#!/usr/bin/env python3
"""Live Mission-Control Terminal Dashboard for NM Labs Ever_Evo (read-only WAL SQLite).

Usage (from WorkInProgress/ever_evo):
  ../.venv/bin/python scripts/dashboard_ever_evo.py runs/ever_evo_prod_v1
  ../.venv/bin/python scripts/dashboard_ever_evo.py runs/ever_evo_prod_v1 --interval 15
  ../.venv/bin/python scripts/dashboard_ever_evo.py runs/ever_evo_prod_v1 --no-color
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ever_evo.config import extract_hop2_cf_scores


class _C:
    def __init__(self, enabled: bool):
        self.on = enabled

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def green(self, s: str) -> str:
        return self._w("1;32", s)

    def yellow(self, s: str) -> str:
        return self._w("1;33", s)

    def red(self, s: str) -> str:
        return self._w("1;31", s)

    def cyan(self, s: str) -> str:
        return self._w("1;36", s)

    def magenta(self, s: str) -> str:
        return self._w("1;35", s)


def _bar(frac: float, width: int = 20) -> str:
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _fmt_pct(v: float | None, width: int = 6) -> str:
    if v is None:
        return f"{'--':>{width}}"
    return f"{float(v) * 100.0:{width - 1}.1f}%"


def _fmt_k(v: float | int | None, suffix: str = "k") -> str:
    if v is None:
        return "--"
    fv = float(v)
    if abs(fv) >= 1_000_000:
        return f"{fv / 1_000_000.0:.2f}M"
    if abs(fv) >= 1_000:
        return f"{fv / 1_000.0:.1f}{suffix}"
    return f"{fv:.0f}"


def _fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m:02d}m{ss:02d}s"


def _dna_brief(genome: dict[str, Any]) -> str:
    nodes = genome.get("nodes") or []
    edges = genome.get("edges") or []
    if not nodes:
        return "?"
    ops: list[str] = []
    for nd in nodes[1:-1]:
        op = str(nd.get("op", "?"))
        if op == "component":
            cid = str(nd.get("component_id") or "comp")
            cid = (
                cid.replace("bp_cell_", "")
                .replace("bp_adapter_", "")
                .replace("bp_subgraph_", "")
                .replace("_register_reader", "_rd")
                .replace("_v1", "")
            )
            ops.append(cid)
        else:
            ops.append(op)
    op_str = "+".join(ops[:4]) + ("+" if len(ops) > 4 else "")
    return f"N{len(nodes)}/E{len(edges)} [{op_str}]"


def _query_gpus(slots: list[int]) -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except Exception:
        return []
    want = set(slots) if slots else None
    gpus: list[dict[str, Any]] = []
    for ln in out.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            if want is not None and idx not in want:
                continue
            gpus.append({
                "idx": idx,
                "util": float(parts[1]),
                "mem_used": float(parts[2]),
                "mem_tot": float(parts[3]),
                "power": float(parts[4]),
                "temp": float(parts[5]),
            })
        except ValueError:
            continue
    return gpus


def _load_snapshot(db_path: Path) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    try:
        kv: dict[str, Any] = {}
        for r in con.execute("SELECT key, value_json FROM kv_state"):
            try:
                kv[str(r["key"])] = json.loads(r["value_json"])
            except Exception:
                kv[str(r["key"])] = r["value_json"]

        exp_counts: dict[str, int] = {}
        for r in con.execute(
            "SELECT source_version, rung, COUNT(*) AS n FROM experiments "
            "WHERE is_fixture=0 AND is_sealed_holdout=0 GROUP BY source_version, rung"
        ):
            exp_counts[f"{r['source_version']}_r{r['rung']}"] = int(r["n"])

        ee_rows = [
            dict(r)
            for r in con.execute(
                "SELECT exp_id, arch_id, canonical_hash, seed, stable, quarantined, abort_reason, "
                "origin, stage, host_id, mode, root_founders_json, genome_json, metrics_json, cost_json, created_utc "
                "FROM experiments WHERE source_version='ever_evo' AND rung=2 AND is_fixture=0 AND is_sealed_holdout=0 "
                "ORDER BY created_utc ASC, exp_id ASC"
            )
        ]

        jobs = [
            dict(r)
            for r in con.execute(
                "SELECT job_id, cycle_id, bucket, kind, status, worker_id, physical_gpu_slot, "
                "started_epoch, last_heartbeat_epoch, finished_epoch, attempts, actual_gpu_s, "
                "error_text, payload_json, result_json, updated_utc "
                "FROM jobs ORDER BY started_epoch ASC, job_id ASC"
            )
        ]

        cycles = [
            dict(r)
            for r in con.execute(
                "SELECT cycle_id, cycle_index, status, model_id, token_cost_json, proposal_json, "
                "critique_json, validation_json, decision_json, updated_utc "
                "FROM research_cycles ORDER BY cycle_index ASC"
            )
        ]

        blueprints = [
            dict(r)
            for r in con.execute(
                "SELECT blueprint_id, version, kind, status, name FROM blueprints "
                "WHERE is_fixture=0 ORDER BY status, blueprint_id, version"
            )
        ]

        try:
            vault = [
                dict(r)
                for r in con.execute(
                    "SELECT vault_id, round_num, exp_id, arch_id, canonical_hash, status, novelty_category, "
                    "alien_property, recommended_action, is_conventional_family, scout_tokens, updated_utc "
                    "FROM mechanism_vault ORDER BY round_num DESC, created_utc DESC LIMIT 12"
                )
            ]
        except sqlite3.OperationalError:
            vault = []

        try:
            lessons = [
                dict(r)
                for r in con.execute(
                    "SELECT lesson_id, source_kind, source_id, title, verdict, mechanism_takeaway, "
                    "next_experimental_clue, created_utc FROM research_lessons ORDER BY created_utc DESC LIMIT 6"
                )
            ]
        except sqlite3.OperationalError:
            lessons = []

        now_ep = time.time()
        window_cut = now_ep - 86400.0
        budget_rows = [
            dict(r)
            for r in con.execute(
                "SELECT bucket, reserved_gpu_s, actual_gpu_s, settled, charge_kind, created_epoch, settled_epoch "
                "FROM budget_ledger WHERE settled=0 OR settled_epoch>=? OR (settled_epoch=0 AND created_epoch>=?)",
                (window_cut, window_cut),
            )
        ]

        return {
            "kv": kv,
            "exp_counts": exp_counts,
            "ee_rows": ee_rows,
            "jobs": jobs,
            "cycles": cycles,
            "blueprints": blueprints,
            "vault": vault,
            "lessons": lessons,
            "budget_rows": budget_rows,
        }
    finally:
        con.close()


def _extract_arch_features(genome: dict[str, Any], host_id: str) -> tuple[set[str], set[str]]:
    """Extract (component_and_op_tags, recurrent_families) from a saved Ever_Evo genome dict."""
    tags: set[str] = set()
    families: set[str] = set()

    def _walk(nodes_list: list[dict[str, Any]]) -> None:
        for nd in nodes_list:
            op = str(nd.get("op", ""))
            if op == "component":
                cid = str(nd.get("component_id") or "")
                if "gru" in cid:
                    tags.add("gru")
                    families.add("gru")
                if "hilbert_delta" in cid:
                    tags.add("hilbert_delta")
                    families.add("hilbert_delta")
                if "gated_bilinear" in cid:
                    tags.add("evo8_gated_bilinear")
                    families.add("evo8_gated_bilinear")
                if "d17194ce" in cid:
                    tags.add("evo8_d17194ce")
                    families.add("evo8_d17194ce")
                if "minmax" in cid:
                    tags.add("evo8_minmax")
                if "direct_register_reader" in cid:
                    tags.add("direct_rd")
                if "recurrent_register_reader" in cid:
                    tags.add("recurrent_rd")
                if "gated_register_reader" in cid:
                    tags.add("gated_rd")
                cspec = nd.get("component_spec")
                if isinstance(cspec, dict) and isinstance(cspec.get("nodes"), list):
                    _walk(cspec["nodes"])
            elif op not in ("input", "output", ""):
                tags.add(op)
                if op in ("min", "max"):
                    tags.add("min_max")

    _walk(genome.get("nodes") or [])
    if not families:
        if host_id == "gru_internal_reg":
            families.add("gru")
            tags.add("gru")
        elif host_id == "hilbert_internal_reg":
            families.add("hilbert_delta")
            tags.add("hilbert_delta")
        elif host_id == "evo8_7c608ee3_internal_reg":
            families.add("evo8_gated_bilinear")
            tags.add("evo8_gated_bilinear")
        elif host_id == "evo8_d17194ce_internal_reg":
            families.add("evo8_d17194ce")
            tags.add("evo8_d17194ce")
        else:
            families.add("alien_scratch")
    return tags, families


def _compute_diversity_metrics(ee_archs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Astra's 3 convergence diagnostics: Top-20 N_eff founders, component enrichment, per-family Q."""
    def _founder_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "unique_founders": 0, "effective_founders": 0.0, "top_founder": "-", "top_share": 0.0}
        weights: dict[str, float] = defaultdict(float)
        for it in subset:
            fset = sorted({str(f) for f in (it.get("founders") or []) if str(f)}) or [str(it["hash"])[:12]]
            w = 1.0 / float(len(fset))
            for f in fset:
                weights[f] += w
        tot = sum(weights.values())
        if tot <= 0.0:
            return {"n": len(subset), "unique_founders": 0, "effective_founders": 0.0, "top_founder": "-", "top_share": 0.0}
        probs = sorted(((f, v / tot) for f, v in weights.items()), key=lambda kv: (-kv[1], kv[0]))
        hhi = sum(p * p for _, p in probs)
        n_eff = (1.0 / hhi) if hhi > 0.0 else 0.0
        return {
            "n": len(subset),
            "unique_founders": len(probs),
            "effective_founders": round(n_eff, 2),
            "top_founder": probs[0][0][:12],
            "top_share": round(probs[0][1], 4),
        }

    top20 = sorted(ee_archs, key=lambda x: (-x["q"], -x["swap"], x["hash"]))[:20]
    confirmed = [x for x in ee_archs if int(x["n_seeds"]) >= 2]

    tracked_tags = (
        "gru",
        "hilbert_delta",
        "evo8_gated_bilinear",
        "evo8_d17194ce",
        "silu",
        "convex_lerp",
        "complex_mul",
        "state_query_gate",
        "min_max",
    )
    n_pop = max(1, len(ee_archs))
    n_t20 = max(1, len(top20))
    n_cnf = len(confirmed)
    enrichment: list[dict[str, Any]] = []
    for tg in tracked_tags:
        p_cnt = sum(1 for x in ee_archs if tg in x["tags"])
        t_cnt = sum(1 for x in top20 if tg in x["tags"])
        c_cnt = sum(1 for x in confirmed if tg in x["tags"])
        if p_cnt == 0 and t_cnt == 0 and c_cnt == 0:
            continue
        p_rate = p_cnt / n_pop
        t_rate = t_cnt / n_t20
        c_rate = (c_cnt / n_cnf) if n_cnf > 0 else None
        enrichment.append({
            "tag": tg,
            "pop_rate": p_rate,
            "top20_rate": t_rate,
            "conf_rate": c_rate,
            "top20_ratio": (t_rate / p_rate) if p_rate > 0 else 0.0,
            "conf_ratio": ((c_rate / p_rate) if (c_rate is not None and p_rate > 0) else None),
        })
    enrichment.sort(key=lambda x: (-(x["conf_rate"] if x["conf_rate"] is not None else x["top20_rate"]), -x["top20_ratio"], x["tag"]))

    family_order = ("gru", "hilbert_delta", "evo8_gated_bilinear", "evo8_d17194ce", "alien_scratch")
    by_family: list[dict[str, Any]] = []
    for fam in family_order:
        f_pop = [x for x in ee_archs if fam in x["families"]]
        f_cnf = [x for x in f_pop if int(x["n_seeds"]) >= 2]
        f_s1 = [x for x in f_pop if int(x["n_seeds"]) == 1]
        best_c = max(f_cnf, key=lambda x: (x["q"], x["swap"])) if f_cnf else None
        best_1 = max(f_s1, key=lambda x: (x["q"], x["swap"])) if f_s1 else None
        by_family.append({
            "family": fam,
            "n_pop": len(f_pop),
            "n_conf": len(f_cnf),
            "best_conf": best_c,
            "best_s1": best_1,
        })

    return {
        "top20_founders": _founder_stats(top20),
        "confirmed_founders": _founder_stats(confirmed),
        "n_confirmed": n_cnf,
        "enrichment": enrichment,
        "by_family": by_family,
    }


def _aggregate_ee(ee_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    aborts: Counter[str] = Counter()
    parsed_rows: list[dict[str, Any]] = []

    for r in ee_rows:
        m = json.loads(r["metrics_json"] or "{}")
        c = json.loads(r["cost_json"] or "{}")
        g = json.loads(r["genome_json"] or "{}")
        rfs = json.loads(r.get("root_founders_json") or "[]")
        sw = m.get("world_swap_probe") or {}
        ex_h = extract_hop2_cf_scores(m.get("hop2_cf_probe"))
        rt = m.get("reg_telemetry") or {}
        h1 = ex_h["hop1_cf_both"]
        h2 = ex_h["hop2_cf_both"]
        mh_bal = 0.0
        if h1 is not None and h2 is not None and (h1 + h2) > 1e-9:
            hm = 2.0 * h1 * h2 / (h1 + h2)
            mh_bal = 0.7 * hm + 0.3 * (0.5 * (h1 + h2))
        tags, families = _extract_arch_features(g, str(r.get("host_id") or ""))
        item = {
            "exp_id": r["exp_id"],
            "arch_id": r["arch_id"],
            "hash": r["canonical_hash"],
            "seed": int(r["seed"]),
            "stable": bool(r["stable"]),
            "abort": str(r["abort_reason"] or ""),
            "origin": str(r["origin"] or ""),
            "host_id": str(r.get("host_id") or ""),
            "mode": str(r["mode"] or ""),
            "founders": [str(f) for f in rfs if str(f)] or [str(r["canonical_hash"])[:12]],
            "tags": tags,
            "families": families,
            "q": float(m["quality_q"]) if m.get("quality_q") is not None else None,
            "leg": float(m["evo8_legacy_overall"]) if m.get("evo8_legacy_overall") is not None else None,
            "know": float(m["knowledge_mean"]) if m.get("knowledge_mean") is not None else None,
            "swap": float(sw["both_correct_frac"]) if sw.get("both_correct_frac") is not None else None,
            "unch": float(sw.get("unchanged_acc_mean")) if sw.get("unchanged_acc_mean") is not None else None,
            "flip": float(sw.get("unchanged_incorrect_flip_rate")) if sw.get("unchanged_incorrect_flip_rate") is not None else None,
            "h1": h1,
            "h2": h2,
            "mh_bal": mh_bal,
            "btok": float(rt["bytes_read_per_tok"]) if rt.get("bytes_read_per_tok") is not None else None,
            "pre_btok": float(rt["pre_answer_bytes_per_pos"]) if rt.get("pre_answer_bytes_per_pos") is not None else None,
            "rpos": float(rt["reads_per_eval_pos"]) if rt.get("reads_per_eval_pos") is not None else None,
            "params": int(c.get("parameters") or 0),
            "state": int(c.get("total_state_floats") or 0),
            "tps": float(c.get("tokens_per_second") or 0.0),
            "sec": float(c.get("seconds") or 0.0),
            "dna": _dna_brief(g),
            "created_utc": str(r["created_utc"] or ""),
        }
        parsed_rows.append(item)
        if not item["stable"]:
            aborts[item["abort"] or "unstable"] += 1
        elif item["q"] is not None:
            by_hash[item["hash"]].append(item)

    archs: list[dict[str, Any]] = []
    for h, grp in by_hash.items():
        # Deduplicate by seed
        by_sd = {x["seed"]: x for x in grp}
        vals = list(by_sd.values())
        n = len(vals)
        def _avg(k: str) -> float | None:
            xs = [x[k] for x in vals if x[k] is not None]
            return (sum(xs) / len(xs)) if xs else None
        h1_m, h2_m = _avg("h1"), _avg("h2")
        mh_m = 0.0
        if h1_m is not None and h2_m is not None and (h1_m + h2_m) > 1e-9:
            hm = 2.0 * h1_m * h2_m / (h1_m + h2_m)
            mh_m = 0.7 * hm + 0.3 * (0.5 * (h1_m + h2_m))
        _alias = {
            "structural_mutation": "struct_mut",
            "component_composition": "comp_comp",
            "primitive_scratch": "scratch",
            "unrelated_crossover": "crossover",
            "markov_guided": "markov",
            "shuffled_prior_ctrl": "shuf_ctrl",
            "scout_stepping_stone": "scout_ss",
            "scout_confirm": "scout_cfm",
        }
        origins = sorted({_alias.get(x["origin"].split(":")[-1], x["origin"].split(":")[-1]) for x in vals if x["origin"]})
        archs.append({
            "arch_id": vals[0]["arch_id"],
            "exp_id": vals[-1]["exp_id"],
            "hash": h,
            "n_seeds": n,
            "seeds": sorted(by_sd.keys()),
            "strategy": "/".join(origins[:2])[:16],
            "q": _avg("q") or 0.0,
            "leg": _avg("leg") or 0.0,
            "know": _avg("know") or 0.0,
            "swap": _avg("swap") or 0.0,
            "unch": _avg("unch"),
            "flip": _avg("flip"),
            "h1": h1_m,
            "h2": h2_m,
            "mh_bal": mh_m,
            "btok": _avg("btok"),
            "pre_btok": _avg("pre_btok"),
            "rpos": _avg("rpos"),
            "params": vals[-1]["params"],
            "state": vals[-1]["state"],
            "tps": _avg("tps") or 0.0,
            "dna": vals[-1]["dna"],
            "founders": sorted({f for x in vals for f in x["founders"]}),
            "tags": set().union(*(x["tags"] for x in vals)),
            "families": set().union(*(x["families"] for x in vals)),
            "is_scratch": any("primitive_scratch" in x["origin"] for x in vals),
        })
    return archs, parsed_rows, aborts


def render_dashboard(workspace: Path, *, journal_mode: str = "live", use_color: bool = True) -> str:
    c = _C(use_color)
    db_name = "ever_evo_offline_demo.sqlite" if journal_mode == "offline_demo" else "ever_evo_live.sqlite"
    db_path = workspace / db_name
    if not db_path.exists():
        return f"Waiting for database: {db_path}"

    cfg_path = workspace / ("config_offline_demo.json" if journal_mode == "offline_demo" else "config_live.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    snap = _load_snapshot(db_path)
    kv = snap["kv"]
    jobs = snap["jobs"]
    cycles = snap["cycles"]
    ee_archs, ee_rows, aborts = _aggregate_ee(snap["ee_rows"])

    now_ep = time.time()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    q_cnt = Counter(j["status"] for j in jobs)
    n_tot = len(jobs)
    n_done = q_cnt.get("completed", 0)
    n_leased = q_cnt.get("leased", 0)
    n_pend = q_cnt.get("pending", 0)
    n_fail = q_cnt.get("failed", 0)

    paused = bool(kv.get("paused", False))
    draining = bool(kv.get("drain_requested", False))
    last_rd = int(kv.get("last_reconciled_round", 0) or 0)
    hw_cfg = cfg.get("hardware") or {}
    allowed_slots = list(hw_cfg.get("allowed_gpu_slots") or [4, 5, 6, 7])
    conc_cfg = int(hw_cfg.get("concurrent_jobs_per_gpu", 2) or 2)
    target_lanes = max(1, len(allowed_slots) * conc_cfg)

    if draining:
        st_lbl = c.yellow(f"DRAINING ({n_leased} in-flight)")
    elif paused:
        st_lbl = c.yellow("PAUSED")
    elif n_leased > 0:
        st_lbl = c.green(f"RUNNING ({n_leased}/{target_lanes} lanes active)")
    elif n_pend > 0:
        st_lbl = c.yellow(f"QUEUED ({n_pend} pending, 0 leased)")
    else:
        st_lbl = c.cyan("IDLE / COMPLETED")

    # Overlap & throughput calculation across train_eval jobs
    train_spans = [
        (j["started_epoch"], j["finished_epoch"] if j["finished_epoch"] > 0 else now_ep)
        for j in jobs
        if j["kind"] == "train_eval" and j["started_epoch"] > 0
    ]
    wall_s = (max(b for _, b in train_spans) - min(a for a, _ in train_spans)) if train_spans else 0.0
    lane_s = sum(max(0.0, b - a) for a, b in train_spans)
    avg_lanes = (lane_s / wall_s) if wall_s > 1.0 else 0.0
    n_ee_done = len(ee_rows)
    archs_per_hr = (n_ee_done / (wall_s / 3600.0)) if wall_s > 30.0 else 0.0

    # Budget accounting (24h rolling window)
    bud_tot_cap = float((cfg.get("budget") or {}).get("total_search_gpu_seconds", 36000.0) or 36000.0)
    bud_by_b: dict[str, float] = defaultdict(float)
    lost_gpu_s = 0.0
    for br in snap["budget_rows"]:
        amt = float(br["actual_gpu_s"]) if br["settled"] else float(br["reserved_gpu_s"])
        bud_by_b[str(br["bucket"])] += amt
        if str(br["charge_kind"]) != "measured" and br["settled"]:
            lost_gpu_s += float(br["actual_gpu_s"])
    bud_used = sum(bud_by_b.values())

    lines: list[str] = []
    W = 112
    lines.append(c.bold("=" * W))
    lines.append(
        f"  {c.cyan('NM LABS EVER_EVO -- LIVE MISSION CONTROL')}  |  {st_lbl}  |  {c.dim(now_str)}"
    )
    lines.append(
        f"  Workspace: {c.bold(str(workspace))} ({journal_mode})  |  Reconciled Round: {c.bold(str(last_rd))}  |  "
        f"Width: d={kv.get('seed_library_dim', '?')}  |  Concurrency: c={conc_cfg} ({target_lanes} lanes)"
    )
    lines.append(c.bold("=" * W))

    # GPU live telemetry strip
    gpus = _query_gpus(allowed_slots)
    if gpus:
        g_parts = []
        tot_w = 0.0
        for g in gpus:
            tot_w += g["power"]
            u_s = f"{g['util']:3.0f}%"
            u_col = c.green(u_s) if g["util"] >= 20 else c.yellow(u_s)
            g_parts.append(
                f"GPU{g['idx']}: {u_col} {g['mem_used']/1024:.1f}/{g['mem_tot']/1024:.0f}GB {g['power']:3.0f}W {g['temp']:2.0f}C"
            )
        lines.append("  " + "  |  ".join(g_parts) + f"  |  Total: {c.bold(f'{tot_w:.0f}W')}")

    # Queue + throughput + budget strip
    q_frac = (n_done / n_tot) if n_tot > 0 else 0.0
    lost_str = c.green(f"{lost_gpu_s:.1f}s") if lost_gpu_s <= 0.01 else c.red(f"{lost_gpu_s:.1f}s")
    abort_str = ", ".join(f"{k}:{v}" for k, v in aborts.most_common(3)) if aborts else "none"
    lines.append(
        f"  Queue: {_bar(q_frac, 18)} {n_done}/{n_tot} done (leased={n_leased}, pend={n_pend}, fail={n_fail})  |  "
        f"Rate: {c.bold(f'{archs_per_hr:.1f}')} evals/hr  |  Avg Lanes: {c.bold(f'{avg_lanes:.2f}')}  |  Lost: {lost_str}"
    )
    b_frac = (bud_used / bud_tot_cap) if bud_tot_cap > 0 else 0.0
    ai_cap = bud_tot_cap * float((cfg.get("budget") or {}).get("max_ai_trial_gpu_frac", 0.10) or 0.10)
    lines.append(
        f"  24h Budget: {_bar(b_frac, 18)} {_fmt_k(bud_used, 'k')}/{_fmt_k(bud_tot_cap, 'k')} lane-s ({b_frac*100:.1f}%)  |  "
        f"Exp={_fmt_k(bud_by_b['exploration'])}  Evo={_fmt_k(bud_by_b['evolution'])}  "
        f"AI={_fmt_k(bud_by_b['ai_trial'])}/{_fmt_k(ai_cap)}  |  Aborts: {abort_str}"
    )
    n_ee_r0 = int(snap["exp_counts"].get("ever_evo_r0", 0) or 0)
    r0_fun = kv.get("last_r0_funnel_status") if isinstance(kv.get("last_r0_funnel_status"), dict) else None
    r0_extra = f"  |  R0 Screened={c.bold(str(n_ee_r0))}" if n_ee_r0 > 0 else ""
    if r0_fun and int(r0_fun.get("enqueued", 0) or 0) > 0:
        r0_extra += (
            f" (r{r0_fun.get('round')}: {r0_fun.get('stable')}/{r0_fun.get('enqueued')}->"
            f"prom={r0_fun.get('n_promoted')} in {r0_fun.get('elapsed_s', 0)}s)"
        )
    recent_waves = [
        int((json.loads(r.get("cost_json") or "{}") or {}).get("wave_streams", 0) or 0)
        for r in snap["ee_rows"][-8:]
        if int((json.loads(r.get("cost_json") or "{}") or {}).get("wave_streams", 0) or 0) > 1
    ]
    wave_tag = f"  |  GPU Wave={c.green(f'1proc x {max(recent_waves)}streams')}" if recent_waves else ""
    lines.append(
        f"  Census: Ever_Evo R2={c.bold(str(n_ee_done))} ({len(ee_archs)} unique stable){r0_extra}  |  "
        f"Evo10={snap['exp_counts'].get('evo10_r2', 0)}  |  Evo8 R2={snap['exp_counts'].get('evo8_r2', 0)}  |  "
        f"DeepSeek Cycles={c.bold(str(len(cycles)))}{wave_tag}"
    )

    # Yardsticks & NM Labs Milestone Tracker
    lines.append("")
    lines.append(c.bold("  --- REFERENCE YARDSTICKS (EVO10 H200) & MILESTONE ---"))
    lines.append(
        "  Evo5 Gen27 D192 (2-Hop Record): Q=47.7% | Know=59.3% | Swap=80.2% | H1/H2CF=52.0%/58.0% | P=2.38M S=1024 | 11.0k tok/s"
    )
    lines.append(
        "  Evo10 Direct Specialist       : Q=42.3% | Know=39.4% | Swap=94.0% | H1/H2CF= 2.0%/ 2.0% | P=2.38M S=1024 | 15.0k tok/s"
    )
    ms_hits = [
        x for x in ee_archs
        if int(x["n_seeds"]) >= 2 and int(x["params"]) < 1_000_000
        and x["q"] >= 0.42 and x["swap"] >= 0.85
        and (x["h1"] or 0.0) >= 0.60 and (x["h2"] or 0.0) >= 0.60
    ]
    if ms_hits:
        best_ms = max(ms_hits, key=lambda x: (x["q"], x["mh_bal"]))
        lines.append(
            c.green(
                f"  Milestone (<1M, Sd>=2, Q>=42%, Swap>=85%, H1&H2>=60%): ACHIEVED ({len(ms_hits)})! "
                f"Leader={best_ms['exp_id'].replace('ee:', '')[:20]} Q={_fmt_pct(best_ms['q'])} "
                f"Swap={_fmt_pct(best_ms['swap'])} CF={_fmt_pct(best_ms['h1'])}/{_fmt_pct(best_ms['h2'])}"
            )
        )
    else:
        sub1m = [x for x in ee_archs if int(x["params"]) < 1_000_000 and x["mh_bal"] > 0.0]
        if sub1m:
            def _ms_gap(x: dict[str, Any]) -> float:
                return (
                    max(0.0, 0.42 - x["q"]) * 2.0
                    + max(0.0, 0.85 - x["swap"])
                    + max(0.0, 0.60 - (x["h1"] or 0.0))
                    + max(0.0, 0.60 - (x["h2"] or 0.0))
                )
            cl = min(sub1m, key=lambda x: (_ms_gap(x), -int(x["n_seeds"]), -x["q"]))
            lines.append(
                f"  Milestone (<1M, Sd>=2, Q>=42%, Swap>=85%, H1&H2>=60%): Closest={cl['exp_id'].replace('ee:', '')[:20]} "
                f"(Sd={cl['n_seeds']}) Q={_fmt_pct(cl['q']).strip()} Swap={_fmt_pct(cl['swap']).strip()} "
                f"CF={_fmt_pct(cl['h1']).strip()}/{_fmt_pct(cl['h2']).strip()} P={_fmt_k(cl['params'])}"
            )

    def _render_table(title: str, items: list[dict[str, Any]], *, badge_fn=None) -> None:
        lines.append("")
        lines.append(c.bold(f"  --- {title} ---"))
        hdr = f"  {'#':>2} {'Arch / Exp':<20} {'Sd':>2} {'Q':>6} {'Leg':>6} {'Know':>6} {'Swap':>6} {'H1/H2 CF':>13} {'B/PreB':>9} {'P/S':>11} {'tok/s':>6} {'Strategy / DNA'}"
        lines.append(c.dim(hdr))
        if not items:
            lines.append("     (none yet)")
            return
        for i, it in enumerate(items, 1):
            cf_s = f"{_fmt_pct(it['h1'], 6)}/{_fmt_pct(it['h2'], 6)}"
            b_part = f"{it['btok']:4.0f}" if it["btok"] is not None else "  --"
            p_part = f"{it['pre_btok']:4.0f}" if it.get("pre_btok") is not None else "  --"
            bt_s = f"{b_part}/{p_part}"
            ps_s = f"{_fmt_k(it['params'])}/{it['state']}"
            badge = badge_fn(it) if badge_fn else ""
            if (it["h1"] or 0.0) >= 0.52 and (it["h2"] or 0.0) >= 0.58:
                cf_col = c.green(cf_s)
            elif it["mh_bal"] >= 0.30:
                cf_col = c.cyan(cf_s)
            else:
                cf_col = cf_s
            sw_s = _fmt_pct(it["swap"], 6)
            sw_col = c.green(sw_s) if it["swap"] >= 0.85 else (c.cyan(sw_s) if it["swap"] >= 0.60 else sw_s)
            aid_s = it["exp_id"].replace("ee:", "")[:20]
            lines.append(
                f"  {i:>2} {aid_s:<20} {it['n_seeds']:>2} {_fmt_pct(it['q'], 6)} {_fmt_pct(it['leg'], 6)} "
                f"{_fmt_pct(it['know'], 6)} {sw_col} {cf_col} {bt_s} {ps_s:>11} {_fmt_k(it['tps']):>6} "
                f"{it['strategy']} {it['dna']} {badge}"
            )

    top_mh = sorted(
        [x for x in ee_archs if x["mh_bal"] > 0.0],
        key=lambda x: (-x["mh_bal"], -x["swap"], -x["q"]),
    )[:5]
    _render_table(
        "TOP 5 TWO-HOP MULTI-HOP CHAMPIONS (H1CF / H2CF)",
        top_mh,
        badge_fn=lambda it: c.green("*NEW RECORD*") if ((it["h1"] or 0.0) > 0.52 and (it["h2"] or 0.0) > 0.58) else "",
    )

    top_q = sorted(ee_archs, key=lambda x: (-x["q"], -x["swap"]))[:5]
    _render_table("TOP 5 OVERALL QUALITY (Q) CHAMPIONS", top_q)

    # Compact highlights: Best Direct, Best Alien Scratch, Best Skip-Efficient
    best_dir = sorted(ee_archs, key=lambda x: (-x["swap"], -x["q"]))[:2]
    best_scr = sorted([x for x in ee_archs if x["is_scratch"]], key=lambda x: (-(x["mh_bal"] + 0.5 * x["swap"]), -x["q"]))[:2]
    best_skp = sorted(
        [x for x in ee_archs if x["btok"] is not None and 0.0 < x["btok"] < 7800.0 and x["swap"] >= 0.50],
        key=lambda x: (x["btok"], -x["swap"]),
    )[:2]
    highlights: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for tag, grp in (("DIRECT", best_dir), ("SCRATCH", best_scr), ("SKIP-EFF", best_skp)):
        for it in grp:
            if it["hash"] not in seen_h:
                seen_h.add(it["hash"])
                highlights.append({**it, "_tag": tag})
    _render_table(
        "SPECIALIST HIGHLIGHTS (DIRECT / ALIEN SCRATCH / SELECTIVE SKIP)",
        highlights,
        badge_fn=lambda it: c.magenta(f"[{it.get('_tag', '')}]"),
    )

    # Population Diversity, Founder Independence & Per-Family Progress (Astra's 3 convergence diagnostics)
    div = _compute_diversity_metrics(ee_archs)
    t20f = div["top20_founders"]
    cnff = div["confirmed_founders"]
    lines.append("")
    lines.append(c.bold("  --- POPULATION DIVERSITY & FAMILY CONVERGENCE ---"))
    conv_flag = ""
    if t20f["n"] >= 8 and (t20f["effective_founders"] < 3.0 or t20f["top_share"] > 0.50):
        conv_flag = "  " + c.yellow("[CONVERGENCE WARNING]")
    neff_s = f"{t20f['effective_founders']:.2f}"
    lines.append(
        f"  Top-20 Independent Founders : N_eff={c.bold(neff_s)} "
        f"(unique={t20f['unique_founders']}/{t20f['n']}, top1={t20f['top_founder']} {t20f['top_share']*100:.0f}%)"
        f"  |  Confirmed (Sd>=2, n={div['n_confirmed']}): N_eff={cnff['effective_founders']:.2f} "
        f"(unique={cnff['unique_founders']}){conv_flag}"
    )
    if div["enrichment"]:
        enr_parts = []
        for en in div["enrichment"][:6]:
            if en["conf_rate"] is not None:
                enr_parts.append(
                    f"{en['tag']}: Cnf={en['conf_rate']*100:.0f}%/T20={en['top20_rate']*100:.0f}% vs Pop={en['pop_rate']*100:.0f}% ({en['top20_ratio']:.1f}x)"
                )
            else:
                enr_parts.append(
                    f"{en['tag']}: T20={en['top20_rate']*100:.0f}% vs Pop={en['pop_rate']*100:.0f}% ({en['top20_ratio']:.1f}x)"
                )
        lines.append("  Component Enrichment        : " + " | ".join(enr_parts[:3]))
        if len(enr_parts) > 3:
            lines.append("                                " + " | ".join(enr_parts[3:6]))
    lines.append(c.dim(f"  {'Recurrent Family':<21} {'Pop':>4} {'Cnf':>4}  {'Best Confirmed Q (Sd>=2, Swap / H1-H2CF)':<41} {'Best 1-Seed Q (Swap / H1-H2CF)'}"))
    for fb in div["by_family"]:
        def _fmt_fam_best(it: dict[str, Any] | None) -> str:
            if it is None:
                return "--"
            return f"{_fmt_pct(it['q']).strip()} (Sw={_fmt_pct(it['swap']).strip()} CF={_fmt_pct(it['h1']).strip()}/{_fmt_pct(it['h2']).strip()})"
        lines.append(
            f"  {fb['family']:<21} {fb['n_pop']:>4} {fb['n_conf']:>4}  {_fmt_fam_best(fb['best_conf']):<41} {_fmt_fam_best(fb['best_s1'])}"
        )

    # Live DeepSeek Neural Mechanic Lab Notebook
    lines.append("")
    lines.append(c.bold("  --- LIVE DEEPSEEK NEURAL MECHANIC REVIEWS ---"))
    if not cycles:
        rv_st = kv.get("review_state") or {}
        rv_ev = int((cfg.get("budget") or {}).get("review_trigger_new_evals", 16) or 16)
        done_since = n_ee_done - int(rv_st.get("last_review_eval_count", 0) or 0)
        lines.append(f"  No reviews completed yet ({done_since}/{rv_ev} evals toward next automatic DeepSeek trigger).")
    else:
        for cy in cycles[-5:]:
            tc = json.loads(cy["token_cost_json"] or "{}")
            prop = json.loads(cy["proposal_json"] or "{}")
            crit = json.loads(cy["critique_json"] or "{}")
            val = json.loads(cy["validation_json"] or "{}")
            dec = json.loads(cy["decision_json"] or "{}")
            st_c = str(cy["status"])
            st_col = c.green(st_c) if st_c in ("completed", "validated") else (c.red(st_c) if st_c == "rejected" else c.yellow(st_c))
            act = prop.get("action") or "-"
            pname = str(prop.get("proposal_name") or prop.get("reuse_blueprint_id") or "-")[:42]
            host = str(prop.get("target_host") or "-")
            cver = str(crit.get("verdict") or "-")
            dver = str(dec.get("verdict") or "-")
            toks = int(tc.get("total_tokens", 0) or 0)
            errs = val.get("errors") or []
            err_s = f" | err={errs[0][:50]}" if errs else ""
            pair_s = ""
            ch_ph = ((dec.get("current_host_decision") or {}).get("per_host") or {}).get(host) or (dec.get("per_host") or {}).get(host)
            if isinstance(ch_ph, dict) and ch_ph.get("paired_delta_q_mean") is not None:
                dq = float(ch_ph["paired_delta_q_mean"]) * 100.0
                dleg = float(ch_ph.get("paired_delta_legacy_mean") or 0.0) * 100.0
                csw = float(ch_ph.get("cand_swap_both_mean") or 0.0) * 100.0
                pair_s = f" | dQ={dq:+.1f}pp dLeg={dleg:+.1f}pp Sw={csw:.0f}%"
            lines.append(
                f"  {c.bold(cy['cycle_id'])} [{st_col}] {cy['model_id']} ({_fmt_k(toks)} tok) | "
                f"{act}: {pname} -> {host} | critic={cver} | decision={dver}{pair_s}{err_s}"
            )

    # Promoted / non-initial blueprints
    promoted = [b for b in snap["blueprints"] if b["status"] in ("validated", "established") and not b["blueprint_id"].startswith("bp_cell_")]
    if promoted:
        lines.append("  Promoted Blueprints: " + ", ".join(f"{b['blueprint_id']} v{b['version']} ({b['status']})" for b in promoted))

    # Alien Mechanism Vault, Post-Mortem Lessons & Strategy A/B Scoreboard (v9.4)
    vault_items = snap.get("vault") or []
    lesson_items = snap.get("lessons") or []
    last_scout = kv.get("last_alien_scout_status") or {}
    if vault_items or lesson_items or last_scout:
        lines.append("")
        lines.append(c.bold("  --- ALIEN MECHANISM VAULT, LESSONS & STRATEGY A/B SCOREBOARD ---"))
        by_hash_arch = {x["hash"]: x for x in ee_archs}
        if vault_items:
            lines.append(c.dim(f"  {'Vault ID':<18} {'St':<9} {'Cat':<17} {'Sd':>2} {'Q':>6} {'Swap':>6} {'H2CF':>6}  {'Alien Property'}"))
            for v in vault_items[:6]:
                ai = by_hash_arch.get(v["canonical_hash"])
                sd_s = f"{ai['n_seeds']:>2}" if ai else " ?"
                q_s = _fmt_pct(ai["q"], 6) if ai else "    --"
                sw_s = _fmt_pct(ai["swap"], 6) if ai else "    --"
                h2_s = _fmt_pct(ai["h2"], 6) if ai else "    --"
                st_v = str(v["status"])[:9]
                st_col = c.green(f"{st_v:<9}") if st_v == "confirmed" else (c.cyan(f"{st_v:<9}") if st_v == "bookmarked" else c.dim(f"{st_v:<9}"))
                lines.append(
                    f"  {v['vault_id']:<18} {st_col} {str(v['novelty_category'])[:17]:<17} {sd_s} {q_s} {sw_s} {h2_s}  {str(v['alien_property'])[:52]}"
                )
        elif last_scout:
            lines.append(f"  Scout Status: {last_scout.get('status')} (rd={last_scout.get('ran_during_round')}, added={last_scout.get('bookmarks_added', 0)})")
        if lesson_items:
            for ls in lesson_items[:3]:
                lines.append(
                    f"  Lesson [{ls['source_id']}/{ls['verdict']}]: {str(ls['mechanism_takeaway'])[:94]}"
                )
        # Compact empirical A/B strategy comparison (watch Scout vs Scratch/Evolution!)
        by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ee_rows:
            if not r["stable"] or r["q"] is None:
                continue
            orig_tok = r["origin"].split(":")[-1] if ":" in r["origin"] else r["origin"]
            s_lbl = {
                "primitive_scratch": "scratch",
                "shuffled_prior_ctrl": "shuf_ctrl",
                "markov_guided": "markov",
                "structural_mutation": "struct_mut",
                "unrelated_crossover": "crossover",
                "component_composition": "comp_comp",
                "scout_stepping_stone": "scout_ss",
                "deepseek_mutator": "ds_mut",
                "r0_deepseek_promoted": "r0_ds",
            }.get(orig_tok, "scout_cfm" if r["origin"].startswith("scout_confirm") else "")
            if s_lbl:
                by_strat[s_lbl].append(r)
        if by_strat:
            ab_parts = []
            for sk in ("scratch", "shuf_ctrl", "markov", "struct_mut", "crossover", "scout_ss", "scout_cfm", "ds_mut", "r0_ds"):
                grp = by_strat.get(sk)
                if not grp:
                    continue
                mq = sum(x["q"] for x in grp) / len(grp)
                bh2 = max((x["h2"] or 0.0) for x in grp)
                ab_parts.append(f"{sk}(n={len(grp)}):avgQ={mq*100:.1f}%/maxH2={bh2*100:.0f}%")
            lines.append("  Strategy A/B: " + " | ".join(ab_parts[:4]))
            if len(ab_parts) > 4:
                lines.append("                " + " | ".join(ab_parts[4:]))
        ds_mut_st = kv.get("last_deepseek_mutator_status") if isinstance(kv.get("last_deepseek_mutator_status"), dict) else None
        if ds_mut_st:
            lines.append(
                f"  DeepSeek Mutator: calls={ds_mut_st.get('calls', 0)} | accepted={ds_mut_st.get('total_accepted', 0)} "
                f"| queued={ds_mut_st.get('queue_depth', 0)} | last_valid={ds_mut_st.get('last_n_valid', 0)} "
                f"| status={ds_mut_st.get('status', '-')}"
            )

    # M7 Surrogate Overpropose-and-Filter Live Calibration & A/B Scoreboard (v9.9)
    surr_st = kv.get("last_surrogate_status") if isinstance(kv.get("last_surrogate_status"), dict) else None
    surr_idx = kv.get("surrogate_predictions_index") if isinstance(kv.get("surrogate_predictions_index"), dict) else {}
    if surr_st or surr_idx:
        lines.append("")
        lines.append(c.bold("  --- M7 SURROGATE OVERPROPOSE-AND-FILTER (LIVE A/B & CALIBRATION) ---"))
        if surr_st:
            sst = str(surr_st.get("status", "-"))
            if sst == "active":
                lines.append(
                    f"  Model: {surr_st.get('model_kind', 'M7')} | Tr={surr_st.get('trained_r2', 0)} R2 + {surr_st.get('trained_r0', 0)} R0 "
                    f"(rd {surr_st.get('trained_at_round', '-')}, {surr_st.get('fit_seconds', 0):.1f}s) | "
                    f"Pool {surr_st.get('pool_size', 0)}->{surr_st.get('selected_n', 0)} ({surr_st.get('score_ms', 0):.0f}ms) | "
                    f"Blowups Blocked: {surr_st.get('predicted_blowups_skipped', 0)} (cum={surr_st.get('cumulative_blowups_skipped', 0)})"
                )
            elif sst == "warming_up":
                lines.append(
                    f"  Status: warming_up ({surr_st.get('available_r2', 0)}/{surr_st.get('min_required_r2', 120)} unique R2 archs)"
                )
            else:
                lines.append(f"  Status: {sst} | {str(surr_st.get('error', ''))[:90]}")
        if surr_idx:
            # Join completed R2 runs against their pre-run surrogate prediction & bucket!
            by_sb: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
            q_errs: list[float] = []
            for r in ee_rows:
                sm = surr_idx.get(r["exp_id"])
                if not isinstance(sm, dict):
                    continue
                bk = str(sm.get("bucket", "other"))
                by_sb[bk].append((r, sm))
                if r["stable"] and r["q"] is not None and sm.get("pred_q") is not None:
                    q_errs.append(abs(float(r["q"]) - float(sm["pred_q"])))
            if by_sb:
                cal_s = f"Live Q MAE={100.0*(sum(q_errs)/len(q_errs)):.2f}pp (n={len(q_errs)})" if q_errs else "Live Q MAE=--"
                parts_sb = []
                for bk, lbl in (
                    ("surrogate_ucb", "UCB"),
                    ("surrogate_uncertain", "Uncertain"),
                    ("surrogate_cert_balance", "CertBal"),
                    ("surrogate_skip_audit", "SkipAud"),
                    ("surrogate_ab_control", "AB_Ctrl"),
                ):
                    grp = by_sb.get(bk)
                    if not grp:
                        continue
                    st_g = [r for r, _ in grp if r["stable"] and r["q"] is not None]
                    bl_pct = 100.0 * sum(1 for r, _ in grp if not r["stable"]) / max(1, len(grp))
                    if st_g:
                        mq = 100.0 * sum(r["q"] for r in st_g) / len(st_g)
                        mh2 = 100.0 * max((r["h2"] or 0.0) for r in st_g)
                        parts_sb.append(f"{lbl}(n={len(grp)}):avgQ={mq:.1f}%/maxH2={mh2:.0f}%/bl={bl_pct:.0f}%")
                    else:
                        parts_sb.append(f"{lbl}(n={len(grp)}):bl={bl_pct:.0f}%")
                lines.append(f"  {cal_s}  |  " + " | ".join(parts_sb[:3]))
                if len(parts_sb) > 3:
                    lines.append("  " + " | ".join(parts_sb[3:]))

    # Active in-flight lanes
    leased_jobs = [j for j in jobs if j["status"] == "leased"]
    lines.append("")
    lines.append(c.bold(f"  --- ACTIVE IN-FLIGHT WORKERS ({len(leased_jobs)}/{target_lanes}) ---"))
    if not leased_jobs:
        lines.append("  (none currently leased)")
    else:
        # Print 2 per line for compact display when running 16+ lanes!
        cells: list[str] = []
        for j in sorted(leased_jobs, key=lambda x: (int(x["physical_gpu_slot"]), str(x["worker_id"]))):
            el = _fmt_dur(now_ep - float(j["started_epoch"])) if j["started_epoch"] > 0 else "--"
            hb = f"{int(max(0, now_ep - float(j['last_heartbeat_epoch'])))}s" if j["last_heartbeat_epoch"] > 0 else "--"
            wid_short = str(j["worker_id"]).replace("worker_", "")
            cells.append(f"{wid_short:<8} {j['job_id'][:28]:<28} {el:>6} (hb {hb:>3})")
        for i in range(0, len(cells), 2):
            row_s = "  " + cells[i]
            if i + 1 < len(cells):
                row_s += "  |  " + cells[i + 1]
            lines.append(row_s)

    # Recent completions feed (last 6)
    recent = ee_rows[-6:][::-1]
    lines.append("")
    lines.append(c.bold("  --- RECENT COMPLETIONS (NEWEST FIRST) ---"))
    if not recent:
        lines.append("  (no Ever_Evo completions yet)")
    else:
        for r in recent:
            if not r["stable"]:
                lines.append(
                    f"  {c.red('ABORT')} {r['exp_id'].replace('ee:', ''):<34} | {r['abort']:<20} | P={_fmt_k(r['params'])} S={r['state']}"
                )
            else:
                cf_s = f"{_fmt_pct(r['h1'], 6)}/{_fmt_pct(r['h2'], 6)}"
                lines.append(
                    f"  {c.green('OK   ')} {r['exp_id'].replace('ee:', ''):<34} | Q={_fmt_pct(r['q'], 6)} "
                    f"Swap={_fmt_pct(r['swap'], 6)} CF={cf_s} B/tok={r['btok'] or 0:5.0f} | "
                    f"P={_fmt_k(r['params'])} {_fmt_k(r['tps'])}/s {_fmt_dur(r['sec'])}"
                )

    lines.append(c.bold("=" * W))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path, help="Ever_Evo workspace directory (e.g. runs/ever_evo_prod_v1)")
    ap.add_argument("--journal-mode", choices=("live", "offline_demo"), default="live")
    ap.add_argument("--interval", type=float, default=0.0, help="Auto-refresh interval in seconds (0 = print once)")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    args = ap.parse_args()

    use_color = (not args.no_color) and sys.stdout.isatty()
    if args.interval <= 0.0:
        print(render_dashboard(args.workspace, journal_mode=args.journal_mode, use_color=use_color))
        return 0

    try:
        while True:
            try:
                out = render_dashboard(args.workspace, journal_mode=args.journal_mode, use_color=use_color)
            except sqlite3.OperationalError as exc:
                out = f"[retrying read-only SQLite snapshot: {exc}]"
            sys.stdout.write("\033[2J\033[H" + out + f"\n(Refreshing every {args.interval:g}s -- press Ctrl+C to exit)\n")
            sys.stdout.flush()
            time.sleep(max(1.0, float(args.interval)))
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
