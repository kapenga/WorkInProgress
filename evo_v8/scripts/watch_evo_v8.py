"""Live Observatory Dashboard for Evo8 — Giant Soup -> Graph Markov -> Speciated Breeding.

Renders `LIVE_EVO8.md` with:
  - Windows-safe PID health banner (NEVER calls os.kill(pid, 0) on Windows!) + wave bar + error.log tail
  - Read-Only Reference Yardsticks (complete-seed validated, printing SwapΔ / ZeroΔ / d9-32 separately!)
  - Stage-2 Graph Markov vs 20% Random Control Scorecard + Top Learned Grammar Transitions (`lift` & `roots`)
  - Emergent Anatomy Atlas (all 5 classes + `strict_single_vector`)
  - Emergent Motif & Lineage Diversity Tracker (`Gate-Cyc`, `Strict1V`, `UniqRoots`, `PersistMem`)
  - Stage-3 Breeding Trajectory
  - Confirmed Rung-2 Leaderboard (all three memory probes `SwapΔ / ZeroΔ / d9-32`, provenance, top-3 blueprints)
  - Failure Telemetry Autopsy (real peak node & actual `max_abs_psi` on blowups!)
  - Fresh Untouched Final TEST (`final=True`, `test_seed_offset=80000`) — Confirmed vs Provisional
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from evo_v8_genesis import ANATOMY_CLASSES_V8, GenesisGraphV8, analyze_anatomy_v8


def _rjson(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # CRITICAL: Never call os.kill(pid, 0) on Windows (0 == CTRL_C_EVENT kills the console group!).
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _format_health_banner(run_dir: Path) -> list[str]:
    status_p = run_dir / "status.json"
    err_p = run_dir / "error.log"

    err_lines: list[str] = []
    if err_p.exists():
        try:
            err_lines = [ln for ln in err_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except Exception:
            err_lines = []
    n_err = len(err_lines)

    st = None
    if status_p.exists():
        try:
            st = _rjson(status_p)
        except Exception:
            st = None

    if st is None:
        return [
            "================================================================================",
            f"⚪ STATUS: NO HEARTBEAT YET | error.log entries: {n_err}",
            "================================================================================",
            "",
        ]

    state = str(st.get("state", "UNKNOWN")).upper()
    pid = int(st.get("pid", 0))
    phase = str(st.get("phase", "?"))
    done = int(st.get("done", 0))
    total = int(st.get("total", 0))
    alive_w = int(st.get("alive_workers", 0))
    tot_w = int(st.get("total_workers", 0))
    restarts = int(st.get("restarts", 0))
    hb_epoch = float(st.get("heartbeat_epoch", 0.0))
    age_s = max(0, int(time.time() - hb_epoch)) if hb_epoch > 0 else -1
    age_str = f"{age_s}s ago" if age_s < 120 else (f"{age_s // 60}m{age_s % 60:02d}s ago" if age_s >= 0 else "unknown")

    alive = _pid_alive(pid)
    stale = (age_s > 900)

    if state == "COMPLETED":
        badge = "✅ STATUS: COMPLETED"
    elif state == "CRASHED" or (state == "RUNNING" and not alive):
        badge = "🔴 STATUS: STOPPED / CRASHED — CHECK error.log!"
    elif state == "RUNNING" and stale:
        badge = f"🔴 STATUS: STALLED (NO HEARTBEAT FOR {age_str}) — CHECK error.log!"
    elif n_err > 0 or restarts > 0:
        badge = f"🟡 STATUS: RUNNING (RECOVERED {n_err} ERRORS / {restarts} RESTARTS)"
    else:
        badge = "🟢 STATUS: RUNNING (HEALTHY)"

    bar = ""
    if total > 0:
        frac = max(0.0, min(1.0, done / float(total)))
        filled = int(round(frac * 20))
        bar = f" | Wave: [{'#' * filled}{'-' * (20 - filled)}] {done}/{total}"

    out = [
        "================================================================================",
        f"{badge}",
        f"   PID={pid} ({'ALIVE' if alive else 'DEAD'}) | Phase: {phase}{bar}",
        f"   Workers: {alive_w}/{tot_w} active | Heartbeat: {age_str} | error.log: {n_err} entries | Restarts: {restarts}",
        "================================================================================",
    ]
    if n_err > 0:
        show_n = 8 if ("🔴" in badge) else 3
        out.append(f"   Recent error.log (last {min(show_n, n_err)} of {n_err}):")
        for ln in err_lines[-show_n:]:
            out.append(f"     ! {ln[:160]}")
        out.append("================================================================================")
    out.append("")
    return out


def _load_dir_rows(folder: Path) -> list[dict]:
    rows: list[dict] = []
    if not folder.exists():
        return rows
    for p in sorted(folder.glob("*.json")):
        try:
            rows.append(_rjson(p))
        except Exception:
            continue
    return rows


def _aggregate_complete_seeds_v8(
    rows: list[dict],
    req_seeds: list[int] | None = None,
    allowed_ids: set[str] | None = None,
    require_final: bool | None = None,
    kind_filter: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Shared complete-seed validator across R2, Yardsticks, and Final TEST (0 failed seeds required)."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if kind_filter is not None and r.get("kind") != kind_filter:
            continue
        if require_final is not None and ("final" in r) and bool(r.get("final", False)) != bool(require_final):
            continue
        cid = r["id"]
        if allowed_ids is not None and cid not in allowed_ids:
            continue
        by_id[cid].append(r)

    if req_seeds is None:
        req_list = sorted({int(r["seed"]) for grp in by_id.values() for r in grp if "seed" in r})
    else:
        req_list = sorted(set(int(s) for s in req_seeds))
    req_set = set(req_list)

    confirmed: list[dict] = []
    provisional: list[dict] = []

    for cid, grp in by_id.items():
        per_seed = {int(r["seed"]): r for r in grp if (not req_set or int(r["seed"]) in req_set)}
        stable_grp = [per_seed[s] for s in sorted(per_seed.keys()) if per_seed[s].get("stable")]
        failed_grp = [per_seed[s] for s in sorted(per_seed.keys()) if not per_seed[s].get("stable")]
        rep = stable_grp[0] if stable_grp else (failed_grp[0] if failed_grp else grp[0])

        per_seed_scores = {
            s: (round(float(per_seed[s].get("raw_overall", 0.0)), 4) if per_seed[s].get("stable") else None)
            for s in sorted(per_seed.keys())
        }
        raw = float(statistics.mean(r.get("raw_overall", 0.0) for r in stable_grp)) if stable_grp else 0.0
        bpt = float(statistics.mean(r.get("val_bpt", 9.99) for r in stable_grp)) if stable_grp else 99.0
        tps = float(statistics.mean(r.get("tokens_per_second", 0.0) for r in stable_grp)) if stable_grp else 0.0
        axes_keys = ("reasoning", "memory", "adaptability", "evo4_overall", "evo5_new_mean")
        axes = {
            k: (float(statistics.mean(r.get("axes", {}).get(k, 0.0) for r in stable_grp)) if stable_grp else 0.0)
            for k in axes_keys
        }
        an = rep.get("anatomy") or (
            analyze_anatomy_v8(GenesisGraphV8.from_dict(rep["genome"]))
            if (rep.get("kind") == "genesis_v8" and rep.get("genome"))
            else {"anatomy_class": rep.get("anatomy_class", "yardstick_ref")}
        )

        mp_rows = [r.get("memory_probe") for r in stable_grp if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
        mem_probe = {}
        if mp_rows:
            sd = float(statistics.mean(m.get("swap_drop", 0.0) for m in mp_rows))
            zd = float(statistics.mean(m.get("zero_drop", 0.0) for m in mp_rows))
            nd = float(statistics.mean(m.get("noise_drop", 0.0) for m in mp_rows))
            pd = float(statistics.mean(m.get("persist_d9_32_swap_drop", m.get("swap_drop", 0.0)) for m in mp_rows))
            mem_probe = {
                "swap_drop": sd,
                "zero_drop": zd,
                "noise_drop": nd,
                "persist_d9_32_swap_drop": pd,
                "uses_memory_causally": bool(sd >= 0.02),
                "uses_persistent_memory": bool(pd >= 0.02),
            }

        n_req = len(req_set) if req_set else len(per_seed)
        rec = {
            "id": cid,
            "kind": rep.get("kind", "genesis_v8"),
            "n_stable": len(stable_grp),
            "n_failed": len(failed_grp),
            "n_req": n_req,
            "per_seed_scores": per_seed_scores,
            "stage": rep.get("stage", "soup"),
            "markov_round": int(rep.get("markov_round", 0)),
            "gen": int(rep.get("gen", -1)),
            "proposal_source": rep.get("proposal_source", "soup"),
            "origin": rep.get("origin", "random_soup"),
            "parent_ids": list(rep.get("parent_ids", [])),
            "root_founders": list(rep.get("root_founders", [cid])),
            "promo_role": rep.get("promo_role", "soup"),
            "anatomy": an,
            "anatomy_class": an.get("anatomy_class", rep.get("anatomy_class", "?")),
            "diagram": rep.get("diagram", ""),
            "genome": rep.get("genome", {}),
            "raw_overall": raw,
            "val_bpt": bpt,
            "tokens_per_second": tps,
            "parameters": int(rep.get("parameters", 0)),
            "total_state_floats": int(rep.get("total_state_floats", 0)),
            "axes": axes,
            "memory_probe": mem_probe,
        }
        is_complete = (len(failed_grp) == 0) and (len(stable_grp) >= n_req) and (n_req > 0)
        if is_complete:
            confirmed.append(rec)
        else:
            provisional.append(rec)

    confirmed.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    provisional.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return confirmed, provisional


def _fmt_mem3(mp: dict | None) -> str:
    """Explicitly format ALL THREE memory probe metrics separately: SwapΔ / ZeroΔ / d9-32!"""
    if not mp:
        return "—"
    return f"{100.0 * mp.get('swap_drop', 0.0):+.1f} / {100.0 * mp.get('zero_drop', 0.0):+.1f} / {100.0 * mp.get('persist_d9_32_swap_drop', 0.0):+.1f}"


def _fmt_pct_or_na(v: float | None, sem: float | None = None, bold: bool = False) -> str:
    if v is None:
        return "N/A"
    core = f"{100.0 * v:.2f}%"
    if sem is not None:
        core = f"{core}±{100.0 * sem:.1f}"
    return f"**{core}**" if bold else core


def _motif_stats_v8(rows: list[dict]) -> dict[str, str]:
    if not rows:
        return {k: "—" for k in ("rec", "single", "strict1v", "gate_c", "mul_c", "sub_c", "mhop", "nz_init", "roots", "persist", "state")}
    ans = [r.get("anatomy", {}) for r in rows]
    n = max(1, len(ans))
    rec_ans = [a for a in ans if a.get("is_recurrent")]
    mp_rows = [r.get("memory_probe") for r in rows if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
    persist_str = f"{100.0 * sum(1 for m in mp_rows if m.get('uses_persistent_memory')) / len(mp_rows):.0f}%" if mp_rows else "—"
    uniq_roots = len({str(rt) for r in rows for rt in (r.get("root_founders") or [r["id"]])})
    return {
        "rec": f"{100.0 * len(rec_ans) / n:.0f}%",
        "single": f"{100.0 * sum(1 for a in ans if a.get('anatomy_class') == 'single_vector_recurrent') / n:.0f}%",
        "strict1v": f"{100.0 * sum(1 for a in ans if a.get('is_strict_single_vector')) / n:.1f}%",
        "gate_c": f"{100.0 * sum(1 for a in ans if a.get('has_full_ternary_gate_in_cycle', a.get('has_gate_in_cycle'))) / n:.0f}%",
        "mul_c": f"{100.0 * sum(1 for a in ans if a.get('has_mul_in_cycle')) / n:.0f}%",
        "sub_c": f"{100.0 * sum(1 for a in ans if a.get('has_sub_in_cycle')) / n:.0f}%",
        "mhop": f"{100.0 * sum(1 for a in ans if a.get('has_multi_hop_feedback')) / n:.0f}%",
        "nz_init": f"{100.0 * sum(1 for a in ans if a.get('non_zero_inits')) / n:.0f}%",
        "roots": str(uniq_roots),
        "persist": persist_str,
        "state": f"{statistics.mean(float(r.get('total_state_floats', 0)) for r in rows):.0f}",
    }


def load_live_evo8(run_dir: Path, top_k: int = 15) -> tuple[str, dict]:
    banner = _format_health_banner(run_dir)
    cfg = _rjson(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    rstate = _rjson(run_dir / "run_state.json") if (run_dir / "run_state.json").exists() else {}
    req_r2_seeds = cfg.get("r2_seeds", None)
    confirm_seeds = cfg.get("confirm_seeds", None)
    prim_lib = cfg.get("primitive_lib", "extended")
    test_offset = cfg.get("test_seed_offset", 80000)

    yard_rows = _load_dir_rows(run_dir / "yardsticks")
    r0_rows = [r for r in _load_dir_rows(run_dir / "rung0") if r.get("kind") == "genesis_v8"]
    r1_rows = [r for r in _load_dir_rows(run_dir / "rung1") if r.get("kind") == "genesis_v8"]
    r2_rows = [r for r in _load_dir_rows(run_dir / "rung2") if r.get("kind") == "genesis_v8"]
    ft_rows = _load_dir_rows(run_dir / "final_test")

    r0_soup = [r for r in r0_rows if r.get("stage") == "soup"]
    r0_mk = [r for r in r0_rows if str(r.get("proposal_source", "")).startswith("markov_r")]
    r0_shuf = [r for r in r0_rows if str(r.get("proposal_source", "")).startswith("markov_shuf_r")]
    r0_ctrl = [r for r in r0_rows if str(r.get("proposal_source", "")).startswith("random_ctrl_r")]
    r0_evo = [r for r in r0_rows if r.get("stage") == "evo"]
    r0_stable = [r for r in r0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
    r0_aborts = Counter(r.get("abort_reason") for r in r0_rows if r.get("abort_reason"))
    r1_stable = [r for r in r1_rows if r.get("stable")]
    r2_conf, r2_prov = _aggregate_complete_seeds_v8(r2_rows, req_seeds=req_r2_seeds, require_final=False, kind_filter="genesis_v8")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines: list[str] = list(banner)
    lines.append(f"# HilbertDelta Evolution v8 — Giant Soup → Graph Markov → Speciated Breeding (`lib={prim_lib}`)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`")
    lines.append(
        f"- **Alien Census:** Rung 0 = `{len(r0_rows)}` (`{len(r0_soup)}` Soup + `{len(r0_mk)}` Markov + `{len(r0_shuf)}` ShufCtrl + `{len(r0_ctrl)}` RandCtrl + `{len(r0_evo)}` Evo; "
        f"`{len(r0_stable)}` credible) → Rung 1 = `{len(r1_rows)}` (`{len(r1_stable)}` stable) → "
        f"Rung 2 = `{len(r2_conf)}` confirmed complete (`{len(r2_prov)}` provisional)"
    )
    lines.append(
        f"- **Protocol:** Equal 3-axis average across `19` scored accuracies (`10` R / `4` M / `5` A); "
        f"R2 = Dev split; Final TEST = fresh untouched `final=True` (`test_seed_offset={test_offset}`)."
    )
    if r0_aborts:
        ab_txt = ", ".join(f"{k}:{v}" for k, v in r0_aborts.most_common())
        lines.append(f"- **3-Point Early Cutoffs / Safety Isolations:** `{ab_txt}`")
    lines.append("")

    # 1. Read-Only Reference Yardsticks (complete-seed validated, ALL 3 memory metrics!)
    if yard_rows:
        lines.append("## Read-Only Reference Yardsticks (Dev Split — Complete-Seed Validated, Never Bred)")
        lines.append("| Reference | R0 BPT ↓ | R1 Mean ↑ | R2 Status | R2 Raw OVR ↑ | R2 R / M / A | New5 | Mem SwapΔ / ZeroΔ / d9–32 | P / S / tok/s |")
        lines.append("|---|---:|---:|---|---:|---|---:|---:|---|")
        yr2_all = [r for r in yard_rows if int(r.get("rung", -1)) == 2]
        yr2_conf, yr2_prov = _aggregate_complete_seeds_v8(yr2_all, req_seeds=req_r2_seeds, require_final=False)
        yr2_map = {r["id"]: (r, True) for r in yr2_conf}
        yr2_map.update({r["id"]: (r, False) for r in yr2_prov})
        by_y: dict[str, list[dict]] = defaultdict(list)
        for r in yard_rows:
            by_y[r.get("promo_role", r["id"])].append(r)
        for yname in sorted(by_y.keys()):
            grp = by_y[yname]
            yr0 = [r for r in grp if int(r.get("rung", -1)) == 0]
            yr1 = [r for r in grp if int(r.get("rung", -1)) == 1]
            cid = grp[0]["id"]
            r0_s = f"{yr0[0]['val_bpt']:.3f}" if (yr0 and yr0[0].get("stable")) else "—"
            r1_s = f"{100.0 * yr1[0]['rung1_mean']:.2f}%" if (yr1 and yr1[0].get("stable")) else "—"
            if cid in yr2_map:
                rec, is_ok = yr2_map[cid]
                st_s = f"OK ({rec['n_stable']}/{rec['n_req']})" if is_ok else f"PARTIAL ({rec['n_stable']}ok/{rec['n_failed']}f)"
                ax = rec["axes"]
                sw_s = _fmt_mem3(rec.get("memory_probe"))
                r2_s = f"**{100.0 * rec['raw_overall']:.2f}%**" if is_ok else f"*{100.0 * rec['raw_overall']:.2f}%*"
                rma_s = f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f}"
                n5_s = f"{100.0 * ax['evo5_new_mean']:.1f}%"
            else:
                st_s, r2_s, rma_s, n5_s, sw_s = "—", "—", "—", "—", "—"
            rep = (yr1 or yr0 or grp)[0]
            p_m = rep.get("parameters", 0) / 1e6
            tps = rep.get("tokens_per_second", 0.0) / 1e3
            lines.append(f"| `{yname}` | {r0_s} | {r1_s} | {st_s} | {r2_s} | {rma_s} | {n5_s} | {sw_s} | {p_m:.2f}M / {rep.get('total_state_floats', 0)} / {tps:.0f}k |")
        lines.append("")

    # 2. Stage-2 Graph Markov vs Matched Shuffled Control & Original Random Control Scorecard
    mk_files = sorted(p for p in run_dir.glob("markov_r*.json") if "_shuf_" not in p.name)
    mk_hist = rstate.get("markov_history", [])
    if mk_files or mk_hist:
        stop_note = f" *(transitioned to Stage 3: `{rstate.get('markov_stopped_reason')}`)*" if rstate.get("markov_stopped_reason") else ""
        lines.append(f"## Stage-2 Graph Markov vs Matched Controls Scorecard (Preselected Independent Audit Panels){stop_note}")
        lines.append("| Round | Arm | N R0 (Cred) | Audit R1 (n) | Audit R2 (ok/plan/all_fail) | Merit R1 Best | Merit R2 Best | Est GPU-s | Status |")
        lines.append("|---:|---|---:|---|---|---:|---:|---:|---|")
        seen_rounds = set()
        for h in sorted(mk_hist, key=lambda x: int(x.get("round", 0))):
            rk = int(h["round"])
            seen_rounds.add(rk)
            arms = h.get("arms", {})
            exp_tag = " (exploratory)" if h.get("exploratory_audit") else ""
            st_lbl = ("IMPROVED" if h.get("improved") else f"flat ({h.get('no_improve_streak', 0)})") + exp_tag
            for arm_k, arm_lbl in (("markov", "Learned Markov"), ("shuf_ctrl", "Shuffled Ctrl"), ("random_ctrl", "Random Ctrl")):
                a = arms.get(arm_k)
                if not a:
                    continue
                cred_s = f"{100.0 * a['r0_cred']:.0f}%" if a.get("r0_cred") is not None else "N/A"
                r1_aud_s = f"{_fmt_pct_or_na(a.get('r1_audit_mean'), a.get('r1_audit_sem'), bold=(arm_k=='markov'))} ({a.get('n_r1_audit_ok', 0)})"
                tot_f = a.get("n_audit_failed_total", a.get("n_r2_audit_failed", 0))
                r2_aud_s = f"{_fmt_pct_or_na(a.get('r2_audit_mean'), a.get('r2_audit_sem'), bold=(arm_k=='markov'))} ({a.get('n_r2_audit_ok', 0)}/{a.get('n_audit_planned', 0)}/{tot_f}f)"
                est_s = a.get("est_gpu_seconds", a.get("gpu_seconds", 0.0))
                lines.append(
                    f"| R{rk} | `{arm_lbl}` | {a.get('n_r0', 0)} ({cred_s}) | {r1_aud_s} | {r2_aud_s} | "
                    f"{_fmt_pct_or_na(a.get('r1_best'))} | {_fmt_pct_or_na(a.get('r2_best'))} | "
                    f"{est_s:.0f}s | {st_lbl if arm_k == 'markov' else 'control'} |"
                )
        for mf in mk_files:
            try:
                rk = int(mf.stem.split("markov_r")[-1])
            except Exception:
                continue
            if rk in seen_rounds:
                continue
            for arm_src, arm_lbl in ((f"markov_r{rk}", "Learned Markov"), (f"markov_shuf_r{rk}", "Shuffled Ctrl"), (f"random_ctrl_r{rk}", "Random Ctrl")):
                r0a = [r for r in r0_rows if r.get("proposal_source") == arm_src]
                r1a = [r for r in r1_stable if r.get("proposal_source") == arm_src]
                cred_s = f"{100.0 * sum(1 for r in r0a if r.get('stable') and r.get('val_bpt', 99.0) < 9.0) / len(r0a):.0f}%" if r0a else "N/A"
                r1_b = _fmt_pct_or_na(max((r["rung1_mean"] for r in r1a), default=None))
                lines.append(f"| R{rk} | `{arm_lbl}` | {len(r0a)} ({cred_s}) | N/A | N/A | {r1_b} | N/A | — | *in progress* |")
        lines.append("")

        latest_mk = _rjson(mk_files[-1])
        td = latest_mk.get("top_discoveries", {})
        if td:
            lines.append(
                f"### Top Learned Graph Markov Transitions (`{mk_files[-1].name}`, fit on "
                f"`{latest_mk.get('n_graphs_fit', 0)}` graphs / `{latest_mk.get('n_unique_roots', 0)}` roots)"
            )
            lines.append("| Level | Connectivity Context | Preferred Op | Prob | Lift vs Unif | Indep. Roots |")
            lines.append("|---|---|---|---:|---:|---:|")
            for lvl, key in (("Role", "roles"), ("Directed Pair", "pairs"), ("2-Hop Triple", "triples"), ("Fan-in Triangle", "triangles")):
                for item in td.get(key, [])[:4]:
                    lines.append(
                        f"| {lvl} | `{item['ctx']}` | `{item['val']}` | {100.0 * item['prob']:.1f}% | **{item['lift']:.2f}×** | {item['roots']} |"
                    )
            lines.append("")

    # 3. Emergent Anatomy Atlas (including Strict Single Vector)
    lines.append("## Emergent Anatomy Atlas (Persistent Vector Structure — Zero-Template)")
    lines.append("| Anatomy Class | R0 Tried | Credible | R1 Tested | R2 Conf | Best R0 BPT ↓ | Best R1 ↑ | Best R2 Raw ↑ | Med tok/s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _atlas_row(label: str, t0: list[dict], t1: list[dict], t2: list[dict]) -> str:
        n = len(t0)
        st0 = [r for r in t0 if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
        best_bpt = f"{min(r['val_bpt'] for r in st0):.3f}" if st0 else "—"
        best_r1 = f"{100.0 * max(r['rung1_mean'] for r in t1):.2f}%" if t1 else "—"
        best_r2 = f"**{100.0 * max(r['raw_overall'] for r in t2):.2f}%**" if t2 else "—"
        tps_vals = [r.get("tokens_per_second", 0.0) for r in st0 if r.get("tokens_per_second", 0.0) > 0]
        med_tps = f"{statistics.median(tps_vals) / 1e3:.0f}k" if tps_vals else "—"
        cred_s = f"{100.0 * len(st0) / n:.0f}%" if n else "—"
        return f"| {label} | {n} | {cred_s} | {len(t1)} | {len(t2)} | {best_bpt} | {best_r1} | {best_r2} | {med_tps} |"

    for acls in ANATOMY_CLASSES_V8:
        lines.append(_atlas_row(
            f"`{acls}`",
            [r for r in r0_rows if r.get("anatomy_class") == acls],
            [r for r in r1_stable if r.get("anatomy_class") == acls],
            [r for r in r2_conf if r.get("anatomy_class") == acls],
        ))
    lines.append(_atlas_row(
        "`strict_single_vector` *(1-vec, 1-slot)*",
        [r for r in r0_rows if r.get("anatomy", {}).get("is_strict_single_vector")],
        [r for r in r1_stable if r.get("anatomy", {}).get("is_strict_single_vector")],
        [r for r in r2_conf if r.get("anatomy", {}).get("is_strict_single_vector")],
    ))
    lines.append("")

    # 4. Emergent Motif & Lineage Diversity Tracker
    top25_r1 = sorted(r1_stable, key=lambda x: -x["rung1_mean"])[: max(1, len(r1_stable) // 4)] if r1_stable else []
    top10_r2 = r2_conf[:10]
    lines.append("## Emergent Motif & Lineage Diversity Tracker")
    lines.append("| Cohort | N | Rec | 1-Vec | Strict1V | Gate3-Cyc | Mul-Cyc | Sub-Cyc | MultiHop | Non0-Init | UniqRoots | PersistMem | State |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, cohort in (
        ("Stage-1 Giant Soup", r0_soup),
        ("Stage-2 Learned Markov", r0_mk),
        ("Stage-2 Shuffled Ctrl", r0_shuf),
        ("Stage-2 Random Ctrl", r0_ctrl),
        ("Stage-3 Speciated Evo", r0_evo),
        ("Top-25% Rung-1", top25_r1),
        ("Top-10 Confirmed R2", top10_r2),
    ):
        ms = _motif_stats_v8(cohort)
        lines.append(
            f"| {label} | {len(cohort)} | {ms['rec']} | {ms['single']} | {ms['strict1v']} | {ms['gate_c']} | "
            f"{ms['mul_c']} | {ms['sub_c']} | {ms['mhop']} | {ms['nz_init']} | {ms['roots']} | {ms['persist']} | {ms['state']} |"
        )
    lines.append("")

    # 5. Stage-3 Evolution Trajectory
    evo_r1 = [r for r in r1_stable if r.get("stage") == "evo" and int(r.get("gen", -1)) >= 0]
    if evo_r1:
        by_gen: dict[int, list[dict]] = defaultdict(list)
        for r in evo_r1:
            by_gen[int(r["gen"])].append(r)
        lines.append("## Stage-3 Speciated Breeding Trajectory (Rung-1 Leaders per Generation)")
        lines.append("| Gen | R1 Survivors | Uniq Roots | Best R1 ↑ | Best BPT ↓ | Leader Anatomy | Origin |")
        lines.append("|---:|---:|---:|---:|---:|---|---|")
        best_so_far = 0.0
        for g_idx in sorted(by_gen.keys())[-20:]:
            grp = by_gen[g_idx]
            ldr = max(grp, key=lambda x: x["rung1_mean"])
            best_so_far = max(best_so_far, ldr["rung1_mean"])
            uroots = len({str((r.get("root_founders") or [r["id"]])[0]) for r in grp})
            lines.append(
                f"| g{g_idx} | {len(grp)} | {uroots} | **{100.0 * ldr['rung1_mean']:.2f}%** (best {100.0 * best_so_far:.2f}%) | "
                f"{min(x['val_bpt'] for x in grp):.3f} | `{ldr['anatomy_class']}` | `{ldr.get('origin', '?')}` |"
            )
        lines.append("")

    # 6. CONFIRMED Rung-2 Leaderboard (Explicitly printing ALL THREE memory probe metrics!)
    if r2_conf:
        lines.append(f"## Top {min(top_k, len(r2_conf))} CONFIRMED Alien Circuits — Rung 2 (All Promised Seeds Complete)")
        lines.append("| # | Source / Orig | Anatomy | Raw OVR ↑ | BPT ↓ | R / M / A | New5 | Mem SwapΔ / ZeroΔ / d9–32 | P / S / tok/s | Root | Circuit |")
        lines.append("|---:|---|---|---:|---:|---|---:|---|---|---|---|")
        for idx, r in enumerate(r2_conf[:top_k], 1):
            ax = r["axes"]
            rma = f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f}"
            mp_s = _fmt_mem3(r.get("memory_probe"))
            p_m = r["parameters"] / 1e6
            tps = r["tokens_per_second"] / 1e3
            rt0 = (r.get("root_founders") or [r["id"]])[0][:8]
            src_lbl = f"{r['proposal_source']}" if r["gen"] < 0 else f"g{r['gen']}:{r['origin'][:10]}"
            lines.append(
                f"| {idx} | `{src_lbl}` | `{r['anatomy_class']}` | **{100.0 * r['raw_overall']:.2f}%** ({r['n_stable']}/{r['n_req']}s) | "
                f"{r['val_bpt']:.3f} | {rma} | {100.0 * ax['evo5_new_mean']:.1f}% | {mp_s} | {p_m:.2f}M / {r['total_state_floats']} / {tps:.0f}k | "
                f"`{rt0}` | `{r['diagram'][:62]}` |"
            )
        lines.append("")

        lines.append("### Top 3 Confirmed Alien Circuit Blueprints (Complete Raw Nodes, Temporal Edges & Provenance)")
        for idx, r in enumerate(r2_conf[:3], 1):
            g = GenesisGraphV8.from_dict(r["genome"])
            mp_txt = _fmt_mem3(r.get("memory_probe"))
            rts = ", ".join(x[:8] for x in r.get("root_founders", [r["id"]]))
            lines.append(
                f"- **#{idx} `{r['id']}` (`{r['anatomy_class']}`, src=`{r['proposal_source']}`, roots=`[{rts}]`, "
                f"Raw={100.0 * r['raw_overall']:.2f}%, BPT={r['val_bpt']:.3f}, State={r['total_state_floats']}, "
                f"Speed={r['tokens_per_second']/1e3:.0f}k, SwapΔ/ZeroΔ/d9-32={mp_txt})**"
            )
            nd_list = ", ".join(f"`N{i}:{nd.op}({nd.dim},{nd.bound},init={nd.init_mode})`" for i, nd in enumerate(g.nodes))
            ed_list = ", ".join(f"`{e.src}→{e.dst}[t-{e.delay},{e.etype[:3]},p{e.port}]`" for e in g.edges)
            lines.append(f"  - Nodes: {nd_list}")
            lines.append(f"  - Edges: {ed_list}")
        lines.append("")

    if r2_prov:
        lines.append(f"## Provisional / Incomplete Rung-2 Entries ({len(r2_prov)} partial or failed-seed models — excluded from confirmed ranking)")
        lines.append("| ID | Source | Anatomy | Seeds OK / Fail / Req | Partial Raw | BPT ↓ |")
        lines.append("|---|---|---|---:|---:|---:|")
        for r in r2_prov[:8]:
            lines.append(f"| `{r['id']}` | `{r['proposal_source']}` | `{r['anatomy_class']}` | {r['n_stable']}/{r['n_failed']}/{r['n_req']} | {100.0 * r['raw_overall']:.2f}% | {r['val_bpt']:.3f} |")
        lines.append("")

    # 7. Real Blowup Failure Telemetry Summary (no masked 999s!)
    blowups = [r for r in (r0_rows + r1_rows + r2_rows) if r.get("abort_reason") == "eval_state_blowup" and r.get("fail_diag")]
    if blowups:
        lines.append(f"## Real State-Blowup Failure Telemetry ({len(blowups)} events logged with actual peak task, state & node)")
        lines.append("| Rung | ID | Anatomy | Actual BPT | Actual max|Ψ| | Peak Node | Task / Replay | Metric |")
        lines.append("|---:|---|---|---:|---:|---|---|---|")
        for r in blowups[-6:]:
            fd = r.get("fail_diag", {})
            pk = f"N{fd['peak_node_idx']} ({fd.get('peak_node_val')})" if "peak_node_idx" in fd else "—"
            tsrc = fd.get("first_bad_task") or fd.get("peak_task") or fd.get("replay_source") or "—"
            lines.append(
                f"| R{r.get('rung', 0)} | `{r['id']}` | `{r.get('anatomy_class', '?')}` | {r.get('val_bpt', 99.0):.3f} | "
                f"{r.get('max_abs_psi', 999.0):.1f} | `{pk}` | `{tsrc}` | `{fd.get('failed_metric', '?')}` |"
            )
        lines.append("")

    # 8. FRESH UNTOUCHED FINAL TEST TABLE (strictly complete-seed validated & manifest-filtered!)
    if ft_rows:
        manifest_p = run_dir / "final_manifest.json"
        allowed_ft = None
        req_ft_seeds = confirm_seeds
        t_off_disp = test_offset
        if manifest_p.exists():
            mf = _rjson(manifest_p)
            req_ft_seeds = mf.get("confirm_seeds", confirm_seeds)
            t_off_disp = mf.get("test_seed_offset", test_offset)
            allowed_ft = {x["id"] for x in mf.get("finalists", [])} | {f"YS_{y}" for y in mf.get("yardsticks", [])}

        ft_conf, ft_prov = _aggregate_complete_seeds_v8(
            ft_rows, req_seeds=req_ft_seeds, allowed_ids=allowed_ft, require_final=True
        )
        lines.append(f"## Fresh Untouched Final Confirmation TEST — CONFIRMED (`final=True`, `seed_offset={t_off_disp}`, Complete Seeds Only)")
        lines.append("| Model / Reference | Source / Anatomy | Seeds | Per-Seed Raw | TEST Raw OVR ↑ | TEST R / M / A | TEST New5 | Mem SwapΔ / ZeroΔ / d9–32 | tok/s |")
        lines.append("|---|---|---|---|---:|---|---:|---:|---:|")
        for r in ft_conf:
            ax = r["axes"]
            sw_s = _fmt_mem3(r.get("memory_probe"))
            ps_s = ", ".join(f"{100.0 * v:.1f}%" for v in r["per_seed_scores"].values() if v is not None)
            lines.append(
                f"| `{r['id']}` | `{r['proposal_source']}` / `{r['anatomy_class']}` | {r['n_stable']}/{r['n_req']} | {ps_s} | "
                f"**{100.0 * r['raw_overall']:.2f}%** | "
                f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f} | "
                f"{100.0 * ax['evo5_new_mean']:.1f}% | {sw_s} | {r['tokens_per_second'] / 1e3:.0f}k |"
            )
        lines.append("")
        if ft_prov:
            lines.append(f"### Provisional / Incomplete Final TEST Entries ({len(ft_prov)} excluded from confirmed TEST)")
            lines.append("| Model | Anatomy | Seeds OK / Fail / Req | Partial Raw |")
            lines.append("|---|---|---|---:|")
            for r in ft_prov:
                lines.append(f"| `{r['id']}` | `{r['anatomy_class']}` | {r['n_stable']}/{r['n_failed']}/{r['n_req']} | {100.0 * r['raw_overall']:.2f}% |")
            lines.append("")

    # 9. Top Rung-1 Survivors
    if r1_stable:
        top_r1 = sorted(r1_stable, key=lambda r: (-r["rung1_mean"], r["val_bpt"]))[:top_k]
        lines.append(f"## Top {len(top_r1)} Rung-1 Alien Survivors (500 Steps, 6-Task Screen)")
        lines.append("| # | Source | Anatomy | R1 Mean ↑ | BPT ↓ | XOR | Hop | Expr | Brk | Swt | CF | P / S / tok/s | Circuit |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for idx, r in enumerate(top_r1, 1):
            ta = r.get("task_accuracy", {})
            p_m = r.get("parameters", 0) / 1e6
            tps = r.get("tokens_per_second", 0.0) / 1e3
            src_lbl = r.get("proposal_source", "soup") if int(r.get("gen", -1)) < 0 else f"g{r.get('gen', -1)}"
            lines.append(
                f"| {idx} | `{src_lbl}` | `{r.get('anatomy_class', '?')}` | **{100.0 * r['rung1_mean']:.2f}%** | {r['val_bpt']:.3f} | "
                f"{100.0 * ta.get('bool_xor', 0.0):.0f} | {100.0 * ta.get('hidden_op', 0.0):.0f} | "
                f"{100.0 * ta.get('expr_eval', 0.0):.0f} | {100.0 * ta.get('brackets_v4', 0.0):.0f} | "
                f"{100.0 * ta.get('task_switch_v4', 0.0):.0f} | {100.0 * ta.get('counterfactual', 0.0):.0f} | "
                f"{p_m:.2f}M / {r.get('total_state_floats', 0)} / {tps:.0f}k | `{r.get('diagram', '')[:54]}` |"
            )
        lines.append("")

    md = "\n".join(lines) + "\n"
    meta = {
        "n_r0": len(r0_rows),
        "n_r1": len(r1_rows),
        "n_r2_confirmed": len(r2_conf),
        "n_r2_provisional": len(r2_prov),
    }
    return md, meta


def write_live_evo8(run_dir: Path, top_k: int = 15) -> str:
    md, _ = load_live_evo8(run_dir, top_k=top_k)
    out_p = run_dir / "LIVE_EVO8.md"
    tmp = out_p.with_suffix(".md.tmp")
    tmp.write_text(md, encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(out_p)
            break
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--watch", type=int, default=0, help="Refresh every N seconds (0=once)")
    args = ap.parse_args()

    while True:
        md = write_live_evo8(args.run_dir, top_k=args.top)
        if args.watch > 0:
            os.system("cls" if os.name == "nt" else "clear")
        print(md, flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
