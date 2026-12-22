"""Live Observatory Dashboard for Evo9 (NM Labs) — External 4 MiB Register, 2-Pass Feedback,
Sparse Top-1 Switchboard, 3-Tier Quality Markov & Continuous Mixed-Source Evolution.

Renders `LIVE_EVO9.md` with:
  - Windows-safe PID health banner (NEVER calls os.kill(pid, 0) on Windows!) + wave bar + error.log tail
  - All 6 Read-Only Reference Yardsticks (explicitly `Reg=No`, reporting `Q`, `Fitness`, `Evo8 Legacy`, `Know`)
  - Continuous 6-Source Proposal Productivity & Founder Diversity Telemetry (`eff_div`, `max_family`, `uniq_struct`)
  - 3-Arm Matched Audit Scorecard (`Learned Markov` vs `Shuffled Ctrl` vs `Random Ctrl`) + Top 3-Tier Transitions
  - Closed-Loop Anatomy & Feature Atlas (self-loops vs multi-node loops, register vs zero-register, switchboard, 2-pass)
  - Confirmed Rung-2 Leaderboard (showing `Q`, `Fitness`, `Evo8 Legacy`, World-Swap, Register & Switchboard telemetry)
  - Fresh Untouched Final Confirmation TEST (`final=True`, manifest-filtered Confirmed vs Provisional)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import time

from evo_v9_genesis import ANATOMY_CLASSES_V9, GenesisGraphV9, analyze_anatomy_v9
from run_evo9_nmlabs import _r1_combined_score, aggregate_complete_r2_v9, compute_founder_diversity_metrics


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
            f"STATUS: NO HEARTBEAT YET | error.log entries: {n_err}",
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
        badge = "STATUS: COMPLETED"
    elif state == "CRASHED" or (state == "RUNNING" and not alive):
        badge = "STATUS: STOPPED / CRASHED -- CHECK error.log!"
    elif state == "RUNNING" and stale:
        badge = f"STATUS: STALLED (NO HEARTBEAT FOR {age_str}) -- CHECK error.log!"
    elif n_err > 0 or restarts > 0:
        badge = f"STATUS: RUNNING (RECOVERED {n_err} ERRORS / {restarts} RESTARTS)"
    else:
        badge = "STATUS: RUNNING (HEALTHY)"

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
        show_n = 8 if ("CRASHED" in badge or "STALLED" in badge) else 3
        out.append(f"   Recent error.log (last {min(show_n, n_err)} of {n_err}):")
        for ln in err_lines[-show_n:]:
            out.append(f"     ! {ln[:160]}")
        out.append("================================================================================")
    out.append("")
    return out


def _load_dir(folder: Path) -> list[dict]:
    rows: list[dict] = []
    if not folder.exists():
        return rows
    for p in sorted(folder.glob("*.json")):
        try:
            rows.append(_rjson(p))
        except Exception:
            continue
    return rows


def _fmt_mean_sem(xs: list[float], pct: bool = True) -> str:
    if not xs:
        return "N/A"
    m = statistics.mean(xs)
    sem = (statistics.stdev(xs) / math.sqrt(len(xs))) if len(xs) >= 2 else 0.0
    if pct:
        return f"{100.0 * m:.2f}%±{100.0 * sem:.2f}"
    return f"{m:.3f}±{sem:.3f}"


def _agg_any_complete(rows: list[dict], req_seeds: list[int], allowed_ids: set[str] | None = None, require_final: bool | None = None):
    """Aggregate complete-seed records across BOTH `genesis_v9` AND reference yardsticks (`yardstick_v6`, `yardstick_evo8`)."""
    req_set = set(int(s) for s in req_seeds)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if require_final is not None and bool(r.get("final", False)) != bool(require_final):
            continue
        if allowed_ids is not None and r["id"] not in allowed_ids:
            continue
        by_id[r["id"]].append(r)

    confirmed, provisional = [], []
    for cid, grp in by_id.items():
        per_seed = {int(r["seed"]): r for r in grp if (not req_set or int(r["seed"]) in req_set)}
        stable_grp = [per_seed[s] for s in sorted(per_seed.keys()) if per_seed[s].get("stable")]
        failed_grp = [per_seed[s] for s in sorted(per_seed.keys()) if not per_seed[s].get("stable")]
        if not per_seed:
            continue
        rep = stable_grp[0] if stable_grp else failed_grp[0]

        def _m(k: str, d: float = 0.0) -> float:
            return float(statistics.mean(float(r.get(k, d)) for r in stable_grp)) if stable_grp else d

        axes = {
            k: (float(statistics.mean(float(r.get("axes", {}).get(k, 0.0)) for r in stable_grp)) if stable_grp else 0.0)
            for k in ("reasoning", "memory", "adaptability", "evo8_legacy_overall", "knowledge_mean")
        }
        ws_rows = [r.get("world_swap_probe") for r in stable_grp if isinstance(r.get("world_swap_probe"), dict) and r["world_swap_probe"]]
        ws = {
            k: (float(statistics.mean(float(w.get(k, 0.0)) for w in ws_rows)) if ws_rows else 0.0)
            for k in (
                "world_a_acc", "world_b_acc", "both_correct_frac",
                "unchanged_acc_a", "unchanged_acc_b", "unchanged_stability",
                "disabled_reads_acc", "enabled_a_minus_disabled_a", "oracle_world_a_acc",
            )
        }
        rt_rows = [r.get("reg_telemetry") for r in stable_grp if isinstance(r.get("reg_telemetry"), dict) and r["reg_telemetry"]]
        rt = {
            k: (float(statistics.mean(float(w.get(k, 0.0)) for w in rt_rows)) if rt_rows else 0.0)
            for k in (
                "physical_read_frac", "skipped_read_frac", "value_gated_frac",
                "reads_per_eval_pos", "bytes_read_per_tok", "materialized_gather_bytes_per_tok",
                "bytes_read_per_site", "pre_answer_bytes_per_pos",
                "sw_bypass_frac", "batch1_latency_ms", "batch1_decode_ms_per_tok", "prefill_16tok_ms_per_tok",
            )
        }
        mp_rows = [r.get("memory_probe") for r in stable_grp if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
        mp = {
            k: (float(statistics.mean(float(w.get(k, 0.0)) for w in mp_rows)) if mp_rows else 0.0)
            for k in ("swap_drop", "persist_d9_32_swap_drop")
        }
        n_req = len(req_set) if req_set else len(per_seed)
        rec = {
            "id": cid,
            "kind": rep.get("kind", "genesis_v9"),
            "promo_role": rep.get("promo_role", ""),
            "uses_register": bool(rep.get("uses_register", False)),
            "has_switchboard": bool(rep.get("has_switchboard", False)),
            "has_2pass_feedback": bool(rep.get("has_2pass_feedback", False)),
            "anatomy_class": rep.get("anatomy_class", "?"),
            "n_stable": len(stable_grp),
            "n_failed": len(failed_grp),
            "n_req": n_req,
            "quality_q": _m("quality_q"),
            "fitness": _m("fitness"),
            "evo8_legacy_overall": _m("evo8_legacy_overall"),
            "knowledge_mean": axes.get("knowledge_mean", 0.0),
            "val_bpt": _m("val_bpt", 99.0),
            "tokens_per_second": _m("tokens_per_second"),
            "useful_tokens_per_second": _m("useful_tokens_per_second", _m("tokens_per_second")),
            "batch1_ms_per_tok": float(rt.get("batch1_decode_ms_per_tok", rt.get("batch1_latency_ms", 0.0))),
            "prefill_16tok_ms_per_tok": float(rt.get("prefill_16tok_ms_per_tok", 0.0)),
            "parameters": int(rep.get("parameters", 0)),
            "active_parameters": int(rep.get("active_parameters", rep.get("parameters", 0))),
            "total_state_floats": int(rep.get("total_state_floats", 0)),
            "scratch_state_floats": int(rep.get("scratch_state_floats", 0)),
            "combined_live_state_bytes": int(rep.get("combined_live_state_bytes", int(rep.get("total_state_floats", 0)) * 4)),
            "axes": axes,
            "world_swap_probe": ws,
            "reg_telemetry": rt,
            "memory_probe": mp,
            "diagram": rep.get("diagram", ""),
        }
        if len(failed_grp) == 0 and len(stable_grp) >= n_req:
            confirmed.append(rec)
        else:
            provisional.append(rec)
    confirmed.sort(key=lambda r: (-r["quality_q"], -r["fitness"], r["id"]))
    provisional.sort(key=lambda r: (-r["quality_q"], r["id"]))
    return confirmed, provisional


def render_report_v9(run_dir: Path) -> str:
    cfg = _rjson(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    r2_seeds = cfg.get("r2_seeds", [3201, 3202])
    confirm_seeds = cfg.get("confirm_seeds", [3501, 3502])
    split_tag = "smoke" if cfg.get("smoke_split") else "dev/test"

    r0_rows = _load_dir(run_dir / "rung0")
    r1_rows = _load_dir(run_dir / "rung1")
    r2_rows = _load_dir(run_dir / "rung2")
    ys_rows = _load_dir(run_dir / "yardsticks")
    test_rows = _load_dir(run_dir / "final_test")

    conf_r2, prov_r2 = aggregate_complete_r2_v9(r2_rows, r2_seeds, require_final=False)
    conf_ys, prov_ys = _agg_any_complete(ys_rows, r2_seeds, require_final=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines = _format_health_banner(run_dir)
    lines.append(f"# NM Labs Evo9 — Open Evolution + 4 MiB Toy Register + 2-Pass Feedback + Switchboard (`lib={cfg.get('primitive_lib', 'evo9')}`, `{split_tag}`)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`")
    n_r0_ok = sum(1 for r in r0_rows if r.get("stable"))
    n_r1_ok = sum(1 for r in r1_rows if r.get("stable"))
    src_cnt = Counter(r.get("proposal_source", "?") for r in r0_rows)
    lines.append(
        f"- **Census:** Rung 0 = `{len(r0_rows)}` (`{n_r0_ok}` credible) -> Rung 1 = `{len(r1_rows)}` (`{n_r1_ok}` stable) "
        f"-> Rung 2 = `{len(conf_r2)}` confirmed complete (`{len(prov_r2)}` provisional)"
    )
    lines.append(
        "- **Scoring:** `Q = 0.35R + 0.20M + 0.20A + 0.04Dir + 0.04Asc + 0.07MH + 0.06App + 0.04Cnf` | "
        "`Fitness = Q + clip(0.01*log2(v/250k), -0.04, +0.015)` | `Evo8 Legacy = (R+M+A)/3` (zero external answers!)"
    )
    aborts = Counter(r.get("abort_reason") for r in (r0_rows + r1_rows + r2_rows) if not r.get("stable") and r.get("abort_reason"))
    if aborts:
        ab_s = ", ".join(f"{k}:{v}" for k, v in aborts.most_common(10))
        lines.append(f"- **Early Cutoffs / Safety Isolations:** `{ab_s}`")
    lines.append("")

    # 1) Read-Only Reference Yardsticks
    lines.append("## Read-Only Reference Yardsticks (Zero-Register, Never Bred or Markov-Fit; Evo8 refs run on shared Evo9 token bus)")
    lines.append("| Reference | Kind | Reg | Status | Q | Fitness | Evo8 Leg | Know | R / M / A | P / S / tok/s (useful) | b1 dec / pref ms |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---|---|---|")
    for r in (conf_ys + prov_ys):
        st_s = f"OK ({r['n_stable']}/{r['n_req']})" if r["n_failed"] == 0 and r["n_stable"] >= r["n_req"] else f"PART ({r['n_stable']}/{r['n_req']},{r['n_failed']}f)"
        ax = r["axes"]
        kind_lbl = "Evo9-bus" if r["kind"] == "yardstick_evo8" else "v6-ref"
        lines.append(
            f"| `{r['id']}` | `{kind_lbl}` | No | {st_s} | **{100.0*r['quality_q']:.2f}%** | {100.0*r['fitness']:.2f}% | "
            f"{100.0*r['evo8_legacy_overall']:.2f}% | {100.0*r['knowledge_mean']:.1f}% | "
            f"{100.0*ax.get('reasoning',0):.1f} / {100.0*ax.get('memory',0):.1f} / {100.0*ax.get('adaptability',0):.1f} | "
            f"{r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k ({r['useful_tokens_per_second']/1e3:.0f}k) | "
            f"{r['batch1_ms_per_tok']:.2f} / {r['prefill_16tok_ms_per_tok']:.2f} |"
        )
    if not (conf_ys or prov_ys):
        lines.append("| *(pending)* | — | — | — | — | — | — | — | — | — | — |")
    lines.append("")

    # 2) Continuous 6-Source Proposal Productivity & Founder Diversity
    div_top20 = compute_founder_diversity_metrics(conf_r2, top_k=20)
    lines.append("## Continuous Mixed-Source Proposal Productivity & Founder Diversity")
    lines.append(
        f"- **Top-20 Confirmed R2 Diversity:** `eff_founder_diversity = {div_top20['effective_founder_diversity']:.2f}` | "
        f"`largest_family_share = {100.0*div_top20['largest_family_share']:.1f}%` | "
        f"`unique_structures = {div_top20['unique_structures_top20']}/{div_top20['n']}`"
    )
    lines.append("| Proposal Source | R0 Tried | R0 Cred% | R1 Tested | R2 Conf | Best R1 Comb | Best R2 Q | Best R2 Fit |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    sources = sorted(set(src_cnt.keys()) | {r.get("proposal_source", "?") for r in conf_r2})
    for src in sources:
        s0 = [r for r in r0_rows if r.get("proposal_source") == src]
        s0_ok = [r for r in s0 if r.get("stable")]
        s1 = [r for r in r1_rows if r.get("proposal_source") == src and r.get("stable")]
        s2 = [r for r in conf_r2 if r.get("proposal_source") == src]
        b1 = f"{100.0*max(_r1_combined_score(r) for r in s1):.2f}%" if s1 else "N/A"
        b2q = f"**{100.0*max(r['quality_q'] for r in s2):.2f}%**" if s2 else "N/A"
        b2f = f"{100.0*max(r['fitness'] for r in s2):.2f}%" if s2 else "N/A"
        cred = f"{100.0*len(s0_ok)/max(1,len(s0)):.0f}%" if s0 else "N/A"
        lines.append(f"| `{src}` | {len(s0)} | {cred} | {len(s1)} | {len(s2)} | {b1} | {b2q} | {b2f} |")
    lines.append("")

    # 3) 3-Arm Matched Audit Scorecard (`Learned Markov` vs `Shuffled Ctrl` vs `Random Ctrl`)
    audit_rounds = sorted({int(r.get("audit_round", 0)) for r in r0_rows if r.get("audit_panel") and int(r.get("audit_round", 0)) > 0})
    if audit_rounds:
        lines.append("## 3-Arm Matched Audit Scorecard (Preselected Panels — Zero Selection Bias, Late-Bloomer Safe)")
        lines.append("| Audit Rd | Arm | R0 (Cred) | Audit R1 (n) | Audit R2 Q (ok/plan/fail) | Est GPU-s |")
        lines.append("|---:|---|---:|---|---|---:|")
        r2_by_id: dict[str, list[dict]] = defaultdict(list)
        for r in r2_rows:
            r2_by_id[r["id"]].append(r)
        for ard in audit_rounds:
            for arm in ("learned_markov", "shuffled_ctrl", "random_ctrl"):
                a0 = [r for r in r0_rows if r.get("audit_panel") and int(r.get("audit_round", 0)) == ard and r.get("audit_arm") == arm]
                a0_ok = [r for r in a0 if r.get("stable")]
                a1 = [r for r in r1_rows if r.get("audit_panel") and int(r.get("audit_round", 0)) == ard and r.get("audit_arm") == arm and r.get("stable")]
                a1_vals = [_r1_combined_score(r) for r in a1]
                planned_ids = [r["id"] for r in a0]
                ok_qs = []
                n_fail = 0
                for cid in planned_ids:
                    grp = [x for x in r2_by_id.get(cid, []) if int(x.get("seed", -1)) in set(r2_seeds)]
                    if not grp:
                        continue
                    st = [x for x in grp if x.get("stable")]
                    fl = [x for x in grp if not x.get("stable")]
                    if len(fl) == 0 and len(st) >= len(r2_seeds):
                        ok_qs.append(statistics.mean(float(x.get("quality_q", 0.0)) for x in st))
                    elif fl:
                        n_fail += 1
                gpu_s = sum(float(r.get("allocated_gpu_seconds", r.get("seconds", 0.0))) for r in a0) + sum(
                    float(r.get("allocated_gpu_seconds", r.get("seconds", 0.0))) for r in a1
                )
                for cid in planned_ids:
                    gpu_s += sum(float(x.get("allocated_gpu_seconds", x.get("seconds", 0.0))) for x in r2_by_id.get(cid, []))
                r2_str = f"**{_fmt_mean_sem(ok_qs)}** ({len(ok_qs)}/{len(planned_ids)}/{n_fail}f)" if ok_qs else f"N/A (0/{len(planned_ids)}/{n_fail}f)"
                lines.append(
                    f"| R{ard} | `{arm}` | {len(a0)} ({100.0*len(a0_ok)/max(1,len(a0)):.0f}%) | "
                    f"{_fmt_mean_sem(a1_vals)} ({len(a1_vals)}) | {r2_str} | {gpu_s:.1f}s |"
                )
        lines.append("")

    # Latest 3-Tier Markov learned summary
    mk_files = sorted((run_dir / "markov").glob("markov_g*.json")) if (run_dir / "markov").exists() else []
    if mk_files:
        mk = _rjson(mk_files[-1])
        lines.append(f"### Latest 3-Tier Graph Markov (`{mk_files[-1].name}`, R0={mk.get('n_graphs_fit',0)}, R1={mk.get('n_r1_fit',0)}, R2={mk.get('n_r2_confirmed_fit',0)})")
        for tname in ("elite_top5", "broad_top25", "specialist"):
            td = mk.get("tiers", {}).get(tname, {})
            if not td or td.get("empty"):
                continue
            sk = td.get("skeleton", {})
            reg_p = sk.get("uses_register", {}).get("1", 0.0)
            fb_p = sk.get("has_2pass_feedback", {}).get("1", 0.0)
            sw_p = sk.get("has_switchboard", {}).get("1", 0.0)
            top_t = td.get("top_discoveries", {}).get("pairs", [])[:3]
            tt_s = "; ".join(f"`{x['ctx']}->{x['val']}` (lift={x['lift']:.2f}x, r={x['roots']})" for x in top_t) or "none yet"
            lines.append(f"- **`{tname}`**: P(reg)={100*reg_p:.0f}%, P(2pass)={100*fb_p:.0f}%, P(switch)={100*sw_p:.0f}% | Top: {tt_s}")
        lines.append("")

    # 4) Closed-Loop Anatomy & Feature Atlas
    lines.append("## Closed-Loop Anatomy & Mechanism Atlas")
    lines.append("| Cohort / Slice | R0 Tried | Cred% | R1 Stbl | R2 Conf | Best R2 Q | Best R2 Fit | Med tok/s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    slices = [
        (cls, lambda r, c=cls: r.get("anatomy_class") == c) for cls in ANATOMY_CLASSES_V9
    ] + [
        ("strict_single_vector", lambda r: bool(r.get("anatomy", {}).get("is_strict_single_vector"))),
        ("multi_node_closed_loop", lambda r: len(r.get("anatomy", {}).get("multi_node_closed_loops", [])) > 0),
        ("uses_register", lambda r: bool(r.get("uses_register"))),
        ("zero_register", lambda r: not bool(r.get("uses_register"))),
        ("has_switchboard", lambda r: bool(r.get("has_switchboard"))),
        ("has_2pass_feedback", lambda r: bool(r.get("has_2pass_feedback"))),
    ]
    for name, pred in slices:
        s0 = [r for r in r0_rows if r.get("kind") == "genesis_v9" and pred(r)]
        s0_ok = [r for r in s0 if r.get("stable")]
        s1 = [r for r in r1_rows if r.get("kind") == "genesis_v9" and r.get("stable") and pred(r)]
        s2 = [r for r in conf_r2 if pred(r)]
        cred = f"{100.0*len(s0_ok)/max(1,len(s0)):.0f}%" if s0 else "N/A"
        bq = f"**{100.0*max(r['quality_q'] for r in s2):.2f}%**" if s2 else "—"
        bf = f"{100.0*max(r['fitness'] for r in s2):.2f}%" if s2 else "—"
        mtps = f"{statistics.median([r['tokens_per_second'] for r in s0_ok])/1e3:.0f}k" if s0_ok else "—"
        lines.append(f"| `{name}` | {len(s0)} | {cred} | {len(s1)} | {len(s2)} | {bq} | {bf} | {mtps} |")
    lines.append("")

    # 5) Confirmed Rung-2 Leaderboard (Side-by-Side Q, Fitness, Evo8 Legacy, World-Swap & Register Telemetry!)
    lines.append("## Top 15 Confirmed Rung-2 Architectures (Complete Seed Sets — Ranked by Quality `Q`)")
    lines.append("| # | ID | Src | Flags | Q | Fit | Evo8 Leg | Know | Swap Both/UnchAcc/Stab/ΔA | Reg RdPos/LogB(MatB)/PreB | Mem d9-32(Jnt) | P(Act/Tot) / S(del+scr) / tok/s (useful) |")
    lines.append("|---:|---|---|---|---:|---:|---:|---:|---|---|---|---|")
    for idx, r in enumerate(conf_r2[:15], 1):
        fl = ("R" if r["uses_register"] else "-") + ("S" if r["has_switchboard"] else "-") + ("F" if r["has_2pass_feedback"] else "-")
        ws = r.get("world_swap_probe", {})
        unch_acc = 0.5 * (ws.get("unchanged_acc_a", 0.0) + ws.get("unchanged_acc_b", 0.0))
        d_a = ws.get("world_a_acc", 0.0) - ws.get("disabled_reads_acc", 0.0)
        sw_s = f"{100*ws.get('both_correct_frac',0):.0f}%/{100*unch_acc:.0f}%/{100*ws.get('unchanged_stability',0):.0f}%/{100*d_a:+.0f}" if ws else "—"
        rt = r.get("reg_telemetry", {})
        rt_s = (
            f"{rt.get('reads_per_eval_pos',0):.2f}/"
            f"{rt.get('bytes_read_per_tok',0):.0f}({rt.get('materialized_gather_bytes_per_tok',0):.0f})B/"
            f"{rt.get('pre_answer_bytes_per_pos',0):.0f}B"
        ) if r["uses_register"] else "no-reg"
        mp = r.get("memory_probe", {})
        mp_s = f"{100*mp.get('persist_d9_32_swap_drop',0):+.1f}({100*mp.get('joint_swap_drop', mp.get('swap_drop', 0)):+.1f})" if mp else "—"
        u_tps = r.get("useful_tokens_per_second", r["tokens_per_second"])
        s_str = f"{r['total_state_floats']}+{r.get('scratch_state_floats',0)}s" if r.get("scratch_state_floats", 0) > 0 else f"{r['total_state_floats']}"
        p_str = f"{r['active_parameters']/1e6:.2f}/{r['parameters']/1e6:.2f}M / {s_str} / {r['tokens_per_second']/1e3:.0f}k ({u_tps/1e3:.0f}k)"
        lines.append(
            f"| {idx} | `{r['id']}` | `{r['proposal_source'][:10]}` | `{fl}` | **{100.0*r['quality_q']:.2f}%** | "
            f"{100.0*r['fitness']:.2f}% | {100.0*r['evo8_legacy_overall']:.2f}% | {100.0*r['knowledge_mean']:.1f}% | "
            f"{sw_s} | {rt_s} | {mp_s} | {p_str} |"
        )
    if not conf_r2:
        lines.append("| — | *(pending)* | — | — | — | — | — | — | — | — | — | — |")
    lines.append("")

    if conf_r2:
        lines.append("### Top 3 Confirmed Rung-2 Blueprints")
        for idx, r in enumerate(conf_r2[:3], 1):
            lines.append(f"- **#{idx} `{r['id']}`** (`{r['anatomy_class']}`, `Q={100*r['quality_q']:.2f}%`, `Fit={100*r['fitness']:.2f}%`, `Evo8={100*r['evo8_legacy_overall']:.2f}%`): `{r['diagram']}`")
        lines.append("")

    # 6) Fresh Untouched Final Confirmation TEST (`final=True`, Manifest-Filtered!)
    fm_path = run_dir / "final_manifest.json"
    if fm_path.exists() or test_rows:
        allowed = None
        slots_map: dict[str, str] = {}
        if fm_path.exists():
            fm = _rjson(fm_path)
            allowed = {x["id"] for x in fm.get("finalists", [])} | {x["id"] for x in fm.get("references", [])}
            for x in fm.get("finalists", []):
                slots_map[x["id"]] = x.get("finalist_slot", "finalist")
            for x in fm.get("references", []):
                slots_map[x["id"]] = "reference"
        conf_t, prov_t = _agg_any_complete(test_rows, confirm_seeds, allowed_ids=allowed, require_final=True)
        lines.append(f"## Fresh Untouched Final Confirmation TEST (`final=True`, `split={'smoke' if cfg.get('smoke_split') else 'test'}`, seeds={confirm_seeds})")
        lines.append("| ID | Slot | Flags | Status | TEST Q | TEST Fit | Evo8 Leg | Know | Swap Both/Unch/Dis | P(Act/Tot) / S / tok/s (useful) | b1 dec / pref ms |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---|---|---|")
        for r in (conf_t + prov_t):
            st_s = f"OK ({r['n_stable']}/{r['n_req']})" if r["n_failed"] == 0 and r["n_stable"] >= r["n_req"] else f"PROV ({r['n_stable']}/{r['n_req']},{r['n_failed']}f)"
            fl = ("R" if r["uses_register"] else "-") + ("S" if r["has_switchboard"] else "-") + ("F" if r["has_2pass_feedback"] else "-")
            ws = r.get("world_swap_probe", {})
            sw_s = f"{100*ws.get('both_correct_frac',0):.0f}%/{100*ws.get('unchanged_stability',0):.0f}%/{100*ws.get('disabled_reads_acc',0):.0f}%" if ws else "—"
            p_str = f"{r['active_parameters']/1e6:.2f}/{r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k ({r['useful_tokens_per_second']/1e3:.0f}k)"
            lines.append(
                f"| `{r['id']}` | `{slots_map.get(r['id'], r['promo_role'])}` | `{fl}` | {st_s} | **{100.0*r['quality_q']:.2f}%** | "
                f"{100.0*r['fitness']:.2f}% | {100.0*r['evo8_legacy_overall']:.2f}% | {100.0*r['knowledge_mean']:.1f}% | "
                f"{sw_s} | {p_str} | {r['batch1_ms_per_tok']:.2f} / {r['prefill_16tok_ms_per_tok']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--interval", type=int, default=0, help="Refresh interval in seconds (0 = render once)")
    args = ap.parse_args()

    while True:
        txt = render_report_v9(args.run_dir)
        out_p = args.run_dir / "LIVE_EVO9.md"
        tmp_p = out_p.with_suffix(".md.tmp")
        tmp_p.write_text(txt, encoding="utf-8")
        tmp_p.replace(out_p)
        print(txt, flush=True)
        if args.interval <= 0:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
