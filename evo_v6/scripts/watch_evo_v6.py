"""Live Primordial Atlas Dashboard for HilbertDelta Evolution v6 (Zero-Prior Open-Topology Discovery)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
import statistics
import time
from pathlib import Path

from evo_v6_topology import TOPOLOGY_FAMILIES, GenomeV6, ascii_wiring_v6, classify_topology_v6


def _rjson(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # Never call os.kill(pid, 0) on Windows (0 == CTRL_C_EVENT kills the console group!).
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


def _aggregate_rung2(rows: list[dict]) -> list[dict]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    agg = []
    for cid, grp in by_id.items():
        stable_grp = [r for r in grp if r.get("stable")]
        rep = stable_grp[0] if stable_grp else grp[0]
        if not stable_grp:
            continue
        raw = float(statistics.mean(r.get("raw_overall", 0.0) for r in stable_grp))
        bpt = float(statistics.mean(r.get("val_bpt", 9.99) for r in stable_grp))
        tps = float(statistics.mean(r.get("tokens_per_second", 0.0) for r in stable_grp))
        axes_keys = ("reasoning", "memory", "adaptability", "evo4_overall", "evo5_new_mean")
        axes = {k: float(statistics.mean(r.get("axes", {}).get(k, 0.0) for r in stable_grp)) for k in axes_keys}

        # Aggregate exact 2K - K TTC across seeds (strictly average curve first, never max-per-seed!)
        ttc_out = {}
        ttc_rows = [r.get("ttc_probe") for r in stable_grp if isinstance(r.get("ttc_probe"), dict) and r["ttc_probe"].get("curve")]
        if ttc_rows:
            k_train = int(ttc_rows[0].get("train_iters", 1))
            common_ks = sorted(set.intersection(*(set(tr["curve"].keys()) for tr in ttc_rows)), key=lambda x: int(x))
            if common_ks:
                curve = {k: float(statistics.mean(tr["curve"][k] for tr in ttc_rows)) for k in common_ks}
                k_key = str(k_train)
                k2_key = str(2 * k_train)
                if k_key in curve and k2_key in curve:
                    ttc_out = {
                        "train_iters": k_train,
                        "contrast": "2K_minus_K",
                        "k_acc": curve[k_key],
                        "k2_acc": curve[k2_key],
                        "gain_2k_minus_k": curve[k2_key] - curve[k_key],
                        "curve": curve,
                    }

        g = GenomeV6.from_dict(rep["genome"])
        agg.append({
            "id": cid,
            "n_seeds": len(stable_grp),
            "topology": rep.get("topology", classify_topology_v6(g)),
            "wiring": rep.get("wiring", ascii_wiring_v6(g)),
            "promo_role": rep.get("promo_role", "soup"),
            "raw_overall": raw,
            "val_bpt": bpt,
            "tokens_per_second": tps,
            "parameters": int(rep.get("parameters", 0)),
            "total_state_floats": int(rep.get("total_state_floats", g.total_state_floats)),
            "pre_layers_parallel": int(rep.get("pre_layers_parallel", 0)),
            "post_layers_parallel": int(rep.get("post_layers_parallel", 0)),
            "axes": axes,
            "ttc": ttc_out,
            "learned_coeffs": rep.get("learned_coeffs", []),
            "genome": rep["genome"],
            "summary": g.short_summary(),
        })
    agg.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return agg


def load_live_atlas_v6(run_dir: Path, top_k: int = 15) -> tuple[str, dict]:
    banner = _format_health_banner(run_dir)

    yard_rows = _load_dir_rows(run_dir / "yardsticks")
    r0_rows = _load_dir_rows(run_dir / "rung0")
    r1_rows = _load_dir_rows(run_dir / "rung1")
    r2_rows = _load_dir_rows(run_dir / "rung2")
    priors = _rjson(run_dir / "learned_priors.json") if (run_dir / "learned_priors.json").exists() else {}

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    r0_stable = [r for r in r0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
    r0_aborts = Counter(r.get("abort_reason") for r in r0_rows if r.get("abort_reason"))
    r1_stable = [r for r in r1_rows if r.get("stable")]
    r2_agg = _aggregate_rung2(r2_rows)

    lines: list[str] = list(banner)
    lines.append("# HilbertDelta Evolution v6 — Primordial Soup Discovery Atlas (Zero-Prior Stage 1)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`")
    lines.append(
        f"- **Funnel Census:** Rung 0 = `{len(r0_rows)}` blank-slate archs (`{len(r0_stable)}` credible) "
        f"→ Rung 1 = `{len(r1_rows)}` (`{len(r1_stable)}` stable) → Rung 2 = `{len(r2_agg)}` full 17-task alien winners (`{len(r2_rows)}` seed runs)"
    )
    if r0_aborts:
        ab_txt = ", ".join(f"{k}:{v}" for k, v in r0_aborts.most_common())
        lines.append(f"- **Rung-0 Early Cutoffs / Safety Isolations:** `{ab_txt}`")
    lines.append("")

    # 1. Read-Only Reference Yardsticks (NEVER parents in Stage 1!)
    if yard_rows:
        lines.append("## Read-Only Reference Yardsticks (Never Mutated or Bred in Stage 1)")
        lines.append("| Reference | R0 BPT ↓ | R1 Mean ↑ | R2 Raw OVR ↑ | R2 R / M / A | Params / State / tok/s | Wiring |")
        lines.append("|---|---:|---:|---:|---|---|---|")
        by_y: dict[str, list[dict]] = defaultdict(list)
        for r in yard_rows:
            by_y[r.get("promo_role", r["id"])].append(r)
        for yname in sorted(by_y.keys()):
            grp = by_y[yname]
            yr0 = [r for r in grp if int(r.get("rung", -1)) == 0]
            yr1 = [r for r in grp if int(r.get("rung", -1)) == 1]
            yr2 = [r for r in grp if int(r.get("rung", -1)) == 2 and r.get("stable")]
            r0_s = f"{yr0[0]['val_bpt']:.3f}" if (yr0 and yr0[0].get("stable")) else "—"
            r1_s = f"{100.0 * yr1[0]['rung1_mean']:.2f}%" if (yr1 and yr1[0].get("stable")) else "—"
            if yr2:
                raw_m = 100.0 * statistics.mean(r["raw_overall"] for r in yr2)
                rr = 100.0 * statistics.mean(r.get("axes", {}).get("reasoning", 0.0) for r in yr2)
                rm = 100.0 * statistics.mean(r.get("axes", {}).get("memory", 0.0) for r in yr2)
                ra = 100.0 * statistics.mean(r.get("axes", {}).get("adaptability", 0.0) for r in yr2)
                r2_s = f"**{raw_m:.2f}%**"
                rma_s = f"{rr:.1f} / {rm:.1f} / {ra:.1f}"
            else:
                r2_s, rma_s = "—", "—"
            rep = (yr2 or yr1 or yr0)[0]
            p_m = rep.get("parameters", 0) / 1e6
            tps = rep.get("tokens_per_second", 0.0) / 1e3
            lines.append(
                f"| `{yname}` | {r0_s} | {r1_s} | {r2_s} | {rma_s} | "
                f"{p_m:.2f}M / {rep.get('total_state_floats', 0)} / {tps:.0f}k | `{rep.get('wiring', '')[:56]}` |"
            )
        lines.append("")

    # 2. Topology Survival Atlas (all 9 topologies!)
    lines.append("## Topology Survival Atlas (All 9 Open-Wiring Families)")
    lines.append("| Topology Family | Tried | Step-50 Kill | R0 Credible | Top-20% Rate | Best R0 BPT ↓ | Best R1 ↑ | Best R2 Raw ↑ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    bpt_sorted = sorted(r["val_bpt"] for r in r0_stable)
    top20_thresh = bpt_sorted[max(0, int(0.20 * len(bpt_sorted)) - 1)] if bpt_sorted else 5.5
    for topo in TOPOLOGY_FAMILIES:
        t_r0 = [r for r in r0_rows if r.get("topology") == topo]
        n = len(t_r0)
        kills = sum(1 for r in t_r0 if r.get("abort_reason") in ("step50_no_learn", "step50_dead"))
        st_r0 = [r for r in t_r0 if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
        hits = sum(1 for r in st_r0 if r["val_bpt"] <= top20_thresh)
        t_r1 = [r for r in r1_stable if r.get("topology") == topo]
        t_r2 = [r for r in r2_agg if r.get("topology") == topo]
        best_bpt = f"{min(r['val_bpt'] for r in st_r0):.3f}" if st_r0 else "—"
        best_r1 = f"{100.0 * max(r['rung1_mean'] for r in t_r1):.2f}%" if t_r1 else "—"
        best_r2 = f"**{100.0 * max(r['raw_overall'] for r in t_r2):.2f}%**" if t_r2 else "—"
        kill_pct = f"{100.0 * kills / n:.0f}%" if n else "—"
        cred_pct = f"{100.0 * len(st_r0) / n:.0f}%" if n else "—"
        top_pct = f"{100.0 * hits / n:.0f}%" if n else "—"
        lines.append(f"| `{topo}` | {n} | {kill_pct} | {cred_pct} | {top_pct} | {best_bpt} | {best_r1} | {best_r2} |")
    lines.append("")

    # 3. Step-150 Cutoff Audit Table (proving whether early cutoff misses late bloomers!)
    if r1_stable:
        lines.append("## Step-150 Cutoff Audit (Does Early BPT Miss Late-Blooming Alien Topologies?)")
        lines.append("| Rung-0 Promotion Channel | Count | Mean R1 ↑ | Max R1 ↑ | Mean R1 BPT ↓ |")
        lines.append("|---|---:|---:|---:|---:|")
        for role in ("rung0_bpt", "rung0_slope", "random_cutoff_audit"):
            grp = [r for r in r1_stable if r.get("promo_role") == role]
            if not grp:
                continue
            m_r1 = 100.0 * statistics.mean(r["rung1_mean"] for r in grp)
            mx_r1 = 100.0 * max(r["rung1_mean"] for r in grp)
            m_bpt = statistics.mean(r["val_bpt"] for r in grp)
            lines.append(f"| `{role}` | {len(grp)} | {m_r1:.2f}% | {mx_r1:.2f}% | {m_bpt:.3f} |")
        lines.append("")

    # 4. Top Alien Blank-Slate Discoveries — Rung 2 (Full 17-Task Confirmed)
    if r2_agg:
        lines.append(f"## Top {min(top_k, len(r2_agg))} Alien Blank-Slate Discoveries — Rung 2 (Full 17-Task Suite)")
        lines.append("| # | Role | Topology | Raw OVR ↑ | BPT ↓ | R / M / A | New5 | P / S / tok/s | Pre/Post || | Wiring & Summary |")
        lines.append("|---:|---|---|---:|---:|---|---:|---|---|---|")
        for idx, r in enumerate(r2_agg[:top_k], 1):
            ax = r["axes"]
            rma = f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f}"
            p_m = r["parameters"] / 1e6
            tps = r["tokens_per_second"] / 1e3
            par = f"{r['pre_layers_parallel']}/{r['post_layers_parallel']}"
            lines.append(
                f"| {idx} | `{r['promo_role']}` | `{r['topology']}` | **{100.0 * r['raw_overall']:.2f}%** ({r['n_seeds']}s) | "
                f"{r['val_bpt']:.3f} | {rma} | {100.0 * ax['evo5_new_mean']:.1f}% | {p_m:.2f}M / {r['total_state_floats']} / {tps:.0f}k | "
                f"{par} | `{r['wiring']}` |"
            )
        lines.append("")

        # Detailed cards for top 3 Rung-2 alien architectures (equations + learned coeffs!)
        lines.append("### Top 3 Rung-2 Alien Blueprints & Learned Equation Coefficients")
        for idx, r in enumerate(r2_agg[:3], 1):
            lines.append(f"- **#{idx} `{r['id']}` (`{r['topology']}`, Raw={100.0 * r['raw_overall']:.2f}%, BPT={r['val_bpt']:.3f})**")
            lines.append(f"  - Wiring: `{r['wiring']}`")
            lines.append(f"  - Genome: `{r['summary']}`")
            if r["learned_coeffs"]:
                c_parts = []
                for bc in r["learned_coeffs"]:
                    c_parts.append(
                        f"B{bc.get('bank', 0)}[{bc.get('commit_mode', '?')}]: out={bc.get('write_out_scale', 1.0):.2f}, "
                        f"gb={bc.get('gate_bias_mean', 0.0):+.2f}, lerp={bc.get('write_lerp_sig', [])[:2]}, eq=`{bc.get('write_eq', '')[:52]}`"
                    )
                lines.append(f"  - Learned coeffs: {' ; '.join(c_parts)}")
        lines.append("")

        # Exact 2K - K TTC table for Rung-2 recurrent winners
        ttc_winners = [r for r in r2_agg if r.get("ttc") and r["ttc"].get("contrast") == "2K_minus_K"]
        if ttc_winners:
            lines.append("## Exact Test-Time Compute Extrapolation (Unbiased `2K − K` Contrast)")
            lines.append("| Architecture | Topology | Train K | Acc(K) | Acc(2K) | `2K − K` Gain |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for r in sorted(ttc_winners, key=lambda x: -x["ttc"]["gain_2k_minus_k"])[:10]:
                t = r["ttc"]
                lines.append(
                    f"| `{r['id']}` | `{r['topology']}` | {t['train_iters']} | {100.0 * t['k_acc']:.2f}% | "
                    f"{100.0 * t['k2_acc']:.2f}% | **{100.0 * t['gain_2k_minus_k']:+.2f} pp** |"
                )
            lines.append("")

    # 5. Top Rung-1 Survivors (6-Task Fast Cognitive Screen)
    if r1_stable:
        top_r1 = sorted(r1_stable, key=lambda r: (-r["rung1_mean"], r["val_bpt"]))[:top_k]
        lines.append(f"## Top {len(top_r1)} Rung-1 Survivors (500 Steps, 6-Task Fast Screen)")
        lines.append("| # | Role | Topology | R1 Mean ↑ | BPT ↓ | XOR | Hop | Expr | Brk | Swt | CF | P / S / tok/s | Wiring |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for idx, r in enumerate(top_r1, 1):
            ta = r.get("task_accuracy", {})
            p_m = r.get("parameters", 0) / 1e6
            tps = r.get("tokens_per_second", 0.0) / 1e3
            lines.append(
                f"| {idx} | `{r.get('promo_role', 'soup')}` | `{r.get('topology', '?')}` | "
                f"**{100.0 * r['rung1_mean']:.2f}%** | {r['val_bpt']:.3f} | "
                f"{100.0 * ta.get('bool_xor', 0.0):.0f} | {100.0 * ta.get('hidden_op', 0.0):.0f} | "
                f"{100.0 * ta.get('expr_eval', 0.0):.0f} | {100.0 * ta.get('brackets_v4', 0.0):.0f} | "
                f"{100.0 * ta.get('task_switch_v4', 0.0):.0f} | {100.0 * ta.get('counterfactual', 0.0):.0f} | "
                f"{p_m:.2f}M / {r.get('total_state_floats', 0)} / {tps:.0f}k | `{r.get('wiring', '')[:54]}` |"
            )
        lines.append("")

    # 6. Empirical Priors Lift Summary (for Stage 2 Breeding!)
    if priors and priors.get("topology_family"):
        lines.append(f"## Empirical Priors (`learned_priors.json`, N={priors.get('n_rung0_total', 0)}, floor={priors.get('exploration_floor', 0.15):.0%})")
        lines.append("| Gene Axis | Top Enriched Choices (Learned Probability for Stage 2 Breeding) |")
        lines.append("|---|---|")
        for axis in ("topology_family", "layer_kind", "commit_mode", "write_gain", "feedback_mode", "direct_output", "math_sharing", "write_ops"):
            dist = priors.get(axis, {})
            if not dist:
                continue
            top_items = sorted(dist.items(), key=lambda kv: -kv[1])[:5]
            txt = ", ".join(f"`{k}`={100.0 * v:.1f}%" for k, v in top_items)
            lines.append(f"| `{axis}` | {txt} |")
        lines.append("")

    md = "\n".join(lines) + "\n"
    meta = {
        "n_r0": len(r0_rows),
        "n_r0_stable": len(r0_stable),
        "n_r1": len(r1_rows),
        "n_r2_archs": len(r2_agg),
    }
    return md, meta


def write_live_atlas_v6(run_dir: Path, top_k: int = 15) -> str:
    md, _ = load_live_atlas_v6(run_dir, top_k=top_k)
    out_p = run_dir / "LIVE_ATLAS.md"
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
        md = write_live_atlas_v6(args.run_dir, top_k=args.top)
        if args.watch > 0:
            os.system("cls" if os.name == "nt" else "clear")
        print(md, flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
