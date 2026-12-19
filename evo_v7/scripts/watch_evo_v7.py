"""Live Observatory Dashboard for Evo7 — Neural Genesis (Zero-Template Temporal Graph Discovery)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from evo_v7_genesis import ANATOMY_CLASSES_V7, GenesisGraphV7, analyze_anatomy_v7, graph_diagram_v7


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


def _aggregate_rung2_v7(rows: list[dict]) -> list[dict]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("kind") == "genesis_v7":
            by_id[r["id"]].append(r)
    agg = []
    for cid, grp in by_id.items():
        st = [r for r in grp if r.get("stable")]
        if not st:
            continue
        rep = st[0]
        raw = float(statistics.mean(r.get("raw_overall", 0.0) for r in st))
        bpt = float(statistics.mean(r.get("val_bpt", 9.99) for r in st))
        tps = float(statistics.mean(r.get("tokens_per_second", 0.0) for r in st))
        axes_keys = ("reasoning", "memory", "adaptability", "evo4_overall", "evo5_new_mean")
        axes = {k: float(statistics.mean(r.get("axes", {}).get(k, 0.0) for r in st)) for k in axes_keys}
        an = rep.get("anatomy") or analyze_anatomy_v7(GenesisGraphV7.from_dict(rep["genome"]))
        agg.append({
            "id": cid,
            "n_seeds": len(st),
            "stage": rep.get("stage", "soup"),
            "gen": int(rep.get("gen", -1)),
            "origin": rep.get("origin", "random_soup"),
            "promo_role": rep.get("promo_role", "soup"),
            "anatomy": an,
            "anatomy_class": an.get("anatomy_class", rep.get("anatomy_class", "?")),
            "diagram": rep.get("diagram", ""),
            "genome": rep["genome"],
            "raw_overall": raw,
            "val_bpt": bpt,
            "tokens_per_second": tps,
            "parameters": int(rep.get("parameters", 0)),
            "total_state_floats": int(rep.get("total_state_floats", 0)),
            "axes": axes,
        })
    agg.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return agg


def _motif_stats(rows: list[dict]) -> dict[str, str]:
    if not rows:
        return {k: "—" for k in ("rec", "conc", "single", "mul", "sub", "dout", "sand", "state", "mdel")}
    ans = [r.get("anatomy", {}) for r in rows]
    n = max(1, len(ans))
    return {
        "rec": f"{100.0 * sum(1 for a in ans if a.get('is_recurrent')) / n:.0f}%",
        "conc": f"{statistics.mean(float(a.get('state_concentration', 0.0)) for a in ans):.2f}",
        "single": f"{100.0 * sum(1 for a in ans if a.get('anatomy_class') == 'single_hub_recurrent') / n:.0f}%",
        "mul": f"{100.0 * sum(1 for a in ans if a.get('has_mul_on_recurrent')) / n:.0f}%",
        "sub": f"{100.0 * sum(1 for a in ans if a.get('has_sub_on_recurrent')) / n:.0f}%",
        "dout": f"{100.0 * sum(1 for a in ans if a.get('has_direct_rec_to_out')) / n:.0f}%",
        "sand": f"{100.0 * sum(1 for a in ans if a.get('has_parallel_sandwich')) / n:.0f}%",
        "state": f"{statistics.mean(float(r.get('total_state_floats', 0)) for r in rows):.0f}",
        "mdel": f"{statistics.mean(float(a.get('max_delay', 0)) for a in ans):.2f}",
    }


def load_live_genesis_v7(run_dir: Path, top_k: int = 15) -> tuple[str, dict]:
    banner = _format_health_banner(run_dir)

    yard_rows = _load_dir_rows(run_dir / "yardsticks")
    r0_rows = [r for r in _load_dir_rows(run_dir / "rung0") if r.get("kind") == "genesis_v7"]
    r1_rows = [r for r in _load_dir_rows(run_dir / "rung1") if r.get("kind") == "genesis_v7"]
    r2_rows = [r for r in _load_dir_rows(run_dir / "rung2") if r.get("kind") == "genesis_v7"]

    r0_soup = [r for r in r0_rows if r.get("stage") == "soup"]
    r0_evo = [r for r in r0_rows if r.get("stage") == "evo"]
    r0_stable = [r for r in r0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
    r0_aborts = Counter(r.get("abort_reason") for r in r0_rows if r.get("abort_reason"))
    r1_stable = [r for r in r1_rows if r.get("stable")]
    r2_agg = _aggregate_rung2_v7(r2_rows)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines: list[str] = list(banner)
    lines.append("# HilbertDelta Evolution v7 — Neural Genesis Observatory (Zero-Template Alien Graphs)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`")
    lines.append(
        f"- **Alien Census:** Rung 0 = `{len(r0_rows)}` (`{len(r0_soup)}` Stage-A Soup + `{len(r0_evo)}` Stage-B Evo; `{len(r0_stable)}` credible) "
        f"→ Rung 1 = `{len(r1_rows)}` (`{len(r1_stable)}` stable) → Rung 2 = `{len(r2_agg)}` full 17-task alien winners (`{len(r2_rows)}` seed runs)"
    )
    if r0_aborts:
        ab_txt = ", ".join(f"{k}:{v}" for k, v in r0_aborts.most_common())
        lines.append(f"- **Early Cutoffs / Faulty-Graph Isolations:** `{ab_txt}`")
    lines.append("")

    # 1. Read-Only Reference Yardsticks (NEVER parents!)
    if yard_rows:
        lines.append("## Read-Only Reference Yardsticks (Zero Privilege — Never Bred in Genesis)")
        lines.append("| Reference | R0 BPT ↓ | R1 Mean ↑ | R2 Raw OVR ↑ | R2 R / M / A | New5 | P / S / tok/s |")
        lines.append("|---|---:|---:|---:|---|---:|---|")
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
                n5 = 100.0 * statistics.mean(r.get("axes", {}).get("evo5_new_mean", 0.0) for r in yr2)
                r2_s, rma_s, n5_s = f"**{raw_m:.2f}%**", f"{rr:.1f} / {rm:.1f} / {ra:.1f}", f"{n5:.1f}%"
            else:
                r2_s, rma_s, n5_s = "—", "—", "—"
            rep = (yr2 or yr1 or yr0)[0]
            p_m = rep.get("parameters", 0) / 1e6
            tps = rep.get("tokens_per_second", 0.0) / 1e3
            lines.append(f"| `{yname}` | {r0_s} | {r1_s} | {r2_s} | {rma_s} | {n5_s} | {p_m:.2f}M / {rep.get('total_state_floats', 0)} / {tps:.0f}k |")
        lines.append("")

    # 2. Emergent Anatomy Atlas (Does recurrence or single-hub emerge over feedforward/FIR?!)
    lines.append("## Emergent Anatomy Atlas (Pure Feedforward vs FIR Delay-Line vs Recurrent Hubs)")
    lines.append("| Anatomy Class | Tried | Fail/Kill % | R0 Credible | Best R0 BPT ↓ | Best R1 ↑ | Best R2 Raw ↑ | Med tok/s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for acls in ANATOMY_CLASSES_V7:
        t0 = [r for r in r0_rows if r.get("anatomy_class") == acls]
        n = len(t0)
        st0 = [r for r in t0 if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
        fails = n - len(st0)
        t1 = [r for r in r1_stable if r.get("anatomy_class") == acls]
        t2 = [r for r in r2_agg if r.get("anatomy_class") == acls]
        best_bpt = f"{min(r['val_bpt'] for r in st0):.3f}" if st0 else "—"
        best_r1 = f"{100.0 * max(r['rung1_mean'] for r in t1):.2f}%" if t1 else "—"
        best_r2 = f"**{100.0 * max(r['raw_overall'] for r in t2):.2f}%**" if t2 else "—"
        tps_vals = [r.get("tokens_per_second", 0.0) for r in st0 if r.get("tokens_per_second", 0.0) > 0]
        med_tps = f"{statistics.median(tps_vals) / 1e3:.0f}k" if tps_vals else "—"
        fail_s = f"{100.0 * fails / n:.0f}%" if n else "—"
        cred_s = f"{100.0 * len(st0) / n:.0f}%" if n else "—"
        lines.append(f"| `{acls}` | {n} | {fail_s} | {cred_s} | {best_bpt} | {best_r1} | {best_r2} | {med_tps} |")
    lines.append("")

    # 3. Emergent Motif Tracker — Do Hilbert-like or Other Organizing Principles Emerge?
    top25_r1 = sorted(r1_stable, key=lambda x: -x["rung1_mean"])[: max(1, len(r1_stable) // 4)] if r1_stable else []
    top10_r2 = r2_agg[:10]
    m_soup = _motif_stats(r0_soup)
    m_evo = _motif_stats(r0_evo)
    m_r1 = _motif_stats(top25_r1)
    m_r2 = _motif_stats(top10_r2)
    lines.append("## Emergent Motif Tracker (What Selection Naturally Discovers From Raw Graphs)")
    lines.append("| Cohort | N | Recurrent | Single-Hub | State Conc | Mul-on-Rec | Sub-on-Rec | Rec→Out | Par-Sandwich | Mean State | Mean Delay |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, cnt, ms in (
        ("Stage-A Random Soup (all)", len(r0_soup), m_soup),
        ("Stage-B Evolved (all)", len(r0_evo), m_evo),
        ("Top-25% Rung-1 Survivors", len(top25_r1), m_r1),
        ("Top-10 Rung-2 Winners", len(top10_r2), m_r2),
    ):
        lines.append(
            f"| {label} | {cnt} | {ms['rec']} | {ms['single']} | {ms['conc']} | {ms['mul']} | {ms['sub']} | {ms['dout']} | {ms['sand']} | {ms['state']} | {ms['mdel']} |"
        )
    lines.append("")

    # 4. Stage B Generation Trajectory (if Stage B has started!)
    evo_r1 = [r for r in r1_stable if r.get("stage") == "evo" and int(r.get("gen", -1)) >= 0]
    if evo_r1:
        by_gen: dict[int, list[dict]] = defaultdict(list)
        for r in evo_r1:
            by_gen[int(r["gen"])].append(r)
        lines.append("## Stage-B Evolution Trajectory (Rung-1 Leaders per Generation)")
        lines.append("| Gen | R1 Survivors | Best R1 ↑ | Best BPT ↓ | Leader Anatomy | Origin |")
        lines.append("|---:|---:|---:|---:|---|---|")
        best_so_far = 0.0
        for g_idx in sorted(by_gen.keys())[-20:]:
            grp = by_gen[g_idx]
            ldr = max(grp, key=lambda x: x["rung1_mean"])
            best_so_far = max(best_so_far, ldr["rung1_mean"])
            lines.append(
                f"| g{g_idx} | {len(grp)} | **{100.0 * ldr['rung1_mean']:.2f}%** (best {100.0 * best_so_far:.2f}%) | "
                f"{min(x['val_bpt'] for x in grp):.3f} | `{ldr['anatomy_class']}` | `{ldr.get('origin', '?')}` |"
            )
        lines.append("")

    # 5. Top Alien Circuits — Rung 2 (Full 17-Task Confirmed)
    if r2_agg:
        lines.append(f"## Top {min(top_k, len(r2_agg))} Alien Circuits — Rung 2 (Full 17-Task Suite)")
        lines.append("| # | Stage/Orig | Anatomy | Raw OVR ↑ | BPT ↓ | R / M / A | New5 | P / S / tok/s | Pre/Core/Post | Circuit Diagram |")
        lines.append("|---:|---|---|---:|---:|---|---:|---|---|---|")
        for idx, r in enumerate(r2_agg[:top_k], 1):
            ax = r["axes"]
            an = r["anatomy"]
            rma = f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f}"
            p_m = r["parameters"] / 1e6
            tps = r["tokens_per_second"] / 1e3
            pcp = f"{an.get('pre_parallel_nodes', 0)}/{an.get('core_nodes', 0)}/{an.get('post_parallel_nodes', 0)}"
            st_lbl = f"{r['stage']}:g{r['gen']}" if r["gen"] >= 0 else r["stage"]
            lines.append(
                f"| {idx} | `{st_lbl}` `{r['origin'][:14]}` | `{r['anatomy_class']}` | **{100.0 * r['raw_overall']:.2f}%** ({r['n_seeds']}s) | "
                f"{r['val_bpt']:.3f} | {rma} | {100.0 * ax['evo5_new_mean']:.1f}% | {p_m:.2f}M / {r['total_state_floats']} / {tps:.0f}k | "
                f"{pcp} | `{r['diagram']}` |"
            )
        lines.append("")

        # Detailed node & edge blueprints of top 3 alien creatures!
        lines.append("### Top 3 Alien Circuit Blueprints (Complete Raw Nodes & Temporal Edges)")
        for idx, r in enumerate(r2_agg[:3], 1):
            g = GenesisGraphV7.from_dict(r["genome"])
            lines.append(
                f"- **#{idx} `{r['id']}` (`{r['anatomy_class']}`, Raw={100.0 * r['raw_overall']:.2f}%, "
                f"BPT={r['val_bpt']:.3f}, State={r['total_state_floats']}, Speed={r['tokens_per_second']/1e3:.0f}k)**"
            )
            nd_list = ", ".join(f"`N{i}:{nd.op}({nd.dim},{nd.bound})`" for i, nd in enumerate(g.nodes))
            ed_list = ", ".join(f"`{e.src}→{e.dst}[t-{e.delay},{e.etype[:3]}]`" for e in g.edges)
            lines.append(f"  - Nodes: {nd_list}")
            lines.append(f"  - Edges: {ed_list}")
        lines.append("")

    # 6. Top Rung-1 Survivors + Cutoff Audit
    if r1_stable:
        top_r1 = sorted(r1_stable, key=lambda r: (-r["rung1_mean"], r["val_bpt"]))[:top_k]
        lines.append(f"## Top {len(top_r1)} Rung-1 Alien Survivors (500 Steps, 6-Task Screen)")
        lines.append("| # | Stage | Anatomy | R1 Mean ↑ | BPT ↓ | XOR | Hop | Expr | Brk | Swt | CF | P / S / tok/s | Circuit |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for idx, r in enumerate(top_r1, 1):
            ta = r.get("task_accuracy", {})
            p_m = r.get("parameters", 0) / 1e6
            tps = r.get("tokens_per_second", 0.0) / 1e3
            st_lbl = f"g{r.get('gen', -1)}" if int(r.get("gen", -1)) >= 0 else "soup"
            lines.append(
                f"| {idx} | `{st_lbl}` | `{r.get('anatomy_class', '?')}` | **{100.0 * r['rung1_mean']:.2f}%** | {r['val_bpt']:.3f} | "
                f"{100.0 * ta.get('bool_xor', 0.0):.0f} | {100.0 * ta.get('hidden_op', 0.0):.0f} | "
                f"{100.0 * ta.get('expr_eval', 0.0):.0f} | {100.0 * ta.get('brackets_v4', 0.0):.0f} | "
                f"{100.0 * ta.get('task_switch_v4', 0.0):.0f} | {100.0 * ta.get('counterfactual', 0.0):.0f} | "
                f"{p_m:.2f}M / {r.get('total_state_floats', 0)} / {tps:.0f}k | `{r.get('diagram', '')[:58]}` |"
            )
        lines.append("")

        audit_roles = ("rung0_bpt", "rung0_slope", "random_cutoff_audit")
        if any(r.get("promo_role") in audit_roles for r in r1_stable):
            lines.append("## Step-150 Cutoff Audit (Stage-A Soup Funnel Validation)")
            lines.append("| Channel | Count | Mean R1 ↑ | Max R1 ↑ | Mean BPT ↓ |")
            lines.append("|---|---:|---:|---:|---:|")
            for role in audit_roles:
                grp = [r for r in r1_stable if r.get("promo_role") == role]
                if grp:
                    lines.append(
                        f"| `{role}` | {len(grp)} | {100.0 * statistics.mean(x['rung1_mean'] for x in grp):.2f}% | "
                        f"{100.0 * max(x['rung1_mean'] for x in grp):.2f}% | {statistics.mean(x['val_bpt'] for x in grp):.3f} |"
                    )
            lines.append("")

    md = "\n".join(lines) + "\n"
    meta = {"n_r0": len(r0_rows), "n_r1": len(r1_rows), "n_r2_archs": len(r2_agg)}
    return md, meta


def write_live_genesis_v7(run_dir: Path, top_k: int = 15) -> str:
    md, _ = load_live_genesis_v7(run_dir, top_k=top_k)
    out_p = run_dir / "LIVE_GENESIS.md"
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
        md = write_live_genesis_v7(args.run_dir, top_k=args.top)
        if args.watch > 0:
            os.system("cls" if os.name == "nt" else "clear")
        print(md, flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
