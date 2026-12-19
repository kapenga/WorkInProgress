"""Live Observatory Dashboard for Evo7 — Neural Genesis v2 (Zero-Template Temporal Graph Discovery)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from evo_v7_genesis import ANATOMY_CLASSES_V7, GenesisGraphV7, analyze_anatomy_v7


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


def _aggregate_rung2_v7(rows: list[dict], req_seeds: list[int] | None = None) -> tuple[list[dict], list[dict]]:
    """Split Rung-2 results strictly into CONFIRMED (all requested seeds stable, 0 failed) vs PROVISIONAL (Astra Bug 4 fix!)."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("kind") == "genesis_v7":
            by_id[r["id"]].append(r)

    if req_seeds is None:
        all_s = sorted({int(r["seed"]) for r in rows if "seed" in r})
        req_set = set(all_s) if all_s else set()
    else:
        req_set = set(int(s) for s in req_seeds)

    confirmed: list[dict] = []
    provisional: list[dict] = []

    for cid, grp in by_id.items():
        # Deduplicate per seed
        per_seed = {int(r["seed"]): r for r in grp if (not req_set or int(r["seed"]) in req_set)}
        stable_grp = [r for r in per_seed.values() if r.get("stable")]
        failed_grp = [r for r in per_seed.values() if not r.get("stable")]
        if not stable_grp:
            continue
        rep = stable_grp[0]
        raw = float(statistics.mean(r.get("raw_overall", 0.0) for r in stable_grp))
        bpt = float(statistics.mean(r.get("val_bpt", 9.99) for r in stable_grp))
        tps = float(statistics.mean(r.get("tokens_per_second", 0.0) for r in stable_grp))
        axes_keys = ("reasoning", "memory", "adaptability", "evo4_overall", "evo5_new_mean")
        axes = {k: float(statistics.mean(r.get("axes", {}).get(k, 0.0) for r in stable_grp)) for k in axes_keys}
        an = rep.get("anatomy") or analyze_anatomy_v7(GenesisGraphV7.from_dict(rep["genome"]))

        # Aggregate functional memory probes across stable seeds
        mp_rows = [r.get("memory_probe") for r in stable_grp if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
        mem_probe = {}
        if mp_rows:
            sd = float(statistics.mean(m.get("swap_drop", 0.0) for m in mp_rows))
            zd = float(statistics.mean(m.get("zero_drop", 0.0) for m in mp_rows))
            nd = float(statistics.mean(m.get("noise_drop", 0.0) for m in mp_rows))
            mem_probe = {
                "swap_drop": sd,
                "zero_drop": zd,
                "noise_drop": nd,
                "uses_memory_causally": bool(sd >= 0.02),
            }

        rec = {
            "id": cid,
            "n_stable": len(stable_grp),
            "n_failed": len(failed_grp),
            "n_req": max(len(req_set), len(per_seed)),
            "n_seeds": len(stable_grp),  # compatibility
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
            "memory_probe": mem_probe,
        }
        is_complete = (len(failed_grp) == 0) and (len(stable_grp) >= rec["n_req"])
        if is_complete:
            confirmed.append(rec)
        else:
            provisional.append(rec)

    confirmed.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    provisional.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return confirmed, provisional


def _motif_stats(rows: list[dict]) -> dict[str, str]:
    if not rows:
        return {k: "—" for k in ("rec", "single", "conc", "mul_c", "mul_r", "sub_c", "mhop", "nz_init", "causal", "state")}
    ans = [r.get("anatomy", {}) for r in rows]
    n = max(1, len(ans))
    rec_ans = [a for a in ans if a.get("is_recurrent")]
    conc_str = f"{statistics.mean(float(a.get('state_concentration', 0.0)) for a in rec_ans):.2f}" if rec_ans else "—"
    mp_rows = [r.get("memory_probe") for r in rows if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
    causal_str = f"{100.0 * sum(1 for m in mp_rows if m.get('uses_memory_causally')) / len(mp_rows):.0f}%" if mp_rows else "—"
    return {
        "rec": f"{100.0 * len(rec_ans) / n:.0f}%",
        "single": f"{100.0 * sum(1 for a in ans if a.get('anatomy_class') == 'single_vector_recurrent') / n:.0f}%",
        "conc": conc_str,
        "mul_c": f"{100.0 * sum(1 for a in ans if a.get('has_mul_in_cycle')) / n:.0f}%",
        "mul_r": f"{100.0 * sum(1 for a in ans if a.get('has_mul_readout')) / n:.0f}%",
        "sub_c": f"{100.0 * sum(1 for a in ans if a.get('has_sub_in_cycle')) / n:.0f}%",
        "mhop": f"{100.0 * sum(1 for a in ans if a.get('has_multi_hop_feedback')) / n:.0f}%",
        "nz_init": f"{100.0 * sum(1 for a in ans if a.get('non_zero_inits')) / n:.0f}%",
        "causal": causal_str,
        "state": f"{statistics.mean(float(r.get('total_state_floats', 0)) for r in rows):.0f}",
    }


def load_live_genesis_v7(run_dir: Path, top_k: int = 15) -> tuple[str, dict]:
    banner = _format_health_banner(run_dir)
    cfg = _rjson(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    req_r2_seeds = cfg.get("r2_seeds", None)
    confirm_seeds = cfg.get("confirm_seeds", None)

    yard_rows = _load_dir_rows(run_dir / "yardsticks")
    r0_rows = [r for r in _load_dir_rows(run_dir / "rung0") if r.get("kind") == "genesis_v7"]
    r1_rows = [r for r in _load_dir_rows(run_dir / "rung1") if r.get("kind") == "genesis_v7"]
    r2_rows = [r for r in _load_dir_rows(run_dir / "rung2") if r.get("kind") == "genesis_v7"]
    ft_rows = _load_dir_rows(run_dir / "final_test")

    r0_soup = [r for r in r0_rows if r.get("stage") == "soup"]
    r0_evo = [r for r in r0_rows if r.get("stage") == "evo"]
    r0_stable = [r for r in r0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
    r0_aborts = Counter(r.get("abort_reason") for r in r0_rows if r.get("abort_reason"))
    r1_stable = [r for r in r1_rows if r.get("stable")]
    r2_conf, r2_prov = _aggregate_rung2_v7(r2_rows, req_seeds=req_r2_seeds)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines: list[str] = list(banner)
    lines.append("# HilbertDelta Evolution v7 — Neural Genesis v2 Observatory (Zero-Template Alien Graphs)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`")
    lines.append(
        f"- **Alien Census:** Rung 0 = `{len(r0_rows)}` (`{len(r0_soup)}` Soup + `{len(r0_evo)}` Evo; `{len(r0_stable)}` credible) "
        f"→ Rung 1 = `{len(r1_rows)}` (`{len(r1_stable)}` stable) → Rung 2 = `{len(r2_conf)}` confirmed complete (`{len(r2_prov)}` provisional partial)"
    )
    lines.append("- **Scoring Protocol:** Equal 3-axis average across `19` scored accuracies (`10` Reasoning / `4` Memory / `5` Adaptability from `23` eval entries); R2 = Dev split, Final Test = untouched `final=True` split.")
    if r0_aborts:
        ab_txt = ", ".join(f"{k}:{v}" for k, v in r0_aborts.most_common())
        lines.append(f"- **Early Cutoffs / Safety Isolations:** `{ab_txt}`")
    lines.append("")

    # 1. Read-Only Reference Yardsticks
    if yard_rows:
        lines.append("## Read-Only Reference Yardsticks (Dev Split — Never Bred in Genesis)")
        lines.append("| Reference | R0 BPT ↓ | R1 Mean ↑ | R2 Raw OVR ↑ | R2 R / M / A | New5 | Mem SwapΔ | P / S / tok/s |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---|")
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
                mps = [r.get("memory_probe", {}).get("swap_drop", 0.0) for r in yr2 if r.get("memory_probe")]
                sw_s = f"{100.0 * statistics.mean(mps):+.1f}pp" if mps else "—"
                r2_s, rma_s, n5_s = f"**{raw_m:.2f}%**", f"{rr:.1f} / {rm:.1f} / {ra:.1f}", f"{n5:.1f}%"
            else:
                r2_s, rma_s, n5_s, sw_s = "—", "—", "—", "—"
            rep = (yr2 or yr1 or yr0)[0]
            p_m = rep.get("parameters", 0) / 1e6
            tps = rep.get("tokens_per_second", 0.0) / 1e3
            lines.append(f"| `{yname}` | {r0_s} | {r1_s} | {r2_s} | {rma_s} | {n5_s} | {sw_s} | {p_m:.2f}M / {rep.get('total_state_floats', 0)} / {tps:.0f}k |")
        lines.append("")

    # 2. Emergent Anatomy Atlas (with exposure & R2 completion tracking!)
    lines.append("## Emergent Anatomy Atlas (Persistent Vector Structure — Zero-Template)")
    lines.append("| Anatomy Class | R0 Tried | Credible | R1 Tested | R2 Conf | Best R0 BPT ↓ | Best R1 ↑ | Best R2 Raw ↑ | Med tok/s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for acls in ANATOMY_CLASSES_V7:
        t0 = [r for r in r0_rows if r.get("anatomy_class") == acls]
        n = len(t0)
        st0 = [r for r in t0 if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
        t1 = [r for r in r1_stable if r.get("anatomy_class") == acls]
        t2 = [r for r in r2_conf if r.get("anatomy_class") == acls]
        best_bpt = f"{min(r['val_bpt'] for r in st0):.3f}" if st0 else "—"
        best_r1 = f"{100.0 * max(r['rung1_mean'] for r in t1):.2f}%" if t1 else "—"
        best_r2 = f"**{100.0 * max(r['raw_overall'] for r in t2):.2f}%**" if t2 else "—"
        tps_vals = [r.get("tokens_per_second", 0.0) for r in st0 if r.get("tokens_per_second", 0.0) > 0]
        med_tps = f"{statistics.median(tps_vals) / 1e3:.0f}k" if tps_vals else "—"
        cred_s = f"{100.0 * len(st0) / n:.0f}%" if n else "—"
        lines.append(f"| `{acls}` | {n} | {cred_s} | {len(t1)} | {len(t2)} | {best_bpt} | {best_r1} | {best_r2} | {med_tps} |")
    lines.append("")

    # 3. Emergent Motif Tracker (separated in-cycle vs readout + causal memory!)
    top25_r1 = sorted(r1_stable, key=lambda x: -x["rung1_mean"])[: max(1, len(r1_stable) // 4)] if r1_stable else []
    top10_r2 = r2_conf[:10]
    lines.append("## Emergent Motif Tracker (Separated Update-Cycle vs Readout + Causal Memory)")
    lines.append("| Cohort | N | Rec | 1-Vec | CycConc | Mul-Cyc | Mul-Rd | Sub-Cyc | MultiHop | Non0-Init | CausalMem | State |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, cohort in (
        ("Stage-A Random Soup (all)", r0_soup),
        ("Stage-B Evolved (all)", r0_evo),
        ("Top-25% Rung-1 Survivors", top25_r1),
        ("Top-10 Confirmed Rung-2", top10_r2),
    ):
        ms = _motif_stats(cohort)
        lines.append(
            f"| {label} | {len(cohort)} | {ms['rec']} | {ms['single']} | {ms['conc']} | {ms['mul_c']} | {ms['mul_r']} | "
            f"{ms['sub_c']} | {ms['mhop']} | {ms['nz_init']} | {ms['causal']} | {ms['state']} |"
        )
    lines.append("")

    # 4. Stage B Trajectory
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

    # 5. CONFIRMED Rung-2 Leaderboard (strictly complete seed sets only!)
    if r2_conf:
        lines.append(f"## Top {min(top_k, len(r2_conf))} CONFIRMED Alien Circuits — Rung 2 (All Promised Seeds Complete)")
        lines.append("| # | Stage/Orig | Anatomy | Raw OVR ↑ | BPT ↓ | R / M / A | New5 | Mem SwapΔ / ZeroΔ | P / S / tok/s | Pre/Core/Post | Circuit |")
        lines.append("|---:|---|---|---:|---:|---|---:|---|---|---|---|")
        for idx, r in enumerate(r2_conf[:top_k], 1):
            ax = r["axes"]
            an = r["anatomy"]
            mp = r.get("memory_probe") or {}
            rma = f"{100.0 * ax['reasoning']:.1f} / {100.0 * ax['memory']:.1f} / {100.0 * ax['adaptability']:.1f}"
            mp_s = f"{100.0 * mp['swap_drop']:+.1f} / {100.0 * mp['zero_drop']:+.1f}" if mp else "—"
            p_m = r["parameters"] / 1e6
            tps = r["tokens_per_second"] / 1e3
            pcp = f"{an.get('pre_parallel_nodes', 0)}/{an.get('core_nodes', 0)}/{an.get('post_parallel_nodes', 0)}"
            st_lbl = f"{r['stage']}:g{r['gen']}" if r["gen"] >= 0 else r["stage"]
            lines.append(
                f"| {idx} | `{st_lbl}` `{r['origin'][:12]}` | `{r['anatomy_class']}` | **{100.0 * r['raw_overall']:.2f}%** ({r['n_stable']}/{r['n_req']}s) | "
                f"{r['val_bpt']:.3f} | {rma} | {100.0 * ax['evo5_new_mean']:.1f}% | {mp_s} | {p_m:.2f}M / {r['total_state_floats']} / {tps:.0f}k | "
                f"{pcp} | `{r['diagram'][:68]}` |"
            )
        lines.append("")

        lines.append("### Top 3 Confirmed Alien Circuit Blueprints (Complete Raw Nodes & Temporal Edges)")
        for idx, r in enumerate(r2_conf[:3], 1):
            g = GenesisGraphV7.from_dict(r["genome"])
            mp = r.get("memory_probe") or {}
            mp_txt = f"CausalMem={mp.get('uses_memory_causally')} (swapΔ={100.0 * mp.get('swap_drop', 0.0):+.1f}pp, zeroΔ={100.0 * mp.get('zero_drop', 0.0):+.1f}pp)" if mp else "n/a"
            lines.append(
                f"- **#{idx} `{r['id']}` (`{r['anatomy_class']}`, Raw={100.0 * r['raw_overall']:.2f}%, "
                f"BPT={r['val_bpt']:.3f}, State={r['total_state_floats']}, Speed={r['tokens_per_second']/1e3:.0f}k, {mp_txt})**"
            )
            nd_list = ", ".join(f"`N{i}:{nd.op}({nd.dim},{nd.bound},init={nd.init_mode})`" for i, nd in enumerate(g.nodes))
            ed_list = ", ".join(f"`{e.src}→{e.dst}[t-{e.delay},{e.etype[:3]},p{e.port}]`" for e in g.edges)
            lines.append(f"  - Nodes: {nd_list}")
            lines.append(f"  - Edges: {ed_list}")
        lines.append("")

    # Provisional / Incomplete Rung-2 table (strictly quarantined from confirmed ranking!)
    if r2_prov:
        lines.append(f"## Provisional / Incomplete Rung-2 Entries ({len(r2_prov)} partial or failed-seed models — excluded from confirmed ranking)")
        lines.append("| ID | Anatomy | Seeds OK / Fail / Req | Partial Raw | BPT ↓ |")
        lines.append("|---|---|---|---:|---:|")
        for r in r2_prov[:8]:
            lines.append(f"| `{r['id']}` | `{r['anatomy_class']}` | {r['n_stable']} / {r['n_failed']} / {r['n_req']} | {100.0 * r['raw_overall']:.2f}% | {r['val_bpt']:.3f} |")
        lines.append("")

    # 6. UNTOUCHED FINAL TEST TABLE (`final=True` on fresh confirmation seeds!)
    if ft_rows:
        lines.append("## Untouched Final Confirmation TEST Results (`final=True`, Fresh Shared Seeds)")
        lines.append("| Model / Reference | Kind / Anatomy | Seeds | TEST Raw OVR ↑ | TEST R / M / A | TEST New5 | Mem SwapΔ / ZeroΔ | tok/s |")
        lines.append("|---|---|---|---:|---|---:|---:|---:|")
        by_ft: dict[str, list[dict]] = defaultdict(list)
        for r in ft_rows:
            by_ft[r["id"]].append(r)
        ft_summary = []
        for cid, grp in by_ft.items():
            st = [r for r in grp if r.get("stable")]
            n_req = len(confirm_seeds) if confirm_seeds else len(grp)
            if not st:
                continue
            rep = st[0]
            mps = [r.get("memory_probe") for r in st if r.get("memory_probe")]
            sw_s = f"{100.0 * statistics.mean(m['swap_drop'] for m in mps):+.1f} / {100.0 * statistics.mean(m['zero_drop'] for m in mps):+.1f}" if mps else "—"
            ft_summary.append((
                -statistics.mean(r["raw_overall"] for r in st),
                f"| `{cid}` | `{rep.get('anatomy_class', rep.get('kind'))}` | {len(st)}/{n_req} | "
                f"**{100.0 * statistics.mean(r['raw_overall'] for r in st):.2f}%** | "
                f"{100.0 * statistics.mean(r['axes']['reasoning'] for r in st):.1f} / {100.0 * statistics.mean(r['axes']['memory'] for r in st):.1f} / {100.0 * statistics.mean(r['axes']['adaptability'] for r in st):.1f} | "
                f"{100.0 * statistics.mean(r['axes']['evo5_new_mean'] for r in st):.1f}% | {sw_s} | "
                f"{statistics.mean(r['tokens_per_second'] for r in st) / 1e3:.0f}k |"
            ))
        for _, row_str in sorted(ft_summary):
            lines.append(row_str)
        lines.append("")

    # 7. Top Rung-1 Survivors + Cutoff Audit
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

    md = "\n".join(lines) + "\n"
    meta = {"n_r0": len(r0_rows), "n_r1": len(r1_rows), "n_r2_confirmed": len(r2_conf), "n_r2_provisional": len(r2_prov)}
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
