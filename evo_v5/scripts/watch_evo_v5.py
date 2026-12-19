"""Live Dashboard & Discovered-Equation Reporter for HilbertDelta Evolution v5."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import statistics
import time
from pathlib import Path

from evo_v5_genome import FOUNDERS_V5, GenomeV5
from evolve_hilbert_v5 import SPECIES_NICHES_V5, _arith_prog_score, compute_tiebreak_fitness_v5, update_species_archive_v5


def _rjson(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _pareto_frontier(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key=lambda r: (-r["tokens_per_second"], -r["raw_overall"]))
    out = []
    best_raw = -1.0
    for r in ordered:
        if r["raw_overall"] > best_raw + 1e-6:
            out.append(r)
            best_raw = r["raw_overall"]
    return out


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
    """Render an unmistakable visual health & error banner at the very top of the monitor."""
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
    stale = (age_s > 900)  # >15 min without heartbeat update while supposed to be RUNNING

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


def load_live_summary_v5(run_dir: Path, top_k: int = 12) -> tuple[str, dict]:
    cfg = _rjson(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    seeds = cfg.get("seeds", [2201, 2202])
    n_seeds_req = len(seeds)
    arena_mix = cfg.get("arena_mix", "v4_extended")
    w_tie = float(cfg.get("w_tie", 0.0008))

    lineage = _rjson(run_dir / "lineage.json") if (run_dir / "lineage.json").exists() else {}
    aliases = _rjson(run_dir / "aliases.json") if (run_dir / "aliases.json").exists() else {}
    mref = _rjson(run_dir / "metabolic_ref.json") if (run_dir / "metabolic_ref.json").exists() else None

    gen_files = sorted(run_dir.glob("generation*.json"), key=lambda p: int(p.stem.replace("generation", "")))
    gens = [_rjson(p) for p in gen_files]

    sel_dir = run_dir / "selection"
    by_id: dict[str, list[dict]] = {}
    if sel_dir.exists():
        for p in sorted(sel_dir.glob("*.json")):
            try:
                r = _rjson(p)
                by_id.setdefault(r["id"], []).append(r)
            except Exception:
                continue

    if mref is None and by_id:
        base_ck = FOUNDERS_V5[0].canonical_key
        ref_rows = by_id.get(base_ck) or next(iter(by_id.values()))
        mref = {
            "device": ref_rows[0].get("device", "unknown"),
            "steps": ref_rows[0].get("steps", 2000),
            "params": float(ref_rows[0].get("parameters", 357_506.0)),
            "state": float(ref_rows[0].get("total_state_floats", 256.0)),
            "tok_s": float(statistics.mean(r.get("tokens_per_second", 150_000.0) for r in ref_rows)),
            "baseline_raw_by_seed": {str(r["seed"]): float(r.get("raw_overall", 0.0)) for r in ref_rows},
        }
    if mref is None:
        banner = "\n".join(_format_health_banner(run_dir))
        return f"{banner}# HilbertDelta Evolution v5 — Waiting for first completed trial in `{run_dir}`...\n", {"n_complete": 0, "n_provisional": 0}

    base_by_seed = mref.get("baseline_raw_by_seed", {})
    complete_pool: dict[str, dict] = {}
    provisional_pool: list[dict] = []
    abort_counts: Counter = Counter()

    for ck, rows in by_id.items():
        g = GenomeV5.from_dict(rows[0]["genome"])
        all_stable = all(r.get("stable", True) for r in rows)
        if not all_stable:
            reason = next((r.get("abort_reason") for r in rows if not r.get("stable", True)), "unstable")
            abort_counts[reason] += 1
        axes_avg = {
            k: statistics.mean(r["axes"].get(k, 0.0) for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall", "legacy_overall", "evo4_overall", "evo5_new_mean")
        } if all_stable else {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0, "legacy_overall": 0.0, "evo4_overall": 0.0, "evo5_new_mean": 0.0}
        tps_avg = statistics.mean(r.get("tokens_per_second", 0.0) for r in rows)
        late_avg = statistics.mean(r.get("late_improvement", 0.0) for r in rows)
        if all_stable:
            fit, pen = compute_tiebreak_fitness_v5(
                axes_avg["overall"], rows[0]["parameters"], rows[0]["total_state_floats"], tps_avg,
                mref["params"], mref["state"], mref["tok_s"], w_tie=w_tie,
            )
            seed_fits = [
                compute_tiebreak_fitness_v5(
                    r["raw_overall"], r["parameters"], r["total_state_floats"], r["tokens_per_second"],
                    mref["params"], mref["state"], mref["tok_s"], w_tie=w_tie,
                )[0]
                for r in rows
            ]
            worst_seed = min(seed_fits)
            p_deltas = [float(r["raw_overall"] - base_by_seed[str(r["seed"])]) for r in rows if str(r["seed"]) in base_by_seed]
            task_names = sorted(rows[0]["metrics"].keys())
            task_acc = {t: float(statistics.mean(r["metrics"][t]["accuracy"] for r in rows)) for t in task_names}
            ttc_rows = [r["ttc_probe"] for r in rows if r.get("ttc_probe") and r["ttc_probe"].get("curve") and r["ttc_probe"].get("contrast") == "2K_minus_K"]
            if ttc_rows and len(ttc_rows) == len(rows):
                ckeys = sorted(ttc_rows[0]["curve"].keys(), key=int)
                k_val = int(ttc_rows[0]["train_iters"])
                avg_curve = {ck_i: float(statistics.mean(tr["curve"][ck_i] for tr in ttc_rows)) for ck_i in ckeys}
                ttc_avg = {
                    "train_iters": k_val,
                    "curve": avg_curve,
                    "extrap_gain": float(avg_curve[str(2 * k_val)] - avg_curve[str(k_val)]),
                    "contrast": "2K_minus_K",
                }
            else:
                ttc_avg = {}
        else:
            fit, pen, worst_seed, p_deltas, task_acc, ttc_avg = -1.0, 0.0, -1.0, [], {}, {}

        entry = {
            "id": ck,
            "genome": g.to_dict(),
            "equations": list(g.equations_str()),
            "summary": g.short_summary(),
            "n_seeds": len(rows),
            "stable": all_stable,
            "fitness": fit,
            "penalty": pen,
            "raw_overall": axes_avg["overall"],
            "evo4_overall": axes_avg["evo4_overall"],
            "evo5_new_mean": axes_avg["evo5_new_mean"],
            "legacy_overall": axes_avg["legacy_overall"],
            "paired_delta_mean": float(statistics.mean(p_deltas)) if p_deltas else 0.0,
            "worst_seed": worst_seed,
            "axes": axes_avg,
            "arith_prog": _arith_prog_score({"task_accuracy": task_acc, "axes": axes_avg}),
            "late_improvement": late_avg,
            "parameters": rows[0]["parameters"],
            "total_state_floats": rows[0]["total_state_floats"],
            "tokens_per_second": tps_avg,
            "task_accuracy": task_acc,
            "ttc_probe": ttc_avg,
            "born": lineage.get(ck, {}).get("born", "?"),
            "origin": lineage.get(ck, {}).get("origin", "unknown"),
        }
        if len(rows) >= n_seeds_req:
            complete_pool[ck] = entry
        else:
            provisional_pool.append(entry)

    stable_complete = sorted(
        [r for r in complete_pool.values() if r["stable"]],
        key=lambda r: (-r["fitness"], -r["worst_seed"], r["parameters"], r["id"]),
    )
    species = update_species_archive_v5(complete_pool) if stable_complete else {}

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    tot_runs = sum(len(v) for v in by_id.values())
    n_gens_cfg = cfg.get("generations", "?")
    lines = _format_health_banner(run_dir) + [
        f"# HilbertDelta Evolution v5 — Open Math & Architecture Discovery Report (`{arena_mix}`)",
        f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{now_utc}`",
        f"- **Progress:** `{len(gens)}/{n_gens_cfg}` gens complete | `{len(complete_pool)}` complete canonical archs (`{len(stable_complete)}` stable, `{len(provisional_pool)}` provisional) | `{tot_runs}` seed runs | `{sum(aliases.values())}` alias collisions skipped",
        f"- **Anchor (`v30-RTW`):** `device={mref.get('device')}` (`steps={mref.get('steps')}`) | `P={int(mref['params']):,}` | `S={int(mref['state'])}` | `V={mref['tok_s']:,.0f} tok/s` | tie-weight=`{w_tie}`",
    ]
    if abort_counts:
        ab_str = ", ".join(f"{k}:{v}" for k, v in abort_counts.most_common())
        lines.append(f"- **Safety aborts (isolated cleanly):** `{ab_str}`")
    lines.append("")

    if gens:
        lines.append("## Generation Progress (Complete Seed Sets)")
        lines.append("| Gen | Best Raw | Best Logic/XOR | Best Arith/Prog | Best Mem | Best Adapt | Leader |")
        lines.append("|---:|---:|---:|---:|---:|---:|---|")
        cum_best_raw = 0.0
        cum_logic = 0.0
        cum_arith = 0.0
        cum_mem = 0.0
        cum_adapt = 0.0
        for gi, gr in enumerate(gens):
            st = [r for r in gr if r.get("stable", True)]
            if not st:
                continue
            cum_best_raw = max(cum_best_raw, max(r["raw_overall"] for r in st))
            cum_logic = max(cum_logic, max(r["axes"].get("bool_mean", 0.0) for r in st))
            cum_arith = max(cum_arith, max(r.get("arith_prog", 0.0) for r in st))
            cum_mem = max(cum_mem, max(r["axes"]["memory"] for r in st))
            cum_adapt = max(cum_adapt, max(r["axes"]["adaptability"] for r in st))
            top = st[0]
            lines.append(
                f"| {gi} | **{cum_best_raw*100:.2f}%** | {cum_logic*100:.1f}% | {cum_arith*100:.1f}% | {cum_mem*100:.1f}% | {cum_adapt*100:.1f}% | `{top['summary']}` |"
            )
        lines.append("")

    if stable_complete:
        lines.append(f"## All-Time Top {min(top_k, len(stable_complete))} COMPLETE Architectures ({n_seeds_req}/{n_seeds_req} Seeds)")
        lines.append("| # | Gen | Origin | Raw (ΔBase) | Evo4 / New5 | R / M / A | dL75 | P / S / tok/s | Architecture |")
        lines.append("|---:|---:|---|---:|---|---|---:|---|---|")
        for idx, r in enumerate(stable_complete[:top_k], 1):
            ax = r["axes"]
            lines.append(
                f"| {idx} | g{r['born']} | `{r['origin']}` | **{r['raw_overall']*100:.2f}%** ({r['paired_delta_mean']*100:+.2f}) "
                f"| {r['evo4_overall']*100:.1f} / {r['evo5_new_mean']*100:.1f} "
                f"| {ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} "
                f"| {r['late_improvement']:.3f} "
                f"| {r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k "
                f"| `{r['summary']}` |"
            )
        lines.append("")

        # Print exact evolved algebraic equations of Top 8!
        lines.append("## Top Discovered Mathematical Equations (Active Reachable Subgraphs)")
        lines.append("| # | Raw | Layers & Depth | Evolved READ Equation | Evolved WRITE Equation |")
        lines.append("|---:|---:|---|---|---|")
        for idx, r in enumerate(stable_complete[:8], 1):
            g = GenomeV5.from_dict(r["genome"])
            r_eq, w_eq = g.equations_str()
            l_str = "+".join(f"{k}:{w}" for k, w in g.layers)
            if g.recur_iters > 1:
                l_str += f" (×{g.recur_iters}{' halt' if g.adaptive_halt else ''})"
            lines.append(f"| {idx} | **{r['raw_overall']*100:.2f}%** | `{l_str}` | `{r_eq}` | `{w_eq}` |")
        lines.append("")

        # Astra's Frozen-Weight Test-Time Compute Extrapolation Table!
        ttc_cands = [r for r in stable_complete if r.get("ttc_probe") and r["ttc_probe"].get("curve")]
        if ttc_cands:
            ttc_cands.sort(key=lambda r: (-r["ttc_probe"].get("extrap_gain", 0.0), -r["raw_overall"]))
            lines.append("## Test-Time Compute Extrapolation (Frozen Weights: 1 → 2 → 4 → 8 → 16 Iters on Evo5 Reasoning)")
            lines.append("| K | 1 | 2 | 4 | 8 | 16 | At K | At 2K | 2K - K | Raw | Architecture |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in ttc_cands[:8]:
                tp = r["ttc_probe"]
                c = tp["curve"]
                k = int(tp["train_iters"])
                lines.append(
                    f"| {tp['train_iters']} | {c.get('1',0)*100:.1f}% | {c.get('2',0)*100:.1f}% | {c.get('4',0)*100:.1f}% "
                    f"| {c.get('8',0)*100:.1f}% | {c.get('16',0)*100:.1f}% | "
                    f"{c[str(k)]*100:.2f}% | {c[str(2*k)]*100:.2f}% | **{tp['extrap_gain']*100:+.2f} pp** "
                    f"| {r['raw_overall']*100:.2f}% | `{r['summary']}` |"
                )
            lines.append("")

    if species:
        lines.append("## 8 Protected Specialist Niches")
        lines.append("| Niche | Raw OVR | Logic / Arith | R / M / A | dL75 | P / S / tok/s | Architecture |")
        lines.append("|---|---:|---|---|---:|---|---|")
        for niche in SPECIES_NICHES_V5:
            r = species.get(niche)
            if not r:
                continue
            ax = r["axes"]
            lines.append(
                f"| **{niche}** | {r['raw_overall']*100:.2f}% | {ax['bool_mean']*100:.1f} / {r['arith_prog']*100:.1f} "
                f"| {ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} "
                f"| {r['late_improvement']:.3f} "
                f"| {r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k "
                f"| `{r['summary']}` |"
            )
        lines.append("")

    if stable_complete:
        front = _pareto_frontier(stable_complete)
        lines.append("## Speed / Quality Pareto Frontier")
        lines.append("| tok/s | Raw OVR | P / S | Architecture |")
        lines.append("|---:|---:|---|---|")
        for r in front[:10]:
            lines.append(f"| {r['tokens_per_second']/1e3:.1f}k | **{r['raw_overall']*100:.2f}%** | {r['parameters']/1e6:.2f}M / {r['total_state_floats']} | `{r['summary']}` |")
        lines.append("")

    # Stage-2 Deep Promotion
    if (run_dir / "deep_promoted.json").exists():
        deep = _rjson(run_dir / "deep_promoted.json")
        lines.append("## Stage-2 Deep Promotion (4,000 Steps, Including Random Pruned Controls)")
        lines.append("| # | Role | Raw (ΔBase) | Logic / Arith | R / M / A | P / S / tok/s | Architecture |")
        lines.append("|---:|---|---:|---|---|---|---|")
        for idx, r in enumerate(deep, 1):
            ax = r["axes"]
            dm = float(statistics.mean(r["paired_deltas_raw"])) if r.get("paired_deltas_raw") else 0.0
            lines.append(
                f"| {idx} | `{r.get('promotion_role', 'niche')}` | **{r['raw_overall']*100:.2f}%** ({dm*100:+.2f}) "
                f"| {ax['bool_mean']*100:.1f} / {r.get('arith_prog', 0.0)*100:.1f} "
                f"| {ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} "
                f"| {r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k "
                f"| `{r['summary']}` |"
            )
        lines.append("")

    # Untouched TEST Confirmation + Per-Task Breakdown!
    if (run_dir / "confirmed.json").exists():
        conf = _rjson(run_dir / "confirmed.json")
        lines.append("## Untouched TEST Confirmation (4,000 Steps, Unseen Seeds)")
        lines.append("| # | Raw (ΔBase) | Logic / Arith | R / M / A | P / S / tok/s | Architecture |")
        lines.append("|---:|---:|---|---|---|---|")
        for idx, r in enumerate(conf, 1):
            ax = r["axes"]
            dm = float(statistics.mean(r["paired_deltas_raw"])) if r.get("paired_deltas_raw") else 0.0
            lines.append(
                f"| {idx} | **{r['raw_overall']*100:.2f}%** ({dm*100:+.2f}) "
                f"| {ax['bool_mean']*100:.1f} / {r.get('arith_prog', 0.0)*100:.1f} "
                f"| {ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} "
                f"| {r['parameters']/1e6:.2f}M / {r['total_state_floats']} / {r['tokens_per_second']/1e3:.0f}k "
                f"| `{r['summary']}` |"
            )
        lines.append("")
        if conf and conf[0].get("task_accuracy"):
            tasks = sorted(conf[0]["task_accuracy"].keys())
            lines.append("### Untouched TEST Per-Task Accuracy Breakdown")
            lines.append("| Task | " + " | ".join(f"#{i+1} ({r['raw_overall']*100:.1f}%)" for i, r in enumerate(conf)) + " |")
            lines.append("|---|" + "|".join("---:" for _ in conf) + "|")
            for t in tasks:
                lines.append("| `" + t + "` | " + " | ".join(f"{r['task_accuracy'].get(t, 0.0)*100:.2f}%" for r in conf) + " |")
            lines.append("")
        if conf and any(r.get("depth_accuracy") for r in conf):
            lines.append("### Untouched TEST Accuracy by Reasoning Depth")
            lines.append("| Task / Depth | " + " | ".join(f"#{i+1}" for i in range(len(conf))) + " |")
            lines.append("|---|" + "|".join("---:" for _ in conf) + "|")
            d0 = next(r["depth_accuracy"] for r in conf if r.get("depth_accuracy"))
            for t, dm in sorted(d0.items()):
                for dk in sorted(dm.keys()):
                    lines.append(
                        f"| `{t}:{dk}` | " + " | ".join(f"{r.get('depth_accuracy', {}).get(t, {}).get(dk, 0.0)*100:.1f}%" for r in conf) + " |"
                    )
            lines.append("")

    if (run_dir / "retimed_finalists.json").exists():
        rt = _rjson(run_dir / "retimed_finalists.json")
        lines.append("## Isolated Finalist Re-Timing (1 Worker/GPU, 1 Stream, Shuffled Order)")
        lines.append("| Isolated tok/s | Device | GPU | P / S | Architecture |")
        lines.append("|---:|---|---|---|---|")
        for r in rt:
            g = GenomeV5.from_dict(r["genome"])
            lines.append(
                f"| **{r['tokens_per_second']/1e3:.1f}k** | {r['device']} | `{r['gpu_slot']}` "
                f"| {r['parameters']/1e6:.2f}M / {r['total_state_floats']} | `{g.short_summary()}` |"
            )
        lines.append("")

    if provisional_pool:
        lines.append(f"## Provisional In-Flight Rows (< {n_seeds_req} Seeds Complete)")
        lines.append("| Seeds | Raw | P / S | Architecture |")
        lines.append("|---|---:|---|---|")
        for r in sorted(provisional_pool, key=lambda x: -x["raw_overall"])[:6]:
            lines.append(f"| {r['n_seeds']}/{n_seeds_req} | {r['raw_overall']*100:.2f}% | {r['parameters']/1e6:.2f}M / {r['total_state_floats']} | `{r['summary']}` |")
        lines.append("")

    return "\n".join(lines) + "\n", {"n_complete": len(complete_pool), "n_provisional": len(provisional_pool)}


def write_live_report_v5(run_dir: Path, top_k: int = 12) -> str:
    md, _ = load_live_summary_v5(run_dir, top_k=top_k)
    out = run_dir / "LIVE_REPORT.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text(md, encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(out)
            break
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--watch", type=float, default=0.0)
    args = ap.parse_args()

    while True:
        md = write_live_report_v5(args.run_dir, top_k=args.top)
        if args.watch > 0:
            print("\033[2J\033[H" + md, flush=True)
            time.sleep(args.watch)
        else:
            print(md, flush=True)
            break


if __name__ == "__main__":
    main()
