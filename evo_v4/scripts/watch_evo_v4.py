"""Hardened Complete-Seed Live Discovery Dashboard for HilbertDelta Evolution v4.

Fixes every reporting issue identified by Astra:
  - Separates COMPLETE seed sets (n_seeds == len(seeds)) from PROVISIONAL partial-seed rows.
  - Computes active-only gene enrichment from canonical_spec() (never dormant genes!).
  - Shows both Evo4 extended score AND Legacy-compat score, full-64 accuracy, scored BPT,
    paired per-seed deltas vs baseline, and the Speed/Quality Pareto frontier.
  - Queries only GPUs listed in CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

from evo_v4_genome import GenomeV4
from evolve_hilbert_v4 import SPECIES_NICHES, compute_metabolic_fitness, update_species_archive_v4


def describe_canonical(spec: dict) -> str:
    """Compact human-readable description derived strictly from active canonical_spec()."""
    parts = [f"{spec['n_vectors']}x{spec['vec_dim']}"]
    if spec["n_vectors"] > 1:
        parts.append(f"{spec['mix_mode'][:3]}/{spec['vector_coupling'][:4]}")
    if spec["slow_frac"] != 0.5:
        parts.append(f"S{int(spec['slow_frac']*100)}({spec['pair_mode'][:4]})")
    if spec["stash_mode"] != "none":
        parts.append(spec["stash_mode"])
    w_str = "-".join(str(w) for w in spec["layer_widths"])
    parts.append(f"d{spec['d_read']}/L{len(spec['layer_widths'])}[{w_str}]")
    if len(spec["query_slots"]) > 1:
        parts.append(f"2Q@{spec['query_slots']}({spec['query_ops'][0][:4]}+{spec['query_ops'][1][:4]})")
    elif spec["query_ops"][0] != "hadamard_self":
        parts.append(f"Q@{spec['query_slots'][0]}:{spec['query_ops'][0][:5]}")
    if spec["read_op"] != "hadamard":
        parts.append(f"R:{spec['read_op'][:4]}")
    if spec["think_ticks"] > 1:
        parts.append(f"{spec['think_ticks']}tick")
    if spec["surprise_input"] != "none":
        parts.append(f"surp:{spec['surprise_input'][:4]}")
    if spec["write_slot"] < len(spec["layer_widths"]):
        parts.append(f"WS{spec['write_slot']}({spec['write_commit'][:3]})")
    if spec["writer_mode"] != "single":
        parts.append(f"{spec['writer_mode']}({spec['write_rules'][0][:4]}+{spec['write_rules'][1][:4]})")
    else:
        parts.append(f"W:{spec['write_rules'][0][:5]}")
    parts.append(f"B:{spec['bind_op'][:4]}")
    if spec["write_gain"] != "fixed":
        parts.append(f"G:{spec['write_gain'][:3]}")
    return " ".join(parts)


def pareto_frontier(records: list[dict]) -> list[dict]:
    """Speed vs Raw-Quality non-dominated Pareto frontier."""
    pts = sorted([r for r in records if r["stable"]], key=lambda r: (-r["tokens_per_second"], -r["raw_overall"]))
    front = []
    best_q = -1.0
    for r in pts:
        if r["raw_overall"] > best_q:
            front.append(r)
            best_q = r["raw_overall"]
    return front


def load_live_summary_v4(run_dir: Path, top_k: int = 10) -> tuple[str, dict]:
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    w_p = float(cfg.get("w_param", 0.015))
    w_s = float(cfg.get("w_state", 0.015))
    w_v = float(cfg.get("w_speed", 0.025))
    seeds = cfg.get("seeds", [])
    n_expected_seeds = max(1, len(seeds))
    n_gens = cfg.get("generations", "?")
    pop_sz = cfg.get("population", "?")
    arena_mix = cfg.get("arena_mix", "v4_extended")

    lin_path = run_dir / "lineage.json"
    lineage = json.loads(lin_path.read_text(encoding="utf-8")) if lin_path.exists() else {}
    alias_path = run_dir / "aliases.json"
    aliases = json.loads(alias_path.read_text(encoding="utf-8")) if alias_path.exists() else {}

    sel_dir = run_dir / "selection"
    raw_files = sorted(sel_dir.glob("*.json")) if sel_dir.exists() else []
    by_id: dict[str, list[dict]] = {}
    for fp in raw_files:
        try:
            row = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_id.setdefault(row["id"], []).append(row)

    ref_path = run_dir / "metabolic_ref.json"
    if ref_path.exists():
        mref = json.loads(ref_path.read_text(encoding="utf-8"))
    else:
        base_ck = GenomeV4().canonical_key
        brows = by_id.get(base_ck, [])
        if brows and all(r.get("stable", True) for r in brows):
            mref = {
                "device": brows[0].get("device", "?"),
                "workers_per_gpu": "?",
                "steps": brows[0].get("steps", "?"),
                "params": float(brows[0]["parameters"]),
                "state": float(brows[0]["total_state_floats"]),
                "tok_s": float(statistics.mean(r["tokens_per_second"] for r in brows)),
                "baseline_raw_by_seed": {str(r["seed"]): float(r["raw_overall"]) for r in brows},
            }
        else:
            mref = {"device": "?", "workers_per_gpu": "?", "steps": "?", "params": 357_506.0, "state": 256.0, "tok_s": 190_000.0, "baseline_raw_by_seed": {}}

    base_by_seed = mref.get("baseline_raw_by_seed", {})
    complete_recs, provisional_recs = [], []

    for ck, rows in by_id.items():
        all_stable = all(r.get("stable", True) for r in rows)
        axes_avg = {
            k: statistics.mean(r["axes"][k] for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall", "legacy_overall")
        }
        tps_avg = statistics.mean(r["tokens_per_second"] for r in rows)
        if all_stable:
            fit, pen = compute_metabolic_fitness(
                axes_avg["overall"], rows[0]["parameters"], rows[0]["total_state_floats"], tps_avg,
                mref["params"], mref["state"], mref["tok_s"], w_p, w_s, w_v,
            )
            worst_seed = min(
                compute_metabolic_fitness(
                    r["raw_overall"], r["parameters"], r["total_state_floats"], r["tokens_per_second"],
                    mref["params"], mref["state"], mref["tok_s"], w_p, w_s, w_v,
                )[0]
                for r in rows
            )
            deltas = [float(r["raw_overall"] - base_by_seed[str(r["seed"])]) for r in rows if str(r["seed"]) in base_by_seed]
            mean_bpt = statistics.mean(
                statistics.mean(v["bpt"] for v in r["metrics"].values() if not v.get("diagnostic_only", False))
                for r in rows if r["metrics"]
            )
            mean_raw64 = statistics.mean(
                statistics.mean(v["raw64_accuracy"] for v in r["metrics"].values() if not v.get("diagnostic_only", False))
                for r in rows if r["metrics"]
            )
        else:
            fit, pen, worst_seed, deltas, mean_bpt, mean_raw64 = 0.0, 0.25, 0.0, [], 0.0, 0.0

        info = lineage.get(ck, {})
        rec = {
            "id": ck,
            "genome": rows[0]["genome"],
            "canonical_spec": rows[0]["canonical_spec"],
            "n_seeds": len(rows),
            "born": info.get("born", 0),
            "origin": info.get("origin", "founder"),
            "stable": all_stable,
            "fitness": fit,
            "metabolic_penalty": pen,
            "raw_overall": axes_avg["overall"],
            "legacy_overall": axes_avg["legacy_overall"],
            "mean_paired_delta_raw": float(statistics.mean(deltas)) if deltas else 0.0,
            "worst_seed": worst_seed,
            "axes": axes_avg,
            "parameters": rows[0]["parameters"],
            "total_state_floats": rows[0]["total_state_floats"],
            "tokens_per_second": tps_avg,
            "mean_bpt": mean_bpt,
            "mean_raw64": mean_raw64,
            "max_abs_psi": max(r["max_abs_psi"] for r in rows),
        }
        if len(rows) >= n_expected_seeds:
            complete_recs.append(rec)
        else:
            provisional_recs.append(rec)

    complete_recs.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], -r["worst_seed"], r["parameters"], r["id"]))
    provisional_recs.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], r["id"]))
    archive = update_species_archive_v4({r["id"]: r for r in complete_recs}) if complete_recs else {}
    gen_files = sorted(run_dir.glob("generation*.json"), key=lambda p: int(p.stem.replace("generation", "")))

    lines = []
    lines.append(f"# HilbertDelta Evolution v4 — Live Discovery Report (`{arena_mix}`)")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}`")
    lines.append(
        f"- **Progress:** `{len(gen_files)}/{n_gens}` gens complete | "
        f"`{len(complete_recs)}` complete canonical architectures (`{len(provisional_recs)}` provisional partial-seed) | "
        f"`{len(raw_files)}` total seed runs | `{sum(aliases.values())}` canonical alias collisions skipped"
    )
    lines.append(
        f"- **Metabolic Anchor:** `device={mref.get('device','?')}` (`workers/gpu={mref.get('workers_per_gpu','?')}`, `steps={mref.get('steps','?')}`) | "
        f"`P={mref['params']:,.0f}` | `S={mref['state']:.0f}` | `V={mref['tok_s']:,.0f} tok/s`"
    )

    if gen_files:
        lines.append("\n## Generation Progress (Complete Seed Sets Only)")
        lines.append("| Gen | Best Net Fit | Best Raw OVR | Best Legacy | Best R / M / A | Leader |")
        lines.append("|---:|---:|---:|---:|---|---|")
        for gf in gen_files:
            gnum = int(gf.stem.replace("generation", ""))
            grows = json.loads(gf.read_text(encoding="utf-8"))
            if grows:
                bf = max(grows, key=lambda r: r["fitness"])
                br = max(r["raw_overall"] for r in grows)
                bl = max(r.get("legacy_overall", 0.0) for r in grows)
                lines.append(
                    f"| {gnum} | **{bf['fitness']*100:.2f}%** | {br*100:.2f}% | {bl*100:.2f}% | "
                    f"{max(r['axes']['reasoning'] for r in grows)*100:.1f} / "
                    f"{max(r['axes']['memory'] for r in grows)*100:.1f} / "
                    f"{max(r['axes']['adaptability'] for r in grows)*100:.1f} | "
                    f"`{describe_canonical(bf['canonical_spec'])}` |"
                )

    lines.append(f"\n## All-Time Top {min(top_k, len(complete_recs))} COMPLETE Architectures ({n_expected_seeds}/{n_expected_seeds} Seeds)")
    lines.append("| # | Gen | Origin | Net Fit | Raw (ΔBase) | Leg | Full64 / BPT | R / M / A | P / S / tok/s | Active Architecture |")
    lines.append("|---:|---:|---|---:|---:|---:|---|---|---|---|")
    for rank, r in enumerate(complete_recs[:top_k], 1):
        ax = r["axes"]
        lines.append(
            f"| {rank} | g{r['born']} | `{r['origin']}` | **{r['fitness']*100:.2f}%** | "
            f"{r['raw_overall']*100:.2f}% ({r['mean_paired_delta_raw']*100:+.2f}) | {r['legacy_overall']*100:.2f}% | "
            f"{r['mean_raw64']*100:.1f}% / {r['mean_bpt']:.2f} | "
            f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
            f"{r['parameters']//1000}K / {r['total_state_floats']} / {r['tokens_per_second']/1000:.0f}k | "
            f"`{describe_canonical(r['canonical_spec'])}` |"
        )

    if provisional_recs:
        lines.append(f"\n## Provisional In-Flight Rows (< {n_expected_seeds} Seeds — Not Ranked Above)")
        lines.append("| Seeds | Origin | Prov Fit | Prov Raw | P / S / tok/s | Active Architecture |")
        lines.append("|---|---|---:|---:|---|---|")
        for r in provisional_recs[:5]:
            lines.append(
                f"| {r['n_seeds']}/{n_expected_seeds} | `{r['origin']}` | {r['fitness']*100:.2f}% | "
                f"{r['raw_overall']*100:.2f}% | {r['parameters']//1000}K / {r['total_state_floats']} / {r['tokens_per_second']/1000:.0f}k | "
                f"`{describe_canonical(r['canonical_spec'])}` |"
            )

    if archive:
        lines.append("\n## 7 Surviving Species Niches (Recomputed Over All Complete Candidates)")
        lines.append("| Species | Net Fit | Raw OVR | R / M / A | P / S / tok/s | Active Architecture |")
        lines.append("|---|---:|---:|---|---|---|")
        for niche in SPECIES_NICHES:
            c = archive.get(niche)
            if c:
                ax = c["axes"]
                lines.append(
                    f"| **{niche}** | {c['fitness']*100:.2f}% | {c['raw_overall']*100:.2f}% | "
                    f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
                    f"{c['parameters']//1000}K / {c['total_state_floats']} / {c['tokens_per_second']/1000:.0f}k | "
                    f"`{describe_canonical(c['canonical_spec'])}` |"
                )

    front = pareto_frontier(complete_recs)
    if front:
        lines.append("\n## Speed / Quality Pareto Frontier")
        lines.append("| tok/s | Raw OVR | Net Fit | P / S | Active Architecture |")
        lines.append("|---:|---:|---:|---|---|")
        for r in front[:8]:
            lines.append(
                f"| {r['tokens_per_second']/1000:.1f}k | {r['raw_overall']*100:.2f}% | {r['fitness']*100:.2f}% | "
                f"{r['parameters']//1000}K / {r['total_state_floats']} | `{describe_canonical(r['canonical_spec'])}` |"
            )

    # Active-Only Gene Prevalence (from canonical_spec ONLY — descriptive, never causal proof!)
    stable_c = [r for r in complete_recs if r["stable"]]
    if len(stable_c) >= 6:
        top_n = min(top_k, max(3, len(stable_c) // 3))
        top_slice = stable_c[:top_n]
        active_keys = ["n_vectors", "mix_mode", "stash_mode", "surprise_input", "write_commit", "writer_mode", "read_op", "bind_op", "write_gain", "think_ticks"]
        enrich = []
        for ak in active_keys:
            tc = Counter(str(r["canonical_spec"][ak]) for r in top_slice)
            ac = Counter(str(r["canonical_spec"][ak]) for r in stable_c)
            val, cnt = tc.most_common(1)[0]
            tp, ap = cnt / len(top_slice), ac[val] / len(stable_c)
            enrich.append((tp - ap, tp, ap, ak, val))
        enrich.sort(reverse=True)
        lines.append(f"\n## Active-Gene Prevalence (Top {top_n} vs {len(stable_c)} Complete — Descriptive Only; Verify Causally via Ablation)")
        lines.append("| Active Gene | Dominant Value | Top Share | Pool Share | Lift |")
        lines.append("|---|---|---:|---:|---:|")
        for lift, tp, ap, ak, val in enrich[:8]:
            lines.append(f"| `{ak}` | **`{val}`** | {tp*100:.0f}% | {ap*100:.0f}% | {lift*100:+.0f} pp |")

    for fname, title in (("deep_promoted.json", "Stage-2 Deep Promotion"), ("confirmed.json", "Untouched TEST Confirmation")):
        fp = run_dir / fname
        if fp.exists():
            crows = json.loads(fp.read_text(encoding="utf-8"))
            lines.append(f"\n## {title}")
            lines.append("| # | Net Fit | Raw (ΔBase) | R / M / A | P / S / tok/s | Active Architecture |")
            lines.append("|---:|---:|---:|---|---|---|")
            for idx, r in enumerate(crows, 1):
                ax = r["axes"]
                lines.append(
                    f"| {idx} | **{r['fitness']*100:.2f}%** | {r['raw_overall']*100:.2f}% ({r.get('mean_paired_delta_raw',0)*100:+.2f}) | "
                    f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
                    f"{r['parameters']//1000}K / {r['total_state_floats']} / {r['tokens_per_second']/1000:.0f}k | "
                    f"`{describe_canonical(r['canonical_spec'])}` |"
                )

    rt_fp = run_dir / "retimed_finalists.json"
    if rt_fp.exists():
        rrows = json.loads(rt_fp.read_text(encoding="utf-8"))
        lines.append("\n## Isolated Finalist Re-Timing (1 Worker/GPU, Shuffled Order)")
        lines.append("| Isolated tok/s | Device | GPU Slot | P / S | Active Architecture |")
        lines.append("|---:|---|---|---|---|")
        for r in rrows:
            lines.append(
                f"| **{r['tokens_per_second']/1000:.1f}k** | {r['device']} | `{r['gpu_slot']}` | "
                f"{r['parameters']//1000}K / {r['total_state_floats']} | `{describe_canonical(r['canonical_spec'])}` |"
            )

    return "\n".join(lines) + "\n", {"n_complete": len(complete_recs), "n_provisional": len(provisional_recs)}


def write_live_report_v4(run_dir: Path, top_k: int = 10) -> str:
    report, _ = load_live_summary_v4(run_dir, top_k=top_k)
    out = run_dir / "LIVE_REPORT.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text(report, encoding="utf-8")
    tmp.replace(out)
    return report


def gpu_banner() -> str:
    try:
        cmd = ["nvidia-smi"]
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis and vis != "-1":
            cmd += ["-i", vis]
        cmd += ["--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"]
        return subprocess.check_output(cmd, text=True, timeout=5).strip()
    except Exception:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--watch", type=int, default=0)
    args = ap.parse_args()

    while True:
        report = write_live_report_v4(args.run_dir, top_k=args.top)
        if args.watch > 0:
            print("\033[2J\033[H", end="")
        print(report, flush=True)
        g = gpu_banner()
        if g:
            print("--- Assigned GPUs ---")
            print(g, flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
