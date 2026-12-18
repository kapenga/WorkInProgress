"""Live Dashboard & Top-10 Discovery Inspector for HilbertDelta Evolution v3.

Works BOTH mid-generation (scanning atomic selection/*.json files as GPUs finish them)
and between generations. Prints a clean terminal report and writes <out>/LIVE_REPORT.md.

Usage:
  python scripts/watch_evo_v3.py runs/h200_evoarch_v3
  python scripts/watch_evo_v3.py runs/h200_evoarch_v3 --watch 30   # auto-refresh every 30s
  python scripts/watch_evo_v3.py runs/h200_evoarch_v3 --top 15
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

from evo_v3_genome import GenomeV3
from evolve_hilbert_v3 import SPECIES_NICHES, compute_metabolic_fitness, update_species_archive


def describe_genome_short(g: dict) -> str:
    """Compact human-readable plain-English description of an EvoArch v3 genome."""
    parts = [f"{g['n_vectors']}x{g['vec_dim']}"]
    if g["n_vectors"] > 1:
        parts.append(g["vector_coupling"][:4])
    if g["slow_frac"] != 0.5:
        parts.append(f"S{int(g['slow_frac']*100)}")
    if g["stash_mode"] != "none":
        parts.append(g["stash_mode"])
    parts.append(f"d{g['d_read']}/{g['layers']}L/{g['units']}{g['width_profile'][:3]}")
    if g["n_queries"] > 1:
        parts.append(f"2Q({g['query_op_1'][:4]}+{g['query_op_2'][:4]})")
    elif g["query_op_1"] != "hadamard_self":
        parts.append(f"Q:{g['query_op_1'][:5]}")
    if g["read_op"] != "hadamard":
        parts.append(f"R:{g['read_op'][:4]}")
    if g["think_ticks"] > 1:
        parts.append(f"{g['think_ticks']}tick")
    if g["writer_mode"] != "single":
        parts.append(f"{g['writer_mode']}({g['write_rule_1'][:4]}+{g['write_rule_2'][:4]})")
    else:
        parts.append(f"W:{g['write_rule_1'][:5]}")
    parts.append(f"B:{g['bind_op'][:4]}")
    if g["write_gain"] != "fixed":
        parts.append(f"G:{g['write_gain'][:3]}")
    return " ".join(parts)


def load_live_summary(run_dir: Path, top_k: int = 10) -> tuple[str, dict]:
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    w_p = float(cfg.get("w_param", 0.015))
    w_s = float(cfg.get("w_state", 0.015))
    w_v = float(cfg.get("w_speed", 0.025))
    seeds = cfg.get("seeds", [])
    n_gens = cfg.get("generations", "?")
    pop_sz = cfg.get("population", "?")

    lin_path = run_dir / "lineage.json"
    lineage = json.loads(lin_path.read_text(encoding="utf-8")) if lin_path.exists() else {}

    sel_dir = run_dir / "selection"
    raw_files = sorted(sel_dir.glob("*.json")) if sel_dir.exists() else []
    by_id: dict[str, list[dict]] = {}
    for fp in raw_files:
        try:
            row = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_id.setdefault(row["id"], []).append(row)

    # Calibrate metabolic reference (from saved metabolic_ref.json or baseline GenomeV3() if finished)
    ref_path = run_dir / "metabolic_ref.json"
    if ref_path.exists():
        mref = json.loads(ref_path.read_text(encoding="utf-8"))
    else:
        base_key = GenomeV3().key
        if base_key in by_id and all(r.get("stable", True) for r in by_id[base_key]):
            brows = by_id[base_key]
            mref = {
                "params": float(brows[0]["parameters"]),
                "state": float(brows[0]["total_state_floats"]),
                "tok_s": float(statistics.mean(r["tokens_per_second"] for r in brows)),
            }
        else:
            mref = {"params": 357_506.0, "state": 256.0, "tok_s": 195_000.0}

    # Aggregate every evaluated architecture (even partial seeds mid-generation!)
    records = []
    for gid, rows in by_id.items():
        all_stable = all(r.get("stable", True) for r in rows)
        axes_avg = {
            k: statistics.mean(r["axes"][k] for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall")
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
        else:
            fit, pen, worst_seed = 0.0, 0.25, 0.0

        info = lineage.get(gid, {})
        records.append({
            "id": gid,
            "genome": rows[0]["genome"],
            "n_seeds": len(rows),
            "born": info.get("born", 0),
            "origin": info.get("origin", "founder"),
            "stable": all_stable,
            "fitness": fit,
            "metabolic_penalty": pen,
            "raw_overall": axes_avg["overall"],
            "worst_seed": worst_seed,
            "axes": axes_avg,
            "parameters": rows[0]["parameters"],
            "main_state_dim": rows[0]["main_state_dim"],
            "total_state_floats": rows[0]["total_state_floats"],
            "layer_widths": rows[0].get("layer_widths", []),
            "tokens_per_second": tps_avg,
            "max_abs_psi": max(r["max_abs_psi"] for r in rows),
        })

    records.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], -r["worst_seed"], r["parameters"], r["id"]))
    archive = update_species_archive({}, records) if records else {}

    # Completed generation progression
    gen_files = sorted(run_dir.glob("generation*.json"), key=lambda p: int(p.stem.replace("generation", "")))

    lines = []
    lines.append(f"# HilbertDelta Evolution v3 — Live Discovery Report")
    lines.append(f"- **Run dir:** `{run_dir}` | **Updated (UTC):** `{time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}`")
    lines.append(
        f"- **Progress:** `{len(gen_files)}/{n_gens}` generations completed | "
        f"`{len(records)}` unique architectures evaluated (`{len(raw_files)}` total seed runs) | "
        f"`pop={pop_sz}`, `seeds={seeds}`"
    )
    lines.append(
        f"- **Metabolic Anchor (baseline v30-RTW):** `P={mref['params']:,.0f}` | "
        f"`S={mref['state']:.0f}` floats | `V={mref['tok_s']:,.0f} tok/s`"
    )

    # Generation curve
    if gen_files:
        lines.append("\n## Generation Progress")
        lines.append("| Gen | Best Net Fit | Best Raw OVR | Best Reasoning | Best Memory | Best Adapt | Leader |")
        lines.append("|---:|---:|---:|---:|---:|---:|---|")
        for gf in gen_files:
            gnum = int(gf.stem.replace("generation", ""))
            grows = json.loads(gf.read_text(encoding="utf-8"))
            if grows:
                best_f = max(grows, key=lambda r: r["fitness"])
                best_raw = max(r["raw_overall"] for r in grows)
                best_r = max(r["axes"]["reasoning"] for r in grows)
                best_m = max(r["axes"]["memory"] for r in grows)
                best_a = max(r["axes"]["adaptability"] for r in grows)
                lines.append(
                    f"| {gnum} | **{best_f['fitness']*100:.2f}%** | {best_raw*100:.2f}% | "
                    f"{best_r*100:.1f}% | {best_m*100:.1f}% | {best_a*100:.1f}% | `{describe_genome_short(best_f['genome'])}` |"
                )

    # Top-K Leaderboard
    lines.append(f"\n## All-Time Top {min(top_k, len(records))} Architectures (Ranked by Net Metabolic Fitness)")
    lines.append("| # | Gen | Origin | Net Fit | Raw OVR | Pen | R / M / A | Params | State | tok/s | Architecture Summary |")
    lines.append("|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|")
    for rank, r in enumerate(records[:top_k], 1):
        ax = r["axes"]
        lines.append(
            f"| {rank} | g{r['born']} | `{r['origin']}` | **{r['fitness']*100:.2f}%** | "
            f"{r['raw_overall']*100:.2f}% | {r['metabolic_penalty']*100:+.2f} | "
            f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
            f"{r['parameters']//1000}K | {r['total_state_floats']} | {r['tokens_per_second']/1000:.0f}k | "
            f"`{describe_genome_short(r['genome'])}` |"
        )

    # 7 Species Archive
    if archive:
        lines.append("\n## 7 Surviving Species Niches")
        lines.append("| Species | Net Fit | Raw OVR | R / M / A | Params | State | tok/s | Architecture Summary |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---|")
        for niche in SPECIES_NICHES:
            c = archive.get(niche)
            if c:
                ax = c["axes"]
                lines.append(
                    f"| **{niche}** | {c['fitness']*100:.2f}% | {c['raw_overall']*100:.2f}% | "
                    f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
                    f"{c['parameters']//1000}K | {c['total_state_floats']} | {c['tokens_per_second']/1000:.0f}k | "
                    f"`{describe_genome_short(c['genome'])}` |"
                )

    # Gene Discovery Insights (which genes are enriched in the Top 10 vs all evaluated!)
    stable_recs = [r for r in records if r["stable"]]
    if len(stable_recs) >= 6:
        top_n = min(top_k, max(3, len(stable_recs) // 3))
        top_slice = stable_recs[:top_n]
        watch_genes = [
            "n_vectors", "stash_mode", "width_profile", "n_queries", "think_ticks",
            "writer_mode", "read_op", "query_op_1", "write_rule_1", "bind_op", "write_gain", "slow_frac",
        ]
        enrich = []
        for gk in watch_genes:
            top_c = Counter(r["genome"][gk] for r in top_slice)
            all_c = Counter(r["genome"][gk] for r in stable_recs)
            best_val, best_cnt = top_c.most_common(1)[0]
            top_pct = best_cnt / len(top_slice)
            all_pct = all_c[best_val] / len(stable_recs)
            lift = top_pct - all_pct
            enrich.append((lift, top_pct, all_pct, gk, best_val))
        enrich.sort(reverse=True)
        lines.append(f"\n## Emerging Gene Patterns (Top {top_n} vs All {len(stable_recs)} Stable Architectures)")
        lines.append("| Gene | Dominant Value in Top Slice | Top Share | Overall Share | Enrichment |")
        lines.append("|---|---|---:|---:|---:|")
        for lift, tp, ap, gk, val in enrich[:8]:
            lines.append(f"| `{gk}` | **`{val}`** | {tp*100:.0f}% | {ap*100:.0f}% | {lift*100:+.0f} pp |")

    # Deep Promotion & Confirmation if present
    for fname, title in (("deep_promoted.json", "Stage-2 Deep Promotion"), ("confirmed.json", "Untouched TEST Confirmation")):
        fp = run_dir / fname
        if fp.exists():
            crows = json.loads(fp.read_text(encoding="utf-8"))
            lines.append(f"\n## {title}")
            lines.append("| # | Net Fit | Raw OVR | R / M / A | Params | State | tok/s | Architecture Summary |")
            lines.append("|---:|---:|---:|---|---:|---:|---:|---|")
            for idx, r in enumerate(crows, 1):
                ax = r["axes"]
                lines.append(
                    f"| {idx} | **{r['fitness']*100:.2f}%** | {r['raw_overall']*100:.2f}% | "
                    f"{ax['reasoning']*100:.1f} / {ax['memory']*100:.1f} / {ax['adaptability']*100:.1f} | "
                    f"{r['parameters']//1000}K | {r['total_state_floats']} | {r['tokens_per_second']/1000:.0f}k | "
                    f"`{describe_genome_short(r['genome'])}` |"
                )

    report = "\n".join(lines) + "\n"
    return report, {"n_records": len(records), "n_gens": len(gen_files)}


def write_live_report(run_dir: Path, top_k: int = 10) -> str:
    report, _ = load_live_summary(run_dir, top_k=top_k)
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
    ap.add_argument("--watch", type=int, default=0, help="Refresh interval in seconds (0 = print once)")
    args = ap.parse_args()

    while True:
        report = write_live_report(args.run_dir, top_k=args.top)
        if args.watch > 0:
            print("\033[2J\033[H", end="")
        print(report, flush=True)
        g = gpu_banner()
        if g:
            print("--- GPUs ---")
            print(g, flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
