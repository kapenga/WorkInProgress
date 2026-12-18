"""HilbertDelta Evolution v3 — Open-Topology 7-Species Metabolic-Cost Evolution Controller.

Features:
  1. Open-Topology GenomeV3 (>10^11 pure-O(1) architectures):
       - Multi-vector banks (1x256, 2x128, 3x128, 4x64, 2x256, etc.) + cross-bank coupling
       - Temporary working copy / scratchpad (prev_delta, gated_clipboard, shadow_undo)
       - Asymmetric layer widths (uniform, front_heavy, back_heavy, diamond, bottleneck) + d_read
       - Multi-hop 1 or 2 independent queries + 1 or 2 internal micro-pondering ticks
       - Single / Dual Reflex+Reflect / Dual Parallel heterogeneous writers + 25 reader/writer math ops
  2. Auto-Calibrated Metabolic-Cost Fitness (relative to measured v30-RTW baseline on the same GPU!):
       metabolic_penalty = w_p * log2(P / P_ref) + w_s * log2(S / S_ref) + w_v * log2(V_ref / V)
       fitness = raw_overall - clamp(metabolic_penalty, -0.025, +0.25)
  3. 7 Surviving Species Niches (MAP-Elites):
       - generalist   : Highest metabolic-adjusted fitness (best intelligence-per-cost!)
       - raw_iq       : Highest unpenalized raw_overall (lets bold larger breakthroughs survive & donate genes!)
       - reasoning    : Best Reasoning axis (Boolean + Compositional Program Exec + 2nd-Order Time Series)
       - memory       : Best Memory axis (Long Dyck-4 Brackets + 9x Repetition Storm + Task Switching)
       - adaptability : Best Adaptability axis (Rule Change + Contradiction + Selective Entity Reassignment)
       - speed        : Fastest competent model (raw_overall >= 0.88 * best_raw_overall)
       - novelty      : Highest-fitness radical explorer (top-half genome_distance from generalist!)
  4. Optional Two-Stage Fidelity (--deep-steps) & Matched-Budget Random Control (--mode random)
  5. Multi-GPU worker dispatch honoring CUDA_VISIBLE_DEVICES (e.g. 4,5,6,7 on 4x H200) + atomic resume!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from evo_v2_arena import score_axes
from evo_v3_genome import (
    FOUNDERS_V3,
    MAX_PARAMS_SAFETY,
    GenomeV3,
    crossover_genomes_v3,
    genome_distance,
    mutate_genome_v3,
    random_genome_v3,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v3_worker.py"

SPECIES_NICHES = (
    "generalist",
    "raw_iq",
    "reasoning",
    "memory",
    "adaptability",
    "speed",
    "novelty",
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute_metabolic_fitness(
    raw_overall: float,
    params: int,
    total_state_floats: int,
    tok_s: float,
    ref_params: float,
    ref_state: float,
    ref_tok_s: float,
    w_param: float = 0.015,
    w_state: float = 0.015,
    w_speed: float = 0.025,
) -> tuple[float, float]:
    """Return (metabolic_adjusted_fitness, clamped_metabolic_penalty).

    Doubling params costs -1.5 pp; doubling recurrent state floats costs -1.5 pp;
    halving throughput costs -2.5 pp. Bonus for being smaller/faster is capped at +2.5 pp
    so tiny dumb architectures can never hijack fitness via negative penalty!
    """
    p_term = w_param * math.log2(max(1.0, params) / max(1.0, ref_params))
    s_term = w_state * math.log2(max(1.0, total_state_floats) / max(1.0, ref_state))
    v_term = w_speed * math.log2(max(1.0, ref_tok_s) / max(1.0, tok_s))
    pen = max(-0.025, min(0.25, p_term + s_term + v_term))
    return float(raw_overall - pen), float(pen)


def visible_devices() -> list[str]:
    inherited = os.getenv("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        return [v.strip() for v in inherited.split(",") if v.strip() and v.strip() != "-1"]
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    ).split()


def dispatch_workers(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    workers_per_gpu: int = 1,
    cpu: bool = False,
) -> None:
    if not jobs:
        return
    if cpu:
        gpu_slots = ["cpu"] * n_gpus
    else:
        slots = visible_devices()
        if n_gpus > len(set(slots)) or len(set(slots)) != len(slots):
            raise ValueError(f"{n_gpus} workers requested, visible devices={slots}")
        gpu_slots = slots[:n_gpus]

    # Expand across workers_per_gpu (e.g. 2 workers/GPU on 4x H200 = 8 concurrent CUDA-Graph workers!)
    worker_slots = [s for _ in range(max(1, workers_per_gpu)) for s in gpu_slots]
    n_workers = min(len(worker_slots), len(jobs))

    procs = []
    try:
        for i in range(n_workers):
            jfile = root / f"{tag}_worker{i}.json"
            write_json(jfile, jobs[i::n_workers])
            env = dict(os.environ)
            if not cpu:
                env["CUDA_VISIBLE_DEVICES"] = worker_slots[i]
            cmd = [sys.executable, "-u", str(WORKER), str(jfile)]
            if cpu:
                cmd.append("--cpu")
            with jfile.with_suffix(".log").open("a", encoding="utf-8") as log:
                p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            procs.append((p, jfile))

        while any(p.poll() is None for p, _ in procs):
            if any(p.poll() not in (0, None) for p, _ in procs):
                break
            time.sleep(1.0)

        for p, jfile in procs:
            if p.poll() not in (0, None):
                raise RuntimeError(f"Worker failed (exit={p.poll()}), see {jfile.with_suffix('.log')}")
    finally:
        for p, _ in procs:
            if p.poll() is None:
                p.terminate()
            p.wait()


def update_species_archive(
    archive: dict[str, dict],
    candidates: list[dict],
    speed_floor_ratio: float = 0.88,
) -> dict[str, dict]:
    """Maintain all 7 distinct surviving species niches (including raw_iq & novelty explorer!)."""
    all_rows: dict[str, dict] = {}
    for entry in archive.values():
        all_rows[entry["id"]] = entry
    for row in candidates:
        all_rows[row["id"]] = row

    stable = [r for r in all_rows.values() if r.get("stable", True)]
    if not stable:
        return archive

    def by(fn):
        return lambda r: (-fn(r), -r["worst_seed"], r["parameters"], r["id"])

    best_gen = sorted(stable, key=by(lambda r: r["fitness"]))[0]
    best_raw = sorted(stable, key=by(lambda r: r["raw_overall"]))[0]
    best_reas = sorted(stable, key=by(lambda r: r["axes"]["reasoning"]))[0]
    best_mem = sorted(stable, key=by(lambda r: r["axes"]["memory"]))[0]
    best_adapt = sorted(stable, key=by(lambda r: r["axes"]["adaptability"]))[0]

    # Speed species: fastest competent architecture (>= 88% of best raw_overall)
    floor = speed_floor_ratio * best_raw["raw_overall"]
    competent = [r for r in stable if r["raw_overall"] >= floor] or [best_gen]
    best_speed = sorted(
        competent,
        key=lambda r: (-r["tokens_per_second"], -r["fitness"], r["parameters"], r["id"]),
    )[0]

    # Novelty species: highest-fitness architecture in the top half of structural+math distance from Generalist!
    g_gen = GenomeV3(**best_gen["genome"])
    others = [r for r in stable if r["id"] != best_gen["id"]]
    if others:
        dists = [genome_distance(g_gen, GenomeV3(**r["genome"])) for r in others]
        med_d = statistics.median(dists)
        far = [r for r, d in zip(others, dists) if d >= med_d and d >= 4] or others
        best_novel = sorted(
            far,
            key=lambda r: (-r["fitness"], -genome_distance(g_gen, GenomeV3(**r["genome"])), r["id"]),
        )[0]
    else:
        best_novel = best_gen

    return {
        "generalist": best_gen,
        "raw_iq": best_raw,
        "reasoning": best_reas,
        "memory": best_mem,
        "adaptability": best_adapt,
        "speed": best_speed,
        "novelty": best_novel,
    }


def select_elites(ranked: list[dict], species_archive: dict[str, dict], n_elite: int) -> list[GenomeV3]:
    elites: list[GenomeV3] = []
    seen: set[GenomeV3] = set()
    for niche in SPECIES_NICHES:
        row = species_archive.get(niche)
        if row is not None:
            g = GenomeV3(**row["genome"])
            if g not in seen and len(elites) < n_elite:
                elites.append(g)
                seen.add(g)
    for row in ranked:
        if len(elites) >= n_elite:
            break
        g = GenomeV3(**row["genome"])
        if g not in seen:
            elites.append(g)
            seen.add(g)
    return elites


def breed_next_generation(
    rng: random.Random,
    elites: list[GenomeV3],
    species_archive: dict[str, dict],
    used: set[GenomeV3],
    count: int,
    mode: str = "evolution",
) -> list[tuple[GenomeV3, list[str], str]]:
    offspring: list[tuple[GenomeV3, list[str], str]] = []
    if mode == "random":
        for _ in range(count):
            for _a in range(256):
                g = random_genome_v3(rng)
                if g not in used:
                    used.add(g)
                    offspring.append((g, [], "random"))
                    break
        return offspring

    niche_champs = [
        (niche, GenomeV3(**row["genome"]))
        for niche, row in species_archive.items()
        if row is not None
    ]

    for _ in range(count):
        roll = rng.random()
        child = None
        parents: list[str] = []
        origin = "mutate"

        for _attempt in range(128):
            if roll < 0.50 and len(elites) >= 2:
                distinct_pairs = [
                    (na, ga, nb, gb)
                    for i, (na, ga) in enumerate(niche_champs)
                    for nb, gb in niche_champs[i + 1 :]
                    if ga != gb
                ]
                if distinct_pairs and rng.random() < 0.80:
                    na, ga, nb, gb = rng.choice(distinct_pairs)
                    cand = crossover_genomes_v3(rng, ga, gb, mutate_prob=0.80)
                    parents = [ga.key, gb.key]
                    origin = f"cross:{na}x{nb}"
                else:
                    ga, gb = rng.sample(elites, 2)
                    cand = crossover_genomes_v3(rng, ga, gb, mutate_prob=0.85)
                    parents = [ga.key, gb.key]
                    origin = "cross:elite"
            elif roll < 0.82 and len(elites) >= 1:
                gp = rng.choice(elites)
                n_muts = rng.choice((1, 1, 2, 3))
                cand = mutate_genome_v3(rng, gp, n_muts=n_muts)
                parents = [gp.key]
                origin = f"mutate:{n_muts}"
            else:
                cand = random_genome_v3(rng)
                parents = []
                origin = "immigrant"

            if cand not in used:
                child = cand
                break
            roll = 0.99

        if child is None:
            while True:
                cand = random_genome_v3(rng)
                if cand not in used:
                    child = cand
                    parents = []
                    origin = "immigrant"
                    break

        used.add(child)
        offspring.append((child, parents, origin))

    return offspring


def evaluate_population(
    root: Path,
    tag: str,
    pop: list[GenomeV3],
    seeds: list[int],
    steps: int,
    n_gpus: int,
    metabolic_ref: dict[str, float] | None,
    w_param: float,
    w_state: float,
    w_speed: float,
    batch_size: int = 128,
    eval_n: int | None = None,
    subdir: str = "selection",
    final: bool = False,
    workers_per_gpu: int = 1,
    cpu: bool = False,
) -> tuple[list[dict], dict[str, float]]:
    folder = root / subdir
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "genome": g.__dict__,
            "seed": s,
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": eval_n,
            "final": final,
            "path": str(folder / f"{g.key}_{s}.json"),
        }
        for s in seeds
        for g in pop
    ]
    missing = [j for j in jobs if not Path(j["path"]).exists()]
    print(f"[{tag}] total_runs={len(jobs)} pending={len(missing)} (steps={steps}, workers={n_gpus}x{workers_per_gpu})", flush=True)
    dispatch_workers(root, tag, missing, n_gpus=n_gpus, workers_per_gpu=workers_per_gpu, cpu=cpu)

    grouped: dict[GenomeV3, list[dict]] = {g: [] for g in pop}
    stream_hashes: dict[int, str] = {}
    for j in jobs:
        row = read_json(Path(j["path"]))
        assert row["seed"] == j["seed"] and row["steps"] == j["steps"] and row["final"] == j["final"]
        assert row["genome"] == j["genome"]
        assert row["parameters"] <= MAX_PARAMS_SAFETY
        assert row["prefix_leak"] == 0.0 and row["gradient_error"] < 1e-3
        assert stream_hashes.setdefault(j["seed"], row["stream_hash"]) == row["stream_hash"]
        if row.get("stable", True):
            assert row["max_abs_psi"] <= 3.005
            recomputed = score_axes(row["metrics"])
            assert abs(recomputed["overall"] - row["raw_overall"]) < 1e-9
        grouped[GenomeV3(**j["genome"])].append(row)

    # Auto-calibrate metabolic reference from the default v30-RTW baseline on THIS exact hardware!
    if metabolic_ref is None:
        base_g = GenomeV3()
        if base_g in grouped and all(r.get("stable", True) for r in grouped[base_g]):
            brows = grouped[base_g]
            metabolic_ref = {
                "params": float(brows[0]["parameters"]),
                "state": float(brows[0]["total_state_floats"]),
                "tok_s": float(statistics.mean(r["tokens_per_second"] for r in brows)),
            }
        else:
            first_stable = next((rs for rs in grouped.values() if all(r.get("stable", True) for r in rs)), None)
            metabolic_ref = {
                "params": float(first_stable[0]["parameters"]) if first_stable else 357_506.0,
                "state": float(first_stable[0]["total_state_floats"]) if first_stable else 256.0,
                "tok_s": float(statistics.mean(r["tokens_per_second"] for r in first_stable)) if first_stable else 195_000.0,
            }

    ranked = []
    for g, rows in grouped.items():
        all_stable = all(r.get("stable", True) for r in rows)
        axes_avg = {
            k: statistics.mean(r["axes"][k] for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall")
        }
        tps_avg = statistics.mean(r["tokens_per_second"] for r in rows)
        if all_stable:
            fit, pen = compute_metabolic_fitness(
                raw_overall=axes_avg["overall"],
                params=rows[0]["parameters"],
                total_state_floats=rows[0]["total_state_floats"],
                tok_s=tps_avg,
                ref_params=metabolic_ref["params"],
                ref_state=metabolic_ref["state"],
                ref_tok_s=metabolic_ref["tok_s"],
                w_param=w_param,
                w_state=w_state,
                w_speed=w_speed,
            )
            seed_fits = [
                compute_metabolic_fitness(
                    r["raw_overall"], r["parameters"], r["total_state_floats"], r["tokens_per_second"],
                    metabolic_ref["params"], metabolic_ref["state"], metabolic_ref["tok_s"],
                    w_param, w_state, w_speed,
                )[0]
                for r in rows
            ]
            worst_seed = min(seed_fits)
        else:
            fit, pen, worst_seed = 0.0, 0.25, 0.0

        task_acc = {}
        if all_stable and rows[0]["metrics"]:
            for tk in rows[0]["metrics"]:
                task_acc[tk] = statistics.mean(r["metrics"][tk]["accuracy"] for r in rows)

        ranked.append(
            {
                "genome": g.__dict__,
                "id": g.key,
                "stable": all_stable,
                "fitness": fit,
                "metabolic_penalty": pen,
                "raw_overall": axes_avg["overall"],
                "worst_seed": worst_seed,
                "axes": axes_avg,
                "parameters": rows[0]["parameters"],
                "main_state_dim": rows[0]["main_state_dim"],
                "total_state_floats": rows[0]["total_state_floats"],
                "layer_widths": rows[0]["layer_widths"],
                "tokens_per_second": tps_avg,
                "max_abs_psi": max(r["max_abs_psi"] for r in rows),
                "task_accuracy": task_acc,
            }
        )

    ranked.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], -r["worst_seed"], r["parameters"], r["id"]))
    return ranked, metabolic_ref


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["evolution", "random"], default="evolution")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--workers-per-gpu", type=int, default=1, help="Concurrent CUDA-Graph workers per GPU (use 2 on 141GB H200s!)")
    ap.add_argument("--population", type=int, default=10)
    ap.add_argument("--elite", type=int, default=7)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--deep-steps", type=int, default=0, help="Optional Stage-2 deeper training steps for all surviving species champions")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--w-param", type=float, default=0.015, help="Fitness penalty per 2x parameters")
    ap.add_argument("--w-state", type=float, default=0.015, help="Fitness penalty per 2x recurrent state floats")
    ap.add_argument("--w-speed", type=float, default=0.025, help="Fitness penalty per 2x slowdown")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2201])
    ap.add_argument("--rng", type=int, default=8701)
    ap.add_argument("--confirm", type=int, nargs="+", help="Fresh confirmation seeds on untouched TEST splits")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not (args.population >= 4 and 2 <= args.elite < args.population and args.generations >= 1 and args.steps >= 10 and args.gpus > 0):
        ap.error("Use population >= 4, 2 <= elite < population, generations >= 1, steps >= 10, gpus > 0")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Duplicate selection seeds")

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    config = {k: v for k, v in vars(args).items() if k not in ("out", "gpus", "workers_per_gpu", "confirm", "cpu")}
    config["source"] = {
        p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()
        for p in ("evolve_hilbert_v3.py", "evo_v3_genome.py", "evo_v2_arena.py", "evo_v3_worker.py")
    }
    manifest = root / "config.json"
    if manifest.exists() and read_json(manifest) != config:
        ap.error("Configuration or source changed. Choose a new --out directory.")
    write_json(manifest, config)

    rng = random.Random(args.rng)
    if args.mode == "random":
        genesis = [GenomeV3()]
        used = set(genesis)
        while len(genesis) < args.population:
            g = random_genome_v3(rng)
            if g not in used:
                genesis.append(g)
                used.add(g)
    else:
        genesis = list(FOUNDERS_V3[: args.population])
        used = set(genesis)
        while len(genesis) < args.population:
            g = random_genome_v3(rng)
            if g not in used:
                genesis.append(g)
                used.add(g)

    lineage = {g.key: {"parents": [], "origin": "founder", "born": 0} for g in genesis}
    species_archive: dict[str, dict] = {}
    metabolic_ref: dict[str, float] | None = None
    pop = genesis

    for gen in range(args.generations):
        write_json(root / "lineage.json", lineage)
        ranks, metabolic_ref = evaluate_population(
            root, f"gen{gen}", pop, args.seeds, args.steps, args.gpus,
            metabolic_ref=metabolic_ref,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="selection", final=False,
            workers_per_gpu=args.workers_per_gpu, cpu=args.cpu,
        )
        species_archive = update_species_archive(species_archive, ranks)
        write_json(root / "metabolic_ref.json", metabolic_ref)
        write_json(root / f"generation{gen}.json", ranks)
        write_json(root / "species_archive.json", species_archive)

        try:
            from watch_evo_v3 import write_live_report
            rep = write_live_report(root, top_k=10)
            print(rep, flush=True)
        except Exception:
            print(f"=== GEN {gen} 7-SPECIES ARCHIVE (ref: P={metabolic_ref['params']:.0f}, S={metabolic_ref['state']:.0f}, V={metabolic_ref['tok_s']:.0f}) ===", flush=True)
            for niche in SPECIES_NICHES:
                c = species_archive.get(niche)
                if c:
                    ax = c["axes"]
                    print(
                        f"  {niche:13s} | FIT={c['fitness']*100:5.2f}% (RAW={c['raw_overall']*100:5.2f}% pen={c['metabolic_penalty']*100:+4.2f}) "
                        f"| R={ax['reasoning']*100:4.1f}% M={ax['memory']*100:4.1f}% A={ax['adaptability']*100:4.1f}% "
                        f"| P={c['parameters']//1000:4d}k S={c['total_state_floats']:4d} {c['tokens_per_second']:7.0f}t/s | {c['id']}",
                        flush=True,
                    )

        if gen + 1 < args.generations:
            elites = select_elites(ranks, species_archive, args.elite)
            next_pop = list(elites)
            n_children = args.population - len(elites)
            for child, parents, origin in breed_next_generation(
                rng, elites, species_archive, used, n_children, mode=args.mode
            ):
                lineage[child.key] = {"parents": parents, "origin": origin, "born": gen + 1}
                next_pop.append(child)
            pop = next_pop

    write_json(root / "lineage.json", lineage)

    # Optional Stage-2 Deep Training Promotion for slow-blooming species champions!
    if args.deep_steps and args.deep_steps > args.steps:
        promoted: list[GenomeV3] = [GenomeV3()]
        for niche in SPECIES_NICHES:
            c = species_archive.get(niche)
            if c is not None:
                g = GenomeV3(**c["genome"])
                if g not in promoted:
                    promoted.append(g)
        deep_ranks, deep_ref = evaluate_population(
            root, "deep_promote", promoted, args.seeds, args.deep_steps, args.gpus,
            metabolic_ref=None,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="deep_selection", final=False,
            workers_per_gpu=args.workers_per_gpu, cpu=args.cpu,
        )
        species_archive = update_species_archive({}, deep_ranks)
        write_json(root / "deep_promoted.json", deep_ranks)
        write_json(root / "species_archive_deep.json", species_archive)
        try:
            from watch_evo_v3 import write_live_report
            write_live_report(root, top_k=10)
        except Exception:
            pass

    winner = species_archive["generalist"]
    write_json(root / "winner.json", winner)

    if args.confirm:
        if set(args.confirm) & set(args.seeds) or len(set(args.confirm)) != len(args.confirm):
            ap.error("Use unique confirmation seeds distinct from selection seeds")
        finalists: list[GenomeV3] = [GenomeV3()]
        for niche in SPECIES_NICHES:
            c = species_archive.get(niche)
            if c is not None:
                g = GenomeV3(**c["genome"])
                if g not in finalists:
                    finalists.append(g)
        confirm_steps = args.deep_steps if (args.deep_steps and args.deep_steps > args.steps) else args.steps
        plan = {"finalists": [g.key for g in finalists], "seeds": args.confirm, "steps": confirm_steps}
        lock = root / "confirmation_plan.json"
        if lock.exists() and read_json(lock) != plan:
            ap.error("Confirmation already committed with a different plan")
        write_json(lock, plan)
        confirmed, _ = evaluate_population(
            root, "final", finalists, args.confirm, confirm_steps, args.gpus,
            metabolic_ref=None,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="confirmation", final=True,
            workers_per_gpu=args.workers_per_gpu, cpu=args.cpu,
        )
        write_json(root / "confirmed.json", confirmed)
        try:
            from watch_evo_v3 import write_live_report
            write_live_report(root, top_k=10)
        except Exception:
            pass

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
