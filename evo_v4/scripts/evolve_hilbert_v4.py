"""HilbertDelta Evolution v4 — Canonical, Hardened 7-Species Multi-GPU Controller.

Implements every selection, deduplication, and reproducibility fix from Astra's review:
  1. Canonical active deduplication (canonical_key) + alias logging (aliases.json).
  2. Retries the SAME mutation/crossover operator up to 16 times on canonical collision
     before falling back to wild immigration.
  3. Prebuilds shared read-only training streams ONCE before spawning workers.
  4. Recomputes ALL 7 species niches (especially speed & novelty) from the ENTIRE pool
     of completed candidates whenever thresholds shift.
  5. Records accelerator, concurrency (workers_per_gpu), GPU placement, and steps in
     metabolic_ref.json, and optionally re-times locked finalists + baseline on isolated
     GPUs in shuffled order (--confirm).
  6. Supports --arena-mix {v4_extended, legacy} and --mode {evolution, random}.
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

from evo_v4_arena import ARENA_VERSION, build_or_load_stream, score_axes_v4
from evo_v4_genome import (
    FOUNDERS_V4,
    MAX_PARAMS_SAFETY,
    GenomeV4,
    canonical_distance,
    crossover_genomes_v4,
    mutate_genome_v4,
    random_genome_v4,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v4_worker.py"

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
    streams_per_worker: int = 1,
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

    worker_slots = [s for _ in range(max(1, workers_per_gpu)) for s in gpu_slots]
    n_workers = min(len(worker_slots), len(jobs))
    eff_streams = 1 if cpu else max(1, int(streams_per_worker))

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
            elif eff_streams > 1:
                cmd.extend(["--streams", str(eff_streams)])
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


def update_species_archive_v4(
    all_completed: dict[str, dict],
    speed_floor_ratio: float = 0.88,
) -> dict[str, dict]:
    """Recompute ALL 7 species niches strictly from the FULL pool of completed candidates!

    Ensures speed and novelty thresholds always reflect all completed individuals whenever
    best_raw or best_generalist advances.
    """
    stable = [r for r in all_completed.values() if r.get("stable", True)]
    if not stable:
        return {}

    def by(fn):
        return lambda r: (-fn(r), -r["worst_seed"], r["parameters"], r["id"])

    best_gen = sorted(stable, key=by(lambda r: r["fitness"]))[0]
    best_raw = sorted(stable, key=by(lambda r: r["raw_overall"]))[0]
    best_reas = sorted(stable, key=by(lambda r: r["axes"]["reasoning"]))[0]
    best_mem = sorted(stable, key=by(lambda r: r["axes"]["memory"]))[0]
    best_adapt = sorted(stable, key=by(lambda r: r["axes"]["adaptability"]))[0]

    floor = speed_floor_ratio * best_raw["raw_overall"]
    competent = [r for r in stable if r["raw_overall"] >= floor] or [best_gen]
    best_speed = sorted(
        competent,
        key=lambda r: (-r["tokens_per_second"], -r["fitness"], r["parameters"], r["id"]),
    )[0]

    g_gen = GenomeV4(**best_gen["genome"])
    others = [r for r in stable if r["id"] != best_gen["id"]]
    if others:
        dists = [canonical_distance(g_gen, GenomeV4(**r["genome"])) for r in others]
        med_d = statistics.median(dists)
        far = [r for r, d in zip(others, dists) if d >= med_d and d >= 3] or others
        best_novel = sorted(
            far,
            key=lambda r: (-r["fitness"], -canonical_distance(g_gen, GenomeV4(**r["genome"])), r["id"]),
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


def select_elites_v4(ranked: list[dict], species_archive: dict[str, dict], n_elite: int) -> list[GenomeV4]:
    elites: list[GenomeV4] = []
    seen_keys: set[str] = set()
    for niche in SPECIES_NICHES:
        row = species_archive.get(niche)
        if row is not None and row["id"] not in seen_keys and len(elites) < n_elite:
            elites.append(GenomeV4(**row["genome"]))
            seen_keys.add(row["id"])
    for row in ranked:
        if len(elites) >= n_elite:
            break
        if row["id"] not in seen_keys:
            elites.append(GenomeV4(**row["genome"]))
            seen_keys.add(row["id"])
    return elites


def breed_next_generation_v4(
    rng: random.Random,
    elites: list[GenomeV4],
    species_archive: dict[str, dict],
    used_canon: set[str],
    aliases: dict[str, int],
    count: int,
    mode: str = "evolution",
) -> list[tuple[GenomeV4, list[str], str]]:
    """Produce `count` canonically distinct offspring.

    Fixes Evo3 collision fallback: retries the SAME chosen operator up to 16 times on
    canonical collision before falling back to wild immigration, and logs alias hits!
    """
    offspring: list[tuple[GenomeV4, list[str], str]] = []
    if mode == "random":
        for _ in range(count):
            for _a in range(256):
                g = random_genome_v4(rng)
                if g.canonical_key not in used_canon:
                    used_canon.add(g.canonical_key)
                    offspring.append((g, [], "random"))
                    break
                aliases[g.canonical_key] = aliases.get(g.canonical_key, 0) + 1
        return offspring

    niche_champs = [
        (niche, GenomeV4(**row["genome"]))
        for niche, row in species_archive.items()
        if row is not None
    ]

    for _ in range(count):
        roll = rng.random()
        op_kind = "cross" if (roll < 0.50 and len(elites) >= 2) else ("mutate" if (roll < 0.85 and len(elites) >= 1) else "immigrant")
        child = None
        parents: list[str] = []
        origin = op_kind

        # Retry the SAME operator up to 16 times before escalating to immigrant!
        for retry in range(24):
            cur_op = op_kind if retry < 16 else "immigrant"
            if cur_op == "cross":
                distinct_pairs = [
                    (na, ga, nb, gb)
                    for i, (na, ga) in enumerate(niche_champs)
                    for nb, gb in niche_champs[i + 1 :]
                    if ga.canonical_key != gb.canonical_key
                ]
                if distinct_pairs and rng.random() < 0.80:
                    na, ga, nb, gb = rng.choice(distinct_pairs)
                    cand = crossover_genomes_v4(rng, ga, gb, mutate_prob=0.80)
                    parents = [ga.canonical_key, gb.canonical_key]
                    origin = f"cross:{na}x{nb}"
                else:
                    ga, gb = rng.sample(elites, 2)
                    cand = crossover_genomes_v4(rng, ga, gb, mutate_prob=0.85)
                    parents = [ga.canonical_key, gb.canonical_key]
                    origin = "cross:elite"
            elif cur_op == "mutate":
                gp = rng.choice(elites)
                n_muts = rng.choice((1, 1, 2, 3))
                cand = mutate_genome_v4(rng, gp, n_muts=n_muts)
                parents = [gp.canonical_key]
                origin = f"mutate:{n_muts}"
            else:
                cand = random_genome_v4(rng)
                parents = []
                origin = "immigrant"

            if cand.canonical_key not in used_canon:
                child = cand
                break
            aliases[cand.canonical_key] = aliases.get(cand.canonical_key, 0) + 1

        if child is None:
            while True:
                cand = random_genome_v4(rng)
                if cand.canonical_key not in used_canon:
                    child = cand
                    parents = []
                    origin = "immigrant"
                    break

        used_canon.add(child.canonical_key)
        offspring.append((child, parents, origin))

    return offspring


def evaluate_population_v4(
    root: Path,
    tag: str,
    pop: list[GenomeV4],
    seeds: list[int],
    steps: int,
    n_gpus: int,
    metabolic_ref: dict | None,
    w_param: float,
    w_state: float,
    w_speed: float,
    arena_mix: str = "v4_extended",
    batch_size: int = 128,
    eval_n: int | None = None,
    subdir: str = "selection",
    final: bool = False,
    workers_per_gpu: int = 1,
    streams_per_worker: int = 1,
    cpu: bool = False,
) -> tuple[list[dict], dict]:
    folder = root / subdir
    folder.mkdir(parents=True, exist_ok=True)
    stream_cache = root / "stream_cache"

    # Prebuild one shared read-only stream per seed ONCE before launching parallel workers!
    for s in seeds:
        build_or_load_stream(stream_cache, seed=s, steps=steps, batch_size=batch_size, arena_mix=arena_mix)

    # Deduplicate dispatch by canonical_key!
    uniq_pop: list[GenomeV4] = []
    seen_ck: set[str] = set()
    for g in pop:
        if g.canonical_key not in seen_ck:
            uniq_pop.append(g)
            seen_ck.add(g.canonical_key)

    jobs = [
        {
            "genome": g.__dict__,
            "canonical_key": g.canonical_key,
            "seed": s,
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": eval_n,
            "arena_mix": arena_mix,
            "final": final,
            "stream_cache_dir": str(stream_cache),
            "path": str(folder / f"{g.canonical_key}_{ARENA_VERSION}_{arena_mix}_{s}.json"),
        }
        for s in seeds
        for g in uniq_pop
    ]
    missing = [j for j in jobs if not Path(j["path"]).exists()]
    print(
        f"[{tag}] total_runs={len(jobs)} pending={len(missing)} "
        f"(steps={steps}, mix={arena_mix}, workers={n_gpus}x{workers_per_gpu}, streams={streams_per_worker})",
        flush=True,
    )
    dispatch_workers(
        root, tag, missing, n_gpus=n_gpus, workers_per_gpu=workers_per_gpu,
        streams_per_worker=streams_per_worker, cpu=cpu,
    )

    grouped: dict[str, list[dict]] = {g.canonical_key: [] for g in uniq_pop}
    genome_by_ck = {g.canonical_key: g for g in uniq_pop}
    stream_hashes: dict[int, str] = {}
    for j in jobs:
        row = read_json(Path(j["path"]))
        assert row["seed"] == j["seed"] and row["steps"] == j["steps"] and row["final"] == j["final"]
        assert row["id"] == j["canonical_key"] and row["arena_mix"] == arena_mix
        assert row["parameters"] <= MAX_PARAMS_SAFETY
        assert row["prefix_leak"] == 0.0 and row["gradient_error"] < 1e-3
        assert stream_hashes.setdefault(j["seed"], row["stream_hash"]) == row["stream_hash"]
        if row.get("stable", True):
            assert row["max_abs_psi"] <= 3.005
            recomputed = score_axes_v4(row["metrics"], arena_mix=arena_mix)
            assert abs(recomputed["overall"] - row["raw_overall"]) < 1e-9
        grouped[j["canonical_key"]].append(row)

    # Auto-calibrate metabolic anchor from baseline GenomeV4() on THIS exact hardware & concurrency!
    base_ck = GenomeV4().canonical_key
    if metabolic_ref is None:
        ref_rows = grouped.get(base_ck) if (base_ck in grouped and all(r.get("stable", True) for r in grouped[base_ck])) else None
        if ref_rows is None:
            ref_rows = next((rs for rs in grouped.values() if all(r.get("stable", True) for r in rs)), None)
        metabolic_ref = {
            "anchor_id": ref_rows[0]["id"] if ref_rows else base_ck,
            "device": ref_rows[0]["device"] if ref_rows else "unknown",
            "workers_per_gpu": workers_per_gpu,
            "n_gpus": n_gpus,
            "steps": steps,
            "arena_mix": arena_mix,
            "params": float(ref_rows[0]["parameters"]) if ref_rows else 357_506.0,
            "state": float(ref_rows[0]["total_state_floats"]) if ref_rows else 256.0,
            "tok_s": float(statistics.mean(r["tokens_per_second"] for r in ref_rows)) if ref_rows else 190_000.0,
            "baseline_raw_by_seed": {str(r["seed"]): float(r["raw_overall"]) for r in ref_rows} if ref_rows else {},
        }

    base_by_seed = metabolic_ref.get("baseline_raw_by_seed", {})
    ranked = []
    for ck, rows in grouped.items():
        g = genome_by_ck[ck]
        all_stable = all(r.get("stable", True) for r in rows)
        axes_avg = {
            k: statistics.mean(r["axes"][k] for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall", "legacy_overall")
        }
        tps_avg = statistics.mean(r["tokens_per_second"] for r in rows)
        if all_stable:
            fit, pen = compute_metabolic_fitness(
                axes_avg["overall"], rows[0]["parameters"], rows[0]["total_state_floats"], tps_avg,
                metabolic_ref["params"], metabolic_ref["state"], metabolic_ref["tok_s"],
                w_param, w_state, w_speed,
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
            paired_deltas = [
                float(r["raw_overall"] - base_by_seed[str(r["seed"])])
                for r in rows
                if str(r["seed"]) in base_by_seed
            ]
        else:
            fit, pen, worst_seed = 0.0, 0.25, 0.0
            paired_deltas = []

        task_acc = {}
        task_bpt = {}
        task_raw64 = {}
        if all_stable and rows[0]["metrics"]:
            for tk in rows[0]["metrics"]:
                task_acc[tk] = statistics.mean(r["metrics"][tk]["accuracy"] for r in rows)
                task_bpt[tk] = statistics.mean(r["metrics"][tk]["bpt"] for r in rows)
                task_raw64[tk] = statistics.mean(r["metrics"][tk]["raw64_accuracy"] for r in rows)

        ranked.append(
            {
                "id": ck,
                "genome": g.__dict__,
                "canonical_spec": g.canonical_spec(),
                "n_seeds": len(rows),
                "complete": len(rows) == len(seeds),
                "stable": all_stable,
                "fitness": fit,
                "metabolic_penalty": pen,
                "raw_overall": axes_avg["overall"],
                "legacy_overall": axes_avg["legacy_overall"],
                "mean_paired_delta_raw": float(statistics.mean(paired_deltas)) if paired_deltas else 0.0,
                "paired_deltas_raw": paired_deltas,
                "worst_seed": worst_seed,
                "axes": axes_avg,
                "parameters": rows[0]["parameters"],
                "main_state_dim": rows[0]["main_state_dim"],
                "total_state_floats": rows[0]["total_state_floats"],
                "layer_widths": rows[0]["layer_widths"],
                "tokens_per_second": tps_avg,
                "mean_bpt": float(statistics.mean(task_bpt.values())) if task_bpt else 0.0,
                "mean_raw64": float(statistics.mean(task_raw64.values())) if task_raw64 else 0.0,
                "max_abs_psi": max(r["max_abs_psi"] for r in rows),
                "pre_clamp_exceedances": float(statistics.mean(r["telemetry"]["pre_clamp_exceedances"] for r in rows)),
                "saturation_frac": float(statistics.mean(r["telemetry"]["saturation_frac"] for r in rows)),
                "task_accuracy": task_acc,
            }
        )

    ranked.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], -r["worst_seed"], r["parameters"], r["id"]))
    return ranked, metabolic_ref


def retime_finalists_isolated(
    root: Path,
    finalists: list[GenomeV4],
    seed: int,
    steps: int,
    arena_mix: str,
    batch_size: int,
    n_gpus: int,
    cpu: bool = False,
) -> list[dict]:
    """Re-time finalists + baseline on isolated devices (1 worker/GPU) in shuffled order."""
    folder = root / "retime"
    folder.mkdir(parents=True, exist_ok=True)
    stream_cache = root / "stream_cache"
    build_or_load_stream(stream_cache, seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix)

    rng = random.Random(99101 + seed)
    order = list(finalists)
    rng.shuffle(order)
    jobs = [
        {
            "genome": g.__dict__,
            "canonical_key": g.canonical_key,
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": 64,
            "arena_mix": arena_mix,
            "final": True,
            "retime_only": True,
            "stream_cache_dir": str(stream_cache),
            "path": str(folder / f"retime_{g.canonical_key}_{seed}.json"),
        }
        for g in order
    ]
    missing = [j for j in jobs if not Path(j["path"]).exists()]
    dispatch_workers(root, "retime", missing, n_gpus=n_gpus, workers_per_gpu=1, cpu=cpu)
    rows = [read_json(Path(j["path"])) for j in jobs]
    rows.sort(key=lambda r: -r["tokens_per_second"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["evolution", "random"], default="evolution")
    ap.add_argument("--arena-mix", choices=["v4_extended", "legacy"], default="v4_extended")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--streams", type=int, default=1, help="Concurrent CUDA-Graph streams per GPU worker (e.g. 8-12 on H200)")
    ap.add_argument("--allow-worker-upgrade", action="store_true", help="Allow resuming an existing --out dir after worker/orchestrator runtime upgrades (genome & arena hashes must still match exactly)")
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--elite", type=int, default=7)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--deep-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--w-param", type=float, default=0.015)
    ap.add_argument("--w-state", type=float, default=0.015)
    ap.add_argument("--w-speed", type=float, default=0.025)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2201])
    ap.add_argument("--rng", type=int, default=8701)
    ap.add_argument("--confirm", type=int, nargs="+")
    ap.add_argument("--no-retime", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not (args.population >= 4 and 2 <= args.elite < args.population and args.generations >= 1 and args.steps >= 10 and args.gpus > 0):
        ap.error("Use population >= 4, 2 <= elite < population, generations >= 1, steps >= 10, gpus > 0")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Duplicate selection seeds")

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    config = {
        k: v for k, v in vars(args).items()
        if k not in ("out", "gpus", "workers_per_gpu", "streams", "allow_worker_upgrade", "confirm", "no_retime", "cpu")
    }
    config["arena_version"] = ARENA_VERSION
    config["source"] = {
        p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()
        for p in ("evolve_hilbert_v4.py", "evo_v4_genome.py", "evo_v4_arena.py", "evo_v4_extra_domains.py", "evo_v4_worker.py")
    }
    manifest = root / "config.json"
    if manifest.exists():
        prev = read_json(manifest)
        if prev != config:
            if args.allow_worker_upgrade:
                # Strictly require identical experiment hyperparameters AND identical genome/arena math!
                prev_core = {k: v for k, v in prev.items() if k not in ("source", "worker_upgraded")}
                curr_core = {k: v for k, v in config.items() if k not in ("source", "worker_upgraded")}
                math_files = ("evo_v4_genome.py", "evo_v4_arena.py", "evo_v4_extra_domains.py")
                prev_math = {f: prev.get("source", {}).get(f) for f in math_files}
                curr_math = {f: config["source"].get(f) for f in math_files}
                if prev_core != curr_core or prev_math != curr_math:
                    ap.error("Experiment config or genome/arena math changed! Cannot use --allow-worker-upgrade.")
                config["worker_upgraded"] = True
            else:
                ap.error("Configuration or source changed. Choose a new --out directory (or pass --allow-worker-upgrade if only worker/runtime changed).")
    write_json(manifest, config)

    rng = random.Random(args.rng)
    genesis: list[GenomeV4] = []
    used_canon: set[str] = set()
    aliases: dict[str, int] = {}

    if args.mode == "random":
        base = GenomeV4()
        genesis.append(base)
        used_canon.add(base.canonical_key)
        while len(genesis) < args.population:
            g = random_genome_v4(rng)
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)
    else:
        for g in FOUNDERS_V4:
            if len(genesis) >= args.population:
                break
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)
        while len(genesis) < args.population:
            g = random_genome_v4(rng)
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)

    lineage = {g.canonical_key: {"parents": [], "origin": "founder", "born": 0} for g in genesis}
    all_completed: dict[str, dict] = {}
    species_archive: dict[str, dict] = {}
    metabolic_ref: dict | None = None
    pop = genesis

    for gen in range(args.generations):
        write_json(root / "lineage.json", lineage)
        ranks, metabolic_ref = evaluate_population_v4(
            root, f"gen{gen}", pop, args.seeds, args.steps, args.gpus,
            metabolic_ref=metabolic_ref,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            arena_mix=args.arena_mix, batch_size=args.batch_size, eval_n=args.eval_n,
            subdir="selection", final=False, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        for r in ranks:
            all_completed[r["id"]] = r
        # Always recompute ALL 7 species niches from the ENTIRE completed pool!
        species_archive = update_species_archive_v4(all_completed)
        write_json(root / "metabolic_ref.json", metabolic_ref)
        write_json(root / f"generation{gen}.json", ranks)
        write_json(root / "species_archive.json", species_archive)
        write_json(root / "aliases.json", aliases)

        try:
            from watch_evo_v4 import write_live_report_v4
            print(write_live_report_v4(root, top_k=10), flush=True)
        except Exception:
            print(f"=== GEN {gen} LEADER: {species_archive['generalist']['id']} FIT={species_archive['generalist']['fitness']*100:.2f}% ===", flush=True)

        if gen + 1 < args.generations:
            elites = select_elites_v4(ranks, species_archive, args.elite)
            next_pop = list(elites)
            n_children = args.population - len(elites)
            for child, parents, origin in breed_next_generation_v4(
                rng, elites, species_archive, used_canon, aliases, n_children, mode=args.mode
            ):
                lineage[child.canonical_key] = {"parents": parents, "origin": origin, "born": gen + 1}
                next_pop.append(child)
            pop = next_pop

    write_json(root / "lineage.json", lineage)
    write_json(root / "aliases.json", aliases)

    # Optional Stage-2 Deep Promotion (includes top species champions + a slow-starting novel explorer!)
    if args.deep_steps and args.deep_steps > args.steps:
        promoted: list[GenomeV4] = [GenomeV4()]
        seen_p = {GenomeV4().canonical_key}
        for niche in SPECIES_NICHES:
            c = species_archive.get(niche)
            if c is not None and c["id"] not in seen_p:
                promoted.append(GenomeV4(**c["genome"]))
                seen_p.add(c["id"])
        deep_ranks, _ = evaluate_population_v4(
            root, "deep_promote", promoted, args.seeds, args.deep_steps, args.gpus,
            metabolic_ref=None,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            arena_mix=args.arena_mix, batch_size=args.batch_size, eval_n=args.eval_n,
            subdir="deep_selection", final=False, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        species_archive = update_species_archive_v4({r["id"]: r for r in deep_ranks})
        write_json(root / "deep_promoted.json", deep_ranks)
        write_json(root / "species_archive_deep.json", species_archive)

    winner = species_archive["generalist"]
    write_json(root / "winner.json", winner)

    if args.confirm:
        if set(args.confirm) & set(args.seeds) or len(set(args.confirm)) != len(args.confirm):
            ap.error("Use unique confirmation seeds distinct from selection seeds")
        finalists: list[GenomeV4] = [GenomeV4()]
        seen_f = {GenomeV4().canonical_key}
        for niche in SPECIES_NICHES:
            c = species_archive.get(niche)
            if c is not None and c["id"] not in seen_f:
                finalists.append(GenomeV4(**c["genome"]))
                seen_f.add(c["id"])
        confirm_steps = args.deep_steps if (args.deep_steps and args.deep_steps > args.steps) else args.steps
        plan = {"finalists": [g.canonical_key for g in finalists], "seeds": args.confirm, "steps": confirm_steps, "arena_mix": args.arena_mix}
        lock = root / "confirmation_plan.json"
        if lock.exists() and read_json(lock) != plan:
            ap.error("Confirmation already committed with a different plan")
        write_json(lock, plan)
        confirmed, _ = evaluate_population_v4(
            root, "final", finalists, args.confirm, confirm_steps, args.gpus,
            metabolic_ref=None,
            w_param=args.w_param, w_state=args.w_state, w_speed=args.w_speed,
            arena_mix=args.arena_mix, batch_size=args.batch_size, eval_n=args.eval_n,
            subdir="confirmation", final=True, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        write_json(root / "confirmed.json", confirmed)
        if not args.no_retime:
            retimed = retime_finalists_isolated(
                root, finalists, seed=args.confirm[0], steps=confirm_steps,
                arena_mix=args.arena_mix, batch_size=args.batch_size, n_gpus=args.gpus, cpu=args.cpu,
            )
            write_json(root / "retimed_finalists.json", retimed)
        try:
            from watch_evo_v4 import write_live_report_v4
            write_live_report_v4(root, top_k=10)
        except Exception:
            pass

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
