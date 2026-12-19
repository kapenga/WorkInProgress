"""HilbertDelta Evolution v5 — Open Architectural & Mathematical Evolution Controller.

Unlocks:
  - Evolved differentiable primitive math graphs (AutoML-Zero style) for Read & Write
  - 9 heterogeneous layer types (1..12 layers), recurrent latent reasoning depth (1..8 iters)
  - Gradual <=2x scaling on vector banks, widths, depth, and iterations
  - Wybren's soft tie-breaker fitness (~0.08 pp per doubling: pure intelligence first, smaller/faster breaks ties!)
  - 8 protected specialist niches across a unified 4-GPU multi-stream pool (no idle GPU islands!)
  - Wall-clock governed overnight schedule (--hours) with automatic Stage-2 Deep Promotion
    (including late-bloomers + random pruned-control falsification), Untouched TEST Confirmation,
    and Isolated Shuffled Re-Timing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from evo_v5_genome import (
    FOUNDERS_V5,
    MAX_PARAMS_SAFETY,
    GenomeV5,
    crossover_genomes_v5,
    genome_distance_v5,
    mutate_genome_v5,
    random_genome_v5,
)
from evo_v5_reasoning_domains import (
    ARENA_V5_VERSION,
    EVO5_NEW_TASKS,
    build_or_load_stream_v5,
    score_axes_v5,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v5_worker.py"

SPECIES_NICHES_V5: tuple[str, ...] = (
    "generalist",
    "logic_xor",
    "arith_prog",
    "memory",
    "adaptability",
    "late_bloomer",
    "efficiency",
    "math_novelty",
)


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)


def compute_tiebreak_fitness_v5(
    raw_overall: float,
    params: float,
    state_floats: float,
    tok_s: float,
    ref_params: float,
    ref_state: float,
    ref_tps: float,
    w_tie: float = 0.0008,
) -> tuple[float, float]:
    """Wybren's soft tie-breaker fitness: pure raw accuracy dominates; size/speed only breaks near-ties (~0.08 pp per doubling)."""
    p_term = w_tie * math.log2(max(1.0, params) / max(1.0, ref_params))
    s_term = w_tie * math.log2(max(1.0, state_floats) / max(1.0, ref_state))
    v_term = w_tie * math.log2(max(1.0, ref_tps) / max(1.0, tok_s))
    pen = max(-0.003, min(0.012, p_term + s_term + v_term))
    return float(raw_overall - pen), float(pen)


def visible_devices() -> list[str]:
    inherited = os.getenv("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        return [v.strip() for v in inherited.split(",") if v.strip() and v.strip() != "-1"]
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    ).split()


def append_error_log_v5(root: Path, message: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with (root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [orchestrator] {message.rstrip()}\n")
    except Exception:
        pass


def write_status_v5(
    root: Path,
    state: str,
    phase: str,
    done: int = 0,
    total: int = 0,
    alive_workers: int = 0,
    total_workers: int = 0,
    restarts: int = 0,
    note: str = "",
) -> None:
    now_ts = time.time()
    payload = {
        "state": state,
        "pid": os.getpid(),
        "phase": phase,
        "done": int(done),
        "total": int(total),
        "alive_workers": int(alive_workers),
        "total_workers": int(total_workers),
        "restarts": int(restarts),
        "note": note,
        "heartbeat_epoch": now_ts,
        "heartbeat_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
    }
    try:
        write_json(root / "status.json", payload)
    except Exception:
        pass


def _write_crash_abort_row(job: dict, reason: str) -> None:
    g = GenomeV5.from_dict(job["genome"])
    row = {
        "id": g.canonical_key,
        "genome": g.to_dict(),
        "canonical_spec": g.canonical_spec(),
        "equations": list(g.equations_str()),
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "batch_size": int(job.get("batch_size", 128)),
        "device": "worker_crash",
        "gpu_slot": "crash",
        "parameters": 0,
        "main_state_dim": g.total_state_floats,
        "total_state_floats": g.total_state_floats,
        "stream_hash": "",
        "seconds": 0.0,
        "tokens_per_second": 0.0,
        "peak_train_bytes": 0,
        "prefix_leak": 0.0,
        "gradient_error": 0.0,
        "telemetry": {"max_abs_psi": 999.0, "pre_clamp_exceedances": 999.0, "saturation_frac": 1.0, "bank_update_rms": []},
        "max_abs_psi": 999.0,
        "init_loss": 999.0,
        "loss_75": 999.0,
        "final_loss": 999.0,
        "late_improvement": 0.0,
        "stable": False,
        "abort_reason": reason,
        "metrics": {},
        "depth_accuracy": {},
        "ttc_probe": {},
        "axes": {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0, "legacy_overall": 0.0, "evo4_overall": 0.0, "evo5_new_mean": 0.0},
        "raw_overall": 0.0,
        "final": bool(job["final"]),
    }
    write_json(Path(job["path"]), row)


def dispatch_workers_v5(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    workers_per_gpu: int = 1,
    streams_per_worker: int = 8,
    cpu: bool = False,
    max_retries: int = 2,
) -> None:
    """Fault-tolerant worker launcher with live status.json heartbeat, error.log recording,
    and automatic worker restart (dropping to streams=1 on final retry) so one bad mutant
    never stalls or kills an overnight run!"""
    if not jobs:
        return
    if cpu:
        gpu_slots = ["cpu"] * n_gpus
    else:
        slots = visible_devices()
        if n_gpus > len(set(slots)) or len(set(slots)) != len(slots):
            raise ValueError(f"{n_gpus} GPUs requested, visible devices={slots}")
        gpu_slots = slots[:n_gpus]

    worker_slots = [s for _ in range(max(1, workers_per_gpu)) for s in gpu_slots]
    total_jobs = len(jobs)
    restarts = 0
    pending = [j for j in jobs if not Path(j["path"]).exists()]

    for attempt in range(max_retries + 1):
        if not pending:
            break
        n_workers = min(len(worker_slots), len(pending))
        # On final retry, drop to 1 stream/worker for maximum fault isolation!
        eff_streams = 1 if (cpu or attempt >= max_retries) else max(1, int(streams_per_worker))
        suffix = "" if attempt == 0 else f"_retry{attempt}"

        procs = []
        try:
            for i in range(n_workers):
                slice_jobs = pending[i::n_workers]
                jfile = root / f"{tag}{suffix}_worker{i}.json"
                write_json(jfile, slice_jobs)
                env = dict(os.environ)
                if not cpu:
                    env["CUDA_VISIBLE_DEVICES"] = worker_slots[i]
                cmd = [sys.executable, "-u", str(WORKER), str(jfile)]
                if cpu:
                    cmd.append("--cpu")
                else:
                    cmd.extend(["--streams", str(eff_streams)])
                with jfile.with_suffix(".log").open("a", encoding="utf-8") as log:
                    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                procs.append((p, jfile, worker_slots[i], slice_jobs))

            last_hb = 0.0
            while any(p.poll() is None for p, _, _, _ in procs):
                now = time.monotonic()
                if now - last_hb >= 10.0:
                    alive = sum(1 for p, _, _, _ in procs if p.poll() is None)
                    done_n = sum(1 for j in jobs if Path(j["path"]).exists())
                    write_status_v5(
                        root, "RUNNING", phase=f"{tag}{suffix}",
                        done=done_n, total=total_jobs,
                        alive_workers=alive, total_workers=n_workers, restarts=restarts,
                    )
                    last_hb = now
                time.sleep(1.0)

            # Inspect any non-zero worker exits (healthy sibling GPUs already finished cleanly!)
            for p, jfile, gslot, slice_jobs in procs:
                rc = p.poll()
                if rc not in (0, None):
                    restarts += 1
                    lpath = jfile.with_suffix(".log")
                    tail_txt = ""
                    try:
                        tail_lines = lpath.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
                        tail_txt = " // ".join(tail_lines)
                    except Exception:
                        pass
                    msg = f"WORKER_CRASH tag={tag}{suffix} gpu={gslot} exit={rc} log={lpath.name} | {tail_txt}"
                    append_error_log_v5(root, msg)
                    print(f"[RECOVER] {msg}", flush=True)
        finally:
            for p, _, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
                p.wait()

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        done_n = total_jobs - len(pending)
        write_status_v5(
            root, "RUNNING", phase=f"{tag}{suffix}",
            done=done_n, total=total_jobs, alive_workers=0, total_workers=n_workers, restarts=restarts,
        )
        if pending and attempt < max_retries:
            append_error_log_v5(
                root,
                f"RESTARTING {len(pending)} unfinished jobs in {tag} (attempt {attempt + 1}/{max_retries}, next streams={1 if attempt + 1 >= max_retries else eff_streams})",
            )
            time.sleep(2.0)

    # Any job still missing after max_retries crashed even solo -> quarantine as unstable so overnight run continues!
    for j in pending:
        if not Path(j["path"]).exists():
            ck = j.get("canonical_key", "unknown")
            append_error_log_v5(root, f"QUARANTINE_FAULTY_MUTANT {ck} seed={j['seed']} after {max_retries} worker restarts")
            _write_crash_abort_row(j, "worker_crash_quarantined")


def _arith_prog_score(r: dict) -> float:
    ta = r.get("task_accuracy", {})
    keys = ("expr_eval", "deduction_chain", "hidden_op", "spatial_nav", "counterfactual", "prog_exec_v4", "timeseries_v4", "path")
    vals = [ta[k] for k in keys if k in ta]
    return float(statistics.mean(vals)) if vals else float(r["axes"].get("reasoning", 0.0))


def update_species_archive_v5(all_completed: dict[str, dict]) -> dict[str, dict]:
    """Recompute all 8 protected specialist niches across the full completed pool."""
    stable = [r for r in all_completed.values() if r.get("stable", True)]
    if not stable:
        return {}

    def by(fn):
        return lambda r: (-fn(r), -r["worst_seed"], r["parameters"], r["id"])

    best_gen = sorted(stable, key=by(lambda r: r["fitness"]))[0]
    best_raw = max(r["raw_overall"] for r in stable)
    best_logic = sorted(stable, key=by(lambda r: r["axes"].get("bool_mean", 0.0)))[0]
    best_arith = sorted(stable, key=by(_arith_prog_score))[0]
    best_mem = sorted(stable, key=by(lambda r: r["axes"]["memory"]))[0]
    best_adapt = sorted(stable, key=by(lambda r: r["axes"]["adaptability"]))[0]

    # Late bloomer: steepest final-quarter loss drop among models within 80% of best_raw
    lb_pool = [r for r in stable if r["raw_overall"] >= 0.80 * best_raw] or stable
    best_late = sorted(lb_pool, key=by(lambda r: r.get("late_improvement", 0.0)))[0]

    # Efficiency: fastest tok/s among models within 92% of best_raw
    eff_pool = [r for r in stable if r["raw_overall"] >= 0.92 * best_raw] or [best_gen]
    best_eff = sorted(eff_pool, key=lambda r: (-r["tokens_per_second"], r["parameters"], -r["fitness"], r["id"]))[0]

    # Math novelty: most structurally & algebraically distant from generalist within 88% of best_raw
    gen_g = GenomeV5.from_dict(best_gen["genome"])
    nov_pool = [r for r in stable if r["raw_overall"] >= 0.88 * best_raw] or stable
    best_nov = sorted(
        nov_pool,
        key=lambda r: (-genome_distance_v5(GenomeV5.from_dict(r["genome"]), gen_g), -r["raw_overall"], r["id"]),
    )[0]

    return {
        "generalist": best_gen,
        "logic_xor": best_logic,
        "arith_prog": best_arith,
        "memory": best_mem,
        "adaptability": best_adapt,
        "late_bloomer": best_late,
        "efficiency": best_eff,
        "math_novelty": best_nov,
    }


def select_elites_v5(ranks: list[dict], species_archive: dict[str, dict], n_elites: int) -> list[GenomeV5]:
    elites: list[GenomeV5] = []
    seen: set[str] = set()
    # Always preserve the 8 protected specialist niches first!
    for niche in SPECIES_NICHES_V5:
        c = species_archive.get(niche)
        if c is not None and c["id"] not in seen and len(elites) < n_elites:
            elites.append(GenomeV5.from_dict(c["genome"]))
            seen.add(c["id"])
    for r in ranks:
        if r.get("stable", True) and r["id"] not in seen and len(elites) < n_elites:
            elites.append(GenomeV5.from_dict(r["genome"]))
            seen.add(r["id"])
    return elites


def breed_next_generation_v5(
    rng: random.Random,
    elites: list[GenomeV5],
    species_archive: dict[str, dict],
    used_canon: set[str],
    aliases: dict[str, int],
    n_children: int,
    mode: str = "evolution",
) -> list[tuple[GenomeV5, list[str], str]]:
    out: list[tuple[GenomeV5, list[str], str]] = []
    champions = [GenomeV5.from_dict(species_archive[k]["genome"]) for k in SPECIES_NICHES_V5 if k in species_archive]
    champ_names = [k for k in SPECIES_NICHES_V5 if k in species_archive]
    if not champions:
        champions = list(elites)
        champ_names = [f"elite{i}" for i in range(len(champions))]

    for idx in range(n_children):
        # Always inject 1-2 fresh random AutoML-Zero explorers per generation to prevent premature convergence!
        if mode == "random" or idx == n_children - 1:
            for _ in range(32):
                cand = random_genome_v5(rng)
                if cand.canonical_key not in used_canon:
                    used_canon.add(cand.canonical_key)
                    out.append((cand, [], "random_explorer"))
                    break
            continue

        # Cross-niche breeding + targeted mutation of elites & specialists
        made = False
        for attempt in range(20):
            if idx % 2 == 0 and len(champions) >= 2:
                i1, i2 = rng.sample(range(len(champions)), 2)
                p1, p2 = champions[i1], champions[i2]
                cand = crossover_genomes_v5(rng, p1, p2)
                origin = f"cross:{champ_names[i1]}x{champ_names[i2]}"
                parents = [p1.canonical_key, p2.canonical_key]
            else:
                p1 = rng.choice(elites if rng.random() < 0.55 else champions)
                n_ed = 1 if attempt < 6 else (2 if attempt < 12 else 3)
                cand = mutate_genome_v5(rng, p1, n_edits=n_ed)
                origin = f"mutate:{n_ed}"
                parents = [p1.canonical_key]
            if cand.canonical_key not in used_canon:
                used_canon.add(cand.canonical_key)
                out.append((cand, parents, origin))
                made = True
                break
            aliases[cand.canonical_key] = aliases.get(cand.canonical_key, 0) + 1

        if not made:
            for _ in range(32):
                cand = random_genome_v5(rng)
                if cand.canonical_key not in used_canon:
                    used_canon.add(cand.canonical_key)
                    out.append((cand, [], "random_fallback"))
                    break
    return out


def evaluate_population_v5(
    root: Path,
    tag: str,
    pop: list[GenomeV5],
    seeds: list[int],
    steps: int,
    n_gpus: int,
    metabolic_ref: dict | None,
    w_tie: float = 0.0008,
    arena_mix: str = "v5_reasoning",
    batch_size: int = 128,
    eval_n: int | None = None,
    subdir: str = "selection",
    final: bool = False,
    workers_per_gpu: int = 1,
    streams_per_worker: int = 8,
    cpu: bool = False,
) -> tuple[list[dict], dict]:
    folder = root / subdir
    folder.mkdir(parents=True, exist_ok=True)
    stream_cache = root / "stream_cache"

    for s in seeds:
        build_or_load_stream_v5(stream_cache, seed=s, steps=steps, batch_size=batch_size, arena_mix=arena_mix)

    uniq_pop: list[GenomeV5] = []
    seen_ck: set[str] = set()
    for g in pop:
        if g.canonical_key not in seen_ck:
            uniq_pop.append(g)
            seen_ck.add(g.canonical_key)

    jobs = [
        {
            "genome": g.to_dict(),
            "canonical_key": g.canonical_key,
            "seed": s,
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": eval_n,
            "arena_mix": arena_mix,
            "final": final,
            "stream_cache_dir": str(stream_cache),
            "path": str(folder / f"{g.canonical_key}_{ARENA_V5_VERSION}_{arena_mix}_{s}.json"),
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
    dispatch_workers_v5(
        root, tag, missing, n_gpus=n_gpus, workers_per_gpu=workers_per_gpu,
        streams_per_worker=streams_per_worker, cpu=cpu,
    )

    grouped: dict[str, list[dict]] = {g.canonical_key: [] for g in uniq_pop}
    genome_by_ck = {g.canonical_key: g for g in uniq_pop}
    for j in jobs:
        row = read_json(Path(j["path"]))
        assert row["seed"] == j["seed"] and row["steps"] == j["steps"] and row["final"] == j["final"]
        assert row["id"] == j["canonical_key"]
        if row.get("stable", True):
            assert row["parameters"] <= MAX_PARAMS_SAFETY
            assert row["prefix_leak"] == 0.0 and row["gradient_error"] < 1e-3
            assert row["max_abs_psi"] <= 3.005
            recomputed = score_axes_v5(row["metrics"], arena_mix=arena_mix)
            assert abs(recomputed["overall"] - row["raw_overall"]) < 1e-9
        grouped[j["canonical_key"]].append(row)

    base_ck = FOUNDERS_V5[0].canonical_key
    if metabolic_ref is None:
        ref_rows = grouped.get(base_ck) if (base_ck in grouped and all(r.get("stable", True) for r in grouped[base_ck])) else None
        if ref_rows is None:
            ref_rows = next((rs for rs in grouped.values() if all(r.get("stable", True) for r in rs)), None)
        metabolic_ref = {
            "anchor_id": ref_rows[0]["id"] if ref_rows else base_ck,
            "device": ref_rows[0]["device"] if ref_rows else "unknown",
            "workers_per_gpu": workers_per_gpu,
            "streams_per_worker": streams_per_worker,
            "n_gpus": n_gpus,
            "steps": steps,
            "arena_mix": arena_mix,
            "params": float(ref_rows[0]["parameters"]) if ref_rows else 357_506.0,
            "state": float(ref_rows[0]["total_state_floats"]) if ref_rows else 256.0,
            "tok_s": float(statistics.mean(r["tokens_per_second"] for r in ref_rows)) if ref_rows else 150_000.0,
            "baseline_raw_by_seed": {str(r["seed"]): float(r["raw_overall"]) for r in ref_rows} if ref_rows else {},
        }

    base_by_seed = metabolic_ref.get("baseline_raw_by_seed", {})
    ranked = []
    for ck, rows in grouped.items():
        g = genome_by_ck[ck]
        all_stable = all(r.get("stable", True) for r in rows)
        axes_avg = {
            k: statistics.mean(r["axes"].get(k, 0.0) for r in rows)
            for k in ("bool_mean", "reasoning", "memory", "adaptability", "overall", "legacy_overall", "evo4_overall", "evo5_new_mean")
        }
        tps_avg = statistics.mean(r["tokens_per_second"] for r in rows)
        late_avg = statistics.mean(r.get("late_improvement", 0.0) for r in rows)
        if all_stable:
            fit, pen = compute_tiebreak_fitness_v5(
                axes_avg["overall"], rows[0]["parameters"], rows[0]["total_state_floats"], tps_avg,
                metabolic_ref["params"], metabolic_ref["state"], metabolic_ref["tok_s"], w_tie=w_tie,
            )
            seed_fits = [
                compute_tiebreak_fitness_v5(
                    r["raw_overall"], r["parameters"], r["total_state_floats"], r["tokens_per_second"],
                    metabolic_ref["params"], metabolic_ref["state"], metabolic_ref["tok_s"], w_tie=w_tie,
                )[0]
                for r in rows
            ]
            worst_seed = min(seed_fits)
            paired_deltas = [
                float(r["raw_overall"] - base_by_seed[str(r["seed"])])
                for r in rows if str(r["seed"]) in base_by_seed
            ]
            task_names = sorted(rows[0]["metrics"].keys())
            task_acc = {t: float(statistics.mean(r["metrics"][t]["accuracy"] for r in rows)) for t in task_names}
            task_bpt = {t: float(statistics.mean(r["metrics"][t]["bpt"] for r in rows)) for t in task_names if not rows[0]["metrics"][t].get("diagnostic_only")}
            task_raw64 = {t: float(statistics.mean(r["metrics"][t]["raw64_accuracy"] for r in rows)) for t in task_names if not rows[0]["metrics"][t].get("diagnostic_only")}
            # Aggregate per-depth accuracy & frozen-weight TTC extrapolation across seeds!
            depth_acc_avg: dict[str, dict[str, float]] = {}
            for t in EVO5_NEW_TASKS:
                if t in rows[0].get("depth_accuracy", {}):
                    dkeys = sorted(rows[0]["depth_accuracy"][t].keys())
                    depth_acc_avg[t] = {
                        dk: float(statistics.mean(r.get("depth_accuracy", {}).get(t, {}).get(dk, 0.0) for r in rows))
                        for dk in dkeys
                    }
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
            abort_reason = None
        else:
            fit, pen, worst_seed, paired_deltas = -1.0, 0.0, -1.0, []
            task_acc, task_bpt, task_raw64, depth_acc_avg, ttc_avg = {}, {}, {}, {}, {}
            abort_reason = next((r.get("abort_reason") for r in rows if not r.get("stable", True)), "unstable")

        ranked.append(
            {
                "id": ck,
                "genome": g.to_dict(),
                "canonical_spec": g.canonical_spec(),
                "equations": list(g.equations_str()),
                "summary": g.short_summary(),
                "seeds": [r["seed"] for r in rows],
                "steps": steps,
                "stable": all_stable,
                "abort_reason": abort_reason,
                "fitness": fit,
                "penalty": pen,
                "raw_overall": axes_avg["overall"],
                "evo4_overall": axes_avg["evo4_overall"],
                "evo5_new_mean": axes_avg["evo5_new_mean"],
                "legacy_overall": axes_avg["legacy_overall"],
                "paired_deltas_raw": paired_deltas,
                "worst_seed": worst_seed,
                "axes": axes_avg,
                "arith_prog": _arith_prog_score({"task_accuracy": task_acc, "axes": axes_avg}),
                "late_improvement": late_avg,
                "parameters": rows[0]["parameters"],
                "total_state_floats": rows[0]["total_state_floats"],
                "tokens_per_second": tps_avg,
                "mean_bpt": float(statistics.mean(task_bpt.values())) if task_bpt else 0.0,
                "mean_raw64": float(statistics.mean(task_raw64.values())) if task_raw64 else 0.0,
                "max_abs_psi": max(r["max_abs_psi"] for r in rows),
                "task_accuracy": task_acc,
                "depth_accuracy": depth_acc_avg,
                "ttc_probe": ttc_avg,
            }
        )

    ranked.sort(key=lambda r: (-int(r["stable"]), -r["fitness"], -r["worst_seed"], r["parameters"], r["id"]))
    return ranked, metabolic_ref


def retime_finalists_isolated_v5(
    root: Path,
    finalists: list[GenomeV5],
    seed: int,
    steps: int,
    arena_mix: str,
    batch_size: int,
    n_gpus: int,
    cpu: bool = False,
) -> list[dict]:
    folder = root / "retime"
    folder.mkdir(parents=True, exist_ok=True)
    stream_cache = root / "stream_cache"
    build_or_load_stream_v5(stream_cache, seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix)

    rng = random.Random(55901 + seed)
    order = list(finalists)
    rng.shuffle(order)
    jobs = [
        {
            "genome": g.to_dict(),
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
    dispatch_workers_v5(root, "retime", missing, n_gpus=n_gpus, workers_per_gpu=1, streams_per_worker=1, cpu=cpu)
    rows = [read_json(Path(j["path"])) for j in jobs]
    rows.sort(key=lambda r: -r["tokens_per_second"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["evolution", "random"], default="evolution")
    ap.add_argument("--arena-mix", choices=["v5_reasoning", "v4_extended", "legacy"], default="v5_reasoning")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--population", type=int, default=16)
    ap.add_argument("--elite", type=int, default=8)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--hours", type=float, default=0.0, help="Optional overnight wall-clock budget in hours (0=run all generations)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--deep-steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--w-tie", type=float, default=0.0008, help="Soft tie-breaker weight (~0.08 pp per doubling)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2201, 2202])
    ap.add_argument("--deep-seeds", type=int, nargs="+", default=[2201, 2202, 2203])
    ap.add_argument("--confirm", type=int, nargs="+")
    ap.add_argument("--rng", type=int, default=9501)
    ap.add_argument("--no-retime", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_status_v5(root, "RUNNING", phase="init", note="starting orchestrator")
    try:
        _run_evolution_v5(args, ap, root)
        write_status_v5(root, "COMPLETED", phase="all_done", note="ALL DONE")
    except SystemExit:
        raise
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-4:]
        append_error_log_v5(root, f"ORCHESTRATOR_CRASH: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        write_status_v5(root, "CRASHED", phase="orchestrator_error", note=f"{type(exc).__name__}: {exc}")
        raise


def _run_evolution_v5(args, ap, root: Path) -> None:
    t_start = time.monotonic()
    # Reserve last 22% of overnight wall-clock budget for Stage-2 Deep Promotion + Untouched TEST Confirmation!
    evo_deadline = (t_start + args.hours * 3600.0 * 0.78) if args.hours > 0 else None

    config = {
        k: v for k, v in vars(args).items()
        if k not in ("out", "gpus", "workers_per_gpu", "streams", "hours", "confirm", "no_retime", "cpu")
    }
    config["arena_version"] = ARENA_V5_VERSION
    config["evo_version"] = "evo_v5.1"
    manifest = root / "config.json"
    if manifest.exists() and read_json(manifest) != config:
        ap.error("Configuration changed for existing --out directory. Choose a new --out directory.")
    write_json(manifest, config)

    rng = random.Random(args.rng)
    genesis: list[GenomeV5] = []
    used_canon: set[str] = set()
    aliases: dict[str, int] = {}

    if args.mode == "random":
        base = FOUNDERS_V5[0]
        genesis.append(base)
        used_canon.add(base.canonical_key)
        while len(genesis) < args.population:
            g = random_genome_v5(rng)
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)
    else:
        for g in FOUNDERS_V5:
            if len(genesis) >= args.population:
                break
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)
        while len(genesis) < args.population:
            g = random_genome_v5(rng)
            if g.canonical_key not in used_canon:
                genesis.append(g)
                used_canon.add(g.canonical_key)

    lineage = {g.canonical_key: {"parents": [], "origin": "founder", "born": 0} for g in genesis}
    all_completed: dict[str, dict] = {}
    species_archive: dict[str, dict] = {}
    metabolic_ref: dict | None = None
    pop = genesis

    for gen in range(args.generations):
        if evo_deadline is not None and gen >= 3 and time.monotonic() >= evo_deadline:
            print(f"[DEADLINE] Reached 78% of {args.hours:.2f}h wall-clock budget after gen {gen - 1}; proceeding to Stage-2 Deep Promotion & Confirmation!", flush=True)
            break

        write_json(root / "lineage.json", lineage)
        ranks, metabolic_ref = evaluate_population_v5(
            root, f"gen{gen}", pop, args.seeds, args.steps, args.gpus,
            metabolic_ref=metabolic_ref, w_tie=args.w_tie, arena_mix=args.arena_mix,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="selection",
            final=False, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        for r in ranks:
            all_completed[r["id"]] = r
        species_archive = update_species_archive_v5(all_completed)
        write_json(root / "metabolic_ref.json", metabolic_ref)
        write_json(root / f"generation{gen}.json", ranks)
        write_json(root / "species_archive.json", species_archive)
        write_json(root / "aliases.json", aliases)

        try:
            from watch_evo_v5 import write_live_report_v5
            print(write_live_report_v5(root, top_k=12), flush=True)
        except Exception as exc:
            print(f"=== GEN {gen} LEADER: {species_archive['generalist']['id']} RAW={species_archive['generalist']['raw_overall']*100:.2f}% (report err: {exc}) ===", flush=True)

        if gen + 1 < args.generations:
            elites = select_elites_v5(ranks, species_archive, args.elite)
            next_pop = list(elites)
            n_children = args.population - len(elites)
            for child, parents, origin in breed_next_generation_v5(
                rng, elites, species_archive, used_canon, aliases, n_children, mode=args.mode
            ):
                lineage[child.canonical_key] = {"parents": parents, "origin": origin, "born": gen + 1}
                next_pop.append(child)
            pop = next_pop

    write_json(root / "lineage.json", lineage)
    write_json(root / "aliases.json", aliases)

    # Stage-2 Deep Promotion: Baseline + 8 Specialists + Top Late-Bloomer + 2 Random Pruned Controls (Astra #5!)
    deep_pool_meta: dict[str, str] = {}
    if args.deep_steps and args.deep_steps > args.steps:
        promoted: list[GenomeV5] = [FOUNDERS_V5[0]]
        seen_p = {FOUNDERS_V5[0].canonical_key}
        deep_pool_meta[FOUNDERS_V5[0].canonical_key] = "baseline"
        for niche in SPECIES_NICHES_V5:
            c = species_archive.get(niche)
            if c is not None and c["id"] not in seen_p:
                promoted.append(GenomeV5.from_dict(c["genome"]))
                seen_p.add(c["id"])
                deep_pool_meta[c["id"]] = f"niche:{niche}"
        # Protect 2 maximally architecturally novel stable candidates regardless of early performance (Astra #5!)
        gen_g_ref = GenomeV5.from_dict(species_archive["generalist"]["genome"]) if "generalist" in species_archive else FOUNDERS_V5[0]
        unseen_stable = [r for r in all_completed.values() if r.get("stable", True) and r["id"] not in seen_p]
        by_novelty = sorted(
            unseen_stable,
            key=lambda r: (-genome_distance_v5(GenomeV5.from_dict(r["genome"]), gen_g_ref), -r.get("late_improvement", 0.0), r["id"]),
        )
        for r in by_novelty[:2]:
            promoted.append(GenomeV5.from_dict(r["genome"]))
            seen_p.add(r["id"])
            deep_pool_meta[r["id"]] = "protected_novel"

        # Add 2 randomly sampled initially-unsuccessful stable candidates (Astra's short-horizon pruning test!)
        stable_all = sorted(
            [r for r in all_completed.values() if r.get("stable", True) and r["id"] not in seen_p],
            key=lambda r: r["raw_overall"],
        )
        lower_half = stable_all[: max(1, len(stable_all) // 2)]
        ctrl_rng = random.Random(args.rng + 777)
        ctrl_rng.shuffle(lower_half)
        for r in lower_half[:2]:
            promoted.append(GenomeV5.from_dict(r["genome"]))
            seen_p.add(r["id"])
            deep_pool_meta[r["id"]] = "random_pruned_ctrl"

        write_json(root / "deep_promotion_roles.json", deep_pool_meta)
        deep_ranks, _ = evaluate_population_v5(
            root, "deep_promote", promoted, args.deep_seeds, args.deep_steps, args.gpus,
            metabolic_ref=None, w_tie=args.w_tie, arena_mix=args.arena_mix,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="deep_selection",
            final=False, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        for r in deep_ranks:
            r["promotion_role"] = deep_pool_meta.get(r["id"], "niche")
        species_archive_deep = update_species_archive_v5({r["id"]: r for r in deep_ranks})
        write_json(root / "deep_promoted.json", deep_ranks)
        write_json(root / "species_archive_deep.json", species_archive_deep)
        active_archive = species_archive_deep
        deep_ranked_list = deep_ranks
    else:
        active_archive = species_archive
        deep_ranked_list = sorted([r for r in all_completed.values() if r.get("stable", True)], key=lambda r: -r["fitness"])

    winner = active_archive["generalist"]
    write_json(root / "winner.json", winner)

    # Phase 3: Untouched TEST Confirmation + Isolated Shuffled Re-Timing
    if args.confirm:
        if set(args.confirm) & set(args.seeds) or len(set(args.confirm)) != len(args.confirm):
            ap.error("Confirmation seeds must be unique and distinct from selection seeds")
        finalists: list[GenomeV5] = [FOUNDERS_V5[0]]
        seen_f = {FOUNDERS_V5[0].canonical_key}
        for niche in ("generalist", "logic_xor", "arith_prog", "memory", "adaptability", "efficiency"):
            c = active_archive.get(niche)
            if c is not None and c["id"] not in seen_f and len(finalists) < 6:
                finalists.append(GenomeV5.from_dict(c["genome"]))
                seen_f.add(c["id"])
        for r in deep_ranked_list:
            if r.get("stable", True) and r["id"] not in seen_f and len(finalists) < 6:
                finalists.append(GenomeV5.from_dict(r["genome"]))
                seen_f.add(r["id"])

        confirm_steps = args.deep_steps if (args.deep_steps and args.deep_steps > args.steps) else args.steps
        plan = {"finalists": [g.canonical_key for g in finalists], "seeds": args.confirm, "steps": confirm_steps, "arena_mix": args.arena_mix}
        lock = root / "confirmation_plan.json"
        if lock.exists() and read_json(lock) != plan:
            ap.error("Confirmation already committed with a different plan")
        write_json(lock, plan)

        confirmed, _ = evaluate_population_v5(
            root, "final", finalists, args.confirm, confirm_steps, args.gpus,
            metabolic_ref=None, w_tie=args.w_tie, arena_mix=args.arena_mix,
            batch_size=args.batch_size, eval_n=args.eval_n, subdir="confirmation",
            final=True, workers_per_gpu=args.workers_per_gpu, streams_per_worker=args.streams, cpu=args.cpu,
        )
        write_json(root / "confirmed.json", confirmed)
        if not args.no_retime:
            retimed = retime_finalists_isolated_v5(
                root, finalists, seed=args.confirm[0], steps=confirm_steps,
                arena_mix=args.arena_mix, batch_size=args.batch_size, n_gpus=args.gpus, cpu=args.cpu,
            )
            write_json(root / "retimed_finalists.json", retimed)
        try:
            from watch_evo_v5 import write_live_report_v5
            write_live_report_v5(root, top_k=12)
        except Exception:
            pass

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
