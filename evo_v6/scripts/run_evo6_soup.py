"""HilbertDelta Evolution v6 — Pure Primordial Soup (Stage 1 Zero-Prior Discovery).

Explores thousands of completely blank-slate, freely wired O=1 architectures across
ALL memory topologies (entrance, middle, late, multi-access, 2-sequential, dual-parallel,
per-layer, top-down delayed feedback) with ZERO human-architecture breeding bias:
  - Read-only yardsticks (v30-RTW + Evo5 Gen-27 Champ) measured once purely as reference lines
  - 3-Rung Early-Cutoff Funnel:
      * Rung 0 (150 steps + step-50 dead-model kill + 12ms BPT probe)
      * Rung 1 (500 steps + fast 6-task cognitive screen + 5% random cutoff audit!)
      * Rung 2 (2000 steps x 2 seeds + full 17-task suite + exact 2K-K TTC + .pt checkpoints)
  - Continuously appends every organism to primordial_census.jsonl
  - Automatically computes empirical mutation probability distributions -> learned_priors.json
    to supercharge Stage 2 breeding!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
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

from evo_v5_reasoning_domains import ARENA_V5_VERSION, build_or_load_stream_v5
from evo_v6_topology import (
    COMMIT_MODES,
    FEEDBACK_MODES,
    LAYER_KINDS,
    TOPOLOGY_FAMILIES,
    WRITE_GAINS,
    GenomeV6,
    ascii_wiring_v6,
    build_yardsticks_v6,
    classify_topology_v6,
    sample_primordial_genome_v6,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v6_soup_worker.py"


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, payload) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)


def append_jsonl(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def append_error_log_v6(root: Path, msg: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with (root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [orchestrator] {msg.rstrip()}\n")
    except Exception:
        pass


def write_status_v6(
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
        "heartbeat_epoch": time.time(),
        "heartbeat_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
    }
    try:
        write_json(root / "status.json", payload)
    except Exception:
        pass


def visible_devices() -> list[str]:
    inherited = os.getenv("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        return [v.strip() for v in inherited.split(",") if v.strip() and v.strip() != "-1"]
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    ).split()


def _quarantine_row(job: dict, reason: str) -> None:
    g = GenomeV6.from_dict(job["genome"])
    row = {
        "id": g.canonical_key,
        "rung": int(job.get("rung", 0)),
        "topology": classify_topology_v6(g),
        "wiring": ascii_wiring_v6(g),
        "genome": g.to_dict(),
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": 0,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "device": "worker_crash",
        "gpu_slot": "crash",
        "parameters": 0,
        "total_state_floats": g.total_state_floats,
        "tokens_per_second": 0.0,
        "init_loss": 999.0,
        "loss_50": 999.0,
        "loss_mid": 999.0,
        "final_loss": 999.0,
        "slope": 0.0,
        "val_bpt": 99.0,
        "val_raw64_acc": 0.0,
        "rung1_mean": 0.0,
        "raw_overall": 0.0,
        "axes": {},
        "task_accuracy": {},
        "depth_accuracy": {},
        "ttc_probe": {},
        "learned_coeffs": [],
        "max_abs_psi": 999.0,
        "stable": False,
        "abort_reason": reason,
        "promo_role": job.get("promo_role", "soup"),
    }
    write_json(Path(job["path"]), row)


def dispatch_workers_v6(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    streams_per_worker: int = 12,
    cpu: bool = False,
    max_retries: int = 2,
) -> None:
    if not jobs:
        return
    if cpu:
        gpu_slots = ["cpu"] * n_gpus
    else:
        slots = visible_devices()
        if n_gpus > len(set(slots)) or len(set(slots)) != len(slots):
            raise ValueError(f"{n_gpus} GPUs requested, visible devices={slots}")
        gpu_slots = slots[:n_gpus]

    total_jobs = len(jobs)
    restarts = 0
    pending = [j for j in jobs if not Path(j["path"]).exists()]

    for attempt in range(max_retries + 1):
        if not pending:
            break
        n_workers = min(len(gpu_slots), len(pending))
        eff_streams = 1 if (cpu or attempt >= max_retries) else max(1, int(streams_per_worker))
        suffix = "" if attempt == 0 else f"_retry{attempt}"

        procs = []
        try:
            for i in range(n_workers):
                slice_jobs = pending[i::n_workers]
                jfile = root / "logs" / f"{tag}{suffix}_w{i}.json"
                write_json(jfile, slice_jobs)
                env = dict(os.environ)
                if not cpu:
                    env["CUDA_VISIBLE_DEVICES"] = gpu_slots[i]
                cmd = [sys.executable, "-u", str(WORKER), str(jfile)]
                if cpu:
                    cmd.append("--cpu")
                else:
                    cmd.extend(["--streams", str(eff_streams)])
                with jfile.with_suffix(".log").open("a", encoding="utf-8") as log:
                    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                procs.append((p, jfile, gpu_slots[i]))

            last_hb = 0.0
            while any(p.poll() is None for p, _, _ in procs):
                now = time.monotonic()
                if now - last_hb >= 10.0:
                    alive = sum(1 for p, _, _ in procs if p.poll() is None)
                    done_n = sum(1 for j in jobs if Path(j["path"]).exists())
                    write_status_v6(
                        root, "RUNNING", phase=f"{tag}{suffix}",
                        done=done_n, total=total_jobs, alive_workers=alive, total_workers=n_workers, restarts=restarts,
                    )
                    last_hb = now
                time.sleep(0.5)

            for p, jfile, gslot in procs:
                rc = p.poll()
                if rc not in (0, None):
                    restarts += 1
                    lpath = jfile.with_suffix(".log")
                    tail_txt = ""
                    try:
                        tail_txt = " // ".join(lpath.read_text(encoding="utf-8", errors="replace").splitlines()[-5:])
                    except Exception:
                        pass
                    msg = f"WORKER_CRASH tag={tag}{suffix} gpu={gslot} exit={rc} log={lpath.name} | {tail_txt}"
                    append_error_log_v6(root, msg)
                    print(f"[RECOVER] {msg}", flush=True)
        finally:
            for p, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
                p.wait()

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        done_n = total_jobs - len(pending)
        write_status_v6(root, "RUNNING", phase=f"{tag}{suffix}", done=done_n, total=total_jobs, alive_workers=0, total_workers=n_workers, restarts=restarts)
        if pending and attempt < max_retries:
            append_error_log_v6(root, f"RESTARTING {len(pending)} unfinished jobs in {tag} (attempt {attempt + 1}/{max_retries})")
            time.sleep(2.0)

    for j in pending:
        if not Path(j["path"]).exists():
            append_error_log_v6(root, f"QUARANTINE_FAULTY_MUTANT {j.get('canonical_key')} rung={j.get('rung')}")
            _quarantine_row(j, "worker_crash_quarantined")


# ---------------------------------------------------------------------------
# Empirical Prior Learning (Stage 1 Census -> Stage 2 Mutation Distributions!)
# ---------------------------------------------------------------------------
def compute_learned_priors_v6(
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_rows: list[dict] | None = None,
    floor: float = 0.15,
) -> dict:
    """Build data-driven probability distributions over every architectural choice from independent
    blank-slate Primordial Soup outcomes (smoothed across Rung 0, Rung 1, and Rung 2 with a uniform floor!)."""
    if not rung0_rows:
        return {}
    rung2_rows = rung2_rows or []

    stable_r0 = [r for r in rung0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 9.0]
    bpt_sorted = sorted(r["val_bpt"] for r in stable_r0)
    top20_thresh = bpt_sorted[max(0, int(0.20 * len(bpt_sorted)) - 1)] if bpt_sorted else 5.5

    def build_dist(all_vals: list[str], extract_fn) -> dict[str, dict]:
        tot_cnt: Counter = Counter()
        top_cnt: Counter = Counter()
        bpts: dict[str, list[float]] = defaultdict(list)
        r1_scores: dict[str, list[float]] = defaultdict(list)
        r2_scores: dict[str, list[float]] = defaultdict(list)

        for r in rung0_rows:
            g = GenomeV6.from_dict(r["genome"])
            vals = extract_fn(g, r)
            is_top = bool(r.get("stable") and r.get("val_bpt", 99.0) <= top20_thresh)
            for v in vals:
                tot_cnt[v] += 1
                if is_top:
                    top_cnt[v] += 1
                if r.get("stable") and r.get("val_bpt", 99.0) < 9.0:
                    bpts[v].append(float(r["val_bpt"]))

        for r in rung1_rows:
            if not r.get("stable"):
                continue
            g = GenomeV6.from_dict(r["genome"])
            for v in extract_fn(g, r):
                r1_scores[v].append(float(r.get("rung1_mean", 0.0)))

        for r in rung2_rows:
            if not r.get("stable"):
                continue
            g = GenomeV6.from_dict(r["genome"])
            for v in extract_fn(g, r):
                r2_scores[v].append(float(r.get("raw_overall", 0.0)))

        # Empirical weight = Laplace-smoothed R0 survival + R1 bonus + smoothed R2 full-eval evidence!
        r2_global = float(statistics.mean(r.get("raw_overall", 0.0) for r in rung2_rows if r.get("stable"))) if any(r.get("stable") for r in rung2_rows) else 0.0
        raw_w = {}
        stats = {}
        for v in all_vals:
            n = tot_cnt[v]
            k = top_cnt[v]
            rate = (k + 1.0) / (n + 5.0)
            r1_m = float(statistics.mean(r1_scores[v])) if r1_scores[v] else 0.0
            n2 = len(r2_scores[v])
            r2_shrunk = ((sum(r2_scores[v]) + 2.0 * r2_global) / (n2 + 2.0)) if r2_global > 0.0 else 0.0
            r2_max = float(max(r2_scores[v])) if r2_scores[v] else 0.0
            raw_w[v] = rate * (1.0 + 1.5 * r1_m) * (1.0 + 3.0 * r2_shrunk + 1.5 * r2_max)
            stats[v] = {
                "tried": int(n),
                "top20_hits": int(k),
                "top20_rate": round(float(k / max(1, n)), 4),
                "mean_bpt": round(float(statistics.mean(bpts[v])), 4) if bpts[v] else 9.99,
                "mean_r1": round(r1_m, 4),
                "n_r2": int(n2),
                "mean_r2": round(float(statistics.mean(r2_scores[v])), 4) if r2_scores[v] else 0.0,
                "max_r2": round(r2_max, 4),
            }

        s_tot = sum(raw_w.values()) or 1.0
        unif = 1.0 / max(1, len(all_vals))
        probs = {v: round(float((1.0 - floor) * (raw_w[v] / s_tot) + floor * unif), 5) for v in all_vals}
        return {"probs": probs, "stats": stats}

    topo_d = build_dist(list(TOPOLOGY_FAMILIES), lambda g, r: [r.get("topology", classify_topology_v6(g))])
    layer_d = build_dist(list(LAYER_KINDS), lambda g, r: list({k for k, _ in g.layers}))
    commit_d = build_dist(list(COMMIT_MODES), lambda g, r: list({b.commit_mode for b in g.banks}))
    gain_d = build_dist(list(WRITE_GAINS), lambda g, r: list({b.write_gain for b in g.banks}))
    fb_d = build_dist(list(FEEDBACK_MODES), lambda g, r: list({b.feedback_mode for b in g.banks}))
    dout_d = build_dist(["direct_out_yes", "direct_out_no"], lambda g, r: ["direct_out_yes" if any(b.direct_output for b in g.banks) else "direct_out_no"])
    math_share_d = build_dist(["shared_math", "per_bank_math"], lambda g, r: ["shared_math" if (len(g.banks) == 1 or len({b.write_prog for b in g.banks}) == 1) else "per_bank_math"])

    # Also score every AutoML-Zero write primitive op!
    all_ops = sorted({nd[0] for r in rung0_rows for b in GenomeV6.from_dict(r["genome"]).banks for nd in b.write_prog})
    wop_d = build_dist(all_ops, lambda g, r: list({nd[0] for b in g.banks for nd in b.write_prog})) if all_ops else {"probs": {}, "stats": {}}

    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "n_rung0_total": len(rung0_rows),
        "n_rung0_stable": len(stable_r0),
        "n_rung1_total": len(rung1_rows),
        "n_rung2_total": len(rung2_rows),
        "top20_bpt_threshold": round(float(top20_thresh), 4),
        "exploration_floor": floor,
        # Ready-to-pass flat sampling weights for sample_primordial_genome_v6(rng, priors=...)
        "topology_family": topo_d["probs"],
        "layer_kind": layer_d["probs"],
        "commit_mode": commit_d["probs"],
        "write_gain": gain_d["probs"],
        "feedback_mode": fb_d["probs"],
        "direct_output": dout_d["probs"],
        "math_sharing": math_share_d["probs"],
        "write_ops": wop_d["probs"],
        # Detailed audit stats for LIVE_ATLAS.md & paper figures
        "details": {
            "topology_family": topo_d["stats"],
            "layer_kind": layer_d["stats"],
            "commit_mode": commit_d["stats"],
            "write_gain": gain_d["stats"],
            "feedback_mode": fb_d["stats"],
            "direct_output": dout_d["stats"],
            "math_sharing": math_share_d["stats"],
            "write_ops": wop_d["stats"],
        },
    }


def _make_job(
    root: Path,
    subdir: str,
    g: GenomeV6,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    eval_n: int | None,
    promo_role: str = "soup",
    save_ckpt: str | None = None,
) -> dict:
    return {
        "genome": g.to_dict(),
        "canonical_key": g.canonical_key,
        "rung": rung,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "final": False,
        "promo_role": promo_role,
        "save_ckpt": save_ckpt,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / subdir / f"r{rung}_{g.canonical_key}_s{seed}.json"),
    }


def run_soup_v6(args, root: Path) -> None:
    t_start = time.monotonic()
    deadline = (t_start + args.hours * 3600.0 * 0.88) if args.hours > 0 else None

    stream_cache = root / "stream_cache"
    # Prebuild shared mmap streams ONCE for Rung 0, Rung 1, and Rung 2!
    build_or_load_stream_v5(stream_cache, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    build_or_load_stream_v5(stream_cache, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    for s2 in args.r2_seeds:
        build_or_load_stream_v5(stream_cache, seed=s2, steps=args.r2_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)

    # 1. Evaluate Read-Only Reference Yardsticks ONCE (NEVER enter the soup or breeding pool!)
    yardsticks = build_yardsticks_v6()
    y_jobs = []
    for yname, yg in yardsticks.items():
        y_jobs.append(_make_job(root, "yardsticks", yg, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=yname))
        y_jobs.append(_make_job(root, "yardsticks", yg, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=yname))
        for s2 in args.r2_seeds:
            y_jobs.append(_make_job(root, "yardsticks", yg, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=yname))
    missing_y = [j for j in y_jobs if not Path(j["path"]).exists()]
    if missing_y:
        print(f"[YARDSTICKS] Evaluating {len(missing_y)} read-only reference runs (v30-RTW & Evo5 Gen-27)...", flush=True)
        dispatch_workers_v6(root, "yardsticks", missing_y, n_gpus=args.gpus, streams_per_worker=min(6, args.r1_streams), cpu=args.cpu)

    # Load existing census for 100% seamless resume!
    census_path = root / "primordial_census.jsonl"
    seen_r0: set[str] = set()
    seen_r1: set[str] = set()
    seen_r2: set[str] = set()
    rung0_rows: list[dict] = []
    rung1_rows: list[dict] = []
    rung2_rows: list[dict] = []
    if census_path.exists():
        for ln in census_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rg = int(row.get("rung", 0))
            if rg == 0:
                rung0_rows.append(row)
                seen_r0.add(row["id"])
            elif rg == 1:
                rung1_rows.append(row)
                seen_r1.add(row["id"])
            elif rg == 2:
                rung2_rows.append(row)
                seen_r2.add(f"{row['id']}_{row['seed']}")

    rng = random.Random(args.rng + len(rung0_rows))
    pending_r1_queue: list[tuple[GenomeV6, str]] = []

    def run_rung2_promotion(tag_r2: str, max_promote: int = 8) -> None:
        """Promote top Rung-1 alien champions (best BPT, best R1, best per-axis, AND best per topology family!) to full Rung 2."""
        stable_r1 = [r for r in rung1_rows if r.get("stable")]
        if not stable_r1:
            return
        already_r2_ids = {r["id"] for r in rung2_rows}
        cands: list[tuple[dict, str]] = []
        picked: set[str] = set(already_r2_ids)

        def pick_one(pool: list[dict], key_fn, role: str) -> None:
            for r in sorted(pool, key=key_fn):
                if r["id"] not in picked and len(cands) < max_promote:
                    picked.add(r["id"])
                    cands.append((r, role))
                    return

        # Pick diverse champions: overall R1, lowest BPT, reasoning, memory, adaptability, plus each topology family!
        pick_one(stable_r1, lambda r: -r["rung1_mean"], "r2_top_r1")
        pick_one(stable_r1, lambda r: r["val_bpt"], "r2_top_bpt")
        pick_one(stable_r1, lambda r: -statistics.mean([r["task_accuracy"].get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]), "r2_top_reason")
        pick_one(stable_r1, lambda r: -statistics.mean([r["task_accuracy"].get(k, 0.0) for k in ("brackets_v4", "task_switch_v4")]), "r2_top_mem")
        pick_one(stable_r1, lambda r: -r["task_accuracy"].get("counterfactual", 0.0), "r2_top_adapt")
        for topo in TOPOLOGY_FAMILIES:
            tpool = [r for r in stable_r1 if r.get("topology") == topo]
            if tpool:
                pick_one(tpool, lambda r: (-r["rung1_mean"], r["val_bpt"]), f"r2_topo:{topo}")

        if not cands:
            return
        r2_jobs = []
        for r, role in cands:
            g = GenomeV6.from_dict(r["genome"])
            for si, s2 in enumerate(args.r2_seeds):
                ckp = str(root / "checkpoints" / f"{g.canonical_key}_s{s2}.pt") if si == 0 else None
                r2_jobs.append(_make_job(root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=role, save_ckpt=ckp))
        missing_r2 = [j for j in r2_jobs if not Path(j["path"]).exists()]
        print(f"[{tag_r2}] Promoting {len(cands)} alien topologies ({len(missing_r2)} runs) to full 17-task Rung 2 ({args.r2_steps} steps)...", flush=True)
        dispatch_workers_v6(root, tag_r2, missing_r2, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
        for j in r2_jobs:
            k2 = f"{j['canonical_key']}_{j['seed']}"
            if k2 not in seen_r2 and Path(j["path"]).exists():
                row = read_json(Path(j["path"]))
                append_jsonl(census_path, row)
                rung2_rows.append(row)
                seen_r2.add(k2)

    # 2. Continuous Pure Primordial Soup Waves!
    for wave_idx in range(args.waves):
        if deadline is not None and wave_idx >= 1 and time.monotonic() >= deadline:
            print(f"[DEADLINE] Reached 88% of {args.hours:.2f}h budget after {wave_idx} waves; running final Rung-2 promotion!", flush=True)
            break

        # Sample `wave_size` completely fresh, independent, blank-slate random architectures!
        wave_genomes: list[GenomeV6] = []
        for _ in range(args.wave_size * 4):
            if len(wave_genomes) >= args.wave_size:
                break
            g = sample_primordial_genome_v6(rng, priors=None, max_soup_state=args.max_soup_state)
            if g.canonical_key not in seen_r0:
                seen_r0.add(g.canonical_key)
                wave_genomes.append(g)

        r0_jobs = [
            _make_job(root, "rung0", g, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role="soup")
            for g in wave_genomes
        ]
        print(f"[WAVE {wave_idx}] Rung 0 screening {len(r0_jobs)} blank-slate random architectures ({args.r0_steps} steps, step-50 cutoff)...", flush=True)
        dispatch_workers_v6(root, f"w{wave_idx}_r0", r0_jobs, n_gpus=args.gpus, streams_per_worker=args.r0_streams, cpu=args.cpu)

        wave_r0_rows: list[dict] = []
        for j in r0_jobs:
            if Path(j["path"]).exists():
                row = read_json(Path(j["path"]))
                append_jsonl(census_path, row)
                rung0_rows.append(row)
                wave_r0_rows.append(row)

        # Ruthless Rung 0 -> Rung 1 promotion: credible compression OR steepest slope + 5% random audit!
        stable_w = [r for r in wave_r0_rows if r.get("stable") and r.get("val_bpt", 99.0) < 5.85]
        n_bpt_keep = max(2, int(round(len(wave_r0_rows) * args.r0_keep_frac)))
        by_bpt = sorted(stable_w, key=lambda r: r["val_bpt"])
        chosen_ids: set[str] = set()
        for r in by_bpt[:n_bpt_keep]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                pending_r1_queue.append((GenomeV6.from_dict(r["genome"]), "rung0_bpt"))
        # Protect 2 steepest downward slopes (slow-starting alien topologies!)
        by_slope = sorted([r for r in stable_w if r["id"] not in chosen_ids], key=lambda r: -r.get("slope", 0.0))
        for r in by_slope[:2]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                pending_r1_queue.append((GenomeV6.from_dict(r["genome"]), "rung0_slope"))
        # 5% random cutoff audit from below-threshold finite models!
        below_pool = [r for r in stable_w if r["id"] not in chosen_ids]
        n_audit = max(1, int(round(len(wave_r0_rows) * 0.05))) if below_pool else 0
        rng.shuffle(below_pool)
        for r in below_pool[:n_audit]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                pending_r1_queue.append((GenomeV6.from_dict(r["genome"]), "random_cutoff_audit"))

        # Run Rung 1 whenever queue is large enough (or on last wave)
        if len(pending_r1_queue) >= max(4, args.gpus * 4) or (wave_idx + 1 == args.waves):
            r1_jobs = []
            for g, role in pending_r1_queue:
                if g.canonical_key not in seen_r1:
                    seen_r1.add(g.canonical_key)
                    r1_jobs.append(_make_job(root, "rung1", g, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=role))
            pending_r1_queue.clear()
            if r1_jobs:
                print(f"[WAVE {wave_idx}] Rung 1 testing {len(r1_jobs)} promoted survivors ({args.r1_steps} steps, 6 core tasks)...", flush=True)
                dispatch_workers_v6(root, f"w{wave_idx}_r1", r1_jobs, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
                for j in r1_jobs:
                    if Path(j["path"]).exists():
                        row = read_json(Path(j["path"]))
                        append_jsonl(census_path, row)
                        rung1_rows.append(row)

        # Periodically promote top Rung-1 alien champions to full 17-task Rung 2!
        if (wave_idx + 1) % max(1, args.r2_every_waves) == 0:
            run_rung2_promotion(f"w{wave_idx}_r2", max_promote=args.r2_batch)

        # Update learned_priors.json + LIVE_ATLAS.md after every wave!
        priors = compute_learned_priors_v6(rung0_rows, rung1_rows, rung2_rows)
        write_json(root / "learned_priors.json", priors)
        try:
            from watch_evo_v6 import write_live_atlas_v6
            write_live_atlas_v6(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v6 render error: {exc}", flush=True)

    # Flush any remaining Rung 1 queue + final Rung 2 promotion!
    if pending_r1_queue:
        r1_jobs = [
            _make_job(root, "rung1", g, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n, promo_role=role)
            for g, role in pending_r1_queue if g.canonical_key not in seen_r1
        ]
        if r1_jobs:
            dispatch_workers_v6(root, "final_r1", r1_jobs, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
            for j in r1_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    append_jsonl(census_path, row)
                    rung1_rows.append(row)

    run_rung2_promotion("final_r2", max_promote=max(10, args.r2_batch))
    priors = compute_learned_priors_v6(rung0_rows, rung1_rows, rung2_rows)
    write_json(root / "learned_priors.json", priors)
    try:
        from watch_evo_v6 import write_live_atlas_v6
        print(write_live_atlas_v6(root), flush=True)
    except Exception:
        pass
    print("ALL DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arena-mix", choices=["v5_reasoning", "v4_extended"], default="v5_reasoning")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--r0-streams", type=int, default=12)
    ap.add_argument("--r1-streams", type=int, default=8)
    ap.add_argument("--wave-size", type=int, default=48, help="Fresh blank-slate random architectures per wave")
    ap.add_argument("--waves", type=int, default=200, help="Max soup waves (governed by --hours when > 0)")
    ap.add_argument("--hours", type=float, default=12.0, help="Wall-clock runtime budget in hours (0=run all waves)")
    ap.add_argument("--r0-steps", type=int, default=150)
    ap.add_argument("--r1-steps", type=int, default=500)
    ap.add_argument("--r2-steps", type=int, default=2000)
    ap.add_argument("--r0-keep-frac", type=float, default=0.20)
    ap.add_argument("--r2-every-waves", type=int, default=4)
    ap.add_argument("--r2-batch", type=int, default=6)
    ap.add_argument("--max-soup-state", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--r0-seed", type=int, default=2201)
    ap.add_argument("--r1-seed", type=int, default=2201)
    ap.add_argument("--r2-seeds", type=int, nargs="+", default=[2201, 2202])
    ap.add_argument("--rng", type=int, default=6001)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_status_v6(root, "RUNNING", phase="init", note="starting Evo6 Primordial Soup")
    try:
        run_soup_v6(args, root)
        write_status_v6(root, "COMPLETED", phase="all_done", note="ALL DONE")
    except SystemExit:
        raise
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-4:]
        append_error_log_v6(root, f"ORCHESTRATOR_CRASH: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        write_status_v6(root, "CRASHED", phase="orchestrator_error", note=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
