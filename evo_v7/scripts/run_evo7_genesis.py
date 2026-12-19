"""HilbertDelta Evolution v7 — Neural Genesis Orchestrator (Stage A Pure Alien Soup -> Stage B NEAT Graph Evolution).

ZERO architectural templates. ZERO built-in Hilbert memory. ZERO human founders in the gene pool.
  - Read-only yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle ff9741ab) run ONCE purely as reference lines.
  - Stage A (Pure Alien Graph Soup): screens hundreds/thousands of completely random temporal graphs
    (pure feedforward, FIR delay-lines, single-hub loops, multi-hub loops, tangled feedback).
  - Stage B (Open Multi-Species Structural Graph Evolution): breeds strictly from Stage A's alien survivors
    via NEAT-style add/del node, add/del edge, mutate delay/op/dim/bound, subgraph crossover, and 15% fresh
    random immigrants across 9 coexisting ecological species niches!
  - Continuously logs every organism & emergent motif to `genesis_census.jsonl` and renders `LIVE_GENESIS.md`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback

from evo_v5_reasoning_domains import ARENA_V5_VERSION, build_or_load_stream_v5
from evo_v6_topology import GenomeV6, MemoryBankGene, build_yardsticks_v6
from evo_v7_genesis import (
    ANATOMY_CLASSES_V7,
    GenesisGraphV7,
    analyze_anatomy_v7,
    crossover_genesis_v7,
    graph_diagram_v7,
    mutate_genesis_v7,
    sample_random_genesis_v7,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v7_worker.py"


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


def append_error_log_v7(root: Path, msg: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with (root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [orchestrator_v7] {msg.rstrip()}\n")
    except Exception:
        pass


def write_status_v7(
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


def build_reference_yardsticks_v7() -> dict[str, GenomeV6]:
    """Read-only reference yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle #1 ff9741ab) — NEVER parents!"""
    ys = build_yardsticks_v6()
    # Add Evo6 Middle #1 blank-slate winner: Tok->[Inh192]->{R:Ψ0(1024)}->[NMU128]->[Fou96]->{W:Ψ0}->[Fou96]->[Cpx128]->Out(+Ψ0)
    # Write eq: min(silu(silu(err)), gate) with tanh_bound!
    evo6_mid_write = (
        ("silu", 4, 0),   # r5 = silu(err)
        ("silu", 5, 0),   # r6 = silu(silu(err))
        ("min", 6, 2),    # r7 = min(silu(silu(err)), gate)
    )
    ys["yardstick_evo6_middle"] = GenomeV6(
        d_read=256,
        layers=(
            ("comp_inhibit", 192),
            ("nmu_mul", 128),
            ("fourier", 96),
            ("fourier", 96),
            ("complex_mul", 128),
        ),
        banks=(
            MemoryBankGene(
                dim=1024,
                read_slots=(1,),
                write_slots=(3,),
                direct_output=True,
                write_gain="scalar",
                commit_mode="tanh_bound",
                write_prog=evo6_mid_write,
            ),
        ),
    )
    return ys


def _quarantine_row_v7(job: dict, reason: str) -> None:
    if job.get("kind") == "genesis_v7":
        g = GenesisGraphV7.from_dict(job["genome"])
        an = analyze_anatomy_v7(g)
        diag = graph_diagram_v7(g)
        tot_s = g.total_state_floats
        cid = g.canonical_key
    else:
        an = {"anatomy_class": "yardstick_ref"}
        diag = str(job.get("diagram", ""))
        tot_s = int(job.get("est_state", 0))
        cid = str(job.get("canonical_key", "yardstick"))

    row = {
        "id": cid,
        "kind": str(job.get("kind", "genesis_v7")),
        "rung": int(job.get("rung", 0)),
        "stage": str(job.get("stage", "soup")),
        "gen": int(job.get("gen", -1)),
        "origin": str(job.get("origin", "random_soup")),
        "anatomy": an,
        "anatomy_class": an["anatomy_class"],
        "diagram": diag,
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": 0,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "device": "worker_crash",
        "gpu_slot": "crash",
        "parameters": 0,
        "total_state_floats": tot_s,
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
        "max_abs_psi": 999.0,
        "stable": False,
        "abort_reason": reason,
        "promo_role": str(job.get("promo_role", "soup")),
    }
    write_json(Path(job["path"]), row)


def dispatch_workers_v7(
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
                    write_status_v7(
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
                    append_error_log_v7(root, msg)
                    print(f"[RECOVER] {msg}", flush=True)
        finally:
            for p, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
                p.wait()

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        done_n = total_jobs - len(pending)
        write_status_v7(root, "RUNNING", phase=f"{tag}{suffix}", done=done_n, total=total_jobs, alive_workers=0, total_workers=n_workers, restarts=restarts)
        if pending and attempt < max_retries:
            append_error_log_v7(root, f"RESTARTING {len(pending)} unfinished jobs in {tag} (attempt {attempt + 1}/{max_retries})")
            time.sleep(2.0)

    for j in pending:
        if not Path(j["path"]).exists():
            append_error_log_v7(root, f"QUARANTINE_FAULTY_ALIEN {j.get('canonical_key')} rung={j.get('rung')}")
            _quarantine_row_v7(j, "worker_crash_quarantined")


def _make_job_v7(
    root: Path,
    subdir: str,
    g: GenesisGraphV7,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    eval_n: int | None,
    stage: str = "soup",
    gen: int = -1,
    origin: str = "random_soup",
    promo_role: str = "soup",
    save_ckpt: str | None = None,
) -> dict:
    return {
        "kind": "genesis_v7",
        "genome": g.to_dict(),
        "canonical_key": g.canonical_key,
        "est_state": int(g.total_state_floats),
        "rung": rung,
        "stage": stage,
        "gen": gen,
        "origin": origin,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "promo_role": promo_role,
        "save_ckpt": save_ckpt,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / subdir / f"r{rung}_{g.canonical_key}_s{seed}.json"),
    }


def _make_yardstick_job_v7(
    root: Path,
    yname: str,
    yg: GenomeV6,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    eval_n: int | None,
) -> dict:
    return {
        "kind": "yardstick_v6",
        "genome": yg.to_dict(),
        "canonical_key": f"YS_{yname}",
        "diagram": yg.short_summary(),
        "est_state": int(yg.total_state_floats),
        "rung": rung,
        "stage": "yardstick",
        "gen": -1,
        "origin": yname,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "promo_role": yname,
        "save_ckpt": None,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / "yardsticks" / f"r{rung}_{yname}_s{seed}.json"),
    }


def select_species_parents_v7(rung1_rows: list[dict], rung2_rows: list[dict], rng: random.Random) -> list[tuple[str, GenesisGraphV7]]:
    """Select breeding parents strictly from ALIEN Genesis organisms across 9 coexisting ecological niches!"""
    # Index best R2 score per canonical id when available
    r2_by_id: dict[str, list[dict]] = {}
    for r in rung2_rows:
        if r.get("kind") == "genesis_v7" and r.get("stable"):
            r2_by_id.setdefault(r["id"], []).append(r)

    pool: list[dict] = []
    seen_p: set[str] = set()
    for r in rung1_rows:
        if r.get("kind") != "genesis_v7" or not r.get("stable"):
            continue
        if r["id"] in seen_p:
            continue
        seen_p.add(r["id"])
        item = dict(r)
        if r["id"] in r2_by_id:
            item["eff_score"] = float(statistics.mean(x["raw_overall"] for x in r2_by_id[r["id"]]))
        else:
            item["eff_score"] = float(r.get("rung1_mean", 0.0))
        pool.append(item)

    if not pool:
        return []

    import math

    def r_score(x: dict) -> float:
        ta = x.get("task_accuracy", {})
        vals = [ta.get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]
        return float(statistics.mean(vals)) if vals else 0.0

    def m_score(x: dict) -> float:
        ta = x.get("task_accuracy", {})
        vals = [ta.get(k, 0.0) for k in ("brackets_v4", "task_switch_v4")]
        return float(statistics.mean(vals)) if vals else 0.0

    def a_score(x: dict) -> float:
        return float(x.get("task_accuracy", {}).get("counterfactual", 0.0))

    def speed_iq(x: dict) -> float:
        tps = max(1000.0, float(x.get("tokens_per_second", 1000.0)))
        return float(x["eff_score"]) * (1.0 + 0.12 * math.log1p(tps / 50_000.0))

    niches: list[tuple[str, list[dict], callable]] = [
        ("generalist", pool, lambda x: -x["eff_score"]),
        ("compression", pool, lambda x: x.get("val_bpt", 99.0)),
        ("reasoning", pool, lambda x: -r_score(x)),
        ("memory", pool, lambda x: -m_score(x)),
        ("adaptability", pool, lambda x: -a_score(x)),
        ("speed_iq", pool, lambda x: -speed_iq(x)),
        ("acyclic_fir", [x for x in pool if x.get("anatomy_class") in ("pure_feedforward", "finite_delay_fir")], lambda x: -x["eff_score"]),
        ("single_hub", [x for x in pool if x.get("anatomy_class") == "single_hub_recurrent"], lambda x: -x["eff_score"]),
        ("multi_tangled", [x for x in pool if x.get("anatomy_class") in ("dual_hub_recurrent", "multi_hub_recurrent", "tangled_feedback")], lambda x: -x["eff_score"]),
    ]

    parents: list[tuple[str, GenesisGraphV7]] = []
    picked_ids: set[str] = set()
    for nname, npool, kfn in niches:
        if not npool:
            continue
        top_n = sorted(npool, key=kfn)[:4]
        # Pick top 1-2 per niche (allowing slight stochasticity beyond #1 to keep diversity!)
        for cand in top_n[:2]:
            if cand["id"] not in picked_ids:
                picked_ids.add(cand["id"])
                parents.append((nname, GenesisGraphV7.from_dict(cand["genome"])))
                break
        if len(top_n) >= 2 and rng.random() < 0.5:
            cand2 = rng.choice(top_n[1:])
            if cand2["id"] not in picked_ids:
                picked_ids.add(cand2["id"])
                parents.append((f"{nname}_alt", GenesisGraphV7.from_dict(cand2["genome"])))

    return parents


def run_genesis_v7(args, root: Path) -> None:
    t_start = time.monotonic()
    deadline = (t_start + args.hours * 3600.0 * 0.88) if args.hours > 0 else None

    stream_cache = root / "stream_cache"
    build_or_load_stream_v5(stream_cache, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    build_or_load_stream_v5(stream_cache, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    for s2 in args.r2_seeds:
        build_or_load_stream_v5(stream_cache, seed=s2, steps=args.r2_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)

    # 1. Read-Only Reference Yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle #1) — NEVER parents!
    yardsticks = build_reference_yardsticks_v7()
    y_jobs = []
    for yname, yg in yardsticks.items():
        y_jobs.append(_make_yardstick_job_v7(root, yname, yg, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n))
        y_jobs.append(_make_yardstick_job_v7(root, yname, yg, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n))
        for s2 in args.r2_seeds:
            y_jobs.append(_make_yardstick_job_v7(root, yname, yg, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n))
    missing_y = [j for j in y_jobs if not Path(j["path"]).exists()]
    if missing_y:
        print(f"[YARDSTICKS] Evaluating {len(missing_y)} read-only reference runs (v30-RTW, Evo5 Gen-27, Evo6 Middle)...", flush=True)
        dispatch_workers_v7(root, "yardsticks", missing_y, n_gpus=args.gpus, streams_per_worker=min(6, args.r1_streams), cpu=args.cpu)

    # Load existing census for 100% seamless resume!
    census_path = root / "genesis_census.jsonl"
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

    def promote_to_rung2(tag_r2: str, max_promote: int = 6) -> None:
        stable_r1 = [r for r in rung1_rows if r.get("kind") == "genesis_v7" and r.get("stable")]
        if not stable_r1:
            return
        already_r2 = {r["id"] for r in rung2_rows}
        picked: set[str] = set(already_r2)
        cands: list[tuple[dict, str]] = []

        def pick(pool: list[dict], kfn, role: str) -> None:
            for r in sorted(pool, key=kfn):
                if r["id"] not in picked and len(cands) < max_promote:
                    picked.add(r["id"])
                    cands.append((r, role))
                    return

        pick(stable_r1, lambda r: -r["rung1_mean"], "r2_top_r1")
        pick(stable_r1, lambda r: r["val_bpt"], "r2_top_bpt")
        pick(stable_r1, lambda r: -statistics.mean([r["task_accuracy"].get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]), "r2_top_reason")
        pick(stable_r1, lambda r: -statistics.mean([r["task_accuracy"].get(k, 0.0) for k in ("brackets_v4", "task_switch_v4")]), "r2_top_mem")
        pick(stable_r1, lambda r: -r["task_accuracy"].get("counterfactual", 0.0), "r2_top_adapt")
        for acls in ANATOMY_CLASSES_V7:
            apool = [r for r in stable_r1 if r.get("anatomy_class") == acls]
            if apool:
                pick(apool, lambda r: (-r["rung1_mean"], r["val_bpt"]), f"r2_anat:{acls}")

        if not cands:
            return
        r2_jobs = []
        for r, role in cands:
            g = GenesisGraphV7.from_dict(r["genome"])
            for si, s2 in enumerate(args.r2_seeds):
                ckp = str(root / "checkpoints" / f"{g.canonical_key}_s{s2}.pt") if si == 0 else None
                r2_jobs.append(_make_job_v7(
                    root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage=str(r.get("stage", "soup")), gen=int(r.get("gen", -1)), origin=str(r.get("origin", "random_soup")),
                    promo_role=role, save_ckpt=ckp,
                ))
        missing_r2 = [j for j in r2_jobs if not Path(j["path"]).exists()]
        print(f"[{tag_r2}] Promoting {len(cands)} alien circuits ({len(missing_r2)} runs) to full 17-task Rung 2 ({args.r2_steps} steps)...", flush=True)
        dispatch_workers_v7(root, tag_r2, missing_r2, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
        for j in r2_jobs:
            k2 = f"{j['canonical_key']}_{j['seed']}"
            if k2 not in seen_r2 and Path(j["path"]).exists():
                row = read_json(Path(j["path"]))
                append_jsonl(census_path, row)
                rung2_rows.append(row)
                seen_r2.add(k2)

    def screen_wave_and_promote_r1(
        tag: str,
        batch_specs: list[tuple[GenesisGraphV7, str, str, int]],
        keep_frac: float,
        include_audit: bool,
    ) -> None:
        r0_jobs = [
            _make_job_v7(
                root, "rung0", g, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n,
                stage=stg, gen=gn, origin=orig, promo_role="soup" if stg == "soup" else "evo_offspring",
            )
            for g, stg, orig, gn in batch_specs
        ]
        dispatch_workers_v7(root, f"{tag}_r0", r0_jobs, n_gpus=args.gpus, streams_per_worker=args.r0_streams, cpu=args.cpu)

        wave_r0: list[dict] = []
        for j in r0_jobs:
            if Path(j["path"]).exists():
                row = read_json(Path(j["path"]))
                append_jsonl(census_path, row)
                rung0_rows.append(row)
                wave_r0.append(row)

        stable_w = [r for r in wave_r0 if r.get("stable") and r.get("val_bpt", 99.0) < 5.85]
        n_keep = max(2, int(round(len(wave_r0) * keep_frac)))
        chosen: list[tuple[dict, str]] = []
        chosen_ids: set[str] = set()
        for r in sorted(stable_w, key=lambda x: x["val_bpt"])[:n_keep]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                chosen.append((r, "rung0_bpt"))
        # Also protect steepest slope
        for r in sorted([x for x in stable_w if x["id"] not in chosen_ids], key=lambda x: -x.get("slope", 0.0))[:2]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                chosen.append((r, "rung0_slope"))
        if include_audit:
            below = [x for x in stable_w if x["id"] not in chosen_ids]
            rng.shuffle(below)
            n_aud = max(1, int(round(len(wave_r0) * 0.05))) if below else 0
            for r in below[:n_aud]:
                if r["id"] not in seen_r1:
                    chosen_ids.add(r["id"])
                    chosen.append((r, "random_cutoff_audit"))

        r1_jobs = []
        for r, role in chosen:
            if r["id"] not in seen_r1:
                seen_r1.add(r["id"])
                g = GenesisGraphV7.from_dict(r["genome"])
                r1_jobs.append(_make_job_v7(
                    root, "rung1", g, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage=str(r.get("stage", "soup")), gen=int(r.get("gen", -1)), origin=str(r.get("origin", "random_soup")),
                    promo_role=role,
                ))
        if r1_jobs:
            dispatch_workers_v7(root, f"{tag}_r1", r1_jobs, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
            for j in r1_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    append_jsonl(census_path, row)
                    rung1_rows.append(row)

    # 2. STAGE A: Pure Alien Primordial Graph Soup (ZERO templates, ZERO breeding!)
    soup_done_waves = sum(1 for r in rung0_rows if r.get("stage") == "soup") // max(1, args.wave_size)
    for w_idx in range(soup_done_waves, args.soup_waves):
        if deadline is not None and w_idx >= 1 and time.monotonic() >= deadline:
            print(f"[DEADLINE] Reached 88% of {args.hours:.2f}h during Stage A soup wave {w_idx}.", flush=True)
            break
        specs: list[tuple[GenesisGraphV7, str, str, int]] = []
        for _ in range(args.wave_size * 6):
            if len(specs) >= args.wave_size:
                break
            g = sample_random_genesis_v7(rng, max_state=args.max_soup_state)
            if g.canonical_key not in seen_r0:
                seen_r0.add(g.canonical_key)
                specs.append((g, "soup", "random_soup", -1))
        print(f"[STAGE A — SOUP WAVE {w_idx}/{args.soup_waves}] Screening {len(specs)} zero-template random graphs...", flush=True)
        screen_wave_and_promote_r1(f"soup_w{w_idx}", specs, keep_frac=args.r0_keep_frac, include_audit=True)
        if (w_idx + 1) % max(1, args.r2_every_waves) == 0:
            promote_to_rung2(f"soup_w{w_idx}_r2", max_promote=args.r2_batch)
        try:
            from watch_evo_v7 import write_live_genesis_v7
            write_live_genesis_v7(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v7 render error: {exc}", flush=True)

    # Ensure at least one Rung-2 sweep after Stage A before Stage B starts
    promote_to_rung2("stage_a_final_r2", max_promote=args.r2_batch)

    # 3. STAGE B: NEAT-Style Open Structural Graph Evolution (strictly bred from Stage A's alien survivors!)
    evo_gens_seen = max([int(r.get("gen", -1)) for r in rung0_rows if r.get("stage") == "evo"], default=-1) + 1
    for gen in range(evo_gens_seen, args.evo_gens):
        if deadline is not None and time.monotonic() >= deadline:
            print(f"[DEADLINE] Reached 88% of {args.hours:.2f}h at Stage B Gen {gen}; running final Rung-2 sweep!", flush=True)
            break

        parents = select_species_parents_v7(rung1_rows, rung2_rows, rng)
        if not parents:
            print("[STAGE B] No stable Stage A survivors yet; sampling extra random wave!", flush=True)
            parents = [("fallback_soup", sample_random_genesis_v7(rng, max_state=args.max_soup_state))]

        n_pop = args.evo_pop
        n_imm = max(2, int(round(n_pop * 0.15)))
        n_cross = max(2, int(round(n_pop * 0.20))) if len(parents) >= 2 else 0
        n_mut = max(1, n_pop - n_imm - n_cross)

        specs = []
        # 65% NEAT structural mutations
        for _ in range(n_mut * 5):
            if len(specs) >= n_mut:
                break
            niche_p, pg = rng.choice(parents)
            k_m = rng.choices((1, 2, 3), weights=(0.55, 0.30, 0.15), k=1)[0]
            child = mutate_genesis_v7(pg, rng, n_muts=k_m, max_state=args.max_evo_state)
            if child.canonical_key not in seen_r0:
                seen_r0.add(child.canonical_key)
                specs.append((child, "evo", f"mut{k_m}:{niche_p}", gen))

        # 20% Subgraph crossover between distinct species!
        c_added = 0
        for _ in range(n_cross * 5):
            if c_added >= n_cross or len(parents) < 2:
                break
            (na, pa), (nb, pb) = rng.sample(parents, 2)
            child = crossover_genesis_v7(pa, pb, rng, max_state=args.max_evo_state)
            if child.canonical_key not in seen_r0:
                seen_r0.add(child.canonical_key)
                specs.append((child, "evo", f"cross:{na}x{nb}", gen))
                c_added += 1

        # 15% Fresh random alien immigrants!
        i_added = 0
        for _ in range(n_imm * 5):
            if i_added >= n_imm:
                break
            imm = sample_random_genesis_v7(rng, max_state=args.max_soup_state)
            if imm.canonical_key not in seen_r0:
                seen_r0.add(imm.canonical_key)
                specs.append((imm, "evo", "immigrant", gen))
                i_added += 1

        print(f"[STAGE B — GEN {gen}/{args.evo_gens}] Screening {len(specs)} evolved alien circuits (from {len(parents)} niche parents)...", flush=True)
        screen_wave_and_promote_r1(f"evo_g{gen}", specs, keep_frac=0.25, include_audit=False)
        if (gen + 1) % max(1, args.r2_every_gens) == 0:
            promote_to_rung2(f"evo_g{gen}_r2", max_promote=args.r2_batch)
        try:
            from watch_evo_v7 import write_live_genesis_v7
            write_live_genesis_v7(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v7 render error: {exc}", flush=True)

    promote_to_rung2("final_r2", max_promote=max(8, args.r2_batch))
    try:
        from watch_evo_v7 import write_live_genesis_v7
        print(write_live_genesis_v7(root), flush=True)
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
    ap.add_argument("--wave-size", type=int, default=48, help="Stage A random alien graphs per soup wave")
    ap.add_argument("--soup-waves", type=int, default=20, help="Stage A pure zero-prior soup waves (20x48=960 aliens)")
    ap.add_argument("--evo-pop", type=int, default=48, help="Stage B offspring per evolution generation")
    ap.add_argument("--evo-gens", type=int, default=60, help="Stage B NEAT structural evolution generations")
    ap.add_argument("--hours", type=float, default=14.0, help="Wall-clock budget in hours (0=run all)")
    ap.add_argument("--r0-steps", type=int, default=150)
    ap.add_argument("--r1-steps", type=int, default=500)
    ap.add_argument("--r2-steps", type=int, default=2000)
    ap.add_argument("--r0-keep-frac", type=float, default=0.20)
    ap.add_argument("--r2-every-waves", type=int, default=4)
    ap.add_argument("--r2-every-gens", type=int, default=3)
    ap.add_argument("--r2-batch", type=int, default=6)
    ap.add_argument("--max-soup-state", type=int, default=2048)
    ap.add_argument("--max-evo-state", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--r0-seed", type=int, default=2201)
    ap.add_argument("--r1-seed", type=int, default=2201)
    ap.add_argument("--r2-seeds", type=int, nargs="+", default=[2201, 2202])
    ap.add_argument("--rng", type=int, default=7001)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_status_v7(root, "RUNNING", phase="init", note="starting Evo7 Neural Genesis")
    try:
        run_genesis_v7(args, root)
        write_status_v7(root, "COMPLETED", phase="all_done", note="ALL DONE")
    except SystemExit:
        raise
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-4:]
        append_error_log_v7(root, f"ORCHESTRATOR_CRASH: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        write_status_v7(root, "CRASHED", phase="orchestrator_error", note=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
