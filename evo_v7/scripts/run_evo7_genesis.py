"""HilbertDelta Evolution v7 — Neural Genesis v2 Orchestrator.

ZERO architectural templates. ZERO built-in Hilbert memory. ZERO human founders in the gene pool.
Incorporates all scientific audit fixes from Astra's Evo7 review:
  - Deficit-based round-robin Rung-2 fairness across all 5 anatomy classes + uniform R2 audit slot!
  - Strict complete-seed tracking & missing (id, seed) resume (never drops a half-evaluated model or lets a crashed seed win!)
  - Comparable cohort parent selection (confirmed multi-seed R2 elites separate from R1 explorers — never mixes 2000-step R2 with 500-step R1!)
  - Frozen-weight functional memory intervention probes (zero/swap/noise) on all Rung-2 & Final-Test models!
  - Untouched Final Confirmation Test Stage (`final=True` on fresh `--confirm-seeds`) with paired per-seed deltas against all 3 read-only yardsticks!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback

from evo_v5_reasoning_domains import ARENA_V5_VERSION, AXES_V5, build_or_load_stream_v5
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
    """Read-only reference yardsticks (v30-RTW, Evo5 Gen-27 approx, Evo6 Middle approx) — NEVER parents!"""
    ys = build_yardsticks_v6()
    evo6_mid_write = (
        ("silu", 4, 0),
        ("silu", 5, 0),
        ("min", 6, 2),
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
        "final": bool(job.get("final", False)),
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
        "memory_probe": {},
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
    final: bool = False,
) -> dict:
    prefix = "ft" if final else f"r{rung}"
    return {
        "kind": "genesis_v7",
        "genome": g.to_dict(),
        "canonical_key": g.canonical_key,
        "est_state": int(g.total_state_floats),
        "rung": rung,
        "final": bool(final),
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
        "path": str(root / subdir / f"{prefix}_{g.canonical_key}_s{seed}.json"),
    }


def _make_yardstick_job_v7(
    root: Path,
    subdir: str,
    yname: str,
    yg: GenomeV6,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    eval_n: int | None,
    final: bool = False,
) -> dict:
    prefix = "ft" if final else f"r{rung}"
    return {
        "kind": "yardstick_v6",
        "genome": yg.to_dict(),
        "canonical_key": f"YS_{yname}",
        "diagram": yg.short_summary(),
        "est_state": int(yg.total_state_floats),
        "rung": rung,
        "final": bool(final),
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
        "path": str(root / subdir / f"{prefix}_{yname}_s{seed}.json"),
    }


def _confirmed_r2_records(rung2_rows: list[dict], req_seeds: list[int]) -> list[dict]:
    """Return ONLY confirmed Rung-2 alien organisms where ALL requested seeds succeeded (zero failed seeds!)."""
    req_set = set(req_seeds)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rung2_rows:
        if r.get("kind") == "genesis_v7" and not r.get("final", False):
            by_id[r["id"]].append(r)

    out = []
    for cid, grp in by_id.items():
        by_s = {int(r["seed"]): r for r in grp if int(r["seed"]) in req_set}
        if len(by_s) < len(req_set):
            continue
        if any(not r.get("stable") for r in by_s.values()):
            continue
        vals = list(by_s.values())
        rep = vals[0]
        ax_keys = ("reasoning", "memory", "adaptability", "overall", "evo5_new_mean")
        out.append({
            "id": cid,
            "genome": rep["genome"],
            "anatomy_class": rep.get("anatomy_class", "?"),
            "raw_overall": float(statistics.mean(x["raw_overall"] for x in vals)),
            "val_bpt": float(statistics.mean(x["val_bpt"] for x in vals)),
            "tokens_per_second": float(statistics.mean(x.get("tokens_per_second", 0.0) for x in vals)),
            "axes": {k: float(statistics.mean(x.get("axes", {}).get(k, 0.0) for x in vals)) for k in ax_keys},
            "stage": rep.get("stage", "soup"),
            "gen": int(rep.get("gen", -1)),
            "origin": rep.get("origin", "random_soup"),
        })
    out.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return out


def select_species_parents_v7(
    rung1_rows: list[dict],
    rung2_rows: list[dict],
    req_r2_seeds: list[int],
    rng: random.Random,
) -> list[tuple[str, GenesisGraphV7]]:
    """Comparable-cohort parent selection (Astra Bug 3 & 4 fix!):
    - Confirmed multi-seed R2 elites are ranked strictly within the R2 cohort (true 3-axis R2 metrics!).
    - R1 exploration parents are ranked strictly within the R1 cohort (comparable 500-step 6-task metrics!).
    NEVER mixes 2000-step R2 scores with 500-step R1 means!
    """
    r2_elites = _confirmed_r2_records(rung2_rows, req_r2_seeds)

    r1_pool: list[dict] = []
    seen_r1: set[str] = set()
    for r in rung1_rows:
        if r.get("kind") == "genesis_v7" and r.get("stable") and r["id"] not in seen_r1:
            seen_r1.add(r["id"])
            r1_pool.append(r)

    parents: list[tuple[str, GenesisGraphV7]] = []
    picked_ids: set[str] = set()

    def _pick_from(pool: list[dict], kfn, label: str, allow_alt: bool = False) -> None:
        if not pool:
            return
        top = sorted(pool, key=kfn)[:4]
        for c in top[:2]:
            if c["id"] not in picked_ids:
                picked_ids.add(c["id"])
                parents.append((label, GenesisGraphV7.from_dict(c["genome"])))
                break
        if allow_alt and len(top) >= 2 and rng.random() < 0.45:
            c2 = rng.choice(top[1:])
            if c2["id"] not in picked_ids:
                picked_ids.add(c2["id"])
                parents.append((f"{label}_alt", GenesisGraphV7.from_dict(c2["genome"])))

    # 1. Confirmed R2 Elites (ranked strictly on comparable R2 2000-step multi-seed metrics!)
    if r2_elites:
        _pick_from(r2_elites, lambda x: -x["raw_overall"], "r2_generalist", allow_alt=True)
        _pick_from(r2_elites, lambda x: -x["axes"]["reasoning"], "r2_reasoning")
        _pick_from(r2_elites, lambda x: -x["axes"]["memory"], "r2_memory")
        _pick_from(r2_elites, lambda x: -x["axes"]["adaptability"], "r2_adaptability")
        _pick_from(
            r2_elites,
            lambda x: -(x["raw_overall"] * (1.0 + 0.10 * math.log1p(max(1000.0, x["tokens_per_second"]) / 50_000.0))),
            "r2_speed_iq",
        )

    # 2. Comparable R1 Exploration Parents (500-step 6-task metrics + ecological anatomy niches!)
    if r1_pool:
        def r1_reason(x: dict) -> float:
            ta = x.get("task_accuracy", {})
            return float(statistics.mean(ta.get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")))

        def r1_mem(x: dict) -> float:
            ta = x.get("task_accuracy", {})
            return float(statistics.mean(ta.get(k, 0.0) for k in ("brackets_v4", "task_switch_v4")))

        _pick_from(r1_pool, lambda x: -x["rung1_mean"], "r1_generalist", allow_alt=True)
        _pick_from(r1_pool, lambda x: x.get("val_bpt", 99.0), "r1_compression")
        _pick_from(r1_pool, lambda x: -r1_reason(x), "r1_reasoning")
        _pick_from(r1_pool, lambda x: -r1_mem(x), "r1_memory")
        _pick_from(
            [x for x in r1_pool if x.get("anatomy_class") in ("pure_feedforward", "finite_delay_fir")],
            lambda x: -x["rung1_mean"],
            "r1_acyclic_fir",
        )
        _pick_from(
            [x for x in r1_pool if x.get("anatomy_class") == "single_vector_recurrent"],
            lambda x: -x["rung1_mean"],
            "r1_single_vec",
        )
        _pick_from(
            [x for x in r1_pool if x.get("anatomy_class") in ("dual_vector_recurrent", "multi_vector_recurrent")],
            lambda x: -x["rung1_mean"],
            "r1_multi_vec",
        )

    return parents


def _reconcile_rows_from_disk(root: Path, census_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Reconcile census against actual JSON result files on disk so interrupted resumes NEVER lose progress!"""
    r0_map: dict[str, dict] = {}
    r1_map: dict[str, dict] = {}
    r2_map: dict[str, dict] = {}

    if census_path.exists():
        for ln in census_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rg = int(row.get("rung", 0))
            if rg == 0:
                r0_map[row["id"]] = row
            elif rg == 1:
                r1_map[row["id"]] = row
            elif rg == 2 and not row.get("final", False):
                r2_map[f"{row['id']}_{row['seed']}"] = row

    for sub, target, keyed_seed in (("rung0", r0_map, False), ("rung1", r1_map, False), ("rung2", r2_map, True)):
        d = root / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            try:
                row = read_json(p)
            except Exception:
                continue
            k = f"{row['id']}_{row['seed']}" if keyed_seed else row["id"]
            if k not in target:
                target[k] = row
                append_jsonl(census_path, row)

    return list(r0_map.values()), list(r1_map.values()), list(r2_map.values())


def _save_run_state(root: Path, st: dict, rng: random.Random) -> None:
    # Serialize Python's Mersenne Twister state cleanly to JSON
    ver, internal, gauss = rng.getstate()
    st_out = dict(st)
    st_out["rng_state"] = [ver, list(internal), gauss]
    st_out["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    write_json(root / "run_state.json", st_out)


def _load_run_state(root: Path, default_seed: int) -> tuple[dict, random.Random]:
    rng = random.Random(default_seed)
    p = root / "run_state.json"
    if not p.exists():
        return {"completed_phases": [], "planned": {}, "all_done": False}, rng
    st = read_json(p)
    rs = st.get("rng_state")
    if isinstance(rs, list) and len(rs) == 3:
        try:
            rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        except Exception:
            pass
    st.setdefault("completed_phases", [])
    st.setdefault("planned", {})
    st.setdefault("all_done", False)
    return st, rng


def run_genesis_v7(args, root: Path) -> None:
    if args.confirm_seeds and (set(args.r2_seeds) & set(args.confirm_seeds)):
        raise ValueError(f"Overlapping search r2_seeds={args.r2_seeds} and confirm_seeds={args.confirm_seeds} are forbidden!")

    run_state, rng = _load_run_state(root, default_seed=args.rng)
    if run_state.get("all_done"):
        print("[RESUME] Run already marked ALL DONE in run_state.json — dispatching 0 jobs.", flush=True)
        try:
            from watch_evo_v7 import write_live_genesis_v7
            print(write_live_genesis_v7(root), flush=True)
        except Exception:
            pass
        print("ALL DONE", flush=True)
        return

    t_start = time.monotonic()
    deadline = (t_start + args.hours * 3600.0 * 0.84) if args.hours > 0 else None

    # Validate existing config.json if resuming; NEVER silently overwrite a previous run's config!
    cfg_p = root / "config.json"
    cfg_payload = {
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": args.arena_mix,
        "r0_steps": args.r0_steps,
        "r1_steps": args.r1_steps,
        "r2_steps": args.r2_steps,
        "r0_seed": args.r0_seed,
        "r1_seed": args.r1_seed,
        "r2_seeds": list(args.r2_seeds),
        "confirm_seeds": list(args.confirm_seeds),
        "confirm_top": int(args.confirm_top),
        "axis_task_counts": {k: len(v) for k, v in AXES_V5.items()},
        "soup_waves": args.soup_waves,
        "wave_size": args.wave_size,
        "evo_gens": args.evo_gens,
        "evo_pop": args.evo_pop,
        "max_soup_state": args.max_soup_state,
        "max_evo_state": args.max_evo_state,
    }
    if cfg_p.exists():
        old_cfg = read_json(cfg_p)
        for k in ("arena_mix", "r2_seeds", "confirm_seeds"):
            if k in old_cfg and old_cfg[k] != cfg_payload[k]:
                raise ValueError(f"Config mismatch on resume for '{k}': existing={old_cfg[k]} vs new={cfg_payload[k]}")
    else:
        write_json(cfg_p, cfg_payload)

    stream_cache = root / "stream_cache"
    build_or_load_stream_v5(stream_cache, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    build_or_load_stream_v5(stream_cache, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    for s2 in sorted(set(args.r2_seeds) | set(args.confirm_seeds)):
        build_or_load_stream_v5(stream_cache, seed=s2, steps=args.r2_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)

    completed_phases: set[str] = set(run_state["completed_phases"])

    def mark_done(phase_name: str) -> None:
        if phase_name not in completed_phases:
            completed_phases.add(phase_name)
            run_state["completed_phases"] = sorted(completed_phases)
        _save_run_state(root, run_state, rng)

    # 1. Read-Only Reference Yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle) — NEVER parents!
    yardsticks = build_reference_yardsticks_v7()
    if "yardsticks" not in completed_phases:
        y_jobs = []
        for yname, yg in yardsticks.items():
            y_jobs.append(_make_yardstick_job_v7(root, "yardsticks", yname, yg, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n))
            y_jobs.append(_make_yardstick_job_v7(root, "yardsticks", yname, yg, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n))
            for s2 in args.r2_seeds:
                y_jobs.append(_make_yardstick_job_v7(root, "yardsticks", yname, yg, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n))
        missing_y = [j for j in y_jobs if not Path(j["path"]).exists()]
        if missing_y:
            print(f"[YARDSTICKS] Evaluating {len(missing_y)} read-only reference runs (v30-RTW, Evo5 Gen-27, Evo6 Middle)...", flush=True)
            dispatch_workers_v7(root, "yardsticks", missing_y, n_gpus=args.gpus, streams_per_worker=min(6, args.r1_streams), cpu=args.cpu)
        mark_done("yardsticks")

    # Reconcile census against result files on disk for lossless resume!
    census_path = root / "genesis_census.jsonl"
    rung0_rows, rung1_rows, rung2_rows = _reconcile_rows_from_disk(root, census_path)
    seen_r0: set[str] = {r["id"] for r in rung0_rows}
    seen_r1: set[str] = {r["id"] for r in rung1_rows}
    seen_r2: set[str] = {f"{r['id']}_{r['seed']}" for r in rung2_rows}

    def promote_to_rung2(tag_r2: str, max_promote: int = 6) -> None:
        """Deficit-fair Rung-2 promotion (counting confirmed completions!) + missing-seed completion + phase checkpoint!"""
        if tag_r2 in completed_phases:
            return
        stable_r1 = [r for r in rung1_rows if r.get("kind") == "genesis_v7" and r.get("stable")]
        if not stable_r1:
            mark_done(tag_r2)
            return

        r2_seeds_by_id: dict[str, set[int]] = defaultdict(set)
        r2_rep_by_id: dict[str, dict] = {}
        for r in rung2_rows:
            if r.get("kind") == "genesis_v7" and not r.get("final", False):
                r2_seeds_by_id[r["id"]].add(int(r["seed"]))
                r2_rep_by_id[r["id"]] = r

        r2_jobs: list[dict] = []
        for cid, sset in sorted(r2_seeds_by_id.items()):
            missing_ss = [s for s in args.r2_seeds if s not in sset]
            if missing_ss:
                rep = r2_rep_by_id[cid]
                g = GenesisGraphV7.from_dict(rep["genome"])
                for s2 in missing_ss:
                    r2_jobs.append(_make_job_v7(
                        root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                        stage=str(rep.get("stage", "soup")), gen=int(rep.get("gen", -1)),
                        origin=str(rep.get("origin", "random_soup")), promo_role=str(rep.get("promo_role", "r2_resume")),
                    ))

        # Deficit counter tracks CONFIRMED multi-seed completions per anatomy class (not failed admissions!)
        confirmed_so_far = _confirmed_r2_records(rung2_rows, args.r2_seeds)
        r2_cls_counts: Counter = Counter(r["anatomy_class"] for r in confirmed_so_far)
        picked: set[str] = set(r2_rep_by_id.keys())
        cands: list[tuple[dict, str]] = []

        def pick(pool: list[dict], kfn, role: str) -> bool:
            for r in sorted(pool, key=kfn):
                if r["id"] not in picked and len(cands) < max_promote:
                    picked.add(r["id"])
                    cands.append((r, role))
                    r2_cls_counts[r.get("anatomy_class", "?")] += 1
                    return True
            return False

        pick(stable_r1, lambda r: -r.get("rung1_mean", 0.0), "r2_top_r1")
        pick(stable_r1, lambda r: r.get("val_bpt", 99.0), "r2_top_bpt")
        pick(stable_r1, lambda r: -statistics.mean([r.get("task_accuracy", {}).get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]), "r2_top_reason")

        unpicked_all = [r for r in stable_r1 if r["id"] not in picked]
        if unpicked_all and len(cands) < max_promote:
            aud = rng.choice(unpicked_all)
            picked.add(aud["id"])
            cands.append((aud, "r2_uniform_audit"))
            r2_cls_counts[aud.get("anatomy_class", "?")] += 1

        while len(cands) < max_promote:
            ordered_classes = sorted(ANATOMY_CLASSES_V7, key=lambda c: (r2_cls_counts[c], rng.random()))
            added_any = False
            for acls in ordered_classes:
                apool = [r for r in stable_r1 if r.get("anatomy_class") == acls and r["id"] not in picked]
                if apool and pick(apool, lambda r: (-r.get("rung1_mean", 0.0), r.get("val_bpt", 99.0)), f"r2_deficit:{acls}"):
                    added_any = True
                    break
            if not added_any:
                if not pick(stable_r1, lambda r: -r.get("rung1_mean", 0.0), "r2_merit_fill"):
                    break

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
        if missing_r2:
            print(f"[{tag_r2}] Promoting {len(cands)} alien circuits ({len(missing_r2)} runs, deficit-fair) to Rung 2 ({args.r2_steps} steps)...", flush=True)
            dispatch_workers_v7(root, tag_r2, missing_r2, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
        for j in r2_jobs:
            k2 = f"{j['canonical_key']}_{j['seed']}"
            if k2 not in seen_r2 and Path(j["path"]).exists():
                row = read_json(Path(j["path"]))
                append_jsonl(census_path, row)
                rung2_rows.append(row)
                seen_r2.add(k2)
        mark_done(tag_r2)

    def screen_wave_and_promote_r1(
        tag: str,
        build_specs_fn,
        keep_frac: float,
        include_audit: bool,
    ) -> None:
        if f"{tag}_r1" in completed_phases:
            return

        # Persist exact planned wave specs BEFORE dispatch so an interruption between R0 and R1 NEVER skips R1!
        if tag in run_state["planned"]:
            saved_specs = run_state["planned"][tag]
            batch_specs = [(GenesisGraphV7.from_dict(x["genome"]), x["stage"], x["origin"], int(x["gen"])) for x in saved_specs]
        else:
            batch_specs = build_specs_fn()
            run_state["planned"][tag] = [
                {"genome": g.to_dict(), "stage": stg, "origin": orig, "gen": gn}
                for g, stg, orig, gn in batch_specs
            ]
            _save_run_state(root, run_state, rng)

        r0_jobs = [
            _make_job_v7(
                root, "rung0", g, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n,
                stage=stg, gen=gn, origin=orig, promo_role="soup" if stg == "soup" else "evo_offspring",
            )
            for g, stg, orig, gn in batch_specs
        ]
        if f"{tag}_r0" not in completed_phases:
            missing_r0 = [j for j in r0_jobs if not Path(j["path"]).exists()]
            if missing_r0:
                dispatch_workers_v7(root, f"{tag}_r0", missing_r0, n_gpus=args.gpus, streams_per_worker=args.r0_streams, cpu=args.cpu)
            for j in r0_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    if row["id"] not in seen_r0:
                        seen_r0.add(row["id"])
                        append_jsonl(census_path, row)
                        rung0_rows.append(row)
            mark_done(f"{tag}_r0")

        # Build wave_r0 from disk for deterministic R1 selection even after crash between R0 and R1!
        wave_r0: list[dict] = [read_json(Path(j["path"])) for j in r0_jobs if Path(j["path"]).exists()]
        stable_w = [r for r in wave_r0 if r.get("stable") and r.get("val_bpt", 99.0) < 5.85]
        n_keep = max(2, int(round(len(wave_r0) * keep_frac)))
        chosen: list[tuple[dict, str]] = []
        chosen_ids: set[str] = set()
        for r in sorted(stable_w, key=lambda x: x["val_bpt"])[:n_keep]:
            if r["id"] not in seen_r1:
                chosen_ids.add(r["id"])
                chosen.append((r, "rung0_bpt"))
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
            g = GenesisGraphV7.from_dict(r["genome"])
            r1_jobs.append(_make_job_v7(
                root, "rung1", g, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n,
                stage=str(r.get("stage", "soup")), gen=int(r.get("gen", -1)), origin=str(r.get("origin", "random_soup")),
                promo_role=role,
            ))
        if r1_jobs:
            missing_r1 = [j for j in r1_jobs if not Path(j["path"]).exists()]
            if missing_r1:
                dispatch_workers_v7(root, f"{tag}_r1", missing_r1, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
            for j in r1_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    if row["id"] not in seen_r1:
                        seen_r1.add(row["id"])
                        append_jsonl(census_path, row)
                        rung1_rows.append(row)
        mark_done(f"{tag}_r1")

    # 2. STAGE A: Pure Alien Primordial Graph Soup
    for w_idx in range(args.soup_waves):
        tag = f"soup_w{w_idx}"
        if f"{tag}_r1" not in completed_phases and deadline is not None and w_idx >= 1 and time.monotonic() >= deadline:
            print(f"[DEADLINE] Reached 84% of {args.hours:.2f}h during Stage A soup wave {w_idx}.", flush=True)
            break

        def _build_soup(wi=w_idx):
            out = []
            local_seen = set(seen_r0)
            for _ in range(args.wave_size * 6):
                if len(out) >= args.wave_size:
                    break
                g = sample_random_genesis_v7(rng, max_state=args.max_soup_state)
                if g.canonical_key not in local_seen:
                    local_seen.add(g.canonical_key)
                    out.append((g, "soup", "random_soup", -1))
            print(f"[STAGE A — SOUP WAVE {wi}/{args.soup_waves}] Screening {len(out)} zero-template random graphs...", flush=True)
            return out

        screen_wave_and_promote_r1(tag, _build_soup, keep_frac=args.r0_keep_frac, include_audit=True)
        if (w_idx + 1) % max(1, args.r2_every_waves) == 0:
            promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch)
        try:
            from watch_evo_v7 import write_live_genesis_v7
            write_live_genesis_v7(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v7 render error: {exc}", flush=True)

    promote_to_rung2("stage_a_final_r2", max_promote=args.r2_batch)

    # 3. STAGE B: NEAT-Style Open Structural Graph Evolution
    for gen in range(args.evo_gens):
        tag = f"evo_g{gen}"
        if f"{tag}_r1" not in completed_phases and deadline is not None and time.monotonic() >= deadline:
            print(f"[DEADLINE] Reached 84% of {args.hours:.2f}h at Stage B Gen {gen}; running final Rung-2 + Untouched TEST!", flush=True)
            break

        def _build_evo(g_idx=gen):
            parents = select_species_parents_v7(rung1_rows, rung2_rows, args.r2_seeds, rng)
            if not parents:
                parents = [("fallback_soup", sample_random_genesis_v7(rng, max_state=args.max_soup_state))]
            n_pop = args.evo_pop
            n_imm = max(2, int(round(n_pop * 0.15)))
            n_cross = max(2, int(round(n_pop * 0.20))) if len(parents) >= 2 else 0
            n_mut = max(1, n_pop - n_imm - n_cross)
            out = []
            local_seen = set(seen_r0)
            for _ in range(n_mut * 5):
                if len(out) >= n_mut:
                    break
                niche_p, pg = rng.choice(parents)
                k_m = rng.choices((1, 2, 3), weights=(0.55, 0.30, 0.15), k=1)[0]
                child = mutate_genesis_v7(pg, rng, n_muts=k_m, max_state=args.max_evo_state)
                if child.canonical_key not in local_seen:
                    local_seen.add(child.canonical_key)
                    out.append((child, "evo", f"mut{k_m}:{niche_p}", g_idx))
            c_added = 0
            for _ in range(n_cross * 5):
                if c_added >= n_cross or len(parents) < 2:
                    break
                (na, pa), (nb, pb) = rng.sample(parents, 2)
                child = crossover_genesis_v7(pa, pb, rng, max_state=args.max_evo_state)
                if child.canonical_key not in local_seen:
                    local_seen.add(child.canonical_key)
                    out.append((child, "evo", f"cross:{na}x{nb}", g_idx))
                    c_added += 1
            i_added = 0
            for _ in range(n_imm * 5):
                if i_added >= n_imm:
                    break
                imm = sample_random_genesis_v7(rng, max_state=args.max_soup_state)
                if imm.canonical_key not in local_seen:
                    local_seen.add(imm.canonical_key)
                    out.append((imm, "evo", "immigrant", g_idx))
                    i_added += 1
            print(f"[STAGE B — GEN {g_idx}/{args.evo_gens}] Screening {len(out)} evolved alien circuits (from {len(parents)} comparable-cohort parents)...", flush=True)
            return out

        screen_wave_and_promote_r1(tag, _build_evo, keep_frac=0.25, include_audit=False)
        if (gen + 1) % max(1, args.r2_every_gens) == 0:
            promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch)
        try:
            from watch_evo_v7 import write_live_genesis_v7
            write_live_genesis_v7(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v7 render error: {exc}", flush=True)

    promote_to_rung2("final_r2", max_promote=max(8, args.r2_batch))

    # 4. FROZEN FINALIST MANIFEST + UNTOUCHED FINAL CONFIRMATION TEST (`final=True` on fresh `--confirm-seeds`!)
    if args.confirm_seeds and args.confirm_top > 0 and "final_test" not in completed_phases:
        manifest_p = root / "final_manifest.json"
        if manifest_p.exists():
            manifest = read_json(manifest_p)
        else:
            confirmed_r2 = _confirmed_r2_records(rung2_rows, args.r2_seeds)
            shortlist: list[dict] = []
            picked_ft: set[str] = set()
            covered_classes: set[str] = set()
            n_merit = min(args.confirm_top, max(1, args.confirm_top // 2))
            for rec in confirmed_r2[:n_merit]:
                shortlist.append({**rec, "selection_role": "final_merit"})
                picked_ft.add(rec["id"])
                covered_classes.add(rec["anatomy_class"])
            # Cover missing anatomy classes by highest R2 score (never fixed feedforward-first!)
            missing_reps = []
            for acls in ANATOMY_CLASSES_V7:
                if acls in covered_classes:
                    continue
                for rec in confirmed_r2:
                    if rec["anatomy_class"] == acls and rec["id"] not in picked_ft:
                        missing_reps.append(rec)
                        break
            missing_reps.sort(key=lambda r: -r["raw_overall"])
            for rec in missing_reps:
                if len(shortlist) < args.confirm_top:
                    shortlist.append({**rec, "selection_role": f"final_class_rep:{rec['anatomy_class']}"})
                    picked_ft.add(rec["id"])
            # Fill any remaining slots strictly by merit!
            for rec in confirmed_r2:
                if len(shortlist) >= args.confirm_top:
                    break
                if rec["id"] not in picked_ft:
                    shortlist.append({**rec, "selection_role": "final_merit"})
                    picked_ft.add(rec["id"])

            manifest = {
                "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
                "confirm_seeds": list(args.confirm_seeds),
                "confirm_top": int(args.confirm_top),
                "finalists": shortlist,
                "yardsticks": sorted(yardsticks.keys()),
            }
            write_json(manifest_p, manifest)

        ft_jobs = []
        for rec in manifest["finalists"]:
            g = GenesisGraphV7.from_dict(rec["genome"])
            for s_c in manifest["confirm_seeds"]:
                ft_jobs.append(_make_job_v7(
                    root, "final_test", g, 2, s_c, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage="final_test", gen=rec["gen"], origin=rec["origin"],
                    promo_role=rec.get("selection_role", "final_confirm"), final=True,
                ))
        for yname in manifest["yardsticks"]:
            yg = yardsticks[yname]
            for s_c in manifest["confirm_seeds"]:
                ft_jobs.append(_make_yardstick_job_v7(
                    root, "final_test", yname, yg, 2, s_c, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n, final=True,
                ))
        missing_ft = [j for j in ft_jobs if not Path(j["path"]).exists()]
        if missing_ft:
            print(f"[FINAL TEST] Evaluating {len(manifest['finalists'])} frozen finalists + {len(manifest['yardsticks'])} yardsticks ({len(missing_ft)} runs) on UNTOUCHED TEST split (`final=True`, seeds={manifest['confirm_seeds']})...", flush=True)
            dispatch_workers_v7(root, "final_test", missing_ft, n_gpus=args.gpus, streams_per_worker=args.r1_streams, cpu=args.cpu)
        mark_done("final_test")

    run_state["all_done"] = True
    _save_run_state(root, run_state, rng)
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
    ap.add_argument("--soup-waves", type=int, default=20, help="Stage A pure zero-prior soup waves")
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
    ap.add_argument("--confirm-top", type=int, default=10, help="Frozen finalists to confirm on untouched final=True TEST split")
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[2301, 2302], help="Fresh shared seeds for untouched TEST confirmation")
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
    write_status_v7(root, "RUNNING", phase="init", note="starting Evo7 Neural Genesis v2")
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
