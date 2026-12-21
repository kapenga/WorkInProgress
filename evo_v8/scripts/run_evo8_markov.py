"""HilbertDelta Evolution v8 — Giant Primordial Soup -> Iterated Graph Markov -> Speciated Breeding.

Three-stage zero-template architecture discovery pipeline (Wybren & Astra Evo8 design):
  - Stage 1 (Giant Pure Primordial Soup):
      Samples ~5,000 independent zero-prior temporal graphs (`extended` default with `gated_add` &
      `convex_lerp`, or `core` 25-op control). Sharp 3-point early cutoff (Step 0 / Step 40 / Step 90)
      eliminates dead/diverging mutants in < 0.8s while preserving true slow-starting learners.
  - Stage 2 (Iterated Connectivity-Conditioned Graph Markov Rounds):
      Fits a family-capped, enrichment-weighted connectivity-conditioned Graph Markov Model
      (`markov_rK.json`) on cumulative R0/R1/confirmed-R2 evidence. Each wave samples 80% Markov
      proposals (half exploit T=0.75, half recombine T=1.15) alongside a matched 20% independent
      random control arm with identical R0->R1 screening and equal-probability random R2 audit.
      Automatically advances to Stage 3 once Markov dev gains plateau (`--markov-patience 2`).
  - Stage 3 (Lineage-Speciated Breeding):
      Comparable-cohort parent selection with HARD root-founder lineage caps (<= 2 parent niches per
      root founder!) + `copy_subgraph` structural mutation + full provenance (`parent_ids`,
      `root_founders`, `fallback_mut`) + 15% fresh random immigrants.
  - Stage 4 (Fresh Untouched Final TEST):
      Freezes `final_manifest.json` and evaluates finalists + 3 read-only yardsticks on a fresh
      untouched `final=True` TEST split (`test_seed_offset=80000`, `confirm_seeds=[2401, 2402]`).
      100% crash-resumable with subprocess hang watchdog timeout and idempotent 0-job restart.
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
from evo_v8_genesis import (
    ANATOMY_CLASSES_V8,
    GenesisGraphV8,
    analyze_anatomy_v8,
    crossover_genesis_v8,
    graph_diagram_v8,
    mutate_genesis_v8,
    sample_random_genesis_v8,
)
from evo_v8_markov import fit_markov_graph_model_v8, sample_from_markov_v8

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v8_worker.py"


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


def append_error_log_v8(root: Path, msg: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with (root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [orchestrator_v8] {msg.rstrip()}\n")
    except Exception:
        pass


def write_status_v8(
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


def build_reference_yardsticks_v8() -> dict[str, GenomeV6]:
    """Read-only reference yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle) — NEVER bred or fit!"""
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


def _quarantine_row_v8(job: dict, reason: str) -> None:
    if job.get("kind") == "genesis_v8":
        g = GenesisGraphV8.from_dict(job["genome"])
        an = analyze_anatomy_v8(g)
        diag = graph_diagram_v8(g)
        tot_s = g.total_state_floats
        cid = g.canonical_key
    else:
        an = {"anatomy_class": "yardstick_ref"}
        diag = str(job.get("diagram", ""))
        tot_s = int(job.get("est_state", 0))
        cid = str(job.get("canonical_key", "yardstick"))

    row = {
        "id": cid,
        "kind": str(job.get("kind", "genesis_v8")),
        "rung": int(job.get("rung", 0)),
        "final": bool(job.get("final", False)),
        "stage": str(job.get("stage", "soup")),
        "markov_round": int(job.get("markov_round", 0)),
        "gen": int(job.get("gen", -1)),
        "proposal_source": str(job.get("proposal_source", "soup")),
        "origin": str(job.get("origin", "random_soup")),
        "parent_ids": list(job.get("parent_ids", [])),
        "root_founders": list(job.get("root_founders", [cid])),
        "fallback_mut": bool(job.get("fallback_mut", False)),
        "proposal_meta": dict(job.get("proposal_meta", {})),
        "promo_role": str(job.get("promo_role", "soup")),
        "anatomy": an,
        "anatomy_class": an["anatomy_class"],
        "diagram": diag,
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": 0,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "test_seed_offset": int(job.get("test_seed_offset", 0)),
        "device": "worker_crash",
        "gpu_slot": "crash",
        "parameters": 0,
        "total_state_floats": tot_s,
        "tokens_per_second": 0.0,
        "init_loss": 999.0,
        "loss_40": 999.0,
        "loss_90": 999.0,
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
        "fail_diag": {"failed_metric": reason},
        "stable": False,
        "abort_reason": reason,
    }
    write_json(Path(job["path"]), row)


def dispatch_workers_v8(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    streams_per_worker: int = 12,
    cpu: bool = False,
    max_retries: int = 2,
    worker_stall_sec: float = 900.0,
) -> None:
    """Bulletproof GPU worker dispatcher with hang-watchdog timeout, stream-shrinking retry & quarantine."""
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
        if cpu or attempt >= max_retries:
            eff_streams = 1
        elif attempt == 0:
            eff_streams = max(1, int(streams_per_worker))
        else:
            eff_streams = max(1, int(streams_per_worker) // (2 ** attempt))
        suffix = "" if attempt == 0 else f"_retry{attempt}"

        procs = []
        stalled_abort = False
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
            last_done = sum(1 for j in jobs if Path(j["path"]).exists())
            last_progress = time.monotonic()

            while any(p.poll() is None for p, _, _ in procs):
                now = time.monotonic()
                done_n = sum(1 for j in jobs if Path(j["path"]).exists())
                if done_n > last_done:
                    last_done = done_n
                    last_progress = now

                if now - last_hb >= 10.0:
                    alive = sum(1 for p, _, _ in procs if p.poll() is None)
                    write_status_v8(
                        root, "RUNNING", phase=f"{tag}{suffix}",
                        done=done_n, total=total_jobs, alive_workers=alive, total_workers=n_workers, restarts=restarts,
                    )
                    last_hb = now

                if worker_stall_sec > 0 and (now - last_progress) > worker_stall_sec:
                    stalled_abort = True
                    restarts += 1
                    msg = (
                        f"WORKER_STALL_TIMEOUT tag={tag}{suffix} no file progress for "
                        f"{int(now - last_progress)}s (done={done_n}/{total_jobs}, streams={eff_streams}) — terminating & retrying"
                    )
                    append_error_log_v8(root, msg)
                    print(f"[WATCHDOG] {msg}", flush=True)
                    break

                time.sleep(0.5)

            if not stalled_abort:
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
                        append_error_log_v8(root, msg)
                        print(f"[RECOVER] {msg}", flush=True)
        finally:
            for p, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
            for p, _, _ in procs:
                try:
                    p.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        done_n = total_jobs - len(pending)
        write_status_v8(
            root, "RUNNING", phase=f"{tag}{suffix}",
            done=done_n, total=total_jobs, alive_workers=0, total_workers=n_workers, restarts=restarts,
        )
        if pending and attempt < max_retries:
            append_error_log_v8(
                root,
                f"RESTARTING {len(pending)} unfinished jobs in {tag} (attempt {attempt + 1}/{max_retries}, next_streams={max(1, eff_streams // 2)})",
            )
            time.sleep(2.0)

    for j in pending:
        if not Path(j["path"]).exists():
            append_error_log_v8(root, f"QUARANTINE_FAULTY_ALIEN {j.get('canonical_key')} rung={j.get('rung')}")
            _quarantine_row_v8(j, "worker_crash_quarantined")


def _make_job_v8(
    root: Path,
    subdir: str,
    g: GenesisGraphV8,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    eval_n: int | None,
    stage: str = "soup",
    markov_round: int = 0,
    gen: int = -1,
    proposal_source: str = "soup",
    origin: str = "random_soup",
    parent_ids: list[str] | None = None,
    root_founders: list[str] | None = None,
    fallback_mut: bool = False,
    proposal_meta: dict | None = None,
    promo_role: str = "soup",
    save_ckpt: str | None = None,
    final: bool = False,
    test_seed_offset: int = 0,
) -> dict:
    prefix = "ft" if final else f"r{rung}"
    return {
        "kind": "genesis_v8",
        "genome": g.to_dict(),
        "canonical_key": g.canonical_key,
        "est_state": int(g.total_state_floats),
        "rung": rung,
        "final": bool(final),
        "test_seed_offset": int(test_seed_offset) if final else 0,
        "stage": stage,
        "markov_round": int(markov_round),
        "gen": int(gen),
        "proposal_source": proposal_source,
        "origin": origin,
        "parent_ids": list(parent_ids or []),
        "root_founders": list(root_founders or [g.canonical_key]),
        "fallback_mut": bool(fallback_mut),
        "proposal_meta": dict(proposal_meta or {}),
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "promo_role": promo_role,
        "save_ckpt": save_ckpt,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / subdir / f"{prefix}_{g.canonical_key}_s{seed}.json"),
    }


def _make_yardstick_job_v8(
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
    test_seed_offset: int = 0,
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
        "test_seed_offset": int(test_seed_offset) if final else 0,
        "stage": "yardstick",
        "markov_round": 0,
        "gen": -1,
        "proposal_source": "yardstick",
        "origin": yname,
        "parent_ids": [],
        "root_founders": [f"YS_{yname}"],
        "fallback_mut": False,
        "proposal_meta": {},
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "promo_role": yname,
        "save_ckpt": None,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / subdir / f"{prefix}_{yname}_s{seed}.json"),
    }


def _confirmed_r2_records_v8(rung2_rows: list[dict], req_seeds: list[int]) -> list[dict]:
    """Return ONLY confirmed Rung-2 alien organisms where ALL requested seeds succeeded (0 failures)."""
    req_set = set(req_seeds)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rung2_rows:
        if r.get("kind") == "genesis_v8" and not r.get("final", False):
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
        an = rep.get("anatomy") or analyze_anatomy_v8(GenesisGraphV8.from_dict(rep["genome"]))
        out.append({
            "id": cid,
            "genome": rep["genome"],
            "anatomy": an,
            "anatomy_class": an.get("anatomy_class", rep.get("anatomy_class", "?")),
            "is_strict_single_vector": bool(an.get("is_strict_single_vector", False)),
            "raw_overall": float(statistics.mean(x["raw_overall"] for x in vals)),
            "val_bpt": float(statistics.mean(x["val_bpt"] for x in vals)),
            "tokens_per_second": float(statistics.mean(x.get("tokens_per_second", 0.0) for x in vals)),
            "axes": {k: float(statistics.mean(x.get("axes", {}).get(k, 0.0) for x in vals)) for k in ax_keys},
            "stage": rep.get("stage", "soup"),
            "markov_round": int(rep.get("markov_round", 0)),
            "gen": int(rep.get("gen", -1)),
            "proposal_source": rep.get("proposal_source", "soup"),
            "origin": rep.get("origin", "random_soup"),
            "parent_ids": list(rep.get("parent_ids", [])),
            "root_founders": list(rep.get("root_founders", [cid])),
        })
    out.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"]))
    return out


def select_species_parents_v8(
    rung1_rows: list[dict],
    rung2_rows: list[dict],
    req_r2_seeds: list[int],
    rng: random.Random,
    max_per_root: int = 2,
) -> list[tuple[str, str, list[str], GenesisGraphV8]]:
    """Lineage-speciated comparable-cohort parent selector (prevents Evo7 single-founder collapse!).

    Returns list of `(niche_label, parent_id, root_founders, GenesisGraphV8)`.
    Enforces a HARD cap of `<= max_per_root` parent slots sharing any single root founder!
    """
    r2_elites = _confirmed_r2_records_v8(rung2_rows, req_r2_seeds)

    r1_pool: list[dict] = []
    seen_r1: set[str] = set()
    for r in rung1_rows:
        if r.get("kind") == "genesis_v8" and r.get("stable") and r["id"] not in seen_r1:
            seen_r1.add(r["id"])
            r1_pool.append(r)

    parents: list[tuple[str, str, list[str], GenesisGraphV8]] = []
    picked_ids: set[str] = set()
    root_counts: Counter = Counter()

    def _can_pick(cand: dict, enforce_cap: bool = True) -> bool:
        cid = cand["id"]
        if cid in picked_ids:
            return False
        if not enforce_cap:
            return True
        roots = cand.get("root_founders") or [cid]
        return all(root_counts[rt] < max_per_root for rt in roots)

    def _register(label: str, cand: dict) -> None:
        cid = cand["id"]
        roots = list(cand.get("root_founders") or [cid])
        picked_ids.add(cid)
        for rt in roots:
            root_counts[rt] += 1
        parents.append((label, cid, roots, GenesisGraphV8.from_dict(cand["genome"])))

    def _pick_from(pool: list[dict], kfn, label: str, allow_alt: bool = False) -> None:
        if not pool:
            return
        ranked = sorted(pool, key=kfn)
        chosen_primary = None
        for c in ranked:
            if _can_pick(c, enforce_cap=True):
                chosen_primary = c
                break
        if chosen_primary is None and not parents:
            # Emergency fallback ONLY when parent pool is completely empty
            for c in ranked:
                if _can_pick(c, enforce_cap=False):
                    chosen_primary = c
                    break
        if chosen_primary is not None:
            _register(label, chosen_primary)
        if allow_alt and len(ranked) >= 2 and rng.random() < 0.50:
            alts = [c for c in ranked[:8] if _can_pick(c, enforce_cap=True)]
            if alts:
                _register(f"{label}_alt", rng.choice(alts[:3]))

    # 1. Confirmed R2 Elites (ranked strictly within comparable 2000-step multi-seed cohort!)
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
        _pick_from(
            [x for x in r2_elites if x.get("is_strict_single_vector")],
            lambda x: -x["raw_overall"],
            "r2_strict_1vec",
        )

    # 2. Comparable R1 Explorers (500-step 6-task metrics + ecological anatomy & motif niches!)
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
            [x for x in r1_pool if x.get("anatomy", {}).get("is_strict_single_vector")],
            lambda x: -x["rung1_mean"],
            "r1_strict_1vec",
        )
        _pick_from(
            [x for x in r1_pool if x.get("anatomy", {}).get("has_gate_in_cycle") or x.get("anatomy", {}).get("has_mul_in_cycle")],
            lambda x: -x["rung1_mean"],
            "r1_gated_cycle",
        )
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


def _reconcile_rows_from_disk_v8(root: Path, census_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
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
    ver, internal, gauss = rng.getstate()
    st_out = dict(st)
    st_out["rng_state"] = [ver, list(internal), gauss]
    st_out["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    write_json(root / "run_state.json", st_out)


def _load_run_state(root: Path, default_seed: int) -> tuple[dict, random.Random]:
    rng = random.Random(default_seed)
    p = root / "run_state.json"
    if not p.exists():
        return {
            "completed_phases": [],
            "planned": {},
            "markov_history": [],
            "markov_stopped_reason": None,
            "all_done": False,
        }, rng
    st = read_json(p)
    rs = st.get("rng_state")
    if isinstance(rs, list) and len(rs) == 3:
        try:
            rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        except Exception:
            pass
    st.setdefault("completed_phases", [])
    st.setdefault("planned", {})
    st.setdefault("markov_history", [])
    st.setdefault("markov_stopped_reason", None)
    st.setdefault("all_done", False)
    return st, rng


def _summarize_markov_round(
    round_idx: int,
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_rows: list[dict],
    req_r2_seeds: list[int],
) -> dict:
    mk_src = f"markov_r{round_idx}"
    ct_src = f"random_ctrl_r{round_idx}"

    r0_mk = [r for r in rung0_rows if r.get("proposal_source") == mk_src]
    r0_ct = [r for r in rung0_rows if r.get("proposal_source") == ct_src]
    r1_mk = [r for r in rung1_rows if r.get("proposal_source") == mk_src and r.get("stable")]
    r1_ct = [r for r in rung1_rows if r.get("proposal_source") == ct_src and r.get("stable")]

    r2_all = _confirmed_r2_records_v8(rung2_rows, req_r2_seeds)
    r2_mk = [r for r in r2_all if r.get("proposal_source") == mk_src]
    r2_ct = [r for r in r2_all if r.get("proposal_source") == ct_src]

    mk_cred = (sum(1 for r in r0_mk if r.get("stable") and r.get("val_bpt", 99.0) < 9.0) / max(1, len(r0_mk))) if r0_mk else 0.0
    ct_cred = (sum(1 for r in r0_ct if r.get("stable") and r.get("val_bpt", 99.0) < 9.0) / max(1, len(r0_ct))) if r0_ct else 0.0
    mk_r1_mean = float(statistics.mean(r["rung1_mean"] for r in r1_mk)) if r1_mk else 0.0
    ct_r1_mean = float(statistics.mean(r["rung1_mean"] for r in r1_ct)) if r1_ct else 0.0
    mk_r1_best = float(max(r["rung1_mean"] for r in r1_mk)) if r1_mk else 0.0
    ct_r1_best = float(max(r["rung1_mean"] for r in r1_ct)) if r1_ct else 0.0
    mk_r2_best = float(max(r["raw_overall"] for r in r2_mk)) if r2_mk else 0.0
    ct_r2_best = float(max(r["raw_overall"] for r in r2_ct)) if r2_ct else 0.0
    mk_r2_top5 = float(statistics.mean(r["raw_overall"] for r in r2_mk[:5])) if r2_mk else 0.0
    uniq_roots_r1 = len({str((r.get("root_founders") or [r["id"]])[0]) for r in r1_mk})

    return {
        "round": int(round_idx),
        "n_markov_r0": len(r0_mk),
        "n_ctrl_r0": len(r0_ct),
        "markov_r0_cred": round(mk_cred, 4),
        "ctrl_r0_cred": round(ct_cred, 4),
        "n_markov_r1": len(r1_mk),
        "n_ctrl_r1": len(r1_ct),
        "markov_r1_mean": round(mk_r1_mean, 5),
        "ctrl_r1_mean": round(ct_r1_mean, 5),
        "markov_r1_best": round(mk_r1_best, 5),
        "ctrl_r1_best": round(ct_r1_best, 5),
        "n_markov_r2": len(r2_mk),
        "n_ctrl_r2": len(r2_ct),
        "markov_r2_best": round(mk_r2_best, 5),
        "ctrl_r2_best": round(ct_r2_best, 5),
        "markov_r2_top5_mean": round(mk_r2_top5, 5),
        "unique_roots_r1": int(uniq_roots_r1),
    }


def run_evo8(args, root: Path) -> None:
    if args.confirm_seeds and (set(args.r2_seeds) & set(args.confirm_seeds)):
        raise ValueError(f"Overlapping search r2_seeds={args.r2_seeds} and confirm_seeds={args.confirm_seeds} are forbidden!")

    run_state, rng = _load_run_state(root, default_seed=args.rng)
    if run_state.get("all_done"):
        print("[RESUME] Run already marked ALL DONE in run_state.json — dispatching 0 jobs.", flush=True)
        try:
            from watch_evo_v8 import write_live_evo8
            print(write_live_evo8(root), flush=True)
        except Exception:
            pass
        print("ALL DONE", flush=True)
        return

    t_start = time.monotonic()
    # Stage time budgets (soft deadlines so Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 all get fair wall time!)
    total_budget_s = (args.hours * 3600.0) if args.hours > 0 else None
    deadline_stage1 = (t_start + total_budget_s * 0.30) if total_budget_s else None
    deadline_stage2 = (t_start + total_budget_s * 0.62) if total_budget_s else None
    deadline_stage3 = (t_start + total_budget_s * 0.86) if total_budget_s else None

    cfg_p = root / "config.json"
    cfg_payload = {
        "evo_version": "evo8_markov_genesis",
        "primitive_lib": args.primitive_lib,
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
        "test_seed_offset": int(args.test_seed_offset),
        "axis_task_counts": {k: len(v) for k, v in AXES_V5.items()},
        "soup_waves": args.soup_waves,
        "wave_size": args.wave_size,
        "max_markov_rounds": args.max_markov_rounds,
        "markov_waves_per_round": args.markov_waves_per_round,
        "markov_patience": args.markov_patience,
        "evo_gens": args.evo_gens,
        "evo_pop": args.evo_pop,
        "max_per_root_niches": args.max_per_root,
        "max_soup_state": args.max_soup_state,
        "max_evo_state": args.max_evo_state,
    }
    if cfg_p.exists():
        old_cfg = read_json(cfg_p)
        for k in ("primitive_lib", "arena_mix", "r2_seeds", "confirm_seeds", "test_seed_offset"):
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

    def refresh_dashboard() -> None:
        try:
            from watch_evo_v8 import write_live_evo8
            write_live_evo8(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v8 render error: {exc}", flush=True)

    # 0. Read-Only Reference Yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle) — NEVER bred or Markov-fit!
    yardsticks = build_reference_yardsticks_v8()
    if "yardsticks" not in completed_phases:
        y_jobs = []
        for yname, yg in yardsticks.items():
            y_jobs.append(_make_yardstick_job_v8(root, "yardsticks", yname, yg, 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n))
            y_jobs.append(_make_yardstick_job_v8(root, "yardsticks", yname, yg, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n))
            for s2 in args.r2_seeds:
                y_jobs.append(_make_yardstick_job_v8(root, "yardsticks", yname, yg, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n))
        missing_y = [j for j in y_jobs if not Path(j["path"]).exists()]
        if missing_y:
            print(f"[YARDSTICKS] Evaluating {len(missing_y)} read-only reference runs (v30-RTW, Evo5 g27, Evo6 middle)...", flush=True)
            dispatch_workers_v8(
                root, "yardsticks", missing_y, n_gpus=args.gpus,
                streams_per_worker=min(6, args.r1_streams), cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
            )
        mark_done("yardsticks")

    census_path = root / "genesis_census.jsonl"
    rung0_rows, rung1_rows, rung2_rows = _reconcile_rows_from_disk_v8(root, census_path)
    seen_r0: set[str] = {r["id"] for r in rung0_rows}
    seen_r1: set[str] = {r["id"] for r in rung1_rows}
    seen_r2: set[str] = {f"{r['id']}_{r['seed']}" for r in rung2_rows}

    def promote_to_rung2(tag_r2: str, max_promote: int = 6, markov_round: int = 0) -> None:
        """Deficit-fair Rung-2 promotion + dedicated strict_1vec slot + paired Markov/Control random R2 audit!"""
        if tag_r2 in completed_phases:
            return
        stable_r1 = [r for r in rung1_rows if r.get("kind") == "genesis_v8" and r.get("stable")]
        if not stable_r1:
            mark_done(tag_r2)
            return

        r2_seeds_by_id: dict[str, set[int]] = defaultdict(set)
        r2_rep_by_id: dict[str, dict] = {}
        for r in rung2_rows:
            if r.get("kind") == "genesis_v8" and not r.get("final", False):
                r2_seeds_by_id[r["id"]].add(int(r["seed"]))
                r2_rep_by_id[r["id"]] = r

        r2_jobs: list[dict] = []
        for cid, sset in sorted(r2_seeds_by_id.items()):
            missing_ss = [s for s in args.r2_seeds if s not in sset]
            if missing_ss:
                rep = r2_rep_by_id[cid]
                g = GenesisGraphV8.from_dict(rep["genome"])
                for s2 in missing_ss:
                    r2_jobs.append(_make_job_v8(
                        root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                        stage=str(rep.get("stage", "soup")), markov_round=int(rep.get("markov_round", 0)),
                        gen=int(rep.get("gen", -1)), proposal_source=str(rep.get("proposal_source", "soup")),
                        origin=str(rep.get("origin", "random_soup")), parent_ids=rep.get("parent_ids", []),
                        root_founders=rep.get("root_founders", [cid]), fallback_mut=bool(rep.get("fallback_mut", False)),
                        proposal_meta=rep.get("proposal_meta", {}), promo_role=str(rep.get("promo_role", "r2_resume")),
                    ))

        confirmed_so_far = _confirmed_r2_records_v8(rung2_rows, args.r2_seeds)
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

        # Merit anchors
        pick(stable_r1, lambda r: -r.get("rung1_mean", 0.0), "r2_top_r1")
        pick(stable_r1, lambda r: r.get("val_bpt", 99.0), "r2_top_bpt")
        pick(stable_r1, lambda r: -statistics.mean([r.get("task_accuracy", {}).get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]), "r2_top_reason")

        # Dedicated strict_single_vector R2 audit slot (Astra Evo7 recommendation!)
        strict_pool = [r for r in stable_r1 if r.get("anatomy", {}).get("is_strict_single_vector") and r["id"] not in picked]
        if strict_pool and len(cands) < max_promote:
            pick(strict_pool, lambda r: (-r.get("rung1_mean", 0.0), r.get("val_bpt", 99.0)), "r2_strict_1vec")

        # Matched Markov vs Random-Control unbiased R2 audit during Stage 2!
        if markov_round > 0:
            mk_unpicked = [r for r in stable_r1 if r.get("proposal_source") == f"markov_r{markov_round}" and r["id"] not in picked]
            ct_unpicked = [r for r in stable_r1 if r.get("proposal_source") == f"random_ctrl_r{markov_round}" and r["id"] not in picked]
            if mk_unpicked and len(cands) < max_promote:
                m_aud = rng.choice(mk_unpicked)
                picked.add(m_aud["id"])
                cands.append((m_aud, f"r2_markov_audit_r{markov_round}"))
                r2_cls_counts[m_aud.get("anatomy_class", "?")] += 1
            if ct_unpicked and len(cands) < max_promote:
                c_aud = rng.choice(ct_unpicked)
                picked.add(c_aud["id"])
                cands.append((c_aud, f"r2_ctrl_audit_r{markov_round}"))
                r2_cls_counts[c_aud.get("anatomy_class", "?")] += 1
        else:
            unpicked_all = [r for r in stable_r1 if r["id"] not in picked]
            if unpicked_all and len(cands) < max_promote:
                aud = rng.choice(unpicked_all)
                picked.add(aud["id"])
                cands.append((aud, "r2_uniform_audit"))
                r2_cls_counts[aud.get("anatomy_class", "?")] += 1

        # Deficit-fair round-robin across all 5 anatomy classes
        while len(cands) < max_promote:
            ordered_classes = sorted(ANATOMY_CLASSES_V8, key=lambda c: (r2_cls_counts[c], rng.random()))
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
            g = GenesisGraphV8.from_dict(r["genome"])
            for si, s2 in enumerate(args.r2_seeds):
                ckp = str(root / "checkpoints" / f"{g.canonical_key}_s{s2}.pt") if si == 0 else None
                r2_jobs.append(_make_job_v8(
                    root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage=str(r.get("stage", "soup")), markov_round=int(r.get("markov_round", 0)),
                    gen=int(r.get("gen", -1)), proposal_source=str(r.get("proposal_source", "soup")),
                    origin=str(r.get("origin", "random_soup")), parent_ids=r.get("parent_ids", []),
                    root_founders=r.get("root_founders", [g.canonical_key]), fallback_mut=bool(r.get("fallback_mut", False)),
                    proposal_meta=r.get("proposal_meta", {}), promo_role=role, save_ckpt=ckp,
                ))

        missing_r2 = [j for j in r2_jobs if not Path(j["path"]).exists()]
        if missing_r2:
            print(f"[{tag_r2}] Promoting {len(cands)} alien circuits ({len(missing_r2)} runs, deficit-fair) to Rung 2 ({args.r2_steps} steps)...", flush=True)
            dispatch_workers_v8(
                root, tag_r2, missing_r2, n_gpus=args.gpus,
                streams_per_worker=args.r1_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
            )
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

        if tag in run_state["planned"]:
            saved_specs = run_state["planned"][tag]
            batch_specs = [
                {
                    **x,
                    "genome_obj": GenesisGraphV8.from_dict(x["genome"]),
                }
                for x in saved_specs
            ]
        else:
            batch_specs = build_specs_fn()
            run_state["planned"][tag] = [
                {
                    "genome": x["genome_obj"].to_dict(),
                    "stage": x["stage"],
                    "markov_round": int(x.get("markov_round", 0)),
                    "gen": int(x.get("gen", -1)),
                    "proposal_source": x["proposal_source"],
                    "origin": x["origin"],
                    "parent_ids": list(x.get("parent_ids", [])),
                    "root_founders": list(x.get("root_founders", [x["genome_obj"].canonical_key])),
                    "fallback_mut": bool(x.get("fallback_mut", False)),
                    "proposal_meta": dict(x.get("proposal_meta", {})),
                }
                for x in batch_specs
            ]
            _save_run_state(root, run_state, rng)

        r0_jobs = [
            _make_job_v8(
                root, "rung0", x["genome_obj"], 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n,
                stage=x["stage"], markov_round=int(x.get("markov_round", 0)), gen=int(x.get("gen", -1)),
                proposal_source=x["proposal_source"], origin=x["origin"],
                parent_ids=x.get("parent_ids", []), root_founders=x.get("root_founders", [x["genome_obj"].canonical_key]),
                fallback_mut=bool(x.get("fallback_mut", False)), proposal_meta=x.get("proposal_meta", {}),
                promo_role=x["proposal_source"],
            )
            for x in batch_specs
        ]
        if f"{tag}_r0" not in completed_phases:
            missing_r0 = [j for j in r0_jobs if not Path(j["path"]).exists()]
            if missing_r0:
                dispatch_workers_v8(
                    root, f"{tag}_r0", missing_r0, n_gpus=args.gpus,
                    streams_per_worker=args.r0_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
                )
            for j in r0_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    if row["id"] not in seen_r0:
                        seen_r0.add(row["id"])
                        append_jsonl(census_path, row)
                        rung0_rows.append(row)
            mark_done(f"{tag}_r0")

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
            g = GenesisGraphV8.from_dict(r["genome"])
            r1_jobs.append(_make_job_v8(
                root, "rung1", g, 1, args.r1_seed, args.r1_steps, args.batch_size, args.arena_mix, args.eval_n,
                stage=str(r.get("stage", "soup")), markov_round=int(r.get("markov_round", 0)),
                gen=int(r.get("gen", -1)), proposal_source=str(r.get("proposal_source", "soup")),
                origin=str(r.get("origin", "random_soup")), parent_ids=r.get("parent_ids", []),
                root_founders=r.get("root_founders", [g.canonical_key]), fallback_mut=bool(r.get("fallback_mut", False)),
                proposal_meta=r.get("proposal_meta", {}), promo_role=role,
            ))
        if r1_jobs:
            missing_r1 = [j for j in r1_jobs if not Path(j["path"]).exists()]
            if missing_r1:
                dispatch_workers_v8(
                    root, f"{tag}_r1", missing_r1, n_gpus=args.gpus,
                    streams_per_worker=args.r1_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
                )
            for j in r1_jobs:
                if Path(j["path"]).exists():
                    row = read_json(Path(j["path"]))
                    if row["id"] not in seen_r1:
                        seen_r1.add(row["id"])
                        append_jsonl(census_path, row)
                        rung1_rows.append(row)
        mark_done(f"{tag}_r1")

    # =========================================================================
    # STAGE 1: GIANT PURE PRIMORDIAL SOUP (Zero Breeding, Pure Exploration)
    # =========================================================================
    for w_idx in range(args.soup_waves):
        tag = f"soup_w{w_idx}"
        if f"{tag}_r1" not in completed_phases and deadline_stage1 is not None and w_idx >= 2 and time.monotonic() >= deadline_stage1:
            print(f"[STAGE 1 BUDGET] Reached Stage-1 wall-clock share (30%) at soup wave {w_idx}; advancing to Stage 2 Graph Markov!", flush=True)
            break

        def _build_soup(wi=w_idx):
            out = []
            local_seen = set(seen_r0)
            for _ in range(args.wave_size * 8):
                if len(out) >= args.wave_size:
                    break
                g = sample_random_genesis_v8(rng, max_state=args.max_soup_state, primitive_lib=args.primitive_lib)
                if g.canonical_key not in local_seen:
                    local_seen.add(g.canonical_key)
                    out.append({
                        "genome_obj": g,
                        "stage": "soup",
                        "markov_round": 0,
                        "gen": -1,
                        "proposal_source": "soup",
                        "origin": "random_soup",
                        "parent_ids": [],
                        "root_founders": [g.canonical_key],
                        "fallback_mut": False,
                        "proposal_meta": {"lib": args.primitive_lib},
                    })
            print(f"[STAGE 1 — GIANT SOUP WAVE {wi + 1}/{args.soup_waves}] Screening {len(out)} blank-slate graphs (lib={args.primitive_lib})...", flush=True)
            return out

        screen_wave_and_promote_r1(tag, _build_soup, keep_frac=args.r0_keep_frac, include_audit=True)
        if (w_idx + 1) % max(1, args.r2_every_waves) == 0:
            promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=0)
        refresh_dashboard()

    promote_to_rung2("stage1_soup_final_r2", max_promote=args.r2_batch, markov_round=0)
    refresh_dashboard()

    # =========================================================================
    # STAGE 2: ITERATED CONNECTIVITY-CONDITIONED GRAPH MARKOV ROUNDS (80/20 Ctrl)
    # =========================================================================
    no_improve_streak = 0
    best_mk_r1_mean = -1.0
    best_mk_r2_best = -1.0
    for h_prev in run_state.get("markov_history", []):
        best_mk_r1_mean = max(best_mk_r1_mean, float(h_prev.get("markov_r1_mean", 0.0)))
        best_mk_r2_best = max(best_mk_r2_best, float(h_prev.get("markov_r2_best", 0.0)))
        no_improve_streak = int(h_prev.get("no_improve_streak", 0))

    for mk_round in range(1, args.max_markov_rounds + 1):
        if run_state.get("markov_stopped_reason"):
            break
        r_done_tag = f"markov_r{mk_round}_done"
        if r_done_tag in completed_phases:
            continue
        if deadline_stage2 is not None and mk_round >= 2 and time.monotonic() >= deadline_stage2:
            run_state["markov_stopped_reason"] = f"wall_clock_after_r{mk_round - 1}"
            _save_run_state(root, run_state, rng)
            print(f"[STAGE 2 BUDGET] Reached Stage-2 wall-clock share (62%) before Markov Round {mk_round}; advancing to Stage 3 Breeding!", flush=True)
            break

        # Fit or load connectivity-conditioned Graph Markov Model for this round
        mk_path = root / f"markov_r{mk_round}.json"
        if mk_path.exists():
            mk_model = read_json(mk_path)
        else:
            confirmed_so_far = _confirmed_r2_records_v8(rung2_rows, args.r2_seeds)
            mk_model = fit_markov_graph_model_v8(
                rung0_rows, rung1_rows, confirmed_so_far,
                primitive_lib=args.primitive_lib,
                exploration_floor=args.markov_floor,
                round_idx=mk_round,
            )
            write_json(mk_path, mk_model)
            print(
                f"[STAGE 2 — MARKOV ROUND {mk_round}/{args.max_markov_rounds}] Fitted markov_r{mk_round}.json on "
                f"{mk_model.get('n_graphs_fit', 0)} graphs ({mk_model.get('n_unique_roots', 0)} roots, "
                f"{mk_model.get('n_r1_fit', 0)} R1, {mk_model.get('n_r2_confirmed_fit', 0)} R2)!",
                flush=True,
            )

        for mw in range(args.markov_waves_per_round):
            tag = f"mk_r{mk_round}_w{mw}"
            if f"{tag}_r1" not in completed_phases and deadline_stage2 is not None and mw >= 1 and time.monotonic() >= deadline_stage2:
                print(f"[STAGE 2 BUDGET] Stopping Markov Round {mk_round} early at wave {mw}.", flush=True)
                break

            def _build_markov_wave(rk=mk_round, mwi=mw, mdl=mk_model):
                n_total = args.wave_size
                n_ctrl = max(2, int(round(n_total * 0.20)))
                n_mk = max(2, n_total - n_ctrl)
                n_exploit = n_mk // 2
                n_recomb = n_mk - n_exploit

                out = []
                local_seen = set(seen_r0)

                # 80% Markov proposals (half exploit T=0.75, half recombine T=1.15)
                for label_t, temp, target_n in (("t075", 0.75, n_exploit), ("t115", 1.15, n_recomb)):
                    added = 0
                    for _ in range(target_n * 10):
                        if added >= target_n:
                            break
                        g, pmeta = sample_from_markov_v8(
                            mdl, rng, temp=temp, max_state=args.max_soup_state, primitive_lib=args.primitive_lib
                        )
                        if g.canonical_key not in local_seen:
                            local_seen.add(g.canonical_key)
                            out.append({
                                "genome_obj": g,
                                "stage": "markov",
                                "markov_round": rk,
                                "gen": -1,
                                "proposal_source": f"markov_r{rk}",
                                "origin": f"markov_r{rk}:{label_t}",
                                "parent_ids": [],
                                "root_founders": [g.canonical_key],
                                "fallback_mut": False,
                                "proposal_meta": pmeta,
                            })
                            added += 1

                # 20% Independent Random Control arm (identical screening & evaluation!)
                c_added = 0
                for _ in range(n_ctrl * 10):
                    if c_added >= n_ctrl:
                        break
                    gc = sample_random_genesis_v8(rng, max_state=args.max_soup_state, primitive_lib=args.primitive_lib)
                    if gc.canonical_key not in local_seen:
                        local_seen.add(gc.canonical_key)
                        out.append({
                            "genome_obj": gc,
                            "stage": "markov",
                            "markov_round": rk,
                            "gen": -1,
                            "proposal_source": f"random_ctrl_r{rk}",
                            "origin": f"random_ctrl_r{rk}",
                            "parent_ids": [],
                            "root_founders": [gc.canonical_key],
                            "fallback_mut": False,
                            "proposal_meta": {"control": True, "lib": args.primitive_lib},
                        })
                        c_added += 1

                print(
                    f"[STAGE 2 — MARKOV R{rk} WAVE {mwi + 1}/{args.markov_waves_per_round}] "
                    f"Screening {len(out) - c_added} Markov + {c_added} Random Control graphs...",
                    flush=True,
                )
                return out

            screen_wave_and_promote_r1(tag, _build_markov_wave, keep_frac=args.r0_keep_frac, include_audit=True)
            if (mw + 1) % max(1, args.r2_every_waves) == 0:
                promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=mk_round)
            refresh_dashboard()

        promote_to_rung2(f"mk_r{mk_round}_final_r2", max_promote=args.r2_batch, markov_round=mk_round)

        # Evaluate round progress and check automatic plateau transition to Stage 3!
        summary = _summarize_markov_round(mk_round, rung0_rows, rung1_rows, rung2_rows, args.r2_seeds)
        if mk_round == 1:
            improved = True
            no_improve_streak = 0
            best_mk_r1_mean = summary["markov_r1_mean"]
            best_mk_r2_best = summary["markov_r2_best"]
        else:
            improved = (
                summary["markov_r1_mean"] >= best_mk_r1_mean + 0.002
                or summary["markov_r2_best"] >= best_mk_r2_best + 0.002
            )
            if improved:
                best_mk_r1_mean = max(best_mk_r1_mean, summary["markov_r1_mean"])
                best_mk_r2_best = max(best_mk_r2_best, summary["markov_r2_best"])
                no_improve_streak = 0
            else:
                no_improve_streak += 1

        summary["improved"] = bool(improved)
        summary["no_improve_streak"] = int(no_improve_streak)
        run_state["markov_history"] = [h for h in run_state["markov_history"] if int(h.get("round", -1)) != mk_round] + [summary]
        mark_done(r_done_tag)
        refresh_dashboard()

        print(
            f"[MARKOV R{mk_round} SUMMARY] Markov R1={100.0 * summary['markov_r1_mean']:.2f}% (best {100.0 * summary['markov_r1_best']:.2f}%) "
            f"vs Ctrl R1={100.0 * summary['ctrl_r1_mean']:.2f}% | R2 Best={100.0 * summary['markov_r2_best']:.2f}% | "
            f"improved={improved} streak={no_improve_streak}/{args.markov_patience}",
            flush=True,
        )
        if no_improve_streak >= args.markov_patience:
            run_state["markov_stopped_reason"] = f"plateau_after_r{mk_round}"
            _save_run_state(root, run_state, rng)
            print(f"[STAGE 2 -> STAGE 3] Markov plateaued for {no_improve_streak} consecutive rounds — launching Lineage-Speciated Breeding!", flush=True)
            break

    # =========================================================================
    # STAGE 3: LINEAGE-SPECIATED BREEDING (Hard Root-Founder Cap <= max_per_root)
    # =========================================================================
    for gen in range(args.evo_gens):
        tag = f"evo_g{gen}"
        if f"{tag}_r1" not in completed_phases and deadline_stage3 is not None and time.monotonic() >= deadline_stage3:
            print(f"[STAGE 3 BUDGET] Reached 86% of {args.hours:.2f}h at Stage-3 Gen {gen}; moving to Final R2 + Untouched TEST!", flush=True)
            break

        def _build_evo(g_idx=gen):
            parents = select_species_parents_v8(
                rung1_rows, rung2_rows, args.r2_seeds, rng, max_per_root=args.max_per_root
            )
            if not parents:
                fg = sample_random_genesis_v8(rng, max_state=args.max_soup_state, primitive_lib=args.primitive_lib)
                parents = [("fallback_soup", fg.canonical_key, [fg.canonical_key], fg)]

            n_pop = args.evo_pop
            n_imm = max(2, int(round(n_pop * 0.15)))
            n_cross = max(2, int(round(n_pop * 0.22))) if len(parents) >= 2 else 0
            n_mut = max(1, n_pop - n_imm - n_cross)

            out = []
            local_seen = set(seen_r0)
            for _ in range(n_mut * 6):
                if len(out) >= n_mut:
                    break
                niche_p, pid, p_roots, pg = rng.choice(parents)
                k_m = rng.choices((1, 2, 3), weights=(0.55, 0.30, 0.15), k=1)[0]
                child = mutate_genesis_v8(
                    pg, rng, n_muts=k_m, max_state=args.max_evo_state, primitive_lib=args.primitive_lib
                )
                if child.canonical_key not in local_seen:
                    local_seen.add(child.canonical_key)
                    out.append({
                        "genome_obj": child,
                        "stage": "evo",
                        "markov_round": 0,
                        "gen": g_idx,
                        "proposal_source": "evo_mut",
                        "origin": f"mut{k_m}:{niche_p}",
                        "parent_ids": [pid],
                        "root_founders": list(p_roots),
                        "fallback_mut": False,
                        "proposal_meta": {"k_mut": k_m},
                    })

            c_added = 0
            for _ in range(n_cross * 6):
                if c_added >= n_cross or len(parents) < 2:
                    break
                (na, pid_a, ra, pa), (nb, pid_b, rb, pb) = rng.sample(parents, 2)
                child, used_fb = crossover_genesis_v8(
                    pa, pb, rng, max_state=args.max_evo_state, primitive_lib=args.primitive_lib
                )
                if child.canonical_key not in local_seen:
                    local_seen.add(child.canonical_key)
                    comb_roots = sorted(set(ra) | set(rb)) if not used_fb else list(ra)
                    out.append({
                        "genome_obj": child,
                        "stage": "evo",
                        "markov_round": 0,
                        "gen": g_idx,
                        "proposal_source": "evo_cross_fb" if used_fb else "evo_cross",
                        "origin": f"cross:{na}x{nb}" if not used_fb else f"cross_fb:{na}",
                        "parent_ids": [pid_a, pid_b] if not used_fb else [pid_a],
                        "root_founders": comb_roots,
                        "fallback_mut": bool(used_fb),
                        "proposal_meta": {},
                    })
                    c_added += 1

            i_added = 0
            for _ in range(n_imm * 6):
                if i_added >= n_imm:
                    break
                imm = sample_random_genesis_v8(rng, max_state=args.max_soup_state, primitive_lib=args.primitive_lib)
                if imm.canonical_key not in local_seen:
                    local_seen.add(imm.canonical_key)
                    out.append({
                        "genome_obj": imm,
                        "stage": "evo",
                        "markov_round": 0,
                        "gen": g_idx,
                        "proposal_source": "evo_immigrant",
                        "origin": "immigrant",
                        "parent_ids": [],
                        "root_founders": [imm.canonical_key],
                        "fallback_mut": False,
                        "proposal_meta": {},
                    })
                    i_added += 1

            uniq_p_roots = len({rt for _, _, rts, _ in parents for rt in rts})
            print(
                f"[STAGE 3 — BREEDING GEN {g_idx + 1}/{args.evo_gens}] Screening {len(out)} offspring "
                f"(from {len(parents)} speciated parents spanning {uniq_p_roots} independent root founders)...",
                flush=True,
            )
            return out

        screen_wave_and_promote_r1(tag, _build_evo, keep_frac=0.25, include_audit=False)
        if (gen + 1) % max(1, args.r2_every_gens) == 0:
            promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=0)
        refresh_dashboard()

    promote_to_rung2("final_r2", max_promote=max(8, args.r2_batch), markov_round=0)
    refresh_dashboard()

    # =========================================================================
    # STAGE 4: FROZEN FINALIST MANIFEST + FRESH UNTOUCHED TEST (seed_offset=80000)
    # =========================================================================
    if args.confirm_seeds and args.confirm_top > 0 and "final_test" not in completed_phases:
        manifest_p = root / "final_manifest.json"
        if manifest_p.exists():
            manifest = read_json(manifest_p)
        else:
            confirmed_r2 = _confirmed_r2_records_v8(rung2_rows, args.r2_seeds)
            shortlist: list[dict] = []
            picked_ft: set[str] = set()
            covered_classes: set[str] = set()
            has_strict_1v = False

            n_merit = min(args.confirm_top, max(1, args.confirm_top // 2))
            for rec in confirmed_r2[:n_merit]:
                shortlist.append({**rec, "selection_role": "final_merit"})
                picked_ft.add(rec["id"])
                covered_classes.add(rec["anatomy_class"])
                has_strict_1v = has_strict_1v or bool(rec.get("is_strict_single_vector"))

            # Cover missing anatomy classes ordered by highest R2 score
            missing_reps = []
            for acls in ANATOMY_CLASSES_V8:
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
                    has_strict_1v = has_strict_1v or bool(rec.get("is_strict_single_vector"))

            # Dedicated strict_single_vector finalist slot if not yet represented!
            if not has_strict_1v and len(shortlist) < args.confirm_top:
                for rec in confirmed_r2:
                    if rec.get("is_strict_single_vector") and rec["id"] not in picked_ft:
                        shortlist.append({**rec, "selection_role": "final_strict_1vec"})
                        picked_ft.add(rec["id"])
                        break

            # Fill remaining slots strictly by merit
            for rec in confirmed_r2:
                if len(shortlist) >= args.confirm_top:
                    break
                if rec["id"] not in picked_ft:
                    shortlist.append({**rec, "selection_role": "final_merit"})
                    picked_ft.add(rec["id"])

            manifest = {
                "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
                "primitive_lib": args.primitive_lib,
                "confirm_seeds": list(args.confirm_seeds),
                "test_seed_offset": int(args.test_seed_offset),
                "confirm_top": int(args.confirm_top),
                "finalists": shortlist,
                "yardsticks": sorted(yardsticks.keys()),
            }
            write_json(manifest_p, manifest)

        ft_jobs = []
        t_off = int(manifest.get("test_seed_offset", args.test_seed_offset))
        for rec in manifest["finalists"]:
            g = GenesisGraphV8.from_dict(rec["genome"])
            for s_c in manifest["confirm_seeds"]:
                ft_jobs.append(_make_job_v8(
                    root, "final_test", g, 2, s_c, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage="final_test", markov_round=int(rec.get("markov_round", 0)), gen=int(rec.get("gen", -1)),
                    proposal_source=str(rec.get("proposal_source", "soup")), origin=str(rec.get("origin", "random_soup")),
                    parent_ids=rec.get("parent_ids", []), root_founders=rec.get("root_founders", [g.canonical_key]),
                    promo_role=rec.get("selection_role", "final_confirm"), final=True, test_seed_offset=t_off,
                ))
        for yname in manifest["yardsticks"]:
            yg = yardsticks[yname]
            for s_c in manifest["confirm_seeds"]:
                ft_jobs.append(_make_yardstick_job_v8(
                    root, "final_test", yname, yg, 2, s_c, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                    final=True, test_seed_offset=t_off,
                ))
        missing_ft = [j for j in ft_jobs if not Path(j["path"]).exists()]
        if missing_ft:
            print(
                f"[STAGE 4 — FRESH UNTOUCHED TEST] Evaluating {len(manifest['finalists'])} frozen finalists + "
                f"{len(manifest['yardsticks'])} yardsticks ({len(missing_ft)} runs, final=True, "
                f"test_seed_offset={t_off}, seeds={manifest['confirm_seeds']})...",
                flush=True,
            )
            dispatch_workers_v8(
                root, "final_test", missing_ft, n_gpus=args.gpus,
                streams_per_worker=args.r1_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
            )
        mark_done("final_test")

    run_state["all_done"] = True
    _save_run_state(root, run_state, rng)
    write_status_v8(root, "COMPLETED", phase="all_done", note="ALL DONE")
    try:
        from watch_evo_v8 import write_live_evo8
        print(write_live_evo8(root), flush=True)
    except Exception:
        pass
    print("ALL DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--primitive-lib", choices=["extended", "core"], default="extended", help="extended adds gated_add + convex_lerp; core is exact Evo7 25-op control")
    ap.add_argument("--arena-mix", choices=["v5_reasoning", "v4_extended"], default="v5_reasoning")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--r0-streams", type=int, default=12)
    ap.add_argument("--r1-streams", type=int, default=8)
    ap.add_argument("--wave-size", type=int, default=48)
    ap.add_argument("--soup-waves", type=int, default=104, help="Stage 1 Giant Soup waves (104x48 = 4,992 blank-slate graphs)")
    ap.add_argument("--max-markov-rounds", type=int, default=4, help="Stage 2 max iterated Graph Markov rounds")
    ap.add_argument("--markov-waves-per-round", type=int, default=24, help="Stage 2 waves per Markov round (24x48 = 1,152 graphs, 80% Markov / 20% Ctrl)")
    ap.add_argument("--markov-patience", type=int, default=2, help="Consecutive non-improving Markov rounds before advancing to Stage 3")
    ap.add_argument("--markov-floor", type=float, default=0.20, help="Uniform exploration floor in Markov conditional tables")
    ap.add_argument("--evo-pop", type=int, default=48, help="Stage 3 offspring per generation")
    ap.add_argument("--evo-gens", type=int, default=40, help="Stage 3 lineage-speciated breeding generations")
    ap.add_argument("--max-per-root", type=int, default=2, help="Hard cap on parent niches sharing any single root founder")
    ap.add_argument("--hours", type=float, default=16.0, help="Total wall-clock budget in hours (0 = run all stages completely)")
    ap.add_argument("--r0-steps", type=int, default=150)
    ap.add_argument("--r1-steps", type=int, default=500)
    ap.add_argument("--r2-steps", type=int, default=2000)
    ap.add_argument("--r0-keep-frac", type=float, default=0.20)
    ap.add_argument("--r2-every-waves", type=int, default=8)
    ap.add_argument("--r2-every-gens", type=int, default=3)
    ap.add_argument("--r2-batch", type=int, default=6)
    ap.add_argument("--confirm-top", type=int, default=10)
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[2401, 2402])
    ap.add_argument("--test-seed-offset", type=int, default=80000, help="Disjoint task-seed offset for untouched Evo8 final=True TEST split")
    ap.add_argument("--worker-stall-sec", type=float, default=900.0, help="Kill & retry worker wave if zero files written for N seconds")
    ap.add_argument("--max-soup-state", type=int, default=2048)
    ap.add_argument("--max-evo-state", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--r0-seed", type=int, default=2201)
    ap.add_argument("--r1-seed", type=int, default=2201)
    ap.add_argument("--r2-seeds", type=int, nargs="+", default=[2201, 2202])
    ap.add_argument("--rng", type=int, default=8001)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_status_v8(root, "RUNNING", phase="init", note="starting Evo8 Giant Soup -> Graph Markov -> Speciated Breeding")
    try:
        run_evo8(args, root)
        write_status_v8(root, "COMPLETED", phase="all_done", note="ALL DONE")
    except SystemExit:
        raise
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-4:]
        append_error_log_v8(root, f"ORCHESTRATOR_CRASH: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        write_status_v8(root, "CRASHED", phase="orchestrator_error", note=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
