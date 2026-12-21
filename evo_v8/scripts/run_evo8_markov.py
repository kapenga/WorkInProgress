"""HilbertDelta Evolution v8 (v2 Audited) — Giant Primordial Soup -> Iterated Graph Markov -> Speciated Breeding.

Three-stage zero-template architecture discovery pipeline incorporating all Astra Evo8 audit fixes:
  - Stage 1 (Giant Pure Primordial Soup):
      Samples ~5,000 independent zero-prior temporal graphs (`extended` default with `gated_add` &
      `convex_lerp`, or `core` 25-op control). Sharp 3-point early cutoff (Step 0 / Step 40 / Step 90).
  - Stage 2 (Iterated Connectivity-Conditioned Graph Markov Rounds with Matched Controls):
      Fits BOTH the learned Graph Markov Model (`markov_rK.json`, strictly within-cohort lift, operative
      backward feedback, exact water-filling family cap) AND a matched shuffled-score control
      (`markov_shuf_rK.json`, identical skeleton prior & temperature, zero learned signal!).
      Each wave evaluates 3 arms: Learned Markov (70%), Matched Shuffled Control (15%), and Original
      Random Control (15%) with SEPARATE per-arm R0->R1 quotas and EQUAL-SIZE preselected R2 audit
      panels chosen BEFORE merit ranking!
  - Stage 3 (Lineage-Speciated Breeding):
      Comparable-cohort parent selection with HARD root-founder cap (<= 2 niches/root) + `copy_subgraph`
      + `wire_full_ternary` + full provenance (`parent_ids`, `root_founders`, `fallback_mut`).
  - Stage 4 (Fresh Untouched Final TEST):
      Frozen `final_manifest.json` evaluated on a disjoint `final=True` split (`test_seed_offset=80000`).
  - Bit-for-Bit Deterministic Crash Recovery:
      Persists exact ordered job manifests AND post-selection RNG state BEFORE every R0, R1, R2, and
      Final TEST dispatch, plus cumulative elapsed time and stage-closure flags. Interrupting at ANY
      single file yields 100% identical R0/R1/R2/Finalist IDs vs an uninterrupted run!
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
from evo_v8_markov import (
    fit_markov_graph_model_v8,
    fit_shuffled_markov_model_v8,
    sample_from_markov_v8,
)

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
        "audit_panel": bool(job.get("audit_panel", False)),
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
        "seconds": 0.0,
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
    audit_panel: bool = False,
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
        "promo_role": promo_role,
        "audit_panel": bool(audit_panel),
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": eval_n,
        "arena_mix": arena_mix,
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
        "promo_role": yname,
        "audit_panel": False,
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": eval_n,
        "arena_mix": arena_mix,
        "save_ckpt": None,
        "stream_cache_dir": str(root / "stream_cache"),
        "path": str(root / subdir / f"{prefix}_{yname}_s{seed}.json"),
    }


def _confirmed_r2_records_v8(rung2_rows: list[dict], req_seeds: list[int]) -> list[dict]:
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
        vals = [by_s[s] for s in sorted(by_s.keys())]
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
            "audit_panel": bool(rep.get("audit_panel", False)),
            "seconds": float(sum(float(x.get("seconds", 0.0)) for x in vals)),
        })
    out.sort(key=lambda x: (-x["raw_overall"], x["val_bpt"], x["id"]))
    return out


def select_species_parents_v8(
    rung1_rows: list[dict],
    rung2_rows: list[dict],
    req_r2_seeds: list[int],
    rng: random.Random,
    max_per_root: int = 2,
) -> list[tuple[str, str, list[str], GenesisGraphV8]]:
    """Lineage-speciated comparable-cohort parent selector with HARD cap <= max_per_root niches per root founder."""
    r2_elites = _confirmed_r2_records_v8(rung2_rows, req_r2_seeds)

    r1_pool: list[dict] = []
    seen_r1: set[str] = set()
    for r in sorted(rung1_rows, key=lambda x: x["id"]):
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
        ranked = sorted(pool, key=lambda x: (kfn(x), x["id"]))
        chosen_primary = None
        for c in ranked:
            if _can_pick(c, enforce_cap=True):
                chosen_primary = c
                break
        if chosen_primary is None and not parents:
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
            [x for x in r1_pool if x.get("anatomy", {}).get("has_full_ternary_gate_in_cycle") or x.get("anatomy", {}).get("has_mul_in_cycle")],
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


def _serialize_rng(rng: random.Random) -> list:
    ver, internal, gauss = rng.getstate()
    return [int(ver), list(internal), gauss]


def _restore_rng(rng: random.Random, rs) -> None:
    if isinstance(rs, list) and len(rs) == 3:
        rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))


def _load_census_only(census_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Load ONLY completed-phase rows from `genesis_census.jsonl` in exact manifest order!
    (Partial files from an interrupted phase are ingested deterministically when that phase's manifest replays!)"""
    r0_rows: list[dict] = []
    r1_rows: list[dict] = []
    r2_rows: list[dict] = []
    seen_r0: set[str] = set()
    seen_r1: set[str] = set()
    seen_r2: set[str] = set()

    if census_path.exists():
        for ln in census_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rg = int(row.get("rung", 0))
            if rg == 0 and row["id"] not in seen_r0:
                seen_r0.add(row["id"])
                r0_rows.append(row)
            elif rg == 1 and row["id"] not in seen_r1:
                seen_r1.add(row["id"])
                r1_rows.append(row)
            elif rg == 2 and not row.get("final", False):
                k2 = f"{row['id']}_{row['seed']}"
                if k2 not in seen_r2:
                    seen_r2.add(k2)
                    r2_rows.append(row)
    return r0_rows, r1_rows, r2_rows


def _save_run_state(root: Path, st: dict, rng: random.Random, base_elapsed: float, t_session: float) -> None:
    st_out = dict(st)
    st_out["rng_state"] = _serialize_rng(rng)
    st_out["elapsed_seconds"] = round(float(base_elapsed + max(0.0, time.monotonic() - t_session)), 2)
    st_out["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    write_json(root / "run_state.json", st_out)


def _load_run_state(root: Path, default_seed: int) -> tuple[dict, random.Random]:
    rng = random.Random(default_seed)
    p = root / "run_state.json"
    if not p.exists():
        return {
            "completed_phases": [],
            "planned_r0": {},
            "planned_r1": {},
            "planned_r2": {},
            "preselected_audit_ids": {},  # markov_round -> {arm: [id, ...]}
            "stage_closed": {"stage1": False, "stage2": False, "stage3": False},
            "elapsed_seconds": 0.0,
            "markov_history": [],
            "markov_best_audit": -1.0,
            "markov_best_r2_best": -1.0,
            "markov_no_improve_streak": 0,
            "markov_stopped_reason": None,
            "all_done": False,
        }, rng
    st = read_json(p)
    _restore_rng(rng, st.get("rng_state"))
    st.setdefault("completed_phases", [])
    st.setdefault("planned_r0", {})
    st.setdefault("planned_r1", {})
    st.setdefault("planned_r2", {})
    st.setdefault("preselected_audit_ids", {})
    st.setdefault("stage_closed", {"stage1": False, "stage2": False, "stage3": False})
    st.setdefault("elapsed_seconds", 0.0)
    st.setdefault("markov_history", [])
    st.setdefault("markov_best_audit", -1.0)
    st.setdefault("markov_best_r2_best", -1.0)
    st.setdefault("markov_no_improve_streak", 0)
    st.setdefault("markov_stopped_reason", None)
    st.setdefault("all_done", False)
    return st, rng


def _row_allocated_gpu_sec(r: dict) -> float:
    if "allocated_gpu_seconds" in r and r["allocated_gpu_seconds"] is not None:
        return float(r["allocated_gpu_seconds"])
    sec = float(r.get("seconds", 0.0))
    ws = max(1, int(r.get("wave_slots", 1)))
    return sec / float(ws)


def _arm_stats(
    arm_source: str,
    audit_ids: set[str],
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    r2_confirmed: list[dict],
    rung2_raw: list[dict],
) -> dict:
    r0_arm = [r for r in rung0_rows if r.get("proposal_source") == arm_source]
    r1_arm = [r for r in rung1_rows if r.get("proposal_source") == arm_source]
    r1_ok = [r for r in r1_arm if r.get("stable")]
    r2_arm = [r for r in r2_confirmed if r.get("proposal_source") == arm_source]
    r2_raw_arm = [r for r in rung2_raw if r.get("proposal_source") == arm_source and not r.get("final", False)]

    # Strictly preselected independent audit panel stats across ALL rungs (R0, R1, R2)!
    r0_aud = [r for r in r0_arm if r["id"] in audit_ids]
    r1_aud_all = [r for r in r1_arm if r["id"] in audit_ids]
    r1_aud = [r for r in r1_ok if r["id"] in audit_ids]
    r2_aud = [r for r in r2_arm if r["id"] in audit_ids]
    r2_raw_aud = [r for r in r2_raw_arm if r["id"] in audit_ids]

    r0_aud_fail_ids = {r["id"] for r in r0_aud if not r.get("stable")}
    r1_aud_fail_ids = {r["id"] for r in r1_aud_all if not r.get("stable")} - r0_aud_fail_ids
    r2_aud_fail_ids = {r["id"] for r in r2_raw_aud if not r.get("stable")} - r0_aud_fail_ids - r1_aud_fail_ids
    tot_aud_failed = len(r0_aud_fail_ids | r1_aud_fail_ids | r2_aud_fail_ids)

    exit_reasons: Counter = Counter()
    for r in r0_aud:
        if not r.get("stable"):
            exit_reasons[f"R0:{r.get('abort_reason', 'fail')}"] += 1
    for r in r1_aud_all:
        if not r.get("stable"):
            exit_reasons[f"R1:{r.get('abort_reason', 'fail')}"] += 1
    for r in r2_raw_aud:
        if not r.get("stable"):
            exit_reasons[f"R2:{r.get('abort_reason', 'fail')}"] += 1

    n_r0 = len(r0_arm)
    r0_cred = (sum(1 for r in r0_arm if r.get("stable") and r.get("val_bpt", 99.0) < 9.0) / n_r0) if n_r0 > 0 else None
    # Use shared-wave allocated GPU seconds across ALL rows (including failed R0/R1/R2 work!)
    est_gpu_sec = (
        sum(_row_allocated_gpu_sec(r) for r in r0_arm)
        + sum(_row_allocated_gpu_sec(r) for r in r1_arm)
        + sum(_row_allocated_gpu_sec(r) for r in r2_raw_arm)
    )

    def _mean_or_none(xs: list[float]) -> float | None:
        return round(float(statistics.mean(xs)), 5) if xs else None

    def _sem_or_none(xs: list[float]) -> float | None:
        return round(float(statistics.stdev(xs) / math.sqrt(len(xs))), 5) if len(xs) >= 2 else None

    def _max_or_none(xs: list[float]) -> float | None:
        return round(float(max(xs)), 5) if xs else None

    n_plan = len(audit_ids)
    return {
        "n_r0": n_r0,
        "r0_cred": round(r0_cred, 4) if r0_cred is not None else None,
        "n_r1_ok": len(r1_ok),
        "r1_mean": _mean_or_none([r["rung1_mean"] for r in r1_ok]),
        "r1_best": _max_or_none([r["rung1_mean"] for r in r1_ok]),
        "n_audit_planned": n_plan,
        "n_r0_audit_failed": len(r0_aud_fail_ids),
        "n_r1_audit_failed": len(r1_aud_fail_ids),
        "n_r1_audit_ok": len(r1_aud),
        "r1_audit_mean": _mean_or_none([r["rung1_mean"] for r in r1_aud]),
        "r1_audit_sem": _sem_or_none([r["rung1_mean"] for r in r1_aud]),
        "n_r2_ok": len(r2_arm),
        "r2_best": _max_or_none([r["raw_overall"] for r in r2_arm]),
        "n_r2_audit_ok": len(r2_aud),
        "n_r2_audit_failed": len(r2_aud_fail_ids),
        "n_audit_failed_total": tot_aud_failed,
        "audit_exit_reasons": dict(exit_reasons),
        "r2_audit_mean": _mean_or_none([r["raw_overall"] for r in r2_aud]),
        "r2_audit_sem": _sem_or_none([r["raw_overall"] for r in r2_aud]),
        "r2_audit_yield_gt35_of_planned": round(sum(1 for r in r2_aud if r["raw_overall"] >= 0.35) / n_plan, 4) if n_plan > 0 else None,
        "r2_yield_gt35": sum(1 for r in r2_arm if r["raw_overall"] >= 0.35),
        "est_gpu_seconds": round(float(est_gpu_sec), 2),
        "gpu_seconds": round(float(est_gpu_sec), 2),
        "unique_roots_r1": len({str(rt) for r in r1_ok for rt in (r.get("root_founders") or [r["id"]])}),
    }


def _summarize_markov_round_v8(
    round_idx: int,
    audit_by_arm: dict[str, list[str]],
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_rows: list[dict],
    req_r2_seeds: list[int],
) -> dict:
    r2_conf = _confirmed_r2_records_v8(rung2_rows, req_r2_seeds)
    arms = {}
    for key, src in (
        ("markov", f"markov_r{round_idx}"),
        ("shuf_ctrl", f"markov_shuf_r{round_idx}"),
        ("random_ctrl", f"random_ctrl_r{round_idx}"),
    ):
        arms[key] = _arm_stats(src, set(audit_by_arm.get(src, [])), rung0_rows, rung1_rows, r2_conf, rung2_rows)
    return {
        "round": int(round_idx),
        "arms": arms,
        "exploratory_audit": bool(arms["markov"]["n_r2_audit_ok"] < 6),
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

    t_session = time.monotonic()
    base_elapsed = float(run_state.get("elapsed_seconds", 0.0))
    total_budget_s = (args.hours * 3600.0) if args.hours > 0 else None

    def elapsed_total() -> float:
        return base_elapsed + max(0.0, time.monotonic() - t_session)

    def budget_exceeded(frac: float) -> bool:
        return total_budget_s is not None and elapsed_total() >= total_budget_s * frac

    # Strict config validation on resume (checks ALL training, batch, seed & eval settings!)
    cfg_p = root / "config.json"
    cfg_payload = {
        "evo_version": "evo8_v2_1_audited",
        "rng": int(args.rng),
        "primitive_lib": args.primitive_lib,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": args.arena_mix,
        "r0_steps": int(args.r0_steps),
        "r1_steps": int(args.r1_steps),
        "r2_steps": int(args.r2_steps),
        "r0_keep_frac": float(args.r0_keep_frac),
        "r2_every_waves": int(args.r2_every_waves),
        "r2_every_gens": int(args.r2_every_gens),
        "r2_batch": int(args.r2_batch),
        "batch_size": int(args.batch_size),
        "eval_n": args.eval_n,
        "r0_seed": int(args.r0_seed),
        "r1_seed": int(args.r1_seed),
        "r2_seeds": list(args.r2_seeds),
        "confirm_seeds": list(args.confirm_seeds),
        "confirm_top": int(args.confirm_top),
        "test_seed_offset": int(args.test_seed_offset),
        "axis_task_counts": {k: len(v) for k, v in AXES_V5.items()},
        "soup_waves": int(args.soup_waves),
        "wave_size": int(args.wave_size),
        "max_markov_rounds": int(args.max_markov_rounds),
        "markov_waves_per_round": int(args.markov_waves_per_round),
        "markov_patience": int(args.markov_patience),
        "markov_floor": float(args.markov_floor),
        "audit_per_arm": int(args.audit_per_arm),
        "evo_gens": int(args.evo_gens),
        "evo_pop": int(args.evo_pop),
        "max_per_root_niches": int(args.max_per_root),
        "max_soup_state": int(args.max_soup_state),
        "max_evo_state": int(args.max_evo_state),
    }
    strict_keys = (
        "evo_version", "rng", "primitive_lib", "arena_mix",
        "r0_steps", "r1_steps", "r2_steps", "r0_keep_frac",
        "r2_every_waves", "r2_every_gens", "r2_batch",
        "batch_size", "eval_n", "r0_seed", "r1_seed", "r2_seeds",
        "confirm_seeds", "confirm_top", "test_seed_offset",
        "wave_size", "soup_waves", "max_markov_rounds", "markov_waves_per_round",
        "markov_patience", "markov_floor", "audit_per_arm",
        "evo_gens", "evo_pop", "max_per_root_niches",
    )
    if cfg_p.exists():
        old_cfg = read_json(cfg_p)
        for k in strict_keys:
            if k in old_cfg and old_cfg[k] != cfg_payload[k]:
                raise ValueError(f"Incompatible resume config for '{k}': existing={old_cfg[k]} vs new={cfg_payload[k]}")
    else:
        write_json(cfg_p, cfg_payload)

    stream_cache = root / "stream_cache"
    build_or_load_stream_v5(stream_cache, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    build_or_load_stream_v5(stream_cache, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)
    for s2 in sorted(set(args.r2_seeds) | set(args.confirm_seeds)):
        build_or_load_stream_v5(stream_cache, seed=s2, steps=args.r2_steps, batch_size=args.batch_size, arena_mix=args.arena_mix)

    completed_phases: set[str] = set(run_state["completed_phases"])

    def persist_state() -> None:
        _save_run_state(root, run_state, rng, base_elapsed, t_session)

    def mark_done(phase_name: str) -> None:
        if phase_name not in completed_phases:
            completed_phases.add(phase_name)
            run_state["completed_phases"] = sorted(completed_phases)
        persist_state()

    def refresh_dashboard() -> None:
        try:
            from watch_evo_v8 import write_live_evo8
            write_live_evo8(root)
        except Exception as exc:
            print(f"[WARN] watch_evo_v8 render error: {exc}", flush=True)

    # 0. Read-Only Reference Yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle) — NEVER bred or fit!
    yardsticks = build_reference_yardsticks_v8()
    if "yardsticks" not in completed_phases:
        y_jobs = []
        for yname, yg in sorted(yardsticks.items()):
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

    # Load ONLY completed-phase rows from census in exact deterministic manifest order!
    census_path = root / "genesis_census.jsonl"
    rung0_rows, rung1_rows, rung2_rows = _load_census_only(census_path)
    seen_r0: set[str] = {r["id"] for r in rung0_rows}
    seen_r1: set[str] = {r["id"] for r in rung1_rows}
    seen_r2: set[str] = {f"{r['id']}_{r['seed']}" for r in rung2_rows}

    def _ingest_manifest_rows(jobs: list[dict], rung: int) -> list[dict]:
        ingested: list[dict] = []
        for j in jobs:
            jp = Path(j["path"])
            if not jp.exists():
                continue
            row = read_json(jp)
            ingested.append(row)
            if rung == 0:
                if row["id"] not in seen_r0:
                    seen_r0.add(row["id"])
                    append_jsonl(census_path, row)
                    rung0_rows.append(row)
            elif rung == 1:
                if row["id"] not in seen_r1:
                    seen_r1.add(row["id"])
                    append_jsonl(census_path, row)
                    rung1_rows.append(row)
            else:
                k2 = f"{row['id']}_{row['seed']}"
                if k2 not in seen_r2:
                    seen_r2.add(k2)
                    append_jsonl(census_path, row)
                    rung2_rows.append(row)
        return ingested

    def promote_to_rung2(tag_r2: str, max_promote: int = 6, markov_round: int = 0) -> None:
        """Deterministic manifest-first Rung-2 promotion:
        Saves EXACT ordered jobs + post-selection RNG BEFORE dispatch so an interruption at ANY job
        produces 100% bit-for-bit identical promotions vs an uninterrupted run!"""
        if tag_r2 in completed_phases:
            return

        if tag_r2 in run_state["planned_r2"]:
            plan = run_state["planned_r2"][tag_r2]
            r2_jobs = plan["jobs"]
            _restore_rng(rng, plan["post_rng"])
        else:
            stable_r1 = [r for r in rung1_rows if r.get("kind") == "genesis_v8" and r.get("stable")]
            r2_jobs = []
            if stable_r1:
                r2_seeds_by_id: dict[str, set[int]] = defaultdict(set)
                r2_rep_by_id: dict[str, dict] = {}
                for r in rung2_rows:
                    if r.get("kind") == "genesis_v8" and not r.get("final", False):
                        r2_seeds_by_id[r["id"]].add(int(r["seed"]))
                        r2_rep_by_id[r["id"]] = r

                # 1. Repair any incomplete seed pairs from earlier phases
                for cid in sorted(r2_seeds_by_id.keys()):
                    sset = r2_seeds_by_id[cid]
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
                                audit_panel=bool(rep.get("audit_panel", False)),
                            ))

                confirmed_so_far = _confirmed_r2_records_v8(rung2_rows, args.r2_seeds)
                r2_cls_counts: Counter = Counter(r["anatomy_class"] for r in confirmed_so_far)
                picked: set[str] = set(r2_rep_by_id.keys())
                cands: list[tuple[dict, str, bool]] = []

                # 2. First, ALWAYS advance any preselected Stage-2 independent audit panel IDs (equal across all 3 arms!)
                if markov_round > 0:
                    aud_map = run_state["preselected_audit_ids"].get(str(markov_round), {})
                    aud_set = {aid for ids in aud_map.values() for aid in ids}
                    for r in sorted(stable_r1, key=lambda x: x["id"]):
                        if r["id"] in aud_set and r["id"] not in picked:
                            picked.add(r["id"])
                            cands.append((r, f"r2_audit_panel:{r.get('proposal_source', '?')}", True))
                            r2_cls_counts[r.get("anatomy_class", "?")] += 1

                # Merit & deficit slots (counted independently of preselected audit panels!)
                merit_added = 0

                def pick(pool: list[dict], kfn, role: str) -> bool:
                    nonlocal merit_added
                    for r in sorted(pool, key=lambda x: (kfn(x), x["id"])):
                        if r["id"] not in picked and merit_added < max_promote:
                            picked.add(r["id"])
                            cands.append((r, role, False))
                            merit_added += 1
                            r2_cls_counts[r.get("anatomy_class", "?")] += 1
                            return True
                    return False

                pick(stable_r1, lambda r: -r.get("rung1_mean", 0.0), "r2_top_r1")
                pick(stable_r1, lambda r: r.get("val_bpt", 99.0), "r2_top_bpt")
                pick(stable_r1, lambda r: -statistics.mean([r.get("task_accuracy", {}).get(k, 0.0) for k in ("bool_xor", "hidden_op", "expr_eval")]), "r2_top_reason")

                strict_pool = [r for r in stable_r1 if r.get("anatomy", {}).get("is_strict_single_vector") and r["id"] not in picked]
                if strict_pool and merit_added < max_promote:
                    pick(strict_pool, lambda r: (-r.get("rung1_mean", 0.0), r.get("val_bpt", 99.0)), "r2_strict_1vec")

                if markov_round == 0:
                    unpicked_all = sorted([r for r in stable_r1 if r["id"] not in picked], key=lambda x: x["id"])
                    if unpicked_all and merit_added < max_promote:
                        aud = rng.choice(unpicked_all)
                        picked.add(aud["id"])
                        cands.append((aud, "r2_uniform_audit", True))
                        merit_added += 1
                        r2_cls_counts[aud.get("anatomy_class", "?")] += 1

                while merit_added < max_promote:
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

                for r, role, is_aud in cands:
                    g = GenesisGraphV8.from_dict(r["genome"])
                    for si, s2 in enumerate(args.r2_seeds):
                        ckp = str(root / "checkpoints" / f"{g.canonical_key}_s{s2}.pt") if si == 0 else None
                        r2_jobs.append(_make_job_v8(
                            root, "rung2", g, 2, s2, args.r2_steps, args.batch_size, args.arena_mix, args.eval_n,
                            stage=str(r.get("stage", "soup")), markov_round=int(r.get("markov_round", 0)),
                            gen=int(r.get("gen", -1)), proposal_source=str(r.get("proposal_source", "soup")),
                            origin=str(r.get("origin", "random_soup")), parent_ids=r.get("parent_ids", []),
                            root_founders=r.get("root_founders", [g.canonical_key]), fallback_mut=bool(r.get("fallback_mut", False)),
                            proposal_meta=r.get("proposal_meta", {}), promo_role=role,
                            audit_panel=bool(is_aud or r.get("audit_panel", False)), save_ckpt=ckp,
                        ))

            # Freeze R2 manifest + post-selection RNG BEFORE launching any worker!
            run_state["planned_r2"][tag_r2] = {"jobs": r2_jobs, "post_rng": _serialize_rng(rng)}
            persist_state()

        missing_r2 = [j for j in r2_jobs if not Path(j["path"]).exists()]
        if missing_r2:
            print(f"[{tag_r2}] Running {len(missing_r2)} Rung-2 jobs ({args.r2_steps} steps)...", flush=True)
            dispatch_workers_v8(
                root, tag_r2, missing_r2, n_gpus=args.gpus,
                streams_per_worker=args.r1_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
            )
        _ingest_manifest_rows(r2_jobs, rung=2)
        mark_done(tag_r2)

    def screen_wave_and_promote_r1(
        tag: str,
        build_specs_fn,
        keep_frac: float,
        include_audit: bool,
        stratify_r1_by_source: bool = False,
        markov_round: int = 0,
    ) -> None:
        if f"{tag}_r1" in completed_phases:
            return

        # --- RUNG 0 (Deterministic manifest + post-RNG saved BEFORE launch!) ---
        if tag in run_state["planned_r0"]:
            plan0 = run_state["planned_r0"][tag]
            r0_jobs = plan0["jobs"]
            if f"{tag}_r0" not in completed_phases:
                _restore_rng(rng, plan0["post_rng"])
        else:
            batch_specs = build_specs_fn()
            # Preselect equal-size independent audit panel BEFORE R0/R1 merit ranking in Stage 2!
            if markov_round > 0 and args.audit_per_arm > 0:
                aud_map = run_state["preselected_audit_ids"].setdefault(str(markov_round), {})
                by_src: dict[str, list[dict]] = defaultdict(list)
                for sp in batch_specs:
                    by_src[sp["proposal_source"]].append(sp)
                for src in sorted(by_src.keys()):
                    existing_aud = aud_map.setdefault(src, [])
                    need = max(0, int(args.audit_per_arm) - len(existing_aud))
                    if need > 0:
                        # Spread preselection across waves (~1-2 per wave until audit_per_arm reached)
                        take_now = min(need, max(1, math.ceil(args.audit_per_arm / max(1, args.markov_waves_per_round))))
                        cands_sp = [sp for sp in by_src[src] if sp["genome_obj"].canonical_key not in existing_aud]
                        if cands_sp:
                            chosen_aud = rng.sample(cands_sp, k=min(take_now, len(cands_sp)))
                            for sp in chosen_aud:
                                sp["audit_panel"] = True
                                existing_aud.append(sp["genome_obj"].canonical_key)

            r0_jobs = [
                _make_job_v8(
                    root, "rung0", x["genome_obj"], 0, args.r0_seed, args.r0_steps, args.batch_size, args.arena_mix, args.eval_n,
                    stage=x["stage"], markov_round=int(x.get("markov_round", 0)), gen=int(x.get("gen", -1)),
                    proposal_source=x["proposal_source"], origin=x["origin"],
                    parent_ids=x.get("parent_ids", []), root_founders=x.get("root_founders", [x["genome_obj"].canonical_key]),
                    fallback_mut=bool(x.get("fallback_mut", False)), proposal_meta=x.get("proposal_meta", {}),
                    promo_role=x["proposal_source"], audit_panel=bool(x.get("audit_panel", False)),
                )
                for x in batch_specs
            ]
            run_state["planned_r0"][tag] = {"jobs": r0_jobs, "post_rng": _serialize_rng(rng)}
            persist_state()

        if f"{tag}_r0" not in completed_phases:
            missing_r0 = [j for j in r0_jobs if not Path(j["path"]).exists()]
            if missing_r0:
                dispatch_workers_v8(
                    root, f"{tag}_r0", missing_r0, n_gpus=args.gpus,
                    streams_per_worker=args.r0_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
                )
            _ingest_manifest_rows(r0_jobs, rung=0)
            mark_done(f"{tag}_r0")

        # --- RUNG 1 (Deterministic manifest + post-RNG saved BEFORE launch!) ---
        if tag in run_state["planned_r1"]:
            plan1 = run_state["planned_r1"][tag]
            r1_jobs = plan1["jobs"]
            _restore_rng(rng, plan1["post_rng"])
        else:
            wave_r0: list[dict] = [read_json(Path(j["path"])) for j in r0_jobs if Path(j["path"]).exists()]
            chosen: list[tuple[dict, str]] = []
            chosen_ids: set[str] = set()

            # 1. Always carry preselected independent audit-panel IDs to R1 (if numerically safe!)
            for r in wave_r0:
                if r.get("audit_panel") and r.get("stable") and r["id"] not in seen_r1 and r["id"] not in chosen_ids:
                    chosen_ids.add(r["id"])
                    chosen.append((r, f"r1_audit_panel:{r.get('proposal_source', '?')}"))

            # 2. Separate per-arm R0->R1 quotas in Stage 2 (prevents one arm crowding out another!)
            def _select_r1_from_pool(pool_w: list[dict], kf: float, do_audit: bool) -> None:
                stable_w = [r for r in pool_w if r.get("stable") and r.get("val_bpt", 99.0) < 5.85]
                if not stable_w:
                    return
                n_keep = max(1, int(round(len(pool_w) * kf))) if stratify_r1_by_source else max(2, int(round(len(pool_w) * kf)))
                for r in sorted(stable_w, key=lambda x: (x["val_bpt"], x["id"]))[:n_keep]:
                    if r["id"] not in seen_r1 and r["id"] not in chosen_ids:
                        chosen_ids.add(r["id"])
                        chosen.append((r, "rung0_bpt"))
                n_slope = 1 if stratify_r1_by_source else 2
                for r in sorted([x for x in stable_w if x["id"] not in chosen_ids and x["id"] not in seen_r1], key=lambda x: (-x.get("slope", 0.0), x["id"]))[:n_slope]:
                    chosen_ids.add(r["id"])
                    chosen.append((r, "rung0_slope"))
                if do_audit:
                    below = sorted([x for x in stable_w if x["id"] not in chosen_ids and x["id"] not in seen_r1], key=lambda x: x["id"])
                    rng.shuffle(below)
                    n_aud = max(1, int(round(len(pool_w) * 0.05))) if below else 0
                    for r in below[:n_aud]:
                        chosen_ids.add(r["id"])
                        chosen.append((r, "random_cutoff_audit"))

            if stratify_r1_by_source:
                by_src_r0: dict[str, list[dict]] = defaultdict(list)
                for r in wave_r0:
                    by_src_r0[str(r.get("proposal_source", "soup"))].append(r)
                for src in sorted(by_src_r0.keys()):
                    _select_r1_from_pool(by_src_r0[src], keep_frac, include_audit)
            else:
                _select_r1_from_pool(wave_r0, keep_frac, include_audit)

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
                    audit_panel=bool(r.get("audit_panel", False)),
                ))
            run_state["planned_r1"][tag] = {"jobs": r1_jobs, "post_rng": _serialize_rng(rng)}
            persist_state()

        if r1_jobs:
            missing_r1 = [j for j in r1_jobs if not Path(j["path"]).exists()]
            if missing_r1:
                dispatch_workers_v8(
                    root, f"{tag}_r1", missing_r1, n_gpus=args.gpus,
                    streams_per_worker=args.r1_streams, cpu=args.cpu, worker_stall_sec=args.worker_stall_sec,
                )
            _ingest_manifest_rows(r1_jobs, rung=1)
        mark_done(f"{tag}_r1")

    # =========================================================================
    # STAGE 1: GIANT PURE PRIMORDIAL SOUP (Zero Breeding, Pure Exploration)
    # =========================================================================
    if not run_state["stage_closed"].get("stage1", False):
        for w_idx in range(args.soup_waves):
            tag = f"soup_w{w_idx}"
            if f"{tag}_r1" not in completed_phases and w_idx >= 2 and budget_exceeded(0.30):
                print(f"[STAGE 1 BUDGET] Reached cumulative 30% budget at soup wave {w_idx}; closing Stage 1 -> Stage 2!", flush=True)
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
                            "audit_panel": False,
                        })
                print(f"[STAGE 1 — GIANT SOUP WAVE {wi + 1}/{args.soup_waves}] Screening {len(out)} blank-slate graphs (lib={args.primitive_lib})...", flush=True)
                return out

            screen_wave_and_promote_r1(tag, _build_soup, keep_frac=args.r0_keep_frac, include_audit=True, stratify_r1_by_source=False, markov_round=0)
            if (w_idx + 1) % max(1, args.r2_every_waves) == 0:
                promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=0)
            refresh_dashboard()

        promote_to_rung2("stage1_soup_final_r2", max_promote=args.r2_batch, markov_round=0)
        run_state["stage_closed"]["stage1"] = True
        persist_state()
        refresh_dashboard()

    # =========================================================================
    # STAGE 2: ITERATED GRAPH MARKOV ROUNDS (70% Learned / 15% Shuffled / 15% Random)
    # =========================================================================
    no_improve_streak = int(run_state.get("markov_no_improve_streak", 0))
    best_mk_audit = float(run_state.get("markov_best_audit", -1.0))
    best_mk_r2_best = float(run_state.get("markov_best_r2_best", -1.0))

    if not run_state["stage_closed"].get("stage2", False):
        for mk_round in range(1, args.max_markov_rounds + 1):
            if run_state.get("markov_stopped_reason"):
                break
            r_done_tag = f"markov_r{mk_round}_done"
            if r_done_tag in completed_phases:
                continue
            if mk_round >= 2 and budget_exceeded(0.62):
                run_state["markov_stopped_reason"] = f"wall_clock_after_r{mk_round - 1}"
                persist_state()
                print(f"[STAGE 2 BUDGET] Reached cumulative 62% budget before Markov Round {mk_round}; advancing to Stage 3!", flush=True)
                break

            mk_path = root / f"markov_r{mk_round}.json"
            shuf_path = root / f"markov_shuf_r{mk_round}.json"
            if mk_path.exists() and shuf_path.exists():
                mk_model = read_json(mk_path)
                shuf_model = read_json(shuf_path)
            else:
                confirmed_so_far = _confirmed_r2_records_v8(rung2_rows, args.r2_seeds)
                mk_model = fit_markov_graph_model_v8(
                    rung0_rows, rung1_rows, confirmed_so_far,
                    primitive_lib=args.primitive_lib,
                    exploration_floor=args.markov_floor,
                    round_idx=mk_round,
                )
                shuf_model = fit_shuffled_markov_model_v8(
                    rung0_rows, rung1_rows, confirmed_so_far,
                    primitive_lib=args.primitive_lib,
                    exploration_floor=args.markov_floor,
                    round_idx=mk_round,
                    seed=args.rng + 50_000 + mk_round,
                )
                write_json(mk_path, mk_model)
                write_json(shuf_path, shuf_model)
                print(
                    f"[STAGE 2 — MARKOV ROUND {mk_round}/{args.max_markov_rounds}] Fitted markov_r{mk_round}.json + "
                    f"matched shuffled control on {mk_model.get('n_graphs_fit', 0)} graphs ({mk_model.get('n_unique_roots', 0)} roots)!",
                    flush=True,
                )

            for mw in range(args.markov_waves_per_round):
                tag = f"mk_r{mk_round}_w{mw}"
                if f"{tag}_r1" not in completed_phases and mw >= 1 and budget_exceeded(0.62):
                    print(f"[STAGE 2 BUDGET] Stopping Markov Round {mk_round} early at wave {mw}.", flush=True)
                    break

                def _build_markov_wave(rk=mk_round, mwi=mw, mdl=mk_model, smdl=shuf_model):
                    n_total = args.wave_size
                    n_shuf = max(1, int(round(n_total * 0.15)))
                    n_ctrl = max(1, int(round(n_total * 0.15)))
                    n_mk = max(2, n_total - n_shuf - n_ctrl)
                    n_exploit = n_mk // 2
                    n_recomb = n_mk - n_exploit

                    out = []
                    local_seen = set(seen_r0)

                    # Arm 1 (70%): Learned Graph Markov (half exploit T=0.75, half recombine T=1.15)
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
                                    "audit_panel": False,
                                })
                                added += 1

                    # Arm 2 (15%): Matched Shuffled-Score Markov Control (same skeleton prior & temperature, zero learning!)
                    s_added = 0
                    for _ in range(n_shuf * 10):
                        if s_added >= n_shuf:
                            break
                        temp_s = 0.75 if (s_added % 2 == 0) else 1.15
                        gs, pmeta_s = sample_from_markov_v8(
                            smdl, rng, temp=temp_s, max_state=args.max_soup_state, primitive_lib=args.primitive_lib
                        )
                        if gs.canonical_key not in local_seen:
                            local_seen.add(gs.canonical_key)
                            out.append({
                                "genome_obj": gs,
                                "stage": "markov",
                                "markov_round": rk,
                                "gen": -1,
                                "proposal_source": f"markov_shuf_r{rk}",
                                "origin": f"markov_shuf_r{rk}",
                                "parent_ids": [],
                                "root_founders": [gs.canonical_key],
                                "fallback_mut": False,
                                "proposal_meta": {**pmeta_s, "shuffled_control": True},
                                "audit_panel": False,
                            })
                            s_added += 1

                    # Arm 3 (15%): Independent Original Random Sampler Control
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
                                "audit_panel": False,
                            })
                            c_added += 1

                    print(
                        f"[STAGE 2 — MARKOV R{rk} WAVE {mwi + 1}/{args.markov_waves_per_round}] "
                        f"Screening {len(out) - s_added - c_added} Learned + {s_added} ShufCtrl + {c_added} RandCtrl...",
                        flush=True,
                    )
                    return out

                screen_wave_and_promote_r1(
                    tag, _build_markov_wave, keep_frac=args.r0_keep_frac, include_audit=True,
                    stratify_r1_by_source=True, markov_round=mk_round,
                )
                if (mw + 1) % max(1, args.r2_every_waves) == 0:
                    promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=mk_round)
                refresh_dashboard()

            promote_to_rung2(f"mk_r{mk_round}_final_r2", max_promote=args.r2_batch, markov_round=mk_round)

            aud_map_r = run_state["preselected_audit_ids"].get(str(mk_round), {})
            summary = _summarize_markov_round_v8(mk_round, aud_map_r, rung0_rows, rung1_rows, rung2_rows, args.r2_seeds)
            mk_a = summary["arms"]["markov"]
            sh_a = summary["arms"]["shuf_ctrl"]
            cur_aud = mk_a["r1_audit_mean"] if mk_a["r1_audit_mean"] is not None else (mk_a["r1_mean"] or 0.0)
            cur_r2b = mk_a["r2_best"] if mk_a["r2_best"] is not None else 0.0

            if mk_round == 1:
                improved = True
                no_improve_streak = 0
                best_mk_audit = cur_aud
                best_mk_r2_best = cur_r2b
            else:
                beats_shuf = (
                    sh_a["r1_audit_mean"] is None
                    or mk_a["r1_audit_mean"] is None
                    or mk_a["r1_audit_mean"] >= sh_a["r1_audit_mean"] + 0.002
                )
                improved = (
                    (cur_aud >= best_mk_audit + 0.002 and beats_shuf)
                    or cur_r2b >= best_mk_r2_best + 0.002
                )
                if improved:
                    best_mk_audit = max(best_mk_audit, cur_aud)
                    best_mk_r2_best = max(best_mk_r2_best, cur_r2b)
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1

            summary["improved"] = bool(improved)
            summary["no_improve_streak"] = int(no_improve_streak)
            run_state["markov_best_audit"] = float(best_mk_audit)
            run_state["markov_best_r2_best"] = float(best_mk_r2_best)
            run_state["markov_no_improve_streak"] = int(no_improve_streak)
            run_state["markov_history"] = [h for h in run_state["markov_history"] if int(h.get("round", -1)) != mk_round] + [summary]

            # Compute plateau stop BEFORE marking round complete -> ONE atomic checkpoint!
            stop_now = no_improve_streak >= args.markov_patience
            if stop_now:
                run_state["markov_stopped_reason"] = f"plateau_after_r{mk_round}"
            mark_done(r_done_tag)
            refresh_dashboard()

            if stop_now:
                print(f"[STAGE 2 -> STAGE 3] Markov plateaued ({no_improve_streak}/{args.markov_patience}) — launching Stage 3 Breeding!", flush=True)
                break

        run_state["stage_closed"]["stage2"] = True
        persist_state()

    # =========================================================================
    # STAGE 3: LINEAGE-SPECIATED BREEDING (Hard Root-Founder Cap <= max_per_root)
    # =========================================================================
    if not run_state["stage_closed"].get("stage3", False):
        for gen in range(args.evo_gens):
            tag = f"evo_g{gen}"
            if f"{tag}_r1" not in completed_phases and budget_exceeded(0.86):
                print(f"[STAGE 3 BUDGET] Reached cumulative 86% budget at Gen {gen}; moving to Final R2 + Untouched TEST!", flush=True)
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
                            "audit_panel": False,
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
                            "audit_panel": False,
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
                            "audit_panel": False,
                        })
                        i_added += 1

                uniq_p_roots = len({rt for _, _, rts, _ in parents for rt in rts})
                print(
                    f"[STAGE 3 — BREEDING GEN {g_idx + 1}/{args.evo_gens}] Screening {len(out)} offspring "
                    f"(from {len(parents)} speciated parents spanning {uniq_p_roots} independent root founders)...",
                    flush=True,
                )
                return out

            screen_wave_and_promote_r1(tag, _build_evo, keep_frac=0.25, include_audit=False, stratify_r1_by_source=False, markov_round=0)
            if (gen + 1) % max(1, args.r2_every_gens) == 0:
                promote_to_rung2(f"{tag}_r2", max_promote=args.r2_batch, markov_round=0)
            refresh_dashboard()

        promote_to_rung2("final_r2", max_promote=max(8, args.r2_batch), markov_round=0)
        run_state["stage_closed"]["stage3"] = True
        persist_state()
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

            missing_reps = []
            for acls in ANATOMY_CLASSES_V8:
                if acls in covered_classes:
                    continue
                for rec in confirmed_r2:
                    if rec["anatomy_class"] == acls and rec["id"] not in picked_ft:
                        missing_reps.append(rec)
                        break
            missing_reps.sort(key=lambda r: (-r["raw_overall"], r["id"]))
            for rec in missing_reps:
                if len(shortlist) < args.confirm_top:
                    shortlist.append({**rec, "selection_role": f"final_class_rep:{rec['anatomy_class']}"})
                    picked_ft.add(rec["id"])
                    has_strict_1v = has_strict_1v or bool(rec.get("is_strict_single_vector"))

            if not has_strict_1v and len(shortlist) < args.confirm_top:
                for rec in confirmed_r2:
                    if rec.get("is_strict_single_vector") and rec["id"] not in picked_ft:
                        shortlist.append({**rec, "selection_role": "final_strict_1vec"})
                        picked_ft.add(rec["id"])
                        break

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
    persist_state()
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
    ap.add_argument("--primitive-lib", choices=["extended", "core"], default="extended")
    ap.add_argument("--arena-mix", choices=["v5_reasoning", "v4_extended"], default="v5_reasoning")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--r0-streams", type=int, default=12)
    ap.add_argument("--r1-streams", type=int, default=8)
    ap.add_argument("--wave-size", type=int, default=48)
    ap.add_argument("--soup-waves", type=int, default=104, help="Stage 1 Giant Soup waves (104x48 = 4,992 graphs)")
    ap.add_argument("--max-markov-rounds", type=int, default=4)
    ap.add_argument("--markov-waves-per-round", type=int, default=24)
    ap.add_argument("--markov-patience", type=int, default=2)
    ap.add_argument("--markov-floor", type=float, default=0.20)
    ap.add_argument("--audit-per-arm", type=int, default=6, help="Equal-size preselected unbiased audit panel per Stage-2 arm per round")
    ap.add_argument("--evo-pop", type=int, default=48)
    ap.add_argument("--evo-gens", type=int, default=40)
    ap.add_argument("--max-per-root", type=int, default=2)
    ap.add_argument("--hours", type=float, default=16.0)
    ap.add_argument("--r0-steps", type=int, default=150)
    ap.add_argument("--r1-steps", type=int, default=500)
    ap.add_argument("--r2-steps", type=int, default=2000)
    ap.add_argument("--r0-keep-frac", type=float, default=0.20)
    ap.add_argument("--r2-every-waves", type=int, default=8)
    ap.add_argument("--r2-every-gens", type=int, default=3)
    ap.add_argument("--r2-batch", type=int, default=6)
    ap.add_argument("--confirm-top", type=int, default=10)
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[2401, 2402])
    ap.add_argument("--test-seed-offset", type=int, default=80000)
    ap.add_argument("--worker-stall-sec", type=float, default=900.0)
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
    write_status_v8(root, "RUNNING", phase="init", note="starting Evo8 v2 (audited)")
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
