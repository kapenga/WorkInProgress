"""Evo9 (NM Labs) — Continuous Mixed-Source Evolution with External 4 MiB Register,
2-Pass Shared-Weight Feedback, Sparse Top-1 Switchboards, and 3-Tier Quality Markov.

Architecture & Scientific Safeguards:
  - Read-Only Reference Yardsticks (6 total, NEVER bred or Markov-fit, all `uses_register=False`):
      `yardstick_v30_rtw`, `yardstick_evo5_gen27`, `yardstick_evo6_middle`,
      `ref_evo8_7c608ee3`, `ref_evo8_d17194ce`, `ref_evo8_90224e68`.
  - Stage 1 — Initial Independent Primordial Soup (`--soup-waves` x `--wave-size`):
      Pure zero-prior open graphs (~65% register-capable, ~35% strictly zero-register; optional
      recurrence, optional 2-pass feedback, optional sparse top-1 switchboard).
  - Stage 2 — Continuous Mixed-Source Evolution (`--mixed-gens` x `--wave-size`):
      Every generation mixes ALL 6 proposal sources simultaneously (default 48 slots):
        * 16 Performance-weighted 3-Tier Markov (6 `elite_top5`, 5 `broad_top25`, 5 `specialist`)
        *  8 Independent random (`random_soup`)
        *  8 Crossover (`crossover`, logging fallback mutations honestly)
        *  8 Local mutation (`local_mut`)
        *  4 Large structural mutation (`struct_mut`, incl. `copy_subgraph`, `toggle_register/feedback/switchboard`)
        *  4 Structural novelty (`novelty`, maximizing `structural_distance_v9` from archive)
      Periodically refits BOTH the 3-Tier Markov (`markov_g{g}.json`) AND a matched Shuffled-Score
      Control (`markov_shuf_g{g}.json`), and runs equal-size preselected 3-arm audit panels
      (`Learned Markov` vs `Shuffled Ctrl` vs `Random Ctrl`) with `audit_panel=True` (bypasses early
      learning cutoffs while keeping strict numerical safety; bookkeeping kept separate from merit!).
      Protected parent niches cover all 8 agreed axes with HARD shared-ancestry root-founder cap
      (`--max-per-root 2`) and separate R1 explorer vs confirmed R2 pools.
  - Stage 3 — Frozen Diverse Finalist Manifest + Fresh Untouched `final=True` TEST:
      Freezes `final_manifest.json` BEFORE touching TEST, reserving quality `Q` winners (capped at
      <= 2 per root family), a fast (`fitness` / >=250k) finalist, a zero-register finalist, a
      register-using finalist, a switchboard finalist, a 2-pass feedback finalist, and all 6 refs.
  - Bit-for-Bit Deterministic Crash Recovery:
      Persists `planned_r0`, `planned_r1`, `planned_r2`, `post_rng`, `stage_closed`, and cumulative
      `elapsed_seconds` atomically before every dispatch; restart after completion dispatches 0 jobs.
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

from evo_v6_topology import GenomeV6, MemoryBankGene, build_yardsticks_v6
from evo_v9_genesis import (
    ANATOMY_CLASSES_V9,
    GenesisGraphV9,
    analyze_anatomy_v9,
    build_evo8_reference_genomes_v9,
    crossover_genesis_v9,
    graph_diagram_v9,
    mutate_genesis_v9,
    sample_random_genesis_v9,
    structural_distance_v9,
)
from evo_v9_markov import (
    fit_multitier_markov_v9,
    sample_from_markov_tier_v9,
)
from evo_v9_worlds import ARENA_V9_VERSION, build_or_load_stream_v9

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v9_worker.py"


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


def append_error_log_v9(root: Path, msg: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with (root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [orchestrator_v9] {msg.rstrip()}\n")
    except Exception:
        pass


def write_status_v9(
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


def build_all_reference_yardsticks_v9() -> tuple[dict[str, GenomeV6], dict[str, GenesisGraphV9]]:
    """6 read-only reference yardsticks (3 historical v6 + 3 Evo8 open graphs) — NEVER bred or fit!"""
    ys_v6 = build_yardsticks_v6()
    evo6_mid_write = (
        ("silu", 4, 0),
        ("silu", 5, 0),
        ("min", 6, 2),
    )
    ys_v6["yardstick_evo6_middle"] = GenomeV6(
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
    ys_evo8 = build_evo8_reference_genomes_v9()
    return ys_v6, ys_evo8


def _quarantine_row_v9(job: dict, reason: str) -> None:
    kind = str(job.get("kind", "genesis_v9"))
    if kind in ("genesis_v9", "yardstick_evo8"):
        g = GenesisGraphV9.from_dict(job["genome"])
        an = analyze_anatomy_v9(g)
        diag = graph_diagram_v9(g)
        tot_s = g.total_state_floats
        cid = str(job.get("canonical_key", g.canonical_key)) if kind == "yardstick_evo8" else g.canonical_key
        u_reg = bool(g.uses_register)
        h_fb = bool(g.has_2pass_feedback)
        h_sw = bool(g.has_switchboard)
    else:
        an = {"anatomy_class": "yardstick_ref", "uses_register": False, "has_2pass_feedback": False, "has_switchboard": False}
        diag = str(job.get("diagram", ""))
        tot_s = int(job.get("est_state", 0))
        cid = str(job.get("canonical_key", "yardstick"))
        u_reg, h_fb, h_sw = False, False, False

    row = {
        "id": cid,
        "kind": kind,
        "rung": int(job.get("rung", 0)),
        "final": bool(job.get("final", False)),
        "split": str(job.get("split", "test" if job.get("final", False) else "dev")),
        "stage": str(job.get("stage", "soup")),
        "gen": int(job.get("gen", -1)),
        "proposal_source": str(job.get("proposal_source", "soup")),
        "markov_tier": str(job.get("markov_tier", "")),
        "origin": str(job.get("origin", "random_soup")),
        "parent_ids": list(job.get("parent_ids", [])),
        "root_founders": list(job.get("root_founders", [cid])),
        "fallback_mut": bool(job.get("fallback_mut", False)),
        "proposal_meta": dict(job.get("proposal_meta", {})),
        "promo_role": str(job.get("promo_role", "soup")),
        "audit_panel": bool(job.get("audit_panel", False)),
        "audit_arm": str(job.get("audit_arm", "")),
        "audit_round": int(job.get("audit_round", 0)),
        "uses_register": u_reg,
        "has_switchboard": h_sw,
        "has_2pass_feedback": h_fb,
        "anatomy": an,
        "anatomy_class": an.get("anatomy_class", "runtime_error"),
        "diagram": diag,
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": 0,
        "arena_version": ARENA_V9_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "test_seed_offset": int(job.get("test_seed_offset", 0)),
        "device": "worker_crash",
        "gpu_slot": "crash",
        "parameters": 0,
        "active_parameters": 0,
        "total_state_floats": tot_s,
        "seconds": 0.0,
        "wave_slots": 1,
        "allocated_gpu_seconds": 0.0,
        "tokens_per_second": 0.0,
        "useful_tokens_per_second": 0.0,
        "batch1_ms_per_tok": 0.0,
        "batch1_decode_ms_per_tok": 0.0,
        "prefill_16tok_ms_per_tok": 0.0,
        "init_loss": 999.0,
        "loss_40": 999.0,
        "loss_90": 999.0,
        "loss_mid": 999.0,
        "final_loss": 999.0,
        "slope": 0.0,
        "val_bpt": 99.0,
        "know_probe_bpt": 99.0,
        "val_raw64_acc": 0.0,
        "rung1_legacy_mean": 0.0,
        "rung1_mean": 0.0,
        "rung1_know_mean": 0.0,
        "quality_q": 0.0,
        "fitness": 0.0,
        "speed_adj": 0.0,
        "raw_overall": 0.0,
        "evo8_legacy_overall": 0.0,
        "knowledge_mean": 0.0,
        "axes": {},
        "task_accuracy": {},
        "knowledge_accuracy": {},
        "depth_accuracy": {},
        "world_swap": {},
        "memory_probe": {},
        "reg_telemetry": {},
        "max_abs_psi": 999.0,
        "fail_diag": {"failed_metric": reason},
        "stable": False,
        "abort_reason": reason,
    }
    write_json(Path(job["path"]), row)


def dispatch_workers_v9(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    streams_per_worker: int = 8,
    cpu: bool = False,
    max_retries: int = 2,
    worker_stall_sec: float = 900.0,
) -> None:
    """Bulletproof GPU/CPU worker dispatcher with hang-watchdog timeout, stream-shrinking retry & quarantine."""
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
        cur_streams = max(1, streams_per_worker // (2 ** attempt))
        n_w = min(len(gpu_slots), len(pending))
        buckets = [pending[i::n_w] for i in range(n_w)]
        procs = []
        done_by_w = [0] * n_w
        last_prog_by_w = [time.monotonic()] * n_w

        for wi, b in enumerate(buckets):
            if not b:
                continue
            jfile = root / f"{tag}_a{attempt}_w{wi}.json"
            lfile = jfile.with_suffix(".log")
            write_json(jfile, b)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if not cpu:
                env["CUDA_VISIBLE_DEVICES"] = gpu_slots[wi]
            cmd = [sys.executable, str(WORKER), str(jfile), "--streams", str(cur_streams)]
            if cpu:
                cmd.append("--cpu")
            log_fh = lfile.open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            procs.append((wi, p, log_fh, jfile, lfile, b))

        done0 = sum(1 for j in jobs if Path(j["path"]).exists())
        write_status_v9(root, "RUNNING", tag, done0, total_jobs, len(procs), len(procs), restarts)

        failed = []
        while procs:
            still = []
            now_m = time.monotonic()
            for wi, p, log_fh, jfile, lfile, b in procs:
                d_w = sum(1 for j in b if Path(j["path"]).exists())
                if d_w > done_by_w[wi]:
                    done_by_w[wi] = d_w
                    last_prog_by_w[wi] = now_m

                rc = p.poll()
                if rc is None:
                    if (now_m - last_prog_by_w[wi]) > worker_stall_sec:
                        try:
                            p.kill()
                            p.wait(timeout=10)
                        except Exception:
                            pass
                        log_fh.close()
                        msg = f"{tag} attempt={attempt} w{wi} HUNG >{int(worker_stall_sec)}s (done {d_w}/{len(b)})"
                        print(f"[WATCHDOG] {msg}", flush=True)
                        append_error_log_v9(root, msg)
                        failed.append((jfile, -999, lfile))
                        continue
                    still.append((wi, p, log_fh, jfile, lfile, b))
                else:
                    log_fh.close()
                    if rc != 0:
                        tail = ""
                        try:
                            tail = " | ".join(lfile.read_text(encoding="utf-8", errors="replace").splitlines()[-3:])
                        except Exception:
                            pass
                        msg = f"{tag} attempt={attempt} w{wi} exited rc={rc} | {tail}"
                        print(f"[WORKER-RECOVER] {msg}", flush=True)
                        append_error_log_v9(root, msg)
                        failed.append((jfile, rc, lfile))
            procs = still
            done_now = sum(1 for j in jobs if Path(j["path"]).exists())
            write_status_v9(root, "RUNNING", tag, done_now, total_jobs, len(procs), n_w, restarts)
            if procs:
                time.sleep(1.0)

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        if pending and failed:
            restarts += len(failed)
            if attempt < max_retries:
                append_error_log_v9(root, f"{tag} retrying {len(pending)} jobs (attempt={attempt+1}, streams={max(1, cur_streams//2)})")

    for j in pending:
        append_error_log_v9(root, f"QUARANTINE {j.get('canonical_key')} ({tag}) after {max_retries+1} attempts")
        _quarantine_row_v9(j, "worker_crash_quarantined")


# ---------------------------------------------------------------------------
# Archive Loader, Complete-Seed Validator & Founder Diversity Telemetry
# ---------------------------------------------------------------------------
def load_all_rows_v9(folder: Path) -> list[dict]:
    rows: list[dict] = []
    if not folder.exists():
        return rows
    for p in sorted(folder.glob("*.json")):
        try:
            rows.append(read_json(p))
        except Exception:
            continue
    return rows


def aggregate_complete_r2_v9(rows: list[dict], req_seeds: list[int], require_final: bool | None = None) -> tuple[list[dict], list[dict]]:
    """Require ALL seeds in `req_seeds` to exist & be stable (0 failed seeds)."""
    req_set = set(int(s) for s in req_seeds)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("kind") != "genesis_v9":
            continue
        if require_final is not None and bool(r.get("final", False)) != bool(require_final):
            continue
        by_id[r["id"]].append(r)

    confirmed: list[dict] = []
    provisional: list[dict] = []
    for cid, grp in by_id.items():
        per_seed = {int(r["seed"]): r for r in grp if int(r["seed"]) in req_set}
        stable_grp = [per_seed[s] for s in sorted(per_seed.keys()) if per_seed[s].get("stable")]
        failed_grp = [per_seed[s] for s in sorted(per_seed.keys()) if not per_seed[s].get("stable")]
        if not per_seed:
            continue
        rep = stable_grp[0] if stable_grp else failed_grp[0]
        g = GenesisGraphV9.from_dict(rep["genome"])
        an = rep.get("anatomy") or analyze_anatomy_v9(g)

        def _m(key: str, default: float = 0.0) -> float:
            return float(statistics.mean(float(r.get(key, default)) for r in stable_grp)) if stable_grp else default

        axes_keys = ("reasoning", "memory", "adaptability", "evo4_overall", "evo5_new_mean", "evo8_legacy_overall", "knowledge_weighted", "knowledge_mean")
        axes = {k: (float(statistics.mean(float(r.get("axes", {}).get(k, 0.0)) for r in stable_grp)) if stable_grp else 0.0) for k in axes_keys}
        ws_rows = [r.get("world_swap_probe") for r in stable_grp if isinstance(r.get("world_swap_probe"), dict) and r["world_swap_probe"]]
        ws_agg = {}
        if ws_rows:
            for wk in (
                "world_a_acc", "world_b_acc", "both_correct_frac", "answer_followed_swap_frac",
                "unchanged_acc_a", "unchanged_acc_b", "unchanged_stability",
                "disabled_reads_acc", "empty_store_acc", "shuffled_store_acc",
                "oracle_world_a_acc", "oracle_world_b_acc",
            ):
                ws_agg[wk] = float(statistics.mean(float(w.get(wk, 0.0)) for w in ws_rows))
            ws_agg["enabled_a_minus_disabled_a"] = round(ws_agg["world_a_acc"] - ws_agg["disabled_reads_acc"], 4)

        rt_rows = [r.get("reg_telemetry") for r in stable_grp if isinstance(r.get("reg_telemetry"), dict) and r["reg_telemetry"]]
        rt_agg = {}
        if rt_rows:
            for rk in (
                "physical_read_frac", "skipped_read_frac", "value_gated_frac",
                "reads_per_eval_pos", "bytes_read_per_tok", "materialized_gather_bytes_per_tok",
                "bytes_read_per_site", "materialized_gather_bytes_per_site",
                "pre_answer_bytes_per_pos", "post_answer_pad_bytes_per_pos",
                "scratch_writes", "sw_bypass_frac",
                "batch1_latency_ms", "batch1_decode_ms_per_tok", "prefill_16tok_ms_per_tok",
            ):
                rt_agg[rk] = float(statistics.mean(float(rt.get(rk, 0.0)) for rt in rt_rows))

        mp_rows = [r.get("memory_probe") for r in stable_grp if isinstance(r.get("memory_probe"), dict) and r["memory_probe"]]
        mp_agg = {}
        if mp_rows:
            for mk in (
                "swap_drop", "zero_drop", "persist_d9_32_swap_drop",
                "delay_swap_drop", "delay_zero_drop",
                "scratch_swap_drop", "scratch_zero_drop",
                "joint_swap_drop", "joint_zero_drop",
            ):
                if any(mk in m for m in mp_rows):
                    mp_agg[mk] = float(statistics.mean(float(m.get(mk, 0.0)) for m in mp_rows))

        rec = {
            "id": cid,
            "n_stable": len(stable_grp),
            "n_failed": len(failed_grp),
            "n_req": len(req_set),
            "stage": rep.get("stage", "soup"),
            "gen": int(rep.get("gen", -1)),
            "proposal_source": rep.get("proposal_source", "soup"),
            "markov_tier": rep.get("markov_tier", ""),
            "origin": rep.get("origin", "random_soup"),
            "parent_ids": list(rep.get("parent_ids", [])),
            "root_founders": list(rep.get("root_founders", [cid])),
            "promo_role": rep.get("promo_role", "soup"),
            "audit_panel": bool(rep.get("audit_panel", False)),
            "audit_arm": str(rep.get("audit_arm", "")),
            "uses_register": bool(rep.get("uses_register", g.uses_register)),
            "has_switchboard": bool(rep.get("has_switchboard", g.has_switchboard)),
            "has_2pass_feedback": bool(rep.get("has_2pass_feedback", g.has_2pass_feedback)),
            "anatomy": an,
            "anatomy_class": an.get("anatomy_class", "?"),
            "structural_signature": an.get("structural_signature", ""),
            "diagram": rep.get("diagram", graph_diagram_v9(g)),
            "genome": rep["genome"],
            "quality_q": _m("quality_q", 0.0),
            "fitness": _m("fitness", 0.0),
            "speed_adj": _m("speed_adj", 0.0),
            "evo8_legacy_overall": _m("evo8_legacy_overall", 0.0),
            "knowledge_mean": axes.get("knowledge_mean", 0.0),
            "raw_overall": _m("quality_q", 0.0),
            "val_bpt": _m("val_bpt", 99.0),
            "tokens_per_second": _m("tokens_per_second", 0.0),
            "useful_tokens_per_second": _m("useful_tokens_per_second", _m("tokens_per_second", 0.0)),
            "batch1_latency_ms": float(rt_agg.get("batch1_decode_ms_per_tok", rt_agg.get("batch1_latency_ms", 0.0))),
            "batch1_decode_ms_per_tok": float(rt_agg.get("batch1_decode_ms_per_tok", rt_agg.get("batch1_latency_ms", 0.0))),
            "prefill_16tok_ms_per_tok": float(rt_agg.get("prefill_16tok_ms_per_tok", 0.0)),
            "parameters": int(rep.get("parameters", 0)),
            "active_parameters": int(rep.get("active_parameters", rep.get("parameters", 0))),
            "total_state_floats": int(rep.get("total_state_floats", g.total_state_floats)),
            "delay_state_floats": int(rep.get("delay_state_floats", g.delay_state_floats)),
            "scratch_state_floats": int(rep.get("scratch_state_floats", g.scratch_state_floats)),
            "scratch_state_bytes": int(rep.get("scratch_state_bytes", g.scratch_state_bytes)),
            "combined_live_state_bytes": int(rep.get("combined_live_state_bytes", g.combined_live_state_bytes)),
            "axes": axes,
            "world_swap_probe": ws_agg,
            "reg_telemetry": rt_agg,
            "memory_probe": mp_agg,
        }
        if len(failed_grp) == 0 and len(stable_grp) >= len(req_set):
            confirmed.append(rec)
        else:
            provisional.append(rec)

    confirmed.sort(key=lambda r: (-r["quality_q"], -r["fitness"], r["id"]))
    provisional.sort(key=lambda r: (-r["quality_q"], r["id"]))
    return confirmed, provisional


def compute_founder_diversity_metrics(recs: list[dict], top_k: int = 20) -> dict:
    """Compute effective founder diversity `1/sum(p_i^2)`, largest family share, and unique elite structures."""
    if not recs:
        return {"effective_founder_diversity": 0.0, "largest_family_share": 0.0, "unique_structures_top20": 0, "n": 0}
    sub = recs[:top_k]
    shares: dict[str, float] = defaultdict(float)
    for r in sub:
        roots = sorted(set(r.get("root_founders") or [r["id"]]))
        w = 1.0 / max(1, len(roots))
        for rf in roots:
            shares[rf] += w
    tot = sum(shares.values()) or 1.0
    ps = [v / tot for v in shares.values()]
    eff_div = 1.0 / max(1e-12, sum(p * p for p in ps))
    max_sh = max(ps) if ps else 0.0
    uniq_sig = len({r.get("structural_signature", r.get("anatomy", {}).get("structural_signature", r["id"])) for r in sub})
    return {
        "effective_founder_diversity": round(float(eff_div), 3),
        "largest_family_share": round(float(max_sh), 4),
        "unique_structures_top20": int(uniq_sig),
        "n": len(sub),
    }


def _make_job_v9(
    out_path: Path,
    stream_cache_dir: Path,
    g: GenesisGraphV9 | GenomeV6,
    kind: str,
    canonical_key: str,
    rung: int,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    stage: str,
    gen: int,
    proposal_source: str,
    origin: str,
    parent_ids: list[str],
    root_founders: list[str],
    promo_role: str,
    split: str = "dev",
    final: bool = False,
    test_seed_offset: int = 0,
    eval_n: int | None = None,
    fallback_mut: bool = False,
    proposal_meta: dict | None = None,
    markov_tier: str = "",
    audit_panel: bool = False,
    audit_arm: str = "",
    audit_round: int = 0,
) -> dict:
    if isinstance(g, GenesisGraphV9):
        g_dict = g.to_dict()
        est_s = g.total_state_floats
        diag = graph_diagram_v9(g)
    else:
        g_dict = g.to_dict()
        est_s = g.total_state_floats
        diag = g.short_summary()

    return {
        "path": str(out_path),
        "stream_cache_dir": str(stream_cache_dir),
        "kind": kind,
        "canonical_key": canonical_key,
        "genome": g_dict,
        "diagram": diag,
        "est_state": int(est_s),
        "rung": int(rung),
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "arena_mix": arena_mix,
        "eval_n": eval_n,
        "split": split,
        "final": bool(final),
        "test_seed_offset": int(test_seed_offset),
        "stage": stage,
        "gen": int(gen),
        "proposal_source": proposal_source,
        "markov_tier": markov_tier,
        "origin": origin,
        "parent_ids": list(parent_ids),
        "root_founders": list(root_founders),
        "fallback_mut": bool(fallback_mut),
        "proposal_meta": dict(proposal_meta or {}),
        "promo_role": promo_role,
        "audit_panel": bool(audit_panel),
        "audit_arm": audit_arm,
        "audit_round": int(audit_round),
    }


def _r1_combined_score(r: dict) -> float:
    """Single-mix R1 score matching quality `Q` weights (0.75 legacy + 0.25 knowledge) with ZERO double-mixing."""
    if "rung1_legacy_mean" in r:
        return 0.75 * float(r.get("rung1_legacy_mean", 0.0)) + 0.25 * float(r.get("rung1_know_mean", 0.0))
    return float(r.get("rung1_mean", 0.0))


def _is_read_capable(r: dict) -> bool:
    """True strictly when the graph has at least one live `reg_read` (direct or switchboard branch) — excludes write-only graphs."""
    an = r.get("anatomy") or {}
    if "n_reg_reads" in an:
        return int(an.get("n_reg_reads", 0)) > 0
    return bool(r.get("uses_register", False))


def _select_r0_to_r1_v9(
    r0_rows: list[dict],
    rng: random.Random,
    k_bpt: int,
    k_slope: int,
    k_div: int,
    k_audit: int,
) -> list[tuple[dict, str]]:
    """Promote from R0 -> R1 balancing BPT, learning slope, read-capable knowledge probe, structural diversity, and random cutoff audit."""
    usable = [r for r in r0_rows if r.get("stable") and r.get("kind") == "genesis_v9" and not r.get("audit_panel")]
    chosen: list[tuple[dict, str]] = []
    seen: set[str] = set()

    def _take(pool: list[dict], k: int, role: str):
        if k <= 0:
            return
        cnt = 0
        for r in pool:
            if r["id"] in seen:
                continue
            chosen.append((r, role))
            seen.add(r["id"])
            cnt += 1
            if cnt >= k:
                break

    by_bpt = sorted(usable, key=lambda r: (float(r.get("val_bpt", 99.0)), r["id"]))
    _take(by_bpt, k_bpt, "r0_bpt")

    by_slope = sorted(usable, key=lambda r: (-float(r.get("slope", 0.0)), float(r.get("val_bpt", 99.0)), r["id"]))
    _take(by_slope, k_slope, "r0_slope")

    # Diversity slots: protect read-capable knowledge probe (lowest know_probe_bpt, excluding write-only!),
    # zero-register, switchboard, 2-pass feedback, strict 1-vector, and multi-node loops!
    by_know_probe = sorted(
        [r for r in usable if _is_read_capable(r)],
        key=lambda r: (float(r.get("know_probe_bpt", r.get("val_bpt", 99.0))), float(r.get("val_bpt", 99.0)), r["id"]),
    )
    div_buckets = [
        ("r0_reader_know", by_know_probe),
        ("r0_noreg", [r for r in by_bpt if not r.get("uses_register")]),
        ("r0_switch", [r for r in by_bpt if r.get("has_switchboard")]),
        ("r0_2pass", [r for r in by_bpt if r.get("has_2pass_feedback")]),
        ("r0_strict1v", [r for r in by_bpt if r.get("anatomy", {}).get("is_strict_single_vector")]),
        ("r0_multi_loop", [r for r in by_bpt if len(r.get("anatomy", {}).get("multi_node_closed_loops", [])) > 0]),
    ]
    d_added = 0
    for role, bucket in div_buckets:
        if d_added >= k_div:
            break
        for r in bucket:
            if r["id"] not in seen:
                chosen.append((r, role))
                seen.add(r["id"])
                d_added += 1
                break

    # Random cutoff audit (late bloomer check!)
    rem = [r for r in usable if r["id"] not in seen]
    rng.shuffle(rem)
    for r in rem[:k_audit]:
        chosen.append((r, "r0_rand_audit"))
        seen.add(r["id"])

    return chosen


def select_r2_promotions_v9(
    r1_rows: list[dict],
    already_r2: set[str],
    r2_counts_by_class: Counter,
    k_total: int = 8,
    max_per_root: int = 2,
) -> list[tuple[dict, str]]:
    """Coverage-aware, deficit-fair R1 -> R2 promotion (`0.75 legacy + 0.25 know`).

    Counts specialist categories ALREADY covered by top merit picks and explicitly reserves slots
    for all remaining uncovered specialist categories (`reader`, `knowledge`, `zero_register`,
    `switchboard`, `2pass_feedback`) before filling remaining budget with merit & anatomy-deficit picks!
    """
    pool = [r for r in r1_rows if r.get("stable") and r.get("kind") == "genesis_v9" and not r.get("audit_panel") and r["id"] not in already_r2]
    if not pool or k_total <= 0:
        return []
    out: list[tuple[dict, str]] = []
    picked: set[str] = set()
    root_uses: Counter = Counter()

    def _can(r: dict) -> bool:
        if r["id"] in picked:
            return False
        roots = set(r.get("root_founders") or [r["id"]])
        return all(root_uses[rf] < max_per_root for rf in roots)

    def _pick(r: dict, role: str):
        picked.add(r["id"])
        for rf in set(r.get("root_founders") or [r["id"]]):
            root_uses[rf] += 1
        out.append((r, role))

    by_comb = sorted(pool, key=lambda r: (-_r1_combined_score(r), r["id"]))
    best_know_val = max(float(r.get("rung1_know_mean", 0.0)) for r in pool)

    # Specialist category definitions: (role_label, coverage_predicate, ranked_candidates)
    spec_defs = [
        (
            "r2_top_reader",
            lambda r: _is_read_capable(r),
            sorted([r for r in pool if _is_read_capable(r)], key=lambda r: (-float(r.get("rung1_know_mean", 0.0)), -_r1_combined_score(r), r["id"])),
        ),
        (
            "r2_top_know",
            lambda r: float(r.get("rung1_know_mean", 0.0)) >= best_know_val - 1e-12,
            sorted(pool, key=lambda r: (-float(r.get("rung1_know_mean", 0.0)), -_r1_combined_score(r), r["id"])),
        ),
        (
            "r2_top_noreg",
            lambda r: not r.get("uses_register"),
            sorted([r for r in pool if not r.get("uses_register")], key=lambda r: (-_r1_combined_score(r), r["id"])),
        ),
        (
            "r2_top_switch",
            lambda r: bool(r.get("has_switchboard")),
            sorted([r for r in pool if r.get("has_switchboard")], key=lambda r: (-_r1_combined_score(r), r["id"])),
        ),
        (
            "r2_top_2pass",
            lambda r: bool(r.get("has_2pass_feedback")),
            sorted([r for r in pool if r.get("has_2pass_feedback")], key=lambda r: (-_r1_combined_score(r), r["id"])),
        ),
    ]

    def _uncovered_specs_needed() -> int:
        """How many specialist categories still lack coverage AND have an eligible unpicked candidate?"""
        cur_rows = [r for r, _ in out]
        # Account for overlap among remaining specialists (e.g., an unpicked reader that ALSO achieves best_know)
        needed = 0
        sim_rows = list(cur_rows)
        sim_picked = set(picked)
        sim_roots = Counter(root_uses)
        for _role, pred, cands in spec_defs:
            if any(pred(x) for x in sim_rows):
                continue
            for c in cands:
                roots = set(c.get("root_founders") or [c["id"]])
                if c["id"] not in sim_picked and all(sim_roots[rf] < max_per_root for rf in roots):
                    sim_rows.append(c)
                    sim_picked.add(c["id"])
                    for rf in roots:
                        sim_roots[rf] += 1
                    needed += 1
                    break
        return needed

    # 1) Merit winners (`r2_top_r1`), dynamically reserving exact room for ALL uncovered specialist categories!
    max_merit = max(1, k_total // 2)
    for r in by_comb:
        if len(out) >= max_merit:
            break
        if len(out) + _uncovered_specs_needed() >= k_total:
            break
        if _can(r):
            _pick(r, "r2_top_r1")

    # 2) Fill every uncovered specialist category (skipping categories already covered by picked winners!)
    for role, pred, cands in spec_defs:
        if len(out) >= k_total:
            break
        if any(pred(x) for x, _ in out):
            continue
        for r in cands:
            if _can(r):
                _pick(r, role)
                break

    # 3) Fill remaining slots by anatomy deficit fairness, then any leftover merit picks
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in by_comb:
        by_cls[r.get("anatomy_class", "?")].append(r)
    while len(out) < k_total:
        cand_classes = [c for c in ANATOMY_CLASSES_V9 if any(_can(r) for r in by_cls.get(c, []))]
        if not cand_classes:
            break
        cand_classes.sort(key=lambda c: (r2_counts_by_class[c], c))
        picked_any = False
        for c in cand_classes:
            for r in by_cls[c]:
                if _can(r):
                    _pick(r, f"r2_cls_{c[:8]}")
                    r2_counts_by_class[c] += 1
                    picked_any = True
                    break
            if picked_any:
                break
        if not picked_any:
            break

    for r in by_comb:
        if len(out) >= k_total:
            break
        if _can(r):
            _pick(r, "r2_top_r1")

    return out


# ---------------------------------------------------------------------------
# Protected Species Parent Pool (Distinct R1 Explorer & Confirmed R2 Pools + Hard Root Cap!)
# ---------------------------------------------------------------------------
def select_species_parents_v9(
    confirmed_r2: list[dict],
    r1_rows: list[dict],
    max_per_root: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Return `(r2_parents, r1_explorer_parents)` with hard shared-ancestry root-founder cap (`<= max_per_root`).

    Protects all 8 agreed niches:
      1. Raw Quality `Q`
      2. Reasoning
      3. Internal Memory
      4. Adaptability
      5. External Knowledge
      6. Zero-Register
      7. Efficiency (`fitness`)
      8. Structural Novelty
    Plus exploratory niches (`strict_single_vector`, `switchboard`, `2pass_feedback`).
    """
    r2_selected: list[dict] = []
    seen_r2: set[str] = set()
    root_uses: Counter = Counter()

    def _can_add(r: dict, seen_s: set[str]) -> bool:
        if r["id"] in seen_s:
            return False
        roots = set(r.get("root_founders") or [r["id"]])
        return all(root_uses[rf] < max_per_root for rf in roots)

    def _add(r: dict, target: list[dict], seen_s: set[str], niche: str):
        seen_s.add(r["id"])
        for rf in set(r.get("root_founders") or [r["id"]]):
            root_uses[rf] += 1
        rec = dict(r)
        rec["_niche"] = niche
        target.append(rec)

    if confirmed_r2:
        # Compute structural novelty score for each confirmed R2 vs all confirmed R2 signatures
        all_sigs = [r.get("structural_signature", "") for r in confirmed_r2]
        nov_scores: dict[str, float] = {}
        for r in confirmed_r2:
            sig = r.get("structural_signature", "")
            dists = [structural_distance_v9(sig, s) for s in all_sigs if s != sig]
            nov_scores[r["id"]] = float(statistics.mean(dists)) if dists else 1.0

        niches_r2 = [
            ("raw_quality", sorted(confirmed_r2, key=lambda r: (-r["quality_q"], r["id"])), 3),
            ("reasoning", sorted(confirmed_r2, key=lambda r: (-r["axes"].get("reasoning", 0.0), -r["quality_q"], r["id"])), 2),
            ("internal_memory", sorted(confirmed_r2, key=lambda r: (-r["axes"].get("memory", 0.0), -r["quality_q"], r["id"])), 2),
            ("adaptability", sorted(confirmed_r2, key=lambda r: (-r["axes"].get("adaptability", 0.0), -r["quality_q"], r["id"])), 2),
            ("external_knowledge", sorted(confirmed_r2, key=lambda r: (-r.get("knowledge_mean", 0.0), -r["quality_q"], r["id"])), 2),
            ("zero_register", sorted([r for r in confirmed_r2 if not r.get("uses_register")], key=lambda r: (-r["quality_q"], r["id"])), 2),
            ("efficiency", sorted(confirmed_r2, key=lambda r: (-r["fitness"], -r["tokens_per_second"], r["id"])), 2),
            ("structural_novelty", sorted(confirmed_r2, key=lambda r: (-(nov_scores[r["id"]] * max(0.05, r["quality_q"])), r["id"])), 2),
            ("strict_1v", sorted([r for r in confirmed_r2 if r.get("anatomy", {}).get("is_strict_single_vector")], key=lambda r: (-r["quality_q"], r["id"])), 1),
            ("switchboard", sorted([r for r in confirmed_r2 if r.get("has_switchboard")], key=lambda r: (-r["quality_q"], r["id"])), 1),
            ("2pass_feedback", sorted([r for r in confirmed_r2 if r.get("has_2pass_feedback")], key=lambda r: (-r["quality_q"], r["id"])), 1),
        ]
        for n_name, pool_n, quota in niches_r2:
            added = 0
            for r in pool_n:
                if added >= quota:
                    break
                if _can_add(r, seen_r2):
                    _add(r, r2_selected, seen_r2, n_name)
                    added += 1

    # Distinct R1 explorer pool (keeps promising recent R1 breakthroughs breeding even before R2 confirmation!)
    r1_selected: list[dict] = []
    seen_r1: set[str] = set(seen_r2)
    r1_usable = [r for r in r1_rows if r.get("stable") and r.get("kind") == "genesis_v9"]
    r1_by_comb = sorted(r1_usable, key=lambda r: (-_r1_combined_score(r), r["id"]))
    r1_niches = [
        ("r1_top", r1_by_comb, 4),
        ("r1_reader_know", sorted([r for r in r1_usable if _is_read_capable(r)], key=lambda r: (-float(r.get("rung1_know_mean", 0.0)), -_r1_combined_score(r), r["id"])), 2),
        ("r1_noreg", [r for r in r1_by_comb if not r.get("uses_register")], 2),
        ("r1_switch", [r for r in r1_by_comb if r.get("has_switchboard")], 2),
        ("r1_2pass", [r for r in r1_by_comb if r.get("has_2pass_feedback")], 2),
    ]
    for n_name, pool_n, quota in r1_niches:
        added = 0
        for r in pool_n:
            if added >= quota:
                break
            if _can_add(r, seen_r1):
                _add(r, r1_selected, seen_r1, n_name)
                added += 1

    return r2_selected, r1_selected


# ---------------------------------------------------------------------------
# Continuous 6-Source Mixed Proposal Builder
# ---------------------------------------------------------------------------
def _compute_source_quotas(wave_size: int) -> dict[str, int]:
    """Scale the exact 48-slot mix (16 Markov / 8 Rand / 8 Cross / 8 LocMut / 4 StrMut / 4 Nov) cleanly to any wave_size."""
    base = [
        ("markov_elite", 6),
        ("markov_broad", 5),
        ("markov_spec", 5),
        ("random_soup", 8),
        ("crossover", 8),
        ("local_mut", 8),
        ("struct_mut", 4),
        ("novelty", 4),
    ]
    if wave_size == 48:
        return dict(base)
    out = {k: max(1, int(round(wave_size * v / 48.0))) for k, v in base}
    # Adjust to exact wave_size
    keys = [k for k, _ in base]
    idx = 0
    while sum(out.values()) > wave_size:
        k = keys[idx % len(keys)]
        if out[k] > 1:
            out[k] -= 1
        idx += 1
    while sum(out.values()) < wave_size:
        k = keys[idx % len(keys)]
        out[k] += 1
        idx += 1
    return out


def propose_mixed_generation_v9(
    gen_idx: int,
    wave_size: int,
    rng: random.Random,
    seen_ids: set[str],
    r2_parents: list[dict],
    r1_parents: list[dict],
    archive_sigs: list[str],
    markov_model: dict | None,
    shuf_model: dict | None,
    audit_per_arm: int,
    audit_round: int,
    max_state: int,
    primitive_lib: str,
    allow_register: bool,
    allow_feedback: bool,
    allow_switchboard: bool,
) -> tuple[list[dict], dict]:
    """Build one continuous mixed generation + optional matched 3-arm audit panels."""
    quotas = _compute_source_quotas(wave_size)
    parent_pool = (r2_parents * 2 + r1_parents) if r2_parents else r1_parents
    proposals: list[dict] = []
    local_seen: set[str] = set()
    cross_total, cross_fb = 0, 0
    copy_sub_count = 0

    def _register(
        g: GenesisGraphV9,
        proposal_source: str,
        origin: str,
        parent_ids: list[str],
        root_founders: list[str],
        fallback_mut: bool = False,
        proposal_meta: dict | None = None,
        markov_tier: str = "",
        audit_panel: bool = False,
        audit_arm: str = "",
        audit_rd: int = 0,
    ) -> bool:
        cid = g.canonical_key
        if cid in seen_ids or cid in local_seen:
            return False
        local_seen.add(cid)
        proposals.append({
            "genome": g,
            "id": cid,
            "proposal_source": proposal_source,
            "markov_tier": markov_tier,
            "origin": origin,
            "parent_ids": list(parent_ids),
            "root_founders": sorted(set(root_founders)) if root_founders else [cid],
            "fallback_mut": bool(fallback_mut),
            "proposal_meta": dict(proposal_meta or {}),
            "audit_panel": bool(audit_panel),
            "audit_arm": audit_arm,
            "audit_round": int(audit_rd),
        })
        return True

    def _sample_fresh(fn, max_tries: int = 24):
        for _ in range(max_tries):
            res = fn()
            g = res[0] if isinstance(res, tuple) else res
            if g.canonical_key not in seen_ids and g.canonical_key not in local_seen:
                return res
        return None

    tiers_map = (markov_model or {}).get("tiers", {})
    shuf_tiers_map = (shuf_model or {}).get("tiers", {})
    tier_temps = {"elite_top5": 0.90, "broad_top25": 1.05, "specialist": 1.00}

    # 1) 3-Tier Performance-Weighted Markov (16 slots in default 48)
    for src_key, tier_name in [("markov_elite", "elite_top5"), ("markov_broad", "broad_top25"), ("markov_spec", "specialist")]:
        tmod = tiers_map.get(tier_name)
        q = quotas[src_key]
        for _ in range(q):
            res = _sample_fresh(lambda tm=tmod, tn=tier_name: sample_from_markov_tier_v9(
                tm, rng, temp=tier_temps[tn], max_state=max_state, primitive_lib=primitive_lib,
                allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
            ))
            if res is None:
                g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib,
                                             allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard)
                _register(g, src_key, f"mk_fallback:{tier_name}", [], [g.canonical_key], markov_tier=tier_name)
            else:
                g, meta = res
                _register(g, src_key, f"markov:{tier_name}", [], [g.canonical_key], proposal_meta=meta, markov_tier=tier_name)

    # 2) Independent Random Soup (8 slots)
    for _ in range(quotas["random_soup"]):
        res = _sample_fresh(lambda: sample_random_genesis_v9(
            rng, max_state=max_state, primitive_lib=primitive_lib,
            allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
        ))
        g = res if res is not None else sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib)
        _register(g, "random_soup", "random_soup", [], [g.canonical_key])

    # 3) Crossover (8 slots)
    for _ in range(quotas["crossover"]):
        if len(parent_pool) >= 2:
            for _try in range(16):
                pa, pb = rng.sample(parent_pool, 2)
                ga = GenesisGraphV9.from_dict(pa["genome"])
                gb = GenesisGraphV9.from_dict(pb["genome"])
                child, used_fb, cmeta = crossover_genesis_v9(ga, gb, rng, max_state=max_state, primitive_lib=primitive_lib)
                roots = list(pa.get("root_founders", [pa["id"]])) if used_fb else (
                    list(pa.get("root_founders", [pa["id"]])) + list(pb.get("root_founders", [pb["id"]]))
                )
                pids = [pa["id"]] if used_fb else [pa["id"], pb["id"]]
                if _register(child, "crossover", f"cross:{pa.get('_niche','p')}x{pb.get('_niche','p')}", pids, roots, fallback_mut=used_fb, proposal_meta=cmeta):
                    cross_total += 1
                    cross_fb += int(used_fb)
                    break
        else:
            g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib)
            _register(g, "random_soup", "cross_no_parents", [], [g.canonical_key])

    # 4) Local Mutation (8 slots)
    for _ in range(quotas["local_mut"]):
        if parent_pool:
            for _try in range(16):
                p = rng.choice(parent_pool)
                gp = GenesisGraphV9.from_dict(p["genome"])
                child, mmeta = mutate_genesis_v9(
                    gp, rng, n_muts=rng.choice((1, 2)), max_state=max_state, primitive_lib=primitive_lib,
                    mode="local", allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                )
                if _register(child, "local_mut", f"loc:{p.get('_niche','p')}", [p["id"]], list(p.get("root_founders", [p["id"]])), proposal_meta=mmeta):
                    break
        else:
            g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib)
            _register(g, "random_soup", "loc_no_parents", [], [g.canonical_key])

    # 5) Large Structural Mutation (4 slots)
    for _ in range(quotas["struct_mut"]):
        if parent_pool:
            for _try in range(16):
                p = rng.choice(parent_pool)
                gp = GenesisGraphV9.from_dict(p["genome"])
                child, mmeta = mutate_genesis_v9(
                    gp, rng, n_muts=rng.choice((1, 2)), max_state=max_state, primitive_lib=primitive_lib,
                    mode="structural", allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                )
                if _register(child, "struct_mut", f"struct:{p.get('_niche','p')}", [p["id"]], list(p.get("root_founders", [p["id"]])), proposal_meta=mmeta):
                    if mmeta.get("copy_subgraph"):
                        copy_sub_count += 1
                    break
        else:
            g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib)
            _register(g, "random_soup", "struct_no_parents", [], [g.canonical_key])

    # 6) Structural Novelty (4 slots): sample pool of candidates and pick highest `structural_distance_v9` from archive!
    ref_sigs = archive_sigs[-64:] if archive_sigs else []
    for _ in range(quotas["novelty"]):
        best_cand = None
        best_dist = -1.0
        for _k in range(8):
            if parent_pool and rng.random() < 0.55:
                p = rng.choice(parent_pool)
                gp = GenesisGraphV9.from_dict(p["genome"])
                c_g, mmeta = mutate_genesis_v9(
                    gp, rng, n_muts=rng.choice((2, 3)), max_state=max_state, primitive_lib=primitive_lib,
                    mode="structural", allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                )
                pids, roots = [p["id"]], list(p.get("root_founders", [p["id"]]))
                orig = f"nov_mut:{p.get('_niche','p')}"
            else:
                c_g = sample_random_genesis_v9(
                    rng, max_state=max_state, primitive_lib=primitive_lib,
                    allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                )
                pids, roots, mmeta, orig = [], [c_g.canonical_key], {}, "nov_rand"
            if c_g.canonical_key in seen_ids or c_g.canonical_key in local_seen:
                continue
            csig = analyze_anatomy_v9(c_g)["structural_signature"]
            dist = min((structural_distance_v9(csig, s) for s in ref_sigs), default=1.0)
            if dist > best_dist:
                best_dist = dist
                best_cand = (c_g, orig, pids, roots, {"novelty_min_dist": round(float(dist), 4), **mmeta})
        if best_cand is not None:
            c_g, orig, pids, roots, nmeta = best_cand
            if _register(c_g, "novelty", orig, pids, roots, proposal_meta=nmeta):
                ref_sigs.append(analyze_anatomy_v9(c_g)["structural_signature"])

    # Optional Matched 3-Arm Audit Panels (`audit_per_arm` each of Learned Markov, Shuffled Ctrl, Random Ctrl!)
    # Preselected BEFORE R0 evaluation so audit panels have zero selection bias & bypass early learning cutoffs!
    if audit_per_arm > 0 and audit_round > 0:
        for arm_name in ("learned_markov", "shuffled_ctrl", "random_ctrl"):
            for _ in range(audit_per_arm):
                if arm_name == "learned_markov":
                    tn = rng.choice(("elite_top5", "broad_top25", "specialist"))
                    tm = tiers_map.get(tn)
                    res = _sample_fresh(lambda tm=tm, tn=tn: sample_from_markov_tier_v9(
                        tm, rng, temp=tier_temps[tn], max_state=max_state, primitive_lib=primitive_lib,
                        allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                    ))
                    g, meta = res if res is not None else (sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib), {"fallback_uniform": True})
                    _register(g, "audit_markov", f"audit_mk:{tn}", [], [g.canonical_key], proposal_meta=meta, markov_tier=tn, audit_panel=True, audit_arm=arm_name, audit_rd=audit_round)
                elif arm_name == "shuffled_ctrl":
                    tn = rng.choice(("elite_top5", "broad_top25", "specialist"))
                    tm = shuf_tiers_map.get(tn)
                    res = _sample_fresh(lambda tm=tm, tn=tn: sample_from_markov_tier_v9(
                        tm, rng, temp=tier_temps[tn], max_state=max_state, primitive_lib=primitive_lib,
                        allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                    ))
                    g, meta = res if res is not None else (sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib), {"fallback_uniform": True})
                    _register(g, "audit_shuf", f"audit_shuf:{tn}", [], [g.canonical_key], proposal_meta=meta, markov_tier=tn, audit_panel=True, audit_arm=arm_name, audit_rd=audit_round)
                else:
                    res = _sample_fresh(lambda: sample_random_genesis_v9(
                        rng, max_state=max_state, primitive_lib=primitive_lib,
                        allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard,
                    ))
                    g = res if res is not None else sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib)
                    _register(g, "audit_rand", "audit_rand", [], [g.canonical_key], audit_panel=True, audit_arm=arm_name, audit_rd=audit_round)

    stats = {
        "gen": gen_idx,
        "proposed_total": len(proposals),
        "by_source": dict(Counter(p["proposal_source"] for p in proposals)),
        "crossover_total": cross_total,
        "crossover_fallbacks": cross_fb,
        "crossover_fallback_rate": round(cross_fb / max(1, cross_total), 4),
        "copy_subgraph_applied": copy_sub_count,
        "audit_round": audit_round if audit_per_arm > 0 else 0,
    }
    return proposals, stats


# ---------------------------------------------------------------------------
# Frozen Diverse Finalist Manifest (Before Touching Untouched TEST!)
# ---------------------------------------------------------------------------
def build_finalist_manifest_v9(
    confirmed_r2: list[dict],
    ys_v6: dict[str, GenomeV6],
    ys_evo8: dict[str, GenesisGraphV9],
    top_k: int = 8,
    max_per_root: int = 2,
) -> dict:
    """Freeze diverse finalists BEFORE evaluating untouched TEST:
    top Q (<= max_per_root/family), fast (`fitness`), zero-register, register-using, switchboard, 2-pass, + all 6 refs."""
    selected: list[dict] = []
    seen: set[str] = set()
    root_uses: Counter = Counter()

    def _can(r: dict) -> bool:
        if r["id"] in seen:
            return False
        roots = set(r.get("root_founders") or [r["id"]])
        return all(root_uses[rf] < max_per_root for rf in roots)

    def _add(r: dict, slot: str):
        seen.add(r["id"])
        for rf in set(r.get("root_founders") or [r["id"]]):
            root_uses[rf] += 1
        ws = r.get("world_swap_probe") or {}
        both = float(ws.get("both_correct_frac", 0.0))
        wa = float(ws.get("world_a_acc", 0.0))
        dis = float(ws.get("disabled_reads_acc", 0.0))
        unch_a = float(ws.get("unchanged_acc_a", 0.0))
        unch_b = float(ws.get("unchanged_acc_b", 0.0))
        unch_stab = float(ws.get("unchanged_stability", 0.0))
        lift_a = wa - dis  # Matched single-world lift (enabled A minus disabled A; never subtract single-world from BOTH!)
        demo_swap = bool(_is_read_capable(r) and both >= 0.15 and lift_a >= 0.10)
        selected.append({
            "id": r["id"],
            "kind": "genesis_v9",
            "finalist_slot": slot,
            "dev_quality_q": round(float(r["quality_q"]), 5),
            "dev_fitness": round(float(r["fitness"]), 5),
            "dev_evo8_legacy": round(float(r["evo8_legacy_overall"]), 5),
            "dev_tps": round(float(r["tokens_per_second"]), 1),
            "uses_register": bool(r["uses_register"]),
            "n_reg_reads": int(r.get("anatomy", {}).get("n_reg_reads", 0)),
            "demonstrated_swap_reader": demo_swap,
            "dev_swap_both": round(both, 4),
            "dev_enabled_a_minus_disabled_a": round(lift_a, 4),
            "dev_unchanged_acc": round(0.5 * (unch_a + unch_b), 4),
            "dev_unchanged_stability": round(unch_stab, 4),
            "has_switchboard": bool(r["has_switchboard"]),
            "has_2pass_feedback": bool(r["has_2pass_feedback"]),
            "anatomy_class": r["anatomy_class"],
            "root_founders": list(r.get("root_founders", [r["id"]])),
            "origin": r.get("origin", ""),
            "proposal_source": r.get("proposal_source", ""),
            "stage": r.get("stage", ""),
            "gen": int(r.get("gen", -1)),
            "genome": r["genome"],
        })

    def _reader_rank_key(r: dict):
        ws = r.get("world_swap_probe") or {}
        both = float(ws.get("both_correct_frac", 0.0))
        wa = float(ws.get("world_a_acc", 0.0))
        dis = float(ws.get("disabled_reads_acc", 0.0))
        unch_acc = 0.5 * (float(ws.get("unchanged_acc_a", 0.0)) + float(ws.get("unchanged_acc_b", 0.0)))
        unch_stab = float(ws.get("unchanged_stability", 0.0))
        lift_a = wa - dis
        demo = 1 if (both >= 0.15 and lift_a >= 0.10) else 0
        return (-demo, -both, -unch_acc, -unch_stab, -lift_a, -r["quality_q"], r["id"])

    # 1) Guaranteed diversity finalists (always represented if present in confirmed R2!)
    guaranteed = [
        ("best_quality_q", sorted(confirmed_r2, key=lambda r: (-r["quality_q"], r["id"]))),
        ("fast_fitness", sorted(confirmed_r2, key=lambda r: (-r["fitness"], -r["tokens_per_second"], r["id"]))),
        ("zero_register", sorted([r for r in confirmed_r2 if not r["uses_register"]], key=lambda r: (-r["quality_q"], r["id"]))),
        ("register_using", sorted([r for r in confirmed_r2 if _is_read_capable(r)], key=_reader_rank_key)),
        ("switchboard_routed", sorted([r for r in confirmed_r2 if r["has_switchboard"]], key=lambda r: (-r["quality_q"], r["id"]))),
        ("two_pass_feedback", sorted([r for r in confirmed_r2 if r["has_2pass_feedback"]], key=lambda r: (-r["quality_q"], r["id"]))),
    ]
    for slot, pool in guaranteed:
        for r in pool:
            if _can(r):
                _add(r, slot)
                break

    # 2) Fill up to `top_k` with remaining highest-quality `Q` candidates (respecting root cap!)
    for r in sorted(confirmed_r2, key=lambda x: (-x["quality_q"], -x["fitness"], x["id"])):
        if len(selected) >= top_k:
            break
        if _can(r):
            _add(r, "top_quality_q")

    refs = []
    for name, g6 in ys_v6.items():
        refs.append({"id": name, "kind": "yardstick_v6", "finalist_slot": "reference", "uses_register": False, "genome": g6.to_dict()})
    for name, g9 in ys_evo8.items():
        refs.append({"id": name, "kind": "yardstick_evo8", "finalist_slot": "reference", "uses_register": False, "genome": g9.to_dict()})

    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "max_per_root": int(max_per_root),
        "finalists": selected,
        "references": refs,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--streams-per-worker", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-hours", type=float, default=16.0)
    ap.add_argument("--soup-waves", type=int, default=40)
    ap.add_argument("--mixed-gens", type=int, default=60)
    ap.add_argument("--wave-size", type=int, default=48)
    ap.add_argument("--r0-steps", type=int, default=150)
    ap.add_argument("--r1-steps", type=int, default=550)
    ap.add_argument("--r2-steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--r0-seed", type=int, default=3101)
    ap.add_argument("--r1-seed", type=int, default=3101)
    ap.add_argument("--r2-seeds", type=int, nargs="+", default=[3201, 3202])
    ap.add_argument("--confirm-seeds", type=int, nargs="+", default=[3701, 3702])
    ap.add_argument("--test-seed-offset", type=int, default=150000)
    ap.add_argument("--max-state", type=int, default=2048)
    ap.add_argument("--primitive-lib", type=str, default="evo9", choices=("evo9", "extended", "core"))
    ap.add_argument("--arena-mix", type=str, default="v5_reasoning")
    ap.add_argument("--markov-refit-every", type=int, default=4)
    ap.add_argument("--r2-promo-every", type=int, default=2)
    ap.add_argument("--r2-promo-k", type=int, default=8)
    ap.add_argument("--audit-every", type=int, default=4)
    ap.add_argument("--audit-per-arm", type=int, default=3)
    ap.add_argument("--max-per-root", type=int, default=2)
    ap.add_argument("--final-top-k", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--smoke-split", action="store_true", help="Evaluate on disposable 'smoke' split so dev/test stay untouched!")
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--no-feedback", action="store_true")
    ap.add_argument("--no-switchboard", action="store_true")
    ap.add_argument("--seed", type=int, default=9001)
    args = ap.parse_args()

    root: Path = args.run_dir
    root.mkdir(parents=True, exist_ok=True)
    r0_dir = root / "rung0"
    r1_dir = root / "rung1"
    r2_dir = root / "rung2"
    ys_dir = root / "yardsticks"
    test_dir = root / "final_test"
    mk_dir = root / "markov"
    manifest_dir = root / "manifests"
    stream_cache = root / "stream_cache"
    for d in (r0_dir, r1_dir, r2_dir, ys_dir, test_dir, mk_dir, manifest_dir, stream_cache):
        d.mkdir(parents=True, exist_ok=True)

    dev_split = "smoke" if args.smoke_split else "dev"
    test_split = "smoke" if args.smoke_split else "test"

    cfg_path = root / "config.json"
    cfg_now = {
        "arena_version": ARENA_V9_VERSION,
        "arena_mix": args.arena_mix,
        "primitive_lib": args.primitive_lib,
        "max_state": int(args.max_state),
        "soup_waves": int(args.soup_waves),
        "mixed_gens": int(args.mixed_gens),
        "wave_size": int(args.wave_size),
        "r0_steps": int(args.r0_steps),
        "r1_steps": int(args.r1_steps),
        "r2_steps": int(args.r2_steps),
        "batch_size": int(args.batch_size),
        "r0_seed": int(args.r0_seed),
        "r1_seed": int(args.r1_seed),
        "r2_seeds": [int(s) for s in args.r2_seeds],
        "confirm_seeds": [int(s) for s in args.confirm_seeds],
        "test_seed_offset": int(args.test_seed_offset),
        "markov_refit_every": int(args.markov_refit_every),
        "r2_promo_every": int(args.r2_promo_every),
        "r2_promo_k": int(args.r2_promo_k),
        "audit_every": int(args.audit_every),
        "audit_per_arm": int(args.audit_per_arm),
        "max_per_root": int(args.max_per_root),
        "final_top_k": int(args.final_top_k),
        "eval_n": args.eval_n,
        "smoke_split": bool(args.smoke_split),
        "allow_register": not bool(args.no_register),
        "allow_feedback": not bool(args.no_feedback),
        "allow_switchboard": not bool(args.no_switchboard),
        "seed": int(args.seed),
    }
    strict_keys = (
        "arena_version", "arena_mix", "primitive_lib", "max_state",
        "soup_waves", "mixed_gens", "wave_size",
        "r0_steps", "r1_steps", "r2_steps", "batch_size", "r0_seed", "r1_seed",
        "r2_seeds", "confirm_seeds", "test_seed_offset",
        "markov_refit_every", "r2_promo_every", "r2_promo_k",
        "audit_every", "audit_per_arm", "max_per_root", "final_top_k",
        "eval_n", "smoke_split",
        "allow_register", "allow_feedback", "allow_switchboard", "seed",
    )
    if cfg_path.exists():
        old_cfg = read_json(cfg_path)
        for k in strict_keys:
            if old_cfg.get(k) != cfg_now.get(k):
                raise RuntimeError(f"Resume config mismatch on '{k}': saved={old_cfg.get(k)} vs requested={cfg_now.get(k)}")
    else:
        write_json(cfg_path, cfg_now)

    # Persistent run state (cumulative elapsed time + deterministic RNG + stage flags!)
    state_path = root / "run_state.json"
    if state_path.exists():
        run_state = read_json(state_path)
    else:
        run_state = {
            "elapsed_seconds": 0.0,
            "soup_done": False,
            "mixed_done": False,
            "final_done": False,
            "audit_rounds_done": 0,
        }
        write_json(state_path, run_state)

    session_t0 = time.monotonic()
    base_elapsed = float(run_state.get("elapsed_seconds", 0.0))

    def total_elapsed_hours() -> float:
        return (base_elapsed + (time.monotonic() - session_t0)) / 3600.0

    def checkpoint_state(**updates) -> None:
        run_state.update(updates)
        run_state["elapsed_seconds"] = round(base_elapsed + (time.monotonic() - session_t0), 2)
        write_json(state_path, run_state)

    def _save_rng(r: random.Random) -> list:
        st = r.getstate()
        return [st[0], list(st[1]), st[2]]

    def _load_rng(payload: list) -> random.Random:
        r = random.Random()
        r.setstate((payload[0], tuple(payload[1]), payload[2]))
        return r

    rng = random.Random(args.seed)
    ys_v6, ys_evo8 = build_all_reference_yardsticks_v9()

    try:
        # Pre-generate shared training streams deterministically ONCE so workers never race!
        write_status_v9(root, "RUNNING", "stream_cache", 0, 1)
        all_train_specs = {
            (args.r0_seed, args.r0_steps),
            (args.r1_seed, args.r1_steps),
            *[(s, args.r2_steps) for s in args.r2_seeds],
            *[(s, args.r2_steps) for s in args.confirm_seeds],
        }
        for sd, stp in sorted(all_train_specs):
            build_or_load_stream_v9(stream_cache, seed=sd, steps=stp, batch_size=args.batch_size, arena_mix=args.arena_mix)

        # ------------------------------------------------------------------
        # Phase 0: 6 Read-Only Reference Yardsticks (Dev/Smoke Split, NEVER Bred!)
        # ------------------------------------------------------------------
        ys_manifest_p = manifest_dir / "yardsticks.json"
        if ys_manifest_p.exists():
            ys_jobs = read_json(ys_manifest_p)
        else:
            ys_jobs = []
            for yname, g6 in ys_v6.items():
                for sd in args.r2_seeds:
                    ys_jobs.append(_make_job_v9(
                        ys_dir / f"{yname}_s{sd}.json", stream_cache, g6, "yardstick_v6", yname,
                        rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="yardstick", gen=-1,
                        proposal_source="yardstick", origin=yname, parent_ids=[], root_founders=[yname],
                        promo_role="yardstick", split=dev_split, eval_n=args.eval_n,
                    ))
            for yname, g9 in ys_evo8.items():
                for sd in args.r2_seeds:
                    ys_jobs.append(_make_job_v9(
                        ys_dir / f"{yname}_s{sd}.json", stream_cache, g9, "yardstick_evo8", yname,
                        rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="yardstick", gen=-1,
                        proposal_source="yardstick", origin=yname, parent_ids=[], root_founders=[yname],
                        promo_role="yardstick", split=dev_split, eval_n=args.eval_n,
                    ))
            write_json(ys_manifest_p, ys_jobs)

        if any(not Path(j["path"]).exists() for j in ys_jobs):
            dispatch_workers_v9(root, "yardsticks", ys_jobs, args.n_gpus, args.streams_per_worker, cpu=args.cpu)
        checkpoint_state()

        # Helper: collect current archive state
        seen_ids: set[str] = {r["id"] for r in load_all_rows_v9(r0_dir)}

        # ------------------------------------------------------------------
        # Stage 1: Initial Independent Primordial Soup
        # ------------------------------------------------------------------
        soup_budget_h = args.max_hours * 0.35 if args.mixed_gens > 0 else args.max_hours * 0.85
        for w in range(args.soup_waves):
            if run_state.get("soup_done"):
                break
            wm_path = manifest_dir / f"soup_w{w:03d}.json"
            if wm_path.exists():
                wm = read_json(wm_path)
            else:
                if total_elapsed_hours() >= soup_budget_h and w >= 1:
                    checkpoint_state(soup_done=True, post_soup_rng=_save_rng(rng))
                    break
                r0_jobs = []
                local_seen: set[str] = set()
                for _ in range(args.wave_size):
                    g = None
                    for _try in range(24):
                        cand = sample_random_genesis_v9(
                            rng, max_state=args.max_state, primitive_lib=args.primitive_lib,
                            allow_register=not args.no_register, allow_feedback=not args.no_feedback, allow_switchboard=not args.no_switchboard,
                        )
                        if cand.canonical_key not in seen_ids and cand.canonical_key not in local_seen:
                            g = cand
                            break
                    if g is None:
                        continue
                    local_seen.add(g.canonical_key)
                    r0_jobs.append(_make_job_v9(
                        r0_dir / f"{g.canonical_key}_s{args.r0_seed}.json", stream_cache, g, "genesis_v9", g.canonical_key,
                        rung=0, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="soup", gen=w,
                        proposal_source="random_soup", origin="random_soup",
                        parent_ids=[], root_founders=[g.canonical_key], promo_role="soup",
                        split=dev_split, eval_n=args.eval_n,
                    ))
                wm = {"wave": w, "planned_r0": r0_jobs, "planned_r1": None, "planned_r2": None, "post_r0_rng": _save_rng(rng), "post_r1_rng": None, "post_r2_rng": None, "done": False}
                write_json(wm_path, wm)

            rng = _load_rng(wm["post_r0_rng"])
            for j in wm["planned_r0"]:
                seen_ids.add(j["canonical_key"])

            if any(not Path(j["path"]).exists() for j in wm["planned_r0"]):
                dispatch_workers_v9(root, f"soup_w{w:03d}_r0", wm["planned_r0"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            # Plan R1 deterministically
            if wm["planned_r1"] is None:
                w_r0_rows = [read_json(Path(j["path"])) for j in wm["planned_r0"] if Path(j["path"]).exists()]
                n_w = max(1, len(wm["planned_r0"]))
                k_bpt = max(1, int(round(n_w * 8 / 48)))
                k_slp = max(1, int(round(n_w * 2 / 48)))
                k_div = max(1, int(round(n_w * 4 / 48)))
                k_aud = max(1, int(round(n_w * 2 / 48)))
                r1_picks = _select_r0_to_r1_v9(w_r0_rows, rng, k_bpt, k_slp, k_div, k_aud)
                r1_jobs = []
                for row, role in r1_picks:
                    g = GenesisGraphV9.from_dict(row["genome"])
                    r1_jobs.append(_make_job_v9(
                        r1_dir / f"{row['id']}_s{args.r1_seed}.json", stream_cache, g, "genesis_v9", row["id"],
                        rung=1, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="soup", gen=w,
                        proposal_source=row["proposal_source"], origin=row["origin"],
                        parent_ids=row.get("parent_ids", []), root_founders=row.get("root_founders", [row["id"]]),
                        promo_role=role, split=dev_split, eval_n=args.eval_n,
                        audit_panel=(role == "r0_rand_audit"),
                    ))
                wm["planned_r1"] = r1_jobs
                wm["post_r1_rng"] = _save_rng(rng)
                write_json(wm_path, wm)
            else:
                rng = _load_rng(wm["post_r1_rng"])

            if any(not Path(j["path"]).exists() for j in wm["planned_r1"]):
                dispatch_workers_v9(root, f"soup_w{w:03d}_r1", wm["planned_r1"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            # Periodic R2 promotion during soup
            do_r2 = ((w + 1) % max(1, args.r2_promo_every) == 0) or (w == args.soup_waves - 1)
            if do_r2:
                if wm["planned_r2"] is None:
                    r1_all = load_all_rows_v9(r1_dir)
                    r2_all = load_all_rows_v9(r2_dir)
                    already_r2 = {r["id"] for r in r2_all}
                    r2_cls_cnt = Counter(r.get("anatomy_class", "?") for r in r2_all if r.get("stable"))
                    picks = select_r2_promotions_v9(r1_all, already_r2, r2_cls_cnt, k_total=args.r2_promo_k, max_per_root=args.max_per_root)
                    r2_jobs = []
                    for row, role in picks:
                        g = GenesisGraphV9.from_dict(row["genome"])
                        for sd in args.r2_seeds:
                            r2_jobs.append(_make_job_v9(
                                r2_dir / f"{row['id']}_s{sd}.json", stream_cache, g, "genesis_v9", row["id"],
                                rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                                arena_mix=args.arena_mix, stage="soup", gen=w,
                                proposal_source=row["proposal_source"], origin=row["origin"],
                                parent_ids=row.get("parent_ids", []), root_founders=row.get("root_founders", [row["id"]]),
                                promo_role=role, split=dev_split, eval_n=args.eval_n,
                            ))
                    wm["planned_r2"] = r2_jobs
                    wm["post_r2_rng"] = _save_rng(rng)
                    write_json(wm_path, wm)
                else:
                    rng = _load_rng(wm["post_r2_rng"])
                if any(not Path(j["path"]).exists() for j in wm["planned_r2"]):
                    dispatch_workers_v9(root, f"soup_w{w:03d}_r2", wm["planned_r2"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            wm["done"] = True
            write_json(wm_path, wm)
            checkpoint_state(post_soup_rng=_save_rng(rng))

        if not run_state.get("soup_done"):
            checkpoint_state(soup_done=True, post_soup_rng=_save_rng(rng))
        if run_state.get("post_soup_rng") is not None:
            rng = _load_rng(run_state["post_soup_rng"])

        # ------------------------------------------------------------------
        # Stage 2: Continuous Mixed-Source Evolution (6 Sources + 3-Tier Markov + 3-Arm Audit!)
        # ------------------------------------------------------------------
        evo_budget_h = args.max_hours * 0.88
        latest_mk_model: dict | None = None
        latest_shuf_model: dict | None = None
        audit_round_cur = int(run_state.get("audit_rounds_done", 0))

        for g_idx in range(args.mixed_gens):
            if run_state.get("mixed_done"):
                break
            gm_path = manifest_dir / f"mixed_g{g_idx:03d}.json"

            # Periodically refit 3-Tier Markov + Matched Shuffled Control (always at gen 0!)
            mk_file = mk_dir / f"markov_g{g_idx:03d}.json"
            shuf_file = mk_dir / f"markov_shuf_g{g_idx:03d}.json"
            need_refit = (g_idx == 0) or (g_idx % max(1, args.markov_refit_every) == 0)
            if mk_file.exists() and shuf_file.exists():
                latest_mk_model = read_json(mk_file)
                latest_shuf_model = read_json(shuf_file)
            elif need_refit and not gm_path.exists():
                r0_all = load_all_rows_v9(r0_dir)
                r1_all = load_all_rows_v9(r1_dir)
                r2_all = load_all_rows_v9(r2_dir)
                conf_r2_mk, _ = aggregate_complete_r2_v9(r2_all, args.r2_seeds, require_final=False)
                latest_mk_model = fit_multitier_markov_v9(
                    r0_all, r1_all, conf_r2_mk, primitive_lib=args.primitive_lib, round_idx=g_idx + 1,
                )
                latest_shuf_model = fit_multitier_markov_v9(
                    r0_all, r1_all, conf_r2_mk, primitive_lib=args.primitive_lib, round_idx=g_idx + 1,
                    shuffle_scores_seed=args.seed + 7700 + g_idx,
                )
                write_json(mk_file, latest_mk_model)
                write_json(shuf_file, latest_shuf_model)
            elif latest_mk_model is None:
                # Reload most recent fitted markov on resume
                prev_mks = sorted(mk_dir.glob("markov_g*.json"))
                prev_shufs = sorted(mk_dir.glob("markov_shuf_g*.json"))
                if prev_mks:
                    latest_mk_model = read_json(prev_mks[-1])
                if prev_shufs:
                    latest_shuf_model = read_json(prev_shufs[-1])

            if gm_path.exists():
                gm = read_json(gm_path)
            else:
                if total_elapsed_hours() >= evo_budget_h and g_idx >= 1:
                    checkpoint_state(mixed_done=True)
                    break

                r1_all = load_all_rows_v9(r1_dir)
                r2_all = load_all_rows_v9(r2_dir)
                conf_r2, _ = aggregate_complete_r2_v9(r2_all, args.r2_seeds, require_final=False)
                r2_parents, r1_parents = select_species_parents_v9(conf_r2, r1_all, max_per_root=args.max_per_root)
                archive_sigs = [r.get("structural_signature", "") for r in conf_r2] + [
                    r.get("anatomy", {}).get("structural_signature", "") for r in r1_all[-64:] if r.get("stable")
                ]

                do_audit = (args.audit_per_arm > 0) and ((g_idx == 0) or (g_idx % max(1, args.audit_every) == 0))
                this_audit_rd = (audit_round_cur + 1) if do_audit else 0
                props, pstats = propose_mixed_generation_v9(
                    g_idx, args.wave_size, rng, seen_ids, r2_parents, r1_parents, archive_sigs,
                    latest_mk_model, latest_shuf_model,
                    audit_per_arm=(args.audit_per_arm if do_audit else 0),
                    audit_round=this_audit_rd,
                    max_state=args.max_state, primitive_lib=args.primitive_lib,
                    allow_register=not args.no_register, allow_feedback=not args.no_feedback, allow_switchboard=not args.no_switchboard,
                )
                r0_jobs = []
                for p in props:
                    r0_jobs.append(_make_job_v9(
                        r0_dir / f"{p['id']}_s{args.r0_seed}.json", stream_cache, p["genome"], "genesis_v9", p["id"],
                        rung=0, seed=args.r0_seed, steps=args.r0_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="mixed", gen=g_idx,
                        proposal_source=p["proposal_source"], origin=p["origin"],
                        parent_ids=p["parent_ids"], root_founders=p["root_founders"],
                        promo_role=("audit_panel" if p["audit_panel"] else p["proposal_source"]),
                        split=dev_split, eval_n=args.eval_n,
                        fallback_mut=p["fallback_mut"], proposal_meta=p["proposal_meta"],
                        markov_tier=p["markov_tier"],
                        audit_panel=p["audit_panel"], audit_arm=p["audit_arm"], audit_round=p["audit_round"],
                    ))
                div_m = compute_founder_diversity_metrics(conf_r2, top_k=20)
                gm = {
                    "gen": g_idx,
                    "audit_round": this_audit_rd,
                    "proposal_stats": pstats,
                    "founder_diversity_top20": div_m,
                    "planned_r0": r0_jobs,
                    "planned_r1": None,
                    "planned_r2": None,
                    "post_r0_rng": _save_rng(rng),
                    "post_r1_rng": None,
                    "post_r2_rng": None,
                    "done": False,
                }
                write_json(gm_path, gm)
                append_jsonl(root / "gen_telemetry.jsonl", {
                    "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
                    "gen": g_idx,
                    "n_r2_parents": len(r2_parents),
                    "n_r1_parents": len(r1_parents),
                    **pstats,
                    **div_m,
                })

            rng = _load_rng(gm["post_r0_rng"])
            for j in gm["planned_r0"]:
                seen_ids.add(j["canonical_key"])

            if any(not Path(j["path"]).exists() for j in gm["planned_r0"]):
                dispatch_workers_v9(root, f"mixed_g{g_idx:03d}_r0", gm["planned_r0"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            # Plan R1 deterministically: merit picks + ALL preselected audit panel survivors!
            if gm["planned_r1"] is None:
                g_r0_rows = [read_json(Path(j["path"])) for j in gm["planned_r0"] if Path(j["path"]).exists()]
                merit_r0 = [r for r in g_r0_rows if not r.get("audit_panel")]
                audit_r0 = [r for r in g_r0_rows if r.get("audit_panel") and r.get("stable")]
                n_m = max(1, len(merit_r0))
                k_bpt = max(1, int(round(n_m * 8 / 48)))
                k_slp = max(1, int(round(n_m * 2 / 48)))
                k_div = max(1, int(round(n_m * 4 / 48)))
                k_aud = max(1, int(round(n_m * 2 / 48)))
                r1_picks = _select_r0_to_r1_v9(merit_r0, rng, k_bpt, k_slp, k_div, k_aud)
                r1_jobs = []
                for row, role in r1_picks:
                    g = GenesisGraphV9.from_dict(row["genome"])
                    r1_jobs.append(_make_job_v9(
                        r1_dir / f"{row['id']}_s{args.r1_seed}.json", stream_cache, g, "genesis_v9", row["id"],
                        rung=1, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="mixed", gen=g_idx,
                        proposal_source=row["proposal_source"], origin=row["origin"],
                        parent_ids=row.get("parent_ids", []), root_founders=row.get("root_founders", [row["id"]]),
                        promo_role=role, split=dev_split, eval_n=args.eval_n,
                        fallback_mut=bool(row.get("fallback_mut", False)), proposal_meta=row.get("proposal_meta", {}),
                        markov_tier=row.get("markov_tier", ""),
                        audit_panel=(role == "r0_rand_audit"),
                    ))
                # Carry preselected 3-arm audit panel directly into R1!
                for row in audit_r0:
                    g = GenesisGraphV9.from_dict(row["genome"])
                    r1_jobs.append(_make_job_v9(
                        r1_dir / f"{row['id']}_s{args.r1_seed}.json", stream_cache, g, "genesis_v9", row["id"],
                        rung=1, seed=args.r1_seed, steps=args.r1_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="mixed", gen=g_idx,
                        proposal_source=row["proposal_source"], origin=row["origin"],
                        parent_ids=row.get("parent_ids", []), root_founders=row.get("root_founders", [row["id"]]),
                        promo_role="audit_panel", split=dev_split, eval_n=args.eval_n,
                        markov_tier=row.get("markov_tier", ""),
                        audit_panel=True, audit_arm=row.get("audit_arm", ""), audit_round=int(row.get("audit_round", 0)),
                    ))
                gm["planned_r1"] = r1_jobs
                gm["post_r1_rng"] = _save_rng(rng)
                write_json(gm_path, gm)
            else:
                rng = _load_rng(gm["post_r1_rng"])

            if any(not Path(j["path"]).exists() for j in gm["planned_r1"]):
                dispatch_workers_v9(root, f"mixed_g{g_idx:03d}_r1", gm["planned_r1"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            # Plan R2 deterministically: merit R2 promotions (periodic) + preselected 3-arm audit panel!
            do_merit_r2 = ((g_idx + 1) % max(1, args.r2_promo_every) == 0) or (g_idx == args.mixed_gens - 1)
            has_audit_r1 = any(j.get("audit_panel") and j.get("audit_arm") for j in gm["planned_r1"])
            if do_merit_r2 or has_audit_r1:
                if gm["planned_r2"] is None:
                    r2_jobs = []
                    r2_all = load_all_rows_v9(r2_dir)
                    already_r2 = {r["id"] for r in r2_all}
                    if do_merit_r2:
                        r1_all = load_all_rows_v9(r1_dir)
                        r2_cls_cnt = Counter(r.get("anatomy_class", "?") for r in r2_all if r.get("stable"))
                        picks = select_r2_promotions_v9(r1_all, already_r2, r2_cls_cnt, k_total=args.r2_promo_k, max_per_root=args.max_per_root)
                        for row, role in picks:
                            already_r2.add(row["id"])
                            g = GenesisGraphV9.from_dict(row["genome"])
                            for sd in args.r2_seeds:
                                r2_jobs.append(_make_job_v9(
                                    r2_dir / f"{row['id']}_s{sd}.json", stream_cache, g, "genesis_v9", row["id"],
                                    rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                                    arena_mix=args.arena_mix, stage="mixed", gen=g_idx,
                                    proposal_source=row["proposal_source"], origin=row["origin"],
                                    parent_ids=row.get("parent_ids", []), root_founders=row.get("root_founders", [row["id"]]),
                                    promo_role=role, split=dev_split, eval_n=args.eval_n,
                                    fallback_mut=bool(row.get("fallback_mut", False)), proposal_meta=row.get("proposal_meta", {}),
                                    markov_tier=row.get("markov_tier", ""),
                                ))
                    if has_audit_r1:
                        for j1 in gm["planned_r1"]:
                            if not (j1.get("audit_panel") and j1.get("audit_arm")):
                                continue
                            if not Path(j1["path"]).exists():
                                continue
                            r1_row = read_json(Path(j1["path"]))
                            if (not r1_row.get("stable")) or r1_row["id"] in already_r2:
                                continue
                            already_r2.add(r1_row["id"])
                            g = GenesisGraphV9.from_dict(r1_row["genome"])
                            for sd in args.r2_seeds:
                                r2_jobs.append(_make_job_v9(
                                    r2_dir / f"{r1_row['id']}_s{sd}.json", stream_cache, g, "genesis_v9", r1_row["id"],
                                    rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                                    arena_mix=args.arena_mix, stage="mixed", gen=g_idx,
                                    proposal_source=r1_row["proposal_source"], origin=r1_row["origin"],
                                    parent_ids=r1_row.get("parent_ids", []), root_founders=r1_row.get("root_founders", [r1_row["id"]]),
                                    promo_role="audit_panel", split=dev_split, eval_n=args.eval_n,
                                    markov_tier=r1_row.get("markov_tier", ""),
                                    audit_panel=True, audit_arm=r1_row.get("audit_arm", ""), audit_round=int(r1_row.get("audit_round", 0)),
                                ))
                    gm["planned_r2"] = r2_jobs
                    gm["post_r2_rng"] = _save_rng(rng)
                    write_json(gm_path, gm)
                else:
                    rng = _load_rng(gm["post_r2_rng"])

                if any(not Path(j["path"]).exists() for j in gm["planned_r2"]):
                    dispatch_workers_v9(root, f"mixed_g{g_idx:03d}_r2", gm["planned_r2"], args.n_gpus, args.streams_per_worker, cpu=args.cpu)

            if gm.get("audit_round", 0) > audit_round_cur:
                audit_round_cur = int(gm["audit_round"])
            gm["done"] = True
            write_json(gm_path, gm)
            checkpoint_state(audit_rounds_done=audit_round_cur)

        if not run_state.get("mixed_done"):
            checkpoint_state(mixed_done=True)

        # ------------------------------------------------------------------
        # Stage 3: Frozen Finalist Manifest + Fresh Untouched `final=True` TEST
        # ------------------------------------------------------------------
        if not args.smoke_split:
            if int(args.test_seed_offset) < 10000:
                raise RuntimeError(f"Production final TEST requires disjoint --test-seed-offset >= 10000 (got {args.test_seed_offset})")
            if not set(int(s) for s in args.confirm_seeds).isdisjoint(set(int(s) for s in args.r2_seeds)):
                raise RuntimeError(f"Production --confirm-seeds {args.confirm_seeds} must be disjoint from --r2-seeds {args.r2_seeds}")
        fm_path = root / "final_manifest.json"
        if fm_path.exists():
            final_manifest = read_json(fm_path)
        else:
            r2_all = load_all_rows_v9(r2_dir)
            conf_r2, _ = aggregate_complete_r2_v9(r2_all, args.r2_seeds, require_final=False)
            final_manifest = build_finalist_manifest_v9(
                conf_r2, ys_v6, ys_evo8, top_k=args.final_top_k, max_per_root=args.max_per_root,
            )
            write_json(fm_path, final_manifest)

        ft_manifest_p = manifest_dir / "final_test.json"
        if ft_manifest_p.exists():
            test_jobs = read_json(ft_manifest_p)
        else:
            test_jobs = []
            for item in final_manifest["finalists"]:
                g9 = GenesisGraphV9.from_dict(item["genome"])
                for sd in args.confirm_seeds:
                    test_jobs.append(_make_job_v9(
                        test_dir / f"{item['id']}_s{sd}.json", stream_cache, g9, "genesis_v9", item["id"],
                        rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="final_test", gen=int(item.get("gen", -1)),
                        proposal_source=item.get("proposal_source", ""), origin=item.get("origin", ""),
                        parent_ids=[], root_founders=item.get("root_founders", [item["id"]]),
                        promo_role=item["finalist_slot"], split=test_split, final=True,
                        test_seed_offset=args.test_seed_offset, eval_n=args.eval_n,
                    ))
            for item in final_manifest["references"]:
                if item["kind"] == "yardstick_v6":
                    g_ref = GenomeV6.from_dict(item["genome"])
                else:
                    g_ref = GenesisGraphV9.from_dict(item["genome"])
                for sd in args.confirm_seeds:
                    test_jobs.append(_make_job_v9(
                        test_dir / f"{item['id']}_s{sd}.json", stream_cache, g_ref, item["kind"], item["id"],
                        rung=2, seed=sd, steps=args.r2_steps, batch_size=args.batch_size,
                        arena_mix=args.arena_mix, stage="final_test", gen=-1,
                        proposal_source="yardstick", origin=item["id"],
                        parent_ids=[], root_founders=[item["id"]],
                        promo_role="reference", split=test_split, final=True,
                        test_seed_offset=args.test_seed_offset, eval_n=args.eval_n,
                    ))
            write_json(ft_manifest_p, test_jobs)

        if any(not Path(j["path"]).exists() for j in test_jobs):
            dispatch_workers_v9(root, "final_test", test_jobs, args.n_gpus, args.streams_per_worker, cpu=args.cpu)

        checkpoint_state(final_done=True)
        write_status_v9(root, "COMPLETED", "all_done", len(test_jobs), len(test_jobs), 0, 0, 0, note="Evo9 NM Labs completed cleanly")

    except Exception as exc:
        tb = traceback.format_exc()
        append_error_log_v9(root, f"FATAL {type(exc).__name__}: {exc}\n{tb}")
        write_status_v9(root, "CRASHED", "fatal", note=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
