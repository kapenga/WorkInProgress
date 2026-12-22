"""Evo10 (NM Labs) — Fixed-Host Register Interface Discovery, Within-Host Pareto Frontier & Portability Transfer.

Experimental Architecture:
  - Fixed Search Hosts (3, strictly EQUAL budget per host, NEVER ranked together during discovery):
      `host_evo5_gen27` (1,024 state), `host_evo8_7c608ee3` (4,096 state preserved!), `host_evo8_d17194ce` (1,152 state)
  - Reserved Portability Transfer Host (1, UNTOUCHED during discovery):
      `host_evo6_middle` (1,024 state)
  - Phase 0 (`controls`): Native unmodified baselines + matched `access_disabled` controls per search host + `pos_ctrl`.
  - Phase 1 (`panel`): Full 8-variant structured interface panel per host (2 query sources x 2 return paths x 2 sequential reads = 24 total),
      evaluated at the full pilot horizon (`--steps 1800`, complete seed sets, zero premature culling!).
  - Phase 2 (`evolve`, optional `--evo-rounds > 0`): Bounded interface mutations drawn strictly within each host's Pareto frontier
      (paired BOTH, unchanged-fact acc, knowledge mean, legacy retention vs matched `access_disabled` control).
  - Phase 3 (`transfer_test`): Freezes `transfer_manifest.json` (winning interface + runner-up) BEFORE touching reserved
      `host_evo6_middle` or fresh untouched `final=True` TEST (`--confirm-seeds 4701 4702 --test-seed-offset 180000`),
      retrains on `host_evo6_middle` + matched control, and runs strict 65,536-slot 4.000 MiB sparse transfer verification!

Reliability Architecture (fixing Evo9's live timeout incident permanently):
  - Watchdog monitors atomic worker progress files (`progress_{tag}_a{attempt}_w{wi}.json`) whose monotonic `work_units`
    counter advances ONLY after completed optimizer steps (post-CUDA sync) and eval phase transitions.
  - Resets inactivity deadline ONLY on verified `work_units` advance or completed output JSON.
  - Separate hard wall-clock ceiling (`--max-wall-sec`) vs inactivity stall timeout (`--inactivity-stall-sec`).
  - Isolates remaining timed-out jobs 1-per-worker on the final retry on the EXACT same GPU worker path.
  - Tracks cumulative restarts and cleanly distinguishes `worker_timeout_inactivity`, `worker_timeout_wall`,
    `worker_exit_nonzero`, `build_error`, and `model_unstable`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

from evo_v10_hosts import (
    EVO10_ALL_HOSTS,
    EVO10_RESERVED_HOST,
    EVO10_SEARCH_HOSTS,
    RegisterInterfaceGeneV10,
    build_initial_panel_v10,
    mutate_interface_v10,
    verify_host_has_feedback_cycle_v10,
)
from evo_v10_worlds import ARENA_V10_VERSION, build_or_load_stream_v10

HERE = Path(__file__).resolve().parent
WORKER = HERE / "evo_v10_worker.py"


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


def append_event_log_v10(root: Path, level: str, msg: str) -> None:
    """Separate structured event log (`events.log`) vs actual failures (`error.log`) so retry notices never inflate errors!"""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    line = f"[{ts}] [{level}] {msg.rstrip()}\n"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "events.log").open("a", encoding="utf-8") as f:
            f.write(line)
        if level in ("ERROR", "TIMEOUT", "CRASH", "QUARANTINE"):
            with (root / "error.log").open("a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def write_status_v10(
    root: Path,
    state: str,
    phase: str,
    done: int = 0,
    total: int = 0,
    alive_workers: int = 0,
    total_workers: int = 0,
    cum_restarts: int = 0,
    cum_timeouts: int = 0,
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
        "cumulative_restarts": int(cum_restarts),
        "cumulative_timeouts": int(cum_timeouts),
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


def _quarantine_row_v10(job: dict, failure_kind: str, reason: str) -> None:
    row = {
        "job_id": str(job["job_id"]),
        "host_id": str(job["host_id"]),
        "mode": str(job.get("mode", "learned_access")),
        "stage": str(job.get("stage", "panel")),
        "gen": int(job.get("gen", 0)),
        "interface": job.get("interface"),
        "interface_id": str(job.get("interface_id", job.get("mode", ""))),
        "interface_label": str(job.get("interface_label", job.get("mode", ""))),
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": 0,
        "split": str(job.get("split", "dev")),
        "final": bool(job.get("final", False)),
        "arena_version": ARENA_V10_VERSION,
        "stable": False,
        "failure_kind": failure_kind,
        "abort_reason": reason,
        "quality_q": 0.0,
        "fitness": 0.0,
        "evo8_legacy_overall": 0.0,
        "knowledge_mean": 0.0,
        "world_swap_probe": {},
        "hop2_cf_probe": {},
        "memory_probe": {},
        "reg_telemetry": {},
    }
    write_json(Path(job["path"]), row)


def _read_progress_work_units(pfile: Path, expected_tag: str, expected_attempt: int, expected_w: int) -> tuple[int, str]:
    """Read scoped monotonic `work_units` strictly matching `(dispatch_tag, attempt, worker_idx)`."""
    if not pfile.exists():
        return -1, ""
    try:
        d = read_json(pfile)
        if (
            d.get("dispatch_tag") == expected_tag
            and int(d.get("attempt", -1)) == expected_attempt
            and int(d.get("worker_idx", -1)) == expected_w
        ):
            return int(d.get("work_units", 0)), str(d.get("phase", ""))
    except Exception:
        pass
    return -1, ""


def dispatch_workers_v10(
    root: Path,
    tag: str,
    jobs: list[dict],
    n_gpus: int,
    cpu: bool = False,
    max_retries: int = 2,
    inactivity_stall_sec: float = 300.0,
    max_wall_sec: float = 3600.0,
    progress_every: int = 25,
    counters: dict | None = None,
    worker_script: Path | None = None,
) -> dict:
    """Progress-aware dispatcher:
      - Resets inactivity deadline ONLY when monotonic `work_units` strictly increases OR a new output JSON appears.
      - Separate hard wall-clock ceiling (`max_wall_sec`) distinct from stall inactivity (`inactivity_stall_sec`).
      - Resets stale progress files cleanly before each attempt.
      - On final retry (`attempt == max_retries`), isolates remaining jobs 1-per-worker (exact same GPU worker path!)
        so a slow/stuck peer NEVER strands a healthy job!
    """
    if counters is None:
        counters = {"restarts": 0, "timeouts": 0}
    if not jobs:
        return counters

    wscript = worker_script or WORKER
    if cpu:
        gpu_slots = ["cpu"] * max(1, n_gpus)
    else:
        slots = visible_devices()
        if n_gpus > len(set(slots)) or len(set(slots)) != len(slots):
            raise ValueError(f"{n_gpus} GPUs requested, visible devices={slots}")
        gpu_slots = slots[:n_gpus]

    total_jobs = len(jobs)
    pending = [j for j in jobs if not Path(j["path"]).exists()]
    last_failure_kind: dict[str, str] = {}
    prog_dir = root / "worker_progress"
    prog_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(max_retries + 1):
        if not pending:
            break

        # Final retry isolates remaining jobs 1-per-worker (batched across available GPUs sequentially if > n_gpus)
        if attempt == max_retries and len(pending) > 1:
            waves = [[pending[i : i + len(gpu_slots)]] for i in range(0, len(pending), len(gpu_slots))]
            bucket_sets = [[[j] for j in w[0]] for w in waves]
        else:
            n_w = min(len(gpu_slots), len(pending))
            bucket_sets = [[pending[i::n_w] for i in range(n_w)]]

        any_failed = False
        for w_idx, buckets in enumerate(bucket_sets):
            procs = []
            done_by_w = [0] * len(buckets)
            units_by_w = [-1] * len(buckets)
            now0 = time.monotonic()
            last_prog_by_w = [now0] * len(buckets)
            start_by_w = [now0] * len(buckets)

            for wi, b in enumerate(buckets):
                if not b:
                    continue
                sub_tag = f"{tag}_w{w_idx}" if len(bucket_sets) > 1 else tag
                jfile = root / f"{sub_tag}_a{attempt}_w{wi}.json"
                lfile = jfile.with_suffix(".log")
                pfile = prog_dir / f"progress_{sub_tag}_a{attempt}_w{wi}.json"
                # CRITICAL: Reset any stale progress file before launch!
                if pfile.exists():
                    pfile.unlink()
                write_json(jfile, b)
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                if not cpu:
                    env["CUDA_VISIBLE_DEVICES"] = gpu_slots[wi % len(gpu_slots)]
                cmd = [
                    sys.executable, str(wscript), str(jfile),
                    "--progress-file", str(pfile),
                    "--dispatch-tag", sub_tag,
                    "--attempt", str(attempt),
                    "--worker-idx", str(wi),
                    "--progress-every", str(progress_every),
                ]
                if cpu:
                    cmd.append("--cpu")
                log_fh = lfile.open("w", encoding="utf-8")
                p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                procs.append((wi, p, log_fh, jfile, lfile, pfile, sub_tag, b))

            done0 = sum(1 for j in jobs if Path(j["path"]).exists())
            write_status_v10(root, "RUNNING", tag, done0, total_jobs, len(procs), len(procs), counters["restarts"], counters["timeouts"])

            while procs:
                still = []
                now_m = time.monotonic()
                for wi, p, log_fh, jfile, lfile, pfile, sub_tag, b in procs:
                    d_w = sum(1 for j in b if Path(j["path"]).exists())
                    wu, phase_w = _read_progress_work_units(pfile, sub_tag, attempt, wi)
                    if d_w > done_by_w[wi]:
                        done_by_w[wi] = d_w
                        last_prog_by_w[wi] = now_m
                    if wu > units_by_w[wi]:
                        units_by_w[wi] = wu
                        last_prog_by_w[wi] = now_m

                    rc = p.poll()
                    if rc is None:
                        inact = now_m - last_prog_by_w[wi]
                        wall = now_m - start_by_w[wi]
                        if inact > inactivity_stall_sec:
                            try:
                                p.kill()
                                p.wait(timeout=10)
                            except Exception:
                                pass
                            log_fh.close()
                            counters["timeouts"] += 1
                            any_failed = True
                            for j in b:
                                if not Path(j["path"]).exists():
                                    last_failure_kind[j["job_id"]] = "worker_timeout_inactivity"
                            append_event_log_v10(root, "TIMEOUT", f"{sub_tag} a={attempt} w{wi} STALLED >{int(inactivity_stall_sec)}s (wu={units_by_w[wi]}, phase={phase_w}, done={d_w}/{len(b)})")
                            continue
                        if wall > max_wall_sec:
                            try:
                                p.kill()
                                p.wait(timeout=10)
                            except Exception:
                                pass
                            log_fh.close()
                            counters["timeouts"] += 1
                            any_failed = True
                            for j in b:
                                if not Path(j["path"]).exists():
                                    last_failure_kind[j["job_id"]] = "worker_timeout_wall"
                            append_event_log_v10(root, "TIMEOUT", f"{sub_tag} a={attempt} w{wi} WALL >{int(max_wall_sec)}s (wu={units_by_w[wi]}, phase={phase_w}, done={d_w}/{len(b)})")
                            continue
                        still.append((wi, p, log_fh, jfile, lfile, pfile, sub_tag, b))
                    else:
                        log_fh.close()
                        if rc != 0:
                            any_failed = True
                            tail = ""
                            try:
                                tail = " | ".join(lfile.read_text(encoding="utf-8", errors="replace").splitlines()[-3:])
                            except Exception:
                                pass
                            for j in b:
                                if not Path(j["path"]).exists():
                                    last_failure_kind[j["job_id"]] = "worker_exit_nonzero"
                            append_event_log_v10(root, "CRASH", f"{sub_tag} a={attempt} w{wi} rc={rc} | {tail}")
                procs = still
                done_now = sum(1 for j in jobs if Path(j["path"]).exists())
                write_status_v10(root, "RUNNING", tag, done_now, total_jobs, len(procs), len(buckets), counters["restarts"], counters["timeouts"])
                if procs:
                    time.sleep(0.5)

        pending = [j for j in jobs if not Path(j["path"]).exists()]
        if pending and any_failed and attempt < max_retries:
            counters["restarts"] += 1
            mode_note = "isolated 1-per-worker" if (attempt + 1 == max_retries) else "re-bucketed"
            append_event_log_v10(root, "RETRY", f"{tag} retrying {len(pending)} jobs (attempt={attempt+1}, {mode_note})")

    for j in pending:
        fkind = last_failure_kind.get(j["job_id"], "worker_crash_quarantined")
        append_event_log_v10(root, "QUARANTINE", f"{j['job_id']} ({tag}) -> {fkind} after {max_retries+1} attempts")
        _quarantine_row_v10(j, fkind, f"{fkind}_after_{max_retries+1}_attempts")
    return counters


# ---------------------------------------------------------------------------
# Complete-Seed Aggregation & Strict Within-Host Behavioral Pareto Frontier
# ---------------------------------------------------------------------------
def load_rows_v10(folder: Path) -> list[dict]:
    rows = []
    if not folder.exists():
        return rows
    for p in sorted(folder.glob("*.json")):
        try:
            rows.append(read_json(p))
        except Exception:
            continue
    return rows


def aggregate_complete_v10(rows: list[dict], req_seeds: list[int]) -> tuple[list[dict], list[dict]]:
    """Aggregate by `(host_id, mode, interface_id)`, requiring ALL `req_seeds` stable (0 failed)."""
    req_set = set(int(s) for s in req_seeds)
    by_key: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        k = (str(r.get("host_id", "")), str(r.get("mode", "")), str(r.get("interface_id", "")))
        by_key[k].append(r)

    confirmed, provisional = [], []
    for (host_id, mode, iid), grp in by_key.items():
        per_seed = {int(r["seed"]): r for r in grp if (not req_set or int(r["seed"]) in req_set)}
        st = [per_seed[s] for s in sorted(per_seed) if per_seed[s].get("stable")]
        fl = [per_seed[s] for s in sorted(per_seed) if not per_seed[s].get("stable")]
        if not per_seed:
            continue
        rep = st[0] if st else fl[0]

        def _m(k: str, d: float = 0.0) -> float:
            return float(statistics.mean(float(r.get(k, d)) for r in st)) if st else d

        def _m_sub(parent: str, k: str, d: float = 0.0) -> float:
            vals = [float(r[parent][k]) for r in st if isinstance(r.get(parent), dict) and k in r[parent]]
            return float(statistics.mean(vals)) if vals else d

        ws = {
            wk: _m_sub("world_swap_probe", wk)
            for wk in (
                "world_a_acc", "world_b_acc", "both_correct_frac", "answer_followed_swap_frac",
                "unchanged_acc_a", "unchanged_acc_b", "unchanged_acc_mean", "unchanged_stability",
                "unchanged_incorrect_flip_rate", "empty_store_acc", "shuffled_store_acc",
                "disabled_reads_acc", "enabled_a_minus_disabled_a",
            )
        }
        h2 = {
            "hop1_both": float(statistics.mean(float(r["hop2_cf_probe"]["hop1_only_cf"]["both_correct_frac"]) for r in st if isinstance(r.get("hop2_cf_probe"), dict) and "hop1_only_cf" in r["hop2_cf_probe"])) if st and any(isinstance(r.get("hop2_cf_probe"), dict) and "hop1_only_cf" in r["hop2_cf_probe"] for r in st) else 0.0,
            "hop2_both": float(statistics.mean(float(r["hop2_cf_probe"]["hop2_only_cf"]["both_correct_frac"]) for r in st if isinstance(r.get("hop2_cf_probe"), dict) and "hop2_only_cf" in r["hop2_cf_probe"])) if st and any(isinstance(r.get("hop2_cf_probe"), dict) and "hop2_only_cf" in r["hop2_cf_probe"] for r in st) else 0.0,
        }
        ds = {dk: _m_sub("direct_split", dk) for dk in ("store_required_acc", "inline_acc", "know_direct_overall")}
        rt = {rk: _m_sub("reg_telemetry", rk) for rk in ("reads_per_eval_pos", "bytes_read_per_tok", "pre_answer_bytes_per_pos", "bytes_read_per_site")}
        s4 = {sk: _m_sub("swap_4mb_probe", sk) for sk in ("world_a_acc", "world_b_acc", "both_correct_frac", "unchanged_acc_mean", "unchanged_stability", "disabled_reads_acc")} if any(isinstance(r.get("swap_4mb_probe"), dict) for r in st) else None

        rec = {
            "host_id": host_id,
            "mode": mode,
            "interface_id": iid,
            "interface_label": rep.get("interface_label", iid),
            "interface": rep.get("interface"),
            "stage": rep.get("stage", "panel"),
            "gen": int(rep.get("gen", 0)),
            "origin": rep.get("origin", "panel"),
            "n_stable": len(st),
            "n_failed": len(fl),
            "n_req": len(req_set) if req_set else len(per_seed),
            "quality_q": _m("quality_q"),
            "fitness": _m("fitness"),
            "evo8_legacy_overall": _m("evo8_legacy_overall"),
            "knowledge_mean": _m("knowledge_mean"),
            "tokens_per_second": _m("tokens_per_second"),
            "useful_tokens_per_second": _m("useful_tokens_per_second"),
            "batch1_decode_ms_per_tok": _m("batch1_decode_ms_per_tok"),
            "parameters": int(rep.get("parameters", 0)),
            "host_parameters": int(rep.get("host_parameters", 0)),
            "adapter_parameters": int(rep.get("adapter_parameters", 0)),
            "native_state_floats": int(rep.get("native_state_floats", 0)),
            "adapter_state_floats": int(rep.get("adapter_state_floats", 0)),
            "world_swap_probe": ws,
            "hop2_cf_summary": h2,
            "direct_split": ds,
            "reg_telemetry": rt,
            "swap_4mb_probe": s4,
        }
        if len(fl) == 0 and len(st) >= rec["n_req"]:
            confirmed.append(rec)
        else:
            provisional.append(rec)

    return confirmed, provisional


def select_within_host_frontier_v10(
    host_candidates: list[dict],
    matched_disabled_legacy: float,
) -> list[dict]:
    """Non-dominated behavioral Pareto frontier strictly WITHIN one host!
    Axes maximized:
      1. Paired `both_correct_frac`
      2. Unchanged-fact accuracy `unchanged_acc_mean`
      3. External task performance `knowledge_mean`
      4. Legacy skill retention `evo8_legacy_overall - matched_disabled_legacy`
    """
    cands = [c for c in host_candidates if c.get("mode") == "learned_access"]
    if not cands:
        return []

    def _vec(c: dict) -> tuple[float, float, float, float]:
        ws = c.get("world_swap_probe", {})
        return (
            float(ws.get("both_correct_frac", 0.0)),
            float(ws.get("unchanged_acc_mean", 0.0)),
            float(c.get("knowledge_mean", 0.0)),
            float(c.get("evo8_legacy_overall", 0.0)) - float(matched_disabled_legacy),
        )

    vecs = {c["interface_id"]: _vec(c) for c in cands}
    frontier = []
    for c in cands:
        vc = vecs[c["interface_id"]]
        dominated = False
        for o in cands:
            if o["interface_id"] == c["interface_id"]:
                continue
            vo = vecs[o["interface_id"]]
            if all(a >= b - 1e-9 for a, b in zip(vo, vc)) and any(a > b + 1e-9 for a, b in zip(vo, vc)):
                dominated = True
                break
        if not dominated:
            rec = dict(c)
            rec["legacy_delta_vs_disabled"] = round(vc[3], 4)
            frontier.append(rec)

    frontier.sort(
        key=lambda r: (
            -float(r["world_swap_probe"].get("both_correct_frac", 0.0)),
            -float(r["world_swap_probe"].get("unchanged_acc_mean", 0.0)),
            -float(r.get("knowledge_mean", 0.0)),
            -float(r.get("legacy_delta_vs_disabled", 0.0)),
            r["interface_id"],
        )
    )
    return frontier


def select_transfer_interfaces_v10(
    confirmed_all: list[dict],
    disabled_legacy_by_host: dict[str, float],
) -> list[dict]:
    """Select frozen winner + runner-up interface for reserved `host_evo6_middle` portability transfer.

    Prefers interfaces with repeatable paired retrieval + unchanged accuracy + legacy retention across
    multiple search hosts (never ranking hosts together — aggregates per-interface cross-host rank/lift!).
    """
    by_iface: dict[str, list[dict]] = defaultdict(list)
    for r in confirmed_all:
        if r.get("mode") == "learned_access" and r.get("host_id") in EVO10_SEARCH_HOSTS and r.get("interface"):
            by_iface[r["interface_id"]].append(r)

    scored = []
    for iid, grp in by_iface.items():
        n_hosts = len({x["host_id"] for x in grp})
        mean_both = float(statistics.mean(float(x["world_swap_probe"].get("both_correct_frac", 0.0)) for x in grp))
        mean_unch = float(statistics.mean(float(x["world_swap_probe"].get("unchanged_acc_mean", 0.0)) for x in grp))
        mean_know = float(statistics.mean(float(x.get("knowledge_mean", 0.0)) for x in grp))
        mean_h2 = float(statistics.mean(float(x["hop2_cf_summary"].get("hop2_both", 0.0)) for x in grp))
        mean_leg_d = float(statistics.mean(float(x.get("evo8_legacy_overall", 0.0)) - disabled_legacy_by_host.get(x["host_id"], 0.0) for x in grp))
        # Repeatability bonus when verified on >= 2 hosts with non-trivial BOTH
        hosts_with_both = sum(1 for x in grp if float(x["world_swap_probe"].get("both_correct_frac", 0.0)) >= 0.15)
        scored.append({
            "interface_id": iid,
            "interface_label": grp[0]["interface_label"],
            "interface": grp[0]["interface"],
            "n_hosts_tested": n_hosts,
            "n_hosts_with_retrieval": hosts_with_both,
            "mean_both": round(mean_both, 4),
            "mean_unchanged_acc": round(mean_unch, 4),
            "mean_knowledge": round(mean_know, 4),
            "mean_hop2_both": round(mean_h2, 4),
            "mean_legacy_delta_vs_disabled": round(mean_leg_d, 4),
        })

    scored.sort(
        key=lambda x: (
            -x["n_hosts_with_retrieval"],
            -x["mean_both"],
            -x["mean_unchanged_acc"],
            -x["mean_knowledge"],
            -x["mean_legacy_delta_vs_disabled"],
            x["interface_id"],
        )
    )
    return scored[:2]


def _make_job_v10(
    out_path: Path,
    stream_cache: Path,
    host_id: str,
    mode: str,
    iface: RegisterInterfaceGeneV10 | None,
    seed: int,
    steps: int,
    batch_size: int,
    arena_mix: str,
    stage: str,
    gen: int,
    origin: str,
    split: str,
    final: bool = False,
    test_seed_offset: int = 0,
    eval_n: int | None = None,
    include_4mb: bool = False,
    run_eval_oracle: bool = False,
    telemetry_steps: list[int] | None = None,
    parent_id: str = "",
) -> dict:
    iid = iface.canonical_key if iface is not None else mode
    ilbl = iface.short_label() if iface is not None else mode
    jid = f"{stage}_{host_id}_{iid}_s{seed}"
    return {
        "job_id": jid,
        "path": str(out_path),
        "stream_cache_dir": str(stream_cache),
        "host_id": host_id,
        "mode": mode,
        "interface": iface.to_dict() if iface is not None else None,
        "interface_id": iid,
        "interface_label": ilbl,
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "arena_mix": arena_mix,
        "stage": stage,
        "gen": int(gen),
        "origin": origin,
        "parent_id": parent_id,
        "split": split,
        "final": bool(final),
        "test_seed_offset": int(test_seed_offset),
        "eval_n": eval_n,
        "include_4mb": bool(include_4mb),
        "run_eval_oracle": bool(run_eval_oracle),
        "telemetry_steps": list(telemetry_steps or []),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--long-steps", type=int, default=3600, help="Longer continuation horizon per host (0 = skip)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[4201, 4202])
    ap.add_argument("--confirm-seeds", type=int, nargs="+", default=[4701, 4702])
    ap.add_argument("--test-seed-offset", type=int, default=180000)
    ap.add_argument("--evo-rounds", type=int, default=2, help="Bounded within-host mutation rounds after the 24-variant panel")
    ap.add_argument("--muts-per-host", type=int, default=4)
    ap.add_argument("--arena-mix", type=str, default="v5_reasoning")
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--inactivity-stall-sec", type=float, default=300.0)
    ap.add_argument("--max-wall-sec", type=float, default=3600.0)
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument("--smoke-split", action="store_true")
    ap.add_argument("--skip-4mb-transfer", action="store_true")
    ap.add_argument("--seed", type=int, default=10001)
    args = ap.parse_args()

    # Enforce causal feedback-cycle recurrence across ALL Evo10 competing hosts!
    for h_id in EVO10_ALL_HOSTS:
        cyc = verify_host_has_feedback_cycle_v10(h_id)
        if not cyc["has_feedback_cycle"]:
            raise RuntimeError(f"Evo10 requires feedback-cycle recurrence on every host; rejected '{h_id}': {cyc}")

    root: Path = args.run_dir
    for sub in ("controls", "panel", "evolve", "long_cont", "transfer_test", "manifests", "stream_cache", "worker_progress"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    dev_split = "smoke" if args.smoke_split else "dev"
    test_split = "smoke" if args.smoke_split else "test"
    stream_cache = root / "stream_cache"
    manifest_dir = root / "manifests"

    cfg_now = {
        "arena_version": ARENA_V10_VERSION,
        "arena_mix": args.arena_mix,
        "steps": int(args.steps),
        "long_steps": int(args.long_steps),
        "batch_size": int(args.batch_size),
        "seeds": [int(s) for s in args.seeds],
        "confirm_seeds": [int(s) for s in args.confirm_seeds],
        "test_seed_offset": int(args.test_seed_offset),
        "evo_rounds": int(args.evo_rounds),
        "muts_per_host": int(args.muts_per_host),
        "eval_n": args.eval_n,
        "smoke_split": bool(args.smoke_split),
        "seed": int(args.seed),
    }
    cfg_p = root / "config.json"
    if cfg_p.exists():
        old_cfg = read_json(cfg_p)
        for k, v in cfg_now.items():
            if old_cfg.get(k) != v:
                raise RuntimeError(f"Resume config mismatch on '{k}': saved={old_cfg.get(k)} vs requested={v}")
    else:
        write_json(cfg_p, cfg_now)

    state_p = root / "run_state.json"
    run_state = read_json(state_p) if state_p.exists() else {"cumulative_restarts": 0, "cumulative_timeouts": 0, "done": False}
    counters = {"restarts": int(run_state.get("cumulative_restarts", 0)), "timeouts": int(run_state.get("cumulative_timeouts", 0))}

    def save_state(**upd):
        run_state.update(upd)
        run_state["cumulative_restarts"] = int(counters["restarts"])
        run_state["cumulative_timeouts"] = int(counters["timeouts"])
        write_json(state_p, run_state)

    rng = random.Random(args.seed)
    panel_genes = build_initial_panel_v10()
    default_if = panel_genes[0]

    try:
        # Pre-generate training streams once so workers never race!
        write_status_v10(root, "RUNNING", "stream_cache", 0, 1, 0, 0, counters["restarts"], counters["timeouts"])
        specs = {(s, args.steps) for s in args.seeds} | {(s, args.steps) for s in args.confirm_seeds}
        if args.long_steps > 0:
            specs.add((args.seeds[0], args.long_steps))
        for sd, stp in sorted(specs):
            build_or_load_stream_v10(stream_cache, seed=sd, steps=stp, batch_size=args.batch_size, arena_mix=args.arena_mix)

        # Phase 0: Native unmodified baselines + matched `access_disabled` controls + positive control!
        m0_p = manifest_dir / "phase0_controls.json"
        if m0_p.exists():
            ctrl_jobs = read_json(m0_p)
        else:
            ctrl_jobs = []
            for h_id in EVO10_SEARCH_HOSTS:
                for sd in args.seeds:
                    ctrl_jobs.append(_make_job_v10(
                        root / "controls" / f"{h_id}_native_s{sd}.json", stream_cache, h_id, "native_unmodified", None,
                        sd, args.steps, args.batch_size, args.arena_mix, "controls", 0, "native_baseline", dev_split, eval_n=args.eval_n,
                    ))
                    ctrl_jobs.append(_make_job_v10(
                        root / "controls" / f"{h_id}_disabled_s{sd}.json", stream_cache, h_id, "access_disabled", default_if,
                        sd, args.steps, args.batch_size, args.arena_mix, "controls", 0, "matched_disabled", dev_split, eval_n=args.eval_n,
                    ))
            for sd in args.seeds:
                ctrl_jobs.append(_make_job_v10(
                    root / "controls" / f"pos_ctrl_s{sd}.json", stream_cache, "pos_ctrl_prod_mixed_reader", "pos_ctrl", None,
                    sd, args.steps, args.batch_size, args.arena_mix, "controls", 0, "positive_control", dev_split, eval_n=args.eval_n,
                ))
            write_json(m0_p, ctrl_jobs)
        dispatch_workers_v10(root, "phase0_controls", ctrl_jobs, args.n_gpus, cpu=args.cpu, inactivity_stall_sec=args.inactivity_stall_sec, max_wall_sec=args.max_wall_sec, progress_every=args.progress_every, counters=counters)
        save_state(phase0_done=True)

        # Phase 1: Structured 24-variant panel (8 variants x 3 search hosts, full horizon!)
        m1_p = manifest_dir / "phase1_panel.json"
        if m1_p.exists():
            panel_jobs = read_json(m1_p)
        else:
            panel_jobs = []
            t_steps = [150, 550] if args.steps >= 1000 else []
            for h_id in EVO10_SEARCH_HOSTS:
                for g_if in panel_genes:
                    for sd in args.seeds:
                        panel_jobs.append(_make_job_v10(
                            root / "panel" / f"{h_id}_{g_if.canonical_key}_s{sd}.json", stream_cache, h_id, "learned_access", g_if,
                            sd, args.steps, args.batch_size, args.arena_mix, "panel", 0, "panel_8", dev_split,
                            eval_n=args.eval_n, run_eval_oracle=(sd == args.seeds[0]), telemetry_steps=t_steps,
                        ))
            write_json(m1_p, panel_jobs)
        dispatch_workers_v10(root, "phase1_panel", panel_jobs, args.n_gpus, cpu=args.cpu, inactivity_stall_sec=args.inactivity_stall_sec, max_wall_sec=args.max_wall_sec, progress_every=args.progress_every, counters=counters)
        save_state(phase1_done=True)

        # Compute matched disabled legacy baseline per host
        ctrl_conf, _ = aggregate_complete_v10(load_rows_v10(root / "controls"), args.seeds)
        dis_leg = {r["host_id"]: r["evo8_legacy_overall"] for r in ctrl_conf if r["mode"] == "access_disabled"}

        # Phase 2: Bounded within-host interface mutation rounds (STRICTLY equal budget per host!)
        seen_by_host: dict[str, set[str]] = defaultdict(set)
        for j in panel_jobs:
            seen_by_host[j["host_id"]].add(j["interface_id"])

        for rd in range(1, args.evo_rounds + 1):
            m_rd_p = manifest_dir / f"phase2_evo_r{rd:02d}.json"
            if m_rd_p.exists():
                rd_jobs = read_json(m_rd_p)
                for j in rd_jobs:
                    seen_by_host[j["host_id"]].add(j["interface_id"])
            else:
                all_dev_rows = load_rows_v10(root / "panel") + load_rows_v10(root / "evolve")
                conf_dev, _ = aggregate_complete_v10(all_dev_rows, args.seeds)
                rd_jobs = []
                for h_id in EVO10_SEARCH_HOSTS:
                    h_cands = [r for r in conf_dev if r["host_id"] == h_id]
                    frontier = select_within_host_frontier_v10(h_cands, dis_leg.get(h_id, 0.0))
                    parents = frontier if frontier else h_cands
                    if not parents:
                        continue
                    added = 0
                    for _attempt in range(args.muts_per_host * 12):
                        if added >= args.muts_per_host:
                            break
                        par = rng.choice(parents)
                        p_gene = RegisterInterfaceGeneV10.from_dict(par["interface"])
                        child, _ = mutate_interface_v10(p_gene, rng, n_muts=rng.choice((1, 2)))
                        if child.canonical_key in seen_by_host[h_id]:
                            continue
                        seen_by_host[h_id].add(child.canonical_key)
                        added += 1
                        for sd in args.seeds:
                            rd_jobs.append(_make_job_v10(
                                root / "evolve" / f"{h_id}_{child.canonical_key}_s{sd}.json", stream_cache, h_id, "learned_access", child,
                                sd, args.steps, args.batch_size, args.arena_mix, "evolve", rd, f"mut_r{rd}", dev_split,
                                eval_n=args.eval_n, parent_id=par["interface_id"],
                            ))
                write_json(m_rd_p, rd_jobs)
            dispatch_workers_v10(root, f"phase2_evo_r{rd:02d}", rd_jobs, args.n_gpus, cpu=args.cpu, inactivity_stall_sec=args.inactivity_stall_sec, max_wall_sec=args.max_wall_sec, progress_every=args.progress_every, counters=counters)
            save_state(**{f"phase2_r{rd}_done": True})

        # Optional longer continuation per search host + positive control (`--long-steps`)
        if args.long_steps > 0:
            ml_p = manifest_dir / "phase2b_long_cont.json"
            if ml_p.exists():
                long_jobs = read_json(ml_p)
            else:
                all_dev_rows = load_rows_v10(root / "panel") + load_rows_v10(root / "evolve")
                conf_dev, _ = aggregate_complete_v10(all_dev_rows, args.seeds)
                long_jobs = []
                sd0 = args.seeds[0]
                for h_id in EVO10_SEARCH_HOSTS:
                    front = select_within_host_frontier_v10([r for r in conf_dev if r["host_id"] == h_id], dis_leg.get(h_id, 0.0))
                    if front:
                        top_g = RegisterInterfaceGeneV10.from_dict(front[0]["interface"])
                        long_jobs.append(_make_job_v10(
                            root / "long_cont" / f"{h_id}_{top_g.canonical_key}_L{args.long_steps}_s{sd0}.json",
                            stream_cache, h_id, "learned_access", top_g, sd0, args.long_steps, args.batch_size,
                            args.arena_mix, "long_cont", 0, "long_continuation", dev_split, eval_n=args.eval_n,
                            telemetry_steps=[args.steps],
                        ))
                long_jobs.append(_make_job_v10(
                    root / "long_cont" / f"pos_ctrl_L{args.long_steps}_s{sd0}.json",
                    stream_cache, "pos_ctrl_prod_mixed_reader", "pos_ctrl", None, sd0, args.long_steps, args.batch_size,
                    args.arena_mix, "long_cont", 0, "long_pos_ctrl", dev_split, eval_n=args.eval_n,
                ))
                write_json(ml_p, long_jobs)
            dispatch_workers_v10(root, "phase2b_long_cont", long_jobs, args.n_gpus, cpu=args.cpu, inactivity_stall_sec=args.inactivity_stall_sec, max_wall_sec=args.max_wall_sec, progress_every=args.progress_every, counters=counters)
            save_state(long_cont_done=True)

        # Phase 3: Freeze Transfer Manifest BEFORE Touching Reserved `host_evo6_middle` & Fresh TEST!
        if not args.smoke_split:
            if int(args.test_seed_offset) < 10000:
                raise RuntimeError(f"Production transfer TEST requires disjoint --test-seed-offset >= 10000 (got {args.test_seed_offset})")
            if not set(int(s) for s in args.confirm_seeds).isdisjoint(set(int(s) for s in args.seeds)):
                raise RuntimeError("Production --confirm-seeds must be disjoint from dev --seeds")

        tm_p = root / "transfer_manifest.json"
        if tm_p.exists():
            t_manifest = read_json(tm_p)
        else:
            all_dev_rows = load_rows_v10(root / "panel") + load_rows_v10(root / "evolve")
            conf_dev, _ = aggregate_complete_v10(all_dev_rows, args.seeds)
            winners = select_transfer_interfaces_v10(conf_dev, dis_leg)
            t_manifest = {
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
                "reserved_transfer_host": EVO10_RESERVED_HOST,
                "confirm_seeds": [int(s) for s in args.confirm_seeds],
                "test_seed_offset": int(args.test_seed_offset),
                "selected_interfaces": winners,
            }
            write_json(tm_p, t_manifest)

        m3_p = manifest_dir / "phase3_transfer_test.json"
        if m3_p.exists():
            t_jobs = read_json(m3_p)
        else:
            t_jobs = []
            inc_4mb = not bool(args.skip_4mb_transfer)
            # Reserved host native + matched disabled control + frozen winner & runner-up!
            for sd in args.confirm_seeds:
                t_jobs.append(_make_job_v10(
                    root / "transfer_test" / f"{EVO10_RESERVED_HOST}_native_s{sd}.json", stream_cache,
                    EVO10_RESERVED_HOST, "native_unmodified", None, sd, args.steps, args.batch_size,
                    args.arena_mix, "transfer_test", 0, "transfer_native", test_split, final=True,
                    test_seed_offset=args.test_seed_offset, eval_n=args.eval_n, include_4mb=inc_4mb,
                ))
            for idx_w, w_item in enumerate(t_manifest.get("selected_interfaces", [])):
                w_gene = RegisterInterfaceGeneV10.from_dict(w_item["interface"])
                role = "transfer_winner" if idx_w == 0 else "transfer_runner_up"
                for sd in args.confirm_seeds:
                    if idx_w == 0:
                        t_jobs.append(_make_job_v10(
                            root / "transfer_test" / f"{EVO10_RESERVED_HOST}_disabled_{w_gene.canonical_key}_s{sd}.json",
                            stream_cache, EVO10_RESERVED_HOST, "access_disabled", w_gene, sd, args.steps, args.batch_size,
                            args.arena_mix, "transfer_test", 0, "transfer_matched_disabled", test_split, final=True,
                            test_seed_offset=args.test_seed_offset, eval_n=args.eval_n, include_4mb=inc_4mb,
                        ))
                    t_jobs.append(_make_job_v10(
                        root / "transfer_test" / f"{EVO10_RESERVED_HOST}_{role}_{w_gene.canonical_key}_s{sd}.json",
                        stream_cache, EVO10_RESERVED_HOST, "learned_access", w_gene, sd, args.steps, args.batch_size,
                        args.arena_mix, "transfer_test", 0, role, test_split, final=True,
                        test_seed_offset=args.test_seed_offset, eval_n=args.eval_n, include_4mb=inc_4mb,
                    ))
            write_json(m3_p, t_jobs)

        dispatch_workers_v10(root, "phase3_transfer_test", t_jobs, args.n_gpus, cpu=args.cpu, inactivity_stall_sec=args.inactivity_stall_sec, max_wall_sec=args.max_wall_sec, progress_every=args.progress_every, counters=counters)
        save_state(done=True)
        write_status_v10(root, "COMPLETED", "all_done", len(t_jobs), len(t_jobs), 0, 0, counters["restarts"], counters["timeouts"], note="Evo10 completed cleanly")

    except Exception as exc:
        tb = traceback.format_exc()
        append_event_log_v10(root, "CRASH", f"FATAL {type(exc).__name__}: {exc}\n{tb}")
        write_status_v10(root, "CRASHED", "fatal", 0, 0, 0, 0, counters["restarts"], counters["timeouts"], note=str(exc))
        raise


if __name__ == "__main__":
    main()
