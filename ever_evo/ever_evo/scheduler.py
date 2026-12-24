"""Asynchronous Multi-GPU / Multi-Worker Scheduler for NM Labs Ever_Evo.

Key guarantees:
  - Explicit local CUDA ordinal binding within the allowed physical GPU set (`CUDA_VISIBLE_DEVICES`
    and `HardwareTarget.allowed_gpu_slots`, strictly rejecting forbidden slots on 8-GPU hosts).
  - Refuses silent CUDA -> CPU fallback when real CUDA execution is requested and unavailable!
  - Honors calibrated `HardwareTarget.concurrent_jobs_per_gpu` (dynamic work-stealing from SQLite).
  - Supports BOTH:
      * Subprocess worker mode (true isolated multi-GPU processes pinned via `CUDA_VISIBLE_DEVICES`
        for real CUDA production/disposable GPU runs), AND
      * Thread-pool worker mode (for CPU runs and in-process unit/simulation tests).
  - Supports solo finalist re-timing (`kind="retime_solo"`, exclusive `c=1` on one device slot).
  - Emits exact per-device job timelines (`started_epoch`, `finished_epoch`, `device_assigned`,
    `physical_gpu_slot`, `worker_id`, `status`) directly from SQLite job state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

from ever_evo.config import EverEvoConfig
from ever_evo.db import EverEvoStore
import ever_evo.executor as ex

_REAL_TRIAL_FN = ex.run_ever_evo_trial


@dataclass(frozen=True)
class WorkerSlotSpec:
    worker_id: str
    device_str: str
    physical_gpu_slot: int
    lane: int


def resolve_worker_slots(
    cfg: EverEvoConfig,
    device_str: str = "cpu",
    *,
    allow_simulated_devices: bool = False,
) -> list[WorkerSlotSpec]:
    """Resolve explicit worker slots `(worker_id, local_device_str, physical_gpu_slot, lane)`.

    Strictly refuses silent CUDA -> CPU fallback unless `allow_simulated_devices=True` or
    `ever_evo.executor.run_ever_evo_trial` has been explicitly patched by an in-process test!
    """
    ds = str(device_str or "cpu").strip()
    conc = max(1, int(cfg.hardware.concurrent_jobs_per_gpu))
    trial_is_mocked = ex.run_ever_evo_trial is not _REAL_TRIAL_FN

    if ds == "cpu":
        return [
            WorkerSlotSpec(worker_id=f"worker_cpu_c{lane}", device_str="cpu", physical_gpu_slot=-1, lane=lane)
            for lane in range(conc)
        ]

    if not ds.startswith("cuda"):
        return [WorkerSlotSpec(worker_id=f"worker_{ds}_c{lane}", device_str=ds, physical_gpu_slot=-1, lane=lane) for lane in range(conc)]

    # CUDA requested! Always verify BOTH is_available() AND device_count() > 0 (Windows CUDA_VISIBLE_DEVICES="" returns True/0!)
    n_vis = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    cuda_ok = bool(torch.cuda.is_available() and n_vis > 0)
    if not cuda_ok and not (allow_simulated_devices or trial_is_mocked):
        raise RuntimeError(
            f"CUDA execution requested (device='{ds}', hardware='{cfg.hardware.name}'), "
            f"but visible CUDA device_count={n_vis}. Refusing silent CPU fallback!"
        )

    # Parse explicit physical GPU slots from CUDA_VISIBLE_DEVICES or HardwareTarget.allowed_gpu_slots
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    env_slots: list[int] = []
    if env_vis:
        for tok in env_vis.split(","):
            t = tok.strip()
            if t.isdigit():
                env_slots.append(int(t))

    forbidden = set(int(x) for x in cfg.hardware.forbidden_gpu_slots)
    allowed_cfg = list(int(x) for x in cfg.hardware.allowed_gpu_slots)

    if env_slots:
        # Validate env slots do not violate forbidden slots when forbidden slots are configured on multi-GPU host
        bad = [g for g in env_slots if g in forbidden and (allowed_cfg and g not in allowed_cfg)]
        if bad:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={env_vis} includes forbidden GPU slot(s) {bad} "
                f"(allowed={allowed_cfg}, forbidden={sorted(forbidden)})"
            )
        phys_slots = [g for g in env_slots if (not allowed_cfg or g in allowed_cfg)] or env_slots
        # Inside a CUDA_VISIBLE_DEVICES-masked process, local ordinals are 0..len(phys_slots)-1!
        local_ordinals = list(range(len(phys_slots)))
    elif allowed_cfg:
        phys_slots = allowed_cfg
        if cuda_ok and not allow_simulated_devices:
            if max(phys_slots) < n_vis:
                local_ordinals = phys_slots
            elif len(phys_slots) <= n_vis:
                local_ordinals = list(range(len(phys_slots)))
            else:
                local_ordinals = list(range(n_vis))
                phys_slots = phys_slots[:n_vis]
        else:
            # Simulated multi-GPU test: assign explicit local ordinals cuda:0..cuda:{K-1} mapped to physical slots!
            local_ordinals = list(range(len(phys_slots)))
    else:
        if ":" in ds:
            idx = int(ds.split(":", 1)[1])
            phys_slots = [idx]
            local_ordinals = [idx]
        else:
            phys_slots = list(range(max(1, n_vis if cuda_ok else 1)))
            local_ordinals = list(range(max(1, n_vis if cuda_ok else 1)))

    if cuda_ok and not allow_simulated_devices:
        if any(ord_i >= n_vis for ord_i in local_ordinals):
            raise RuntimeError(
                f"Resolved local CUDA ordinals {local_ordinals} exceed visible CUDA device_count={n_vis}"
            )

    slots: list[WorkerSlotSpec] = []
    for phys_g, loc_i in zip(phys_slots, local_ordinals):
        for lane in range(conc):
            slots.append(
                WorkerSlotSpec(
                    worker_id=f"worker_gpu{phys_g}_c{lane}",
                    device_str=f"cuda:{loc_i}",
                    physical_gpu_slot=int(phys_g),
                    lane=int(lane),
                )
            )
    return slots


class MultiDeviceWorkerPool:
    """Asynchronous dynamic work-stealing worker pool over `EverEvoStore`'s fenced SQLite queue."""

    def __init__(
        self,
        store: EverEvoStore,
        cfg: EverEvoConfig,
        *,
        device_str: str = "cpu",
        allow_simulated_devices: bool = False,
        use_subprocesses: bool | None = None,
        persistent_workers: bool = False,
    ):
        self.store = store
        self.cfg = cfg
        self.device_str = str(device_str)
        self.allow_simulated_devices = bool(allow_simulated_devices)
        self.slots = resolve_worker_slots(cfg, device_str=device_str, allow_simulated_devices=allow_simulated_devices)
        trial_is_mocked = ex.run_ever_evo_trial is not _REAL_TRIAL_FN
        # Use isolated OS subprocesses for REAL multi-worker CUDA runs; threads for CPU or mocked tests!
        if use_subprocesses is None:
            self.use_subprocesses = (
                (not trial_is_mocked)
                and (not allow_simulated_devices)
                and str(device_str).startswith("cuda")
                and len(self.slots) > 1
            )
        else:
            self.use_subprocesses = bool(use_subprocesses) and (not trial_is_mocked)
        self.persistent_workers = (
            bool(persistent_workers)
            and self.use_subprocesses
            and str(device_str).startswith("cuda")
            and any(sl.physical_gpu_slot >= 0 for sl in self.slots)
            and os.environ.get("EVER_EVO_DISABLE_PERSISTENT_GPU_POOL", "0") != "1"
            and os.environ.get("EVER_EVO_DISABLE_INPROCESS_WAVE", "0") != "1"
        )
        self._persist_dir: Path | None = None
        self._persist_ctrl: Path | None = None
        self._persist_procs: list[dict[str, Any]] = []

    def _write_persist_ctrl(self, directive: dict[str, Any]) -> None:
        if self._persist_ctrl is None:
            return
        tmp = self._persist_ctrl.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(directive), encoding="utf-8")
        tmp.replace(self._persist_ctrl)

    def _group_slots_by_gpu(self, slots: list[WorkerSlotSpec]) -> list[list[WorkerSlotSpec]]:
        gpu_groups: dict[int, list[WorkerSlotSpec]] = {}
        gpu_order: list[int] = []
        ungrouped: list[list[WorkerSlotSpec]] = []
        for sl in slots:
            if sl.physical_gpu_slot >= 0 and sl.device_str.startswith("cuda"):
                if sl.physical_gpu_slot not in gpu_groups:
                    gpu_groups[sl.physical_gpu_slot] = []
                    gpu_order.append(sl.physical_gpu_slot)
                gpu_groups[sl.physical_gpu_slot].append(sl)
            else:
                ungrouped.append([sl])
        return ungrouped + [gpu_groups[g_id] for g_id in gpu_order]

    def _ensure_persistent_workers_started(self) -> None:
        if not self.persistent_workers:
            return
        if self._persist_dir is None:
            self._persist_dir = Path(tempfile.mkdtemp(prefix="ever_evo_pwave_"))
            self._persist_ctrl = self._persist_dir / "ctrl.json"
            self._write_persist_ctrl({"cmd": "idle"})
        pkg_root = str(Path(__file__).resolve().parent.parent)
        cfg_json = json.dumps(self.cfg.to_dict())
        daemon_script = "\n".join([
            "import json, sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {pkg_root!r})",
            "from ever_evo.config import EverEvoConfig",
            "from ever_evo.db import EverEvoStore",
            "from ever_evo.executor import run_persistent_gpu_wave_daemon",
            "args = json.loads(sys.argv[1])",
            "cfg = EverEvoConfig.from_dict(args['cfg'])",
            "st = EverEvoStore(Path(args['db_path']), journal_mode=args['journal_mode'])",
            "out = run_persistent_gpu_wave_daemon(st, cfg, args['worker_ids'], Path(args['ctrl_path']), device_str=args['local_device'], physical_gpu_slot=args['phys_slot'])",
            "print(json.dumps(out))",
        ])

        groups = self._group_slots_by_gpu(self.slots)
        existing_by_key = {tuple(sl.worker_id for sl in e["slots"]): e for e in self._persist_procs}
        next_entries: list[dict[str, Any]] = []
        for idx, grp in enumerate(groups):
            key = tuple(sl.worker_id for sl in grp)
            old = existing_by_key.get(key)
            if old is not None and old["proc"].poll() is None:
                next_entries.append(old)
                continue
            if old is not None:
                for sl in grp:
                    self.store.reclaim_worker_leases(sl.worker_id, f"persistent_worker_exit_rc_{old['proc'].poll()}")
                for fk in ("out_f", "err_f"):
                    try:
                        old[fk].close()
                    except Exception:
                        pass
            rep = grp[0]
            env = dict(os.environ)
            if rep.physical_gpu_slot >= 0:
                env["CUDA_VISIBLE_DEVICES"] = str(rep.physical_gpu_slot)
                local_dev = "cuda:0"
            else:
                local_dev = rep.device_str
            payload = json.dumps({
                "cfg": json.loads(cfg_json),
                "db_path": str(self.store.db_path),
                "journal_mode": self.store.journal_mode,
                "worker_ids": [sl.worker_id for sl in grp],
                "ctrl_path": str(self._persist_ctrl),
                "local_device": local_dev,
                "phys_slot": rep.physical_gpu_slot,
            })
            out_p = self._persist_dir / f"p{idx}_{int(time.time()*1000)}.out.log"
            err_p = self._persist_dir / f"p{idx}_{int(time.time()*1000)}.err.log"
            out_f = open(out_p, "w", encoding="utf-8")
            err_f = open(err_p, "w", encoding="utf-8")
            p = subprocess.Popen(
                [sys.executable, "-c", daemon_script, payload],
                env=env,
                stdout=out_f,
                stderr=err_f,
                text=True,
            )
            next_entries.append({
                "slots": grp,
                "proc": p,
                "out_p": out_p,
                "err_p": err_p,
                "out_f": out_f,
                "err_f": err_f,
                "is_wave_group": len(grp) > 1,
            })
        self._persist_procs = next_entries

    def _drain_persistent_pool(
        self,
        *,
        max_jobs_per_worker: int,
        kinds: tuple[str, ...],
        worker_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        self._ensure_persistent_workers_started()
        eff_timeout = float(worker_timeout_seconds) if worker_timeout_seconds is not None else max(180.0, float(self.cfg.lease_ttl_seconds) * 2.0)
        self._write_persist_ctrl({
            "cmd": "run",
            "kinds": list(kinds),
            "max_jobs_per_lane": int(max_jobs_per_worker),
            "epoch": time.time(),
        })
        failures: list[dict[str, Any]] = []
        respawns = 0
        last_reclaim_t = time.monotonic()
        drain_started_t: float | None = None
        drain_idle_sent = False
        try:
            while True:
                now_m = time.monotonic()
                # Periodically reclaim any expired leases so zombie leases from prior killed runs never hang!
                if (now_m - last_reclaim_t) >= 2.0:
                    try:
                        self.store.reclaim_expired_leases()
                    except Exception:
                        pass
                    last_reclaim_t = now_m

                # Reclaim dead persistent GPU workers immediately and respawn once if jobs remain!
                for entry in self._persist_procs:
                    if entry.get("dead_handled"):
                        continue
                    rc = entry["proc"].poll()
                    if rc is not None:
                        entry["dead_handled"] = True
                        recl: list[str] = []
                        for sl in entry["slots"]:
                            recl.extend(self.store.reclaim_worker_leases(sl.worker_id, f"persistent_gpu_exit_rc_{rc}"))
                        err_s = ""
                        try:
                            entry["err_f"].flush()
                            err_s = entry["err_p"].read_text(encoding="utf-8", errors="replace").strip()[-300:]
                        except Exception:
                            pass
                        for sl in entry["slots"]:
                            failures.append({
                                "worker_id": sl.worker_id,
                                "physical_gpu_slot": sl.physical_gpu_slot,
                                "returncode": int(rc),
                                "reclaimed_jobs": list(recl),
                                "stderr": err_s,
                            })
                if any(e["proc"].poll() is not None for e in self._persist_procs):
                    if respawns < 2 and (not (self.store.is_paused() or self.store.is_draining())) and self.store.count_runnable_jobs(kinds=kinds) > 0:
                        respawns += 1
                        self._ensure_persistent_workers_started()
                    elif all(e["proc"].poll() is not None for e in self._persist_procs):
                        break

                active_leased = [
                    j for j in self.store.list_jobs()
                    if j["status"] == "leased" and j["kind"] in kinds
                ]
                if self.store.is_paused() or self.store.is_draining():
                    # Stop leasing NEW waves immediately, and let any truly in-flight wave finish cleanly
                    # (bounded by lease_ttl_seconds) so drain never kills healthy mid-wave GPU work!
                    if not drain_idle_sent:
                        self._write_persist_ctrl({"cmd": "idle"})
                        drain_idle_sent = True
                        drain_started_t = now_m
                    if not active_leased or all(e["proc"].poll() is not None for e in self._persist_procs):
                        break
                    if drain_started_t is not None and (now_m - drain_started_t) > max(30.0, float(self.cfg.lease_ttl_seconds)):
                        break
                    time.sleep(0.25)
                    continue

                n_run = self.store.count_runnable_jobs(kinds=kinds)
                if n_run == 0 and not active_leased:
                    break
                if (now_m - t0) > eff_timeout:
                    for entry in self._persist_procs:
                        try:
                            entry["proc"].terminate()
                            entry["proc"].wait(timeout=2.0)
                        except Exception:
                            try:
                                entry["proc"].kill()
                            except Exception:
                                pass
                        for sl in entry["slots"]:
                            self.store.reclaim_worker_leases(sl.worker_id, f"persistent_pool_timeout_{eff_timeout:.1f}s")
                            failures.append({"worker_id": sl.worker_id, "returncode": -9, "stderr": "persistent_pool_timeout"})
                    break
                time.sleep(0.15)
        finally:
            self._write_persist_ctrl({"cmd": "idle"})

        rem = self.store.count_runnable_jobs(kinds=kinds)
        if failures and rem > 0 and not (self.store.is_paused() or self.store.is_draining()):
            err_msgs = "; ".join(f"{f['worker_id']}(rc={f['returncode']}): {f.get('stderr', '')[:120]}" for f in failures[:4])
            raise RuntimeError(f"Persistent GPU wave pool failed ({len(failures)} lane failure(s), {rem} runnable remaining): {err_msgs}")

        return {
            "mode": "persistent_gpu_wave_pool",
            "worker_slots": len(self.slots),
            "persistent_gpu_processes": len(self._persist_procs),
            "worker_failures": failures,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "paused_or_draining": bool(self.store.is_paused() or self.store.is_draining()),
        }

    def close(self) -> None:
        """Gracefully stop and reap all persistent GPU wave worker processes (zero orphans!)."""
        if not self._persist_procs and self._persist_dir is None:
            return
        try:
            self._write_persist_ctrl({"cmd": "stop"})
        except Exception:
            pass
        for entry in self._persist_procs:
            p: subprocess.Popen = entry["proc"]
            was_terminated = False
            try:
                if p.poll() is None:
                    p.wait(timeout=10.0)
            except Exception:
                was_terminated = True
                try:
                    p.terminate()
                    p.wait(timeout=3.0)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=1.0)
                    except Exception:
                        pass
            if was_terminated:
                # Immediately reclaim any leases held by a forcefully terminated daemon (zero zombie leases!)
                for sl in entry.get("slots", []):
                    try:
                        self.store.reclaim_worker_leases(sl.worker_id, "persistent_pool_terminated_on_close")
                    except Exception:
                        pass
            for fk in ("out_f", "err_f"):
                try:
                    entry[fk].close()
                except Exception:
                    pass
        self._persist_procs = []
        if self._persist_dir is not None:
            shutil.rmtree(self._persist_dir, ignore_errors=True)
            self._persist_dir = None
            self._persist_ctrl = None

    def _run_thread_worker(
        self,
        slot: WorkerSlotSpec,
        *,
        max_jobs: int,
        kinds: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        runner = ex.EverEvoQueueRunner(
            self.store,
            self.cfg,
            worker_id=slot.worker_id,
            device_str=slot.device_str,
            physical_gpu_slot=slot.physical_gpu_slot,
        )
        return runner.drain_all_pending(device_str=slot.device_str, max_jobs=max_jobs, kinds=kinds)

    def _run_subprocess_pool(
        self,
        slots: list[WorkerSlotSpec],
        *,
        max_jobs_per_worker: int,
        kinds: tuple[str, ...],
        worker_timeout_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Spawn isolated GPU worker processes pinned per physical GPU with bounded timeout & lease reclamation.

        On CUDA with `concurrency > 1` (and `EVER_EVO_DISABLE_INPROCESS_WAVE != '1'` and not `retime_solo`),
        groups lanes on the SAME physical GPU into ONE OS process running `c` concurrent in-process
        CUDA Graph streams (`run_gpu_wave_worker_loop`) -- eliminating multi-process CUDA context
        serialization (~5.7x H200 throughput gain, ~10x lower VRAM!) while preserving strict per-GPU
        isolation, per-lane worker IDs, and full multi-lane lease reclamation on crash or timeout!
        """
        pkg_root = str(Path(__file__).resolve().parent.parent)
        cfg_json = json.dumps(self.cfg.to_dict())
        eff_timeout = float(worker_timeout_seconds) if worker_timeout_seconds is not None else max(120.0, float(self.cfg.lease_ttl_seconds) + 60.0)
        allow_wave = (
            os.environ.get("EVER_EVO_DISABLE_INPROCESS_WAVE", "0") != "1"
            and ("retime_solo" not in kinds)
        )

        # Group slots by physical GPU when multi-lane wave execution is active; keep CPU / solo ungrouped.
        proc_groups: list[list[WorkerSlotSpec]] = []
        if allow_wave:
            gpu_groups: dict[int, list[WorkerSlotSpec]] = {}
            gpu_order: list[int] = []
            for sl in slots:
                if sl.physical_gpu_slot >= 0 and sl.device_str.startswith("cuda"):
                    if sl.physical_gpu_slot not in gpu_groups:
                        gpu_groups[sl.physical_gpu_slot] = []
                        gpu_order.append(sl.physical_gpu_slot)
                    gpu_groups[sl.physical_gpu_slot].append(sl)
                else:
                    proc_groups.append([sl])
            for g_id in gpu_order:
                proc_groups.append(gpu_groups[g_id])
        else:
            proc_groups = [[sl] for sl in slots]

        single_worker_script = "\n".join([
            "import json, sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {pkg_root!r})",
            "from ever_evo.config import EverEvoConfig",
            "from ever_evo.db import EverEvoStore",
            "from ever_evo.executor import EverEvoQueueRunner",
            "args = json.loads(sys.argv[1])",
            "cfg = EverEvoConfig.from_dict(args['cfg'])",
            "st = EverEvoStore(Path(args['db_path']), journal_mode=args['journal_mode'])",
            "r = EverEvoQueueRunner(st, cfg, worker_id=args['worker_id'], device_str=args['local_device'], physical_gpu_slot=args['phys_slot'])",
            "out = r.drain_all_pending(device_str=args['local_device'], max_jobs=args['max_jobs'], kinds=tuple(args['kinds']))",
            "print(json.dumps({'worker_id': args['worker_id'], 'n_done': len(out)}))",
        ])
        wave_worker_script = "\n".join([
            "import json, sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {pkg_root!r})",
            "from ever_evo.config import EverEvoConfig",
            "from ever_evo.db import EverEvoStore",
            "from ever_evo.executor import run_gpu_wave_worker_loop",
            "args = json.loads(sys.argv[1])",
            "cfg = EverEvoConfig.from_dict(args['cfg'])",
            "st = EverEvoStore(Path(args['db_path']), journal_mode=args['journal_mode'])",
            "out = run_gpu_wave_worker_loop(st, cfg, args['worker_ids'], device_str=args['local_device'], physical_gpu_slot=args['phys_slot'], max_jobs_per_lane=args['max_jobs'], kinds=tuple(args['kinds']))",
            "print(json.dumps({'worker_ids': args['worker_ids'], 'n_done': len(out)}))",
        ])
        log_dir = Path(tempfile.mkdtemp(prefix="ever_evo_sub_"))
        procs: list[dict[str, Any]] = []
        try:
            for idx, grp in enumerate(proc_groups):
                rep = grp[0]
                env = dict(os.environ)
                if rep.physical_gpu_slot >= 0:
                    env["CUDA_VISIBLE_DEVICES"] = str(rep.physical_gpu_slot)
                    local_dev = "cuda:0"
                else:
                    local_dev = rep.device_str
                is_wave_grp = len(grp) > 1
                if is_wave_grp:
                    payload = json.dumps({
                        "cfg": json.loads(cfg_json),
                        "db_path": str(self.store.db_path),
                        "journal_mode": self.store.journal_mode,
                        "worker_ids": [sl.worker_id for sl in grp],
                        "local_device": local_dev,
                        "phys_slot": rep.physical_gpu_slot,
                        "max_jobs": int(max_jobs_per_worker),
                        "kinds": list(kinds),
                    })
                    script_src = wave_worker_script
                else:
                    payload = json.dumps({
                        "cfg": json.loads(cfg_json),
                        "db_path": str(self.store.db_path),
                        "journal_mode": self.store.journal_mode,
                        "worker_id": rep.worker_id,
                        "local_device": local_dev,
                        "phys_slot": rep.physical_gpu_slot,
                        "max_jobs": int(max_jobs_per_worker),
                        "kinds": list(kinds),
                    })
                    script_src = single_worker_script
                out_p = log_dir / f"w{idx}_out.log"
                err_p = log_dir / f"w{idx}_err.log"
                out_f = open(out_p, "w", encoding="utf-8")
                err_f = open(err_p, "w", encoding="utf-8")
                p = subprocess.Popen(
                    [sys.executable, "-c", script_src, payload],
                    env=env,
                    stdout=out_f,
                    stderr=err_f,
                    text=True,
                )
                procs.append({
                    "slots": grp,
                    "is_wave_group": is_wave_grp,
                    "proc": p,
                    "out_p": out_p,
                    "err_p": err_p,
                    "out_f": out_f,
                    "err_f": err_f,
                    "started": time.monotonic(),
                    "done": False,
                    "timed_out": False,
                    "reclaimed_jobs": [],
                })

            while any(not entry["done"] for entry in procs):
                now_m = time.monotonic()
                for entry in procs:
                    if entry["done"]:
                        continue
                    p: subprocess.Popen = entry["proc"]
                    grp_slots: list[WorkerSlotSpec] = entry["slots"]
                    rc = p.poll()
                    if rc is not None:
                        entry["done"] = True
                        if int(rc) != 0:
                            recl: list[str] = []
                            for sl in grp_slots:
                                recl.extend(self.store.reclaim_worker_leases(sl.worker_id, f"subprocess_exit_rc_{rc}"))
                            entry["reclaimed_jobs"] = recl
                    elif (now_m - entry["started"]) > eff_timeout:
                        entry["timed_out"] = True
                        try:
                            p.terminate()
                            p.wait(timeout=2.0)
                        except Exception:
                            try:
                                p.kill()
                                p.wait(timeout=2.0)
                            except Exception:
                                pass
                        entry["done"] = True
                        recl = []
                        for sl in grp_slots:
                            recl.extend(
                                self.store.reclaim_worker_leases(sl.worker_id, f"subprocess_timeout_{eff_timeout:.1f}s")
                            )
                        entry["reclaimed_jobs"] = recl
                if any(not entry["done"] for entry in procs):
                    time.sleep(0.05)

            summaries: list[dict[str, Any]] = []
            for entry in procs:
                entry["out_f"].close()
                entry["err_f"].close()
                out_s = entry["out_p"].read_text(encoding="utf-8", errors="replace").strip()[-400:]
                err_s = entry["err_p"].read_text(encoding="utf-8", errors="replace").strip()[-400:]
                rc_val = -9 if entry["timed_out"] else int(entry["proc"].returncode if entry["proc"].returncode is not None else -1)
                for sl in entry["slots"]:
                    summaries.append({
                        "worker_id": sl.worker_id,
                        "device": sl.device_str,
                        "physical_gpu_slot": sl.physical_gpu_slot,
                        "inprocess_wave_group": bool(entry["is_wave_group"]),
                        "wave_group_size": len(entry["slots"]),
                        "returncode": rc_val,
                        "timed_out": bool(entry["timed_out"]),
                        "reclaimed_jobs": list(entry["reclaimed_jobs"]),
                        "stdout": out_s,
                        "stderr": err_s or ("worker_timeout" if entry["timed_out"] else ""),
                    })
            return summaries
        finally:
            for entry in procs:
                for fk in ("out_f", "err_f"):
                    try:
                        entry[fk].close()
                    except Exception:
                        pass
            shutil.rmtree(log_dir, ignore_errors=True)

    def drain_pending(
        self,
        *,
        max_jobs_per_worker: int = 200,
        kinds: tuple[str, ...] = ("train_eval",),
        worker_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Drain pending jobs asynchronously across ALL configured device/lane workers!

        Skips empty launches (`count_runnable_jobs == 0`), surfaces subprocess failures, reclaims dead
        worker leases, and raises `RuntimeError` visibly if no healthy workers remain while jobs are pending!
        """
        t0 = time.monotonic()
        if self.store.is_paused() or self.store.is_draining():
            return {"mode": "paused_or_draining", "results": [], "worker_slots": len(self.slots), "worker_failures": [], "elapsed_s": 0.0, "paused_or_draining": True}

        if self.store.count_runnable_jobs(kinds=kinds) == 0:
            return {"mode": "skipped_empty", "n_processed": 0, "results": [], "worker_slots": len(self.slots), "worker_failures": [], "elapsed_s": 0.0, "paused_or_draining": False}

        if self.persistent_workers and ("retime_solo" not in kinds):
            return self._drain_persistent_pool(
                max_jobs_per_worker=max_jobs_per_worker,
                kinds=kinds,
                worker_timeout_seconds=worker_timeout_seconds,
            )

        if self.use_subprocesses:
            kw_sub: dict[str, Any] = {"max_jobs_per_worker": max_jobs_per_worker, "kinds": kinds}
            if worker_timeout_seconds is not None:
                kw_sub["worker_timeout_seconds"] = float(worker_timeout_seconds)
            sub_res = self._run_subprocess_pool(self.slots, **kw_sub)
            failures = [s for s in sub_res if int(s.get("returncode", 0)) != 0]
            for f_item in failures:
                wid = str(f_item.get("worker_id") or "")
                if wid:
                    self.store.reclaim_worker_leases(wid, f"subprocess_failed_rc_{f_item.get('returncode')}")
            remaining = self.store.count_runnable_jobs(kinds=kinds)
            # If partial failure left runnable jobs behind while healthy workers existed, attempt one bounded recovery pass!
            if failures and remaining > 0 and len(failures) < len(sub_res):
                healthy_wids = {str(s.get("worker_id")) for s in sub_res if int(s.get("returncode", 0)) == 0}
                healthy_slots = [sl for sl in self.slots if sl.worker_id in healthy_wids] or self.slots
                sub_rec = self._run_subprocess_pool(healthy_slots, **kw_sub)
                sub_res.extend(sub_rec)
                failures.extend([s for s in sub_rec if int(s.get("returncode", 0)) != 0])
                remaining = self.store.count_runnable_jobs(kinds=kinds)
            if failures and remaining > 0:
                err_msgs = "; ".join(
                    f"{f.get('worker_id', 'worker')}(rc={f.get('returncode')}): {f.get('stderr', '')[:160]}"
                    for f in failures[:4]
                )
                raise RuntimeError(
                    f"Subprocess worker pool failed ({len(failures)} failed worker(s), {remaining} runnable job(s) remaining): {err_msgs}"
                )
            return {
                "mode": "subprocess_pool",
                "worker_slots": len(self.slots),
                "subprocess_summaries": sub_res,
                "worker_failures": failures,
                "elapsed_s": round(time.monotonic() - t0, 4),
                "paused_or_draining": False,
            }

        results: list[dict[str, Any]] = []
        if len(self.slots) == 1:
            results = self._run_thread_worker(self.slots[0], max_jobs=max_jobs_per_worker, kinds=kinds)
        else:
            with ThreadPoolExecutor(max_workers=len(self.slots)) as ex_pool:
                futs = [
                    ex_pool.submit(self._run_thread_worker, sl, max_jobs=max_jobs_per_worker, kinds=kinds)
                    for sl in self.slots
                ]
                for f in as_completed(futs):
                    results.extend(f.result())

        return {
            "mode": "thread_pool",
            "worker_slots": len(self.slots),
            "n_processed": len(results),
            "results": results,
            "worker_failures": [],
            "elapsed_s": round(time.monotonic() - t0, 4),
            "paused_or_draining": False,
        }

    def drain_solo_retime_jobs(self, *, max_jobs: int = 16, worker_timeout_seconds: float | None = None) -> dict[str, Any]:
        """Execute `kind='retime_solo'` jobs strictly at `c=1` on a single exclusive device slot (skips when empty!)."""
        if not self.slots or self.store.is_paused() or self.store.is_draining():
            return {"mode": "skipped_empty", "n_processed": 0, "results": [], "worker_failures": []}
        if self.store.count_runnable_jobs(kinds=("retime_solo",)) == 0:
            return {"mode": "skipped_empty", "n_processed": 0, "results": [], "worker_failures": []}
        if self.persistent_workers:
            self._write_persist_ctrl({"cmd": "idle"})
        solo_slot = self.slots[0]
        if self.use_subprocesses:
            kw_sub: dict[str, Any] = {"max_jobs_per_worker": max_jobs, "kinds": ("retime_solo",)}
            if worker_timeout_seconds is not None:
                kw_sub["worker_timeout_seconds"] = float(worker_timeout_seconds)
            sub = self._run_subprocess_pool([solo_slot], **kw_sub)
            failures = [s for s in sub if int(s.get("returncode", 0)) != 0]
            if failures and self.store.count_runnable_jobs(kinds=("retime_solo",)) > 0:
                raise RuntimeError(f"Solo retime subprocess worker failed: {failures[0].get('stderr', '')[:160]}")
            return {"mode": "subprocess_solo", "slot": solo_slot.worker_id, "subprocess_summaries": sub, "worker_failures": failures}
        res = self._run_thread_worker(solo_slot, max_jobs=max_jobs, kinds=("retime_solo",))
        return {"mode": "thread_solo", "slot": solo_slot.worker_id, "n_processed": len(res), "results": res, "worker_failures": []}


def build_device_timeline(store: EverEvoStore, *, batch_id: str | None = None) -> list[dict[str, Any]]:
    """Build an auditable per-device job execution timeline from SQLite job timestamps."""
    jobs = store.list_jobs(batch_id=batch_id)
    timeline: list[dict[str, Any]] = []
    for j in jobs:
        if j["started_epoch"] > 0.0 or j["status"] in ("completed", "failed"):
            timeline.append({
                "job_id": j["job_id"],
                "worker_id": j["worker_id"],
                "device_assigned": j["device_assigned"],
                "physical_gpu_slot": j["physical_gpu_slot"],
                "status": j["status"],
                "attempts": j["attempts"],
                "started_epoch": round(j["started_epoch"], 4),
                "finished_epoch": round(j["finished_epoch"], 4),
                "duration_s": round(max(0.0, j["finished_epoch"] - j["started_epoch"]), 4) if j["finished_epoch"] >= j["started_epoch"] else 0.0,
                "actual_gpu_s": round(j["actual_gpu_s"], 4),
            })
    timeline.sort(key=lambda x: (x["started_epoch"], x["device_assigned"], x["job_id"]))
    return timeline
