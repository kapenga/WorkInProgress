"""Bulletproof Multi-Stream CUDA-Graph Worker for Evo8 (Giant Soup -> Graph Markov -> Speciated Breeding).

Features:
  - Tiered 3-Point Early Cutoff in Rung 0 (150 steps, 12 streams/GPU):
      * Step 0  (< 5ms): causality == 0.0, finite forward/grad, non-zero grad, param limit, solo speed floor
      * Step 40 (< 0.4s): kills dead/diverging learners (`loss_40 > init_loss - 0.05` or `> 10.0` or NaN)
      * Step 90 (< 0.8s): kills stalled non-compressors (`loss_90 > init_loss - 0.18` or stalled > 4.65)
  - Real Failure Telemetry (Astra Evo7 review): logs actual `max_abs_psi`, `val_bpt`, `peak_node_idx`, and
    failing metric on `eval_state_blowup` instead of masking with placeholder `999.0`!
  - Full provenance logging (`proposal_source`, `markov_round`, `parent_ids`, `root_founders`, `fallback_mut`).
  - Distance-resolved per-task causal memory retention curves + fresh `test_seed_offset` for untouched `final=True` TEST.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from evo_v4_worker import make_lr_schedule_v4, save_atomic
from evo_v5_reasoning_domains import (
    ARENA_V5_VERSION,
    build_eval_suite_v5,
    build_or_load_stream_v5,
    score_axes_v5,
)
from evo_v5_worker import evaluate_arena_v5_with_depths_and_ttc
from evo_v6_soup_worker import RUNG1_FAST_TASKS, build_rung0_probe_batch, eval_rung0_probe, eval_rung1_fast
from evo_v6_topology import GenomeV6, build_model_v6
from evo_v7_worker import eval_functional_memory_probes_v7
from evo_v8_genesis import (
    MAX_PARAMS_V8,
    GenesisGraphV8,
    analyze_anatomy_v8,
    build_model_v8,
    graph_diagram_v8,
)

MIN_SOLO_TPS_V8 = 8_000.0
STEP40_MIN_DROP_V8 = 0.05
STEP90_MIN_DROP_V8 = 0.18
MAX_SAFE_STATE_V8 = 200.0  # Hardware sanity guard; actual peak value & node are always logged!


def _append_worker_error(job_path: Path, msg: str) -> None:
    try:
        err_p = job_path.parent.parent / "error.log"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with err_p.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [worker_v8] {msg.rstrip()}\n")
    except Exception:
        pass


def _reset_slot_state(net: torch.nn.Module, opt: torch.optim.Optimizer, init_weights: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, w0 in zip(net.parameters(), init_weights):
            p.copy_(w0)
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()


def _build_organism_v8(job: dict, seed: int, device: torch.device):
    kind = str(job.get("kind", "genesis_v8"))
    if kind == "yardstick_v6":
        g6 = GenomeV6.from_dict(job["genome"])
        net = build_model_v6(g6, seed=seed, device=device)
        meta = {
            "id": str(job.get("canonical_key", g6.canonical_key)),
            "kind": "yardstick_v6",
            "anatomy": {
                "anatomy_class": "yardstick_ref",
                "is_strict_single_vector": False,
                "is_recurrent": True,
                "n_nodes": len(g6.layers) + 2,
                "n_edges": len(g6.layers) + len(g6.banks) * 2,
                "n_delayed_edges": len(g6.banks),
                "n_cycle_delayed_sources": len(g6.banks),
                "max_delay": 1,
                "state_concentration": round(max(b.dim for b in g6.banks) / max(1, g6.total_state_floats), 4),
                "pre_parallel_nodes": int(g6.first_mem_slot) if g6.branch_mode == "trunk" else 0,
                "core_nodes": max(1, int(g6.last_mem_slot - g6.first_mem_slot)) if g6.branch_mode == "trunk" else len(g6.layers),
                "post_parallel_nodes": int(len(g6.layers) - g6.last_mem_slot) if g6.branch_mode == "trunk" else 0,
                "has_mul_in_cycle": True,
                "has_mul_readout": False,
                "has_gate_in_cycle": True,
                "has_sub_in_cycle": True,
                "has_multi_hop_feedback": True,
                "non_zero_inits": [],
            },
            "diagram": str(job.get("diagram", g6.short_summary())),
            "total_state_floats": int(g6.total_state_floats),
            "eval_genome": g6,
        }
        return net, meta

    g8 = GenesisGraphV8.from_dict(job["genome"])
    net = build_model_v8(g8, seed=seed, device=device)
    an = analyze_anatomy_v8(g8)
    meta = {
        "id": g8.canonical_key,
        "kind": "genesis_v8",
        "anatomy": an,
        "diagram": graph_diagram_v8(g8),
        "total_state_floats": int(g8.total_state_floats),
        "eval_genome": g8,
    }
    return net, meta


def _provenance_fields(job: dict, meta: dict) -> dict:
    return {
        "id": meta["id"],
        "kind": meta["kind"],
        "rung": int(job.get("rung", 0)),
        "final": bool(job.get("final", False)),
        "stage": str(job.get("stage", "soup")),
        "markov_round": int(job.get("markov_round", 0)),
        "gen": int(job.get("gen", -1)),
        "proposal_source": str(job.get("proposal_source", "soup")),
        "origin": str(job.get("origin", "random_soup")),
        "parent_ids": list(job.get("parent_ids", [])),
        "root_founders": list(job.get("root_founders", [meta["id"]])),
        "fallback_mut": bool(job.get("fallback_mut", False)),
        "proposal_meta": dict(job.get("proposal_meta", {})),
        "promo_role": str(job.get("promo_role", "soup")),
        "audit_panel": bool(job.get("audit_panel", False)),
        "anatomy": meta["anatomy"],
        "anatomy_class": meta["anatomy"]["anatomy_class"],
        "diagram": meta["diagram"],
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "test_seed_offset": int(job.get("test_seed_offset", 0)),
    }


def _abort_row_v8(
    job: dict,
    meta: dict,
    stream_hash: str,
    dev_name: str,
    gpu_slot: str,
    param_count: int,
    reason: str,
    solo_tps: float = 0.0,
    init_loss: float = 999.0,
    loss_40: float = 999.0,
    loss_90: float = 999.0,
    steps_done: int = 0,
    seconds: float = 0.0,
    actual_val_bpt: float | None = None,
    actual_max_psi: float | None = None,
    fail_diag: dict | None = None,
    wave_slots: int = 1,
) -> dict:
    row = _provenance_fields(job, meta)
    alloc_s = float(seconds) / max(1, int(wave_slots))
    row.update({
        "steps_done": int(steps_done),
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(param_count),
        "total_state_floats": int(meta["total_state_floats"]),
        "stream_hash": stream_hash,
        "seconds": float(seconds),
        "wave_slots": int(max(1, wave_slots)),
        "allocated_gpu_seconds": round(alloc_s, 4),
        "tokens_per_second": float(solo_tps) if reason in ("too_slow", "eval_state_blowup") else 0.0,
        "init_loss": float(init_loss) if math.isfinite(init_loss) else 999.0,
        "loss_40": float(loss_40) if math.isfinite(loss_40) else 999.0,
        "loss_90": float(loss_90) if math.isfinite(loss_90) else 999.0,
        "loss_mid": 999.0,
        "final_loss": 999.0,
        "slope": 0.0,
        "val_bpt": float(actual_val_bpt) if (actual_val_bpt is not None and math.isfinite(actual_val_bpt)) else 99.0,
        "val_raw64_acc": 0.0,
        "rung1_mean": 0.0,
        "raw_overall": 0.0,
        "axes": {},
        "task_accuracy": {},
        "depth_accuracy": {},
        "memory_probe": {},
        "max_abs_psi": float(actual_max_psi) if (actual_max_psi is not None and math.isfinite(actual_max_psi)) else 999.0,
        "fail_diag": fail_diag or {},
        "stable": False,
        "abort_reason": reason,
    })
    return row


@torch.no_grad()
def _probe_peak_node_diag(
    net: torch.nn.Module,
    probe_toks: torch.Tensor,
    eval_suite: dict | None = None,
    task_name: str | None = None,
    batch_start: int = 0,
    device: torch.device | None = None,
) -> dict:
    """Replay the ACTUAL failing task/batch (falling back to probe_toks) to inspect exact per-node peak activations!"""
    try:
        net.eval()
        src_toks = probe_toks[:16]
        src_label = "rung0_probe"
        if eval_suite and task_name and task_name in eval_suite:
            arr = eval_suite[task_name]["tokens"]
            s0 = max(0, min(int(batch_start), max(0, arr.shape[0] - 1)))
            dev = device or probe_toks.device
            src_toks = torch.as_tensor(arr[s0 : s0 + 16], device=dev, dtype=torch.long)
            src_label = f"{task_name}[{s0}:{s0 + src_toks.shape[0]}]"
        logits, diag = net.forward_logits(src_toks, return_diag=True)
        raw_m = float(diag["max_abs_psi"].item())
        out = {
            "replay_source": src_label,
            "logits_finite": bool(torch.isfinite(logits).all().item()),
            "max_abs_psi": raw_m if math.isfinite(raw_m) else None,
        }
        if "node_max_abs" in diag:
            vec = [float(x) if math.isfinite(float(x)) else None for x in diag["node_max_abs"].detach().cpu().tolist()]
            nonfin_nodes = [i for i, v in enumerate(vec) if v is None]
            finite_pairs = [(i, v) for i, v in enumerate(vec) if v is not None]
            out["node_max_abs"] = [round(v, 3) if v is not None else None for v in vec]
            if nonfin_nodes:
                out["nonfinite_nodes"] = nonfin_nodes
                out["peak_node_idx"] = nonfin_nodes[0]
                out["peak_node_val"] = "nonfinite"
            elif finite_pairs:
                pi, pv = max(finite_pairs, key=lambda kv: kv[1])
                out["peak_node_idx"] = pi
                out["peak_node_val"] = round(pv, 3)
        return out
    except Exception:
        return {}


def _evaluate_and_validate_v8(
    net: torch.nn.Module,
    job: dict,
    meta: dict,
    base: dict,
    rung: int,
    arena_mix: str,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
    batch_size: int,
    stream_hash: str,
    dev_name: str,
    gpu_slot: str,
    param_count: int,
    solo_tps: float,
    init_loss: float,
    loss_40: float,
    loss_90: float,
    steps_done: int,
    elapsed: float,
    wave_slots: int = 1,
) -> dict:
    """UNIFIED post-evaluation stability validator shared across multi-stream GPU AND sequential/CPU worker paths!"""
    if rung == 0:
        val_bpt, val_acc, max_psi = eval_rung0_probe(net, probe_toks, probe_mask)
        if not (math.isfinite(val_bpt) and math.isfinite(max_psi) and max_psi < MAX_SAFE_STATE_V8):
            fdiag = _probe_peak_node_diag(net, probe_toks)
            fdiag["failed_metric"] = "nonfinite_bpt" if not math.isfinite(val_bpt) else ("nonfinite_state" if not math.isfinite(max_psi) else "state_exceeded_200")
            return _abort_row_v8(
                job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
                solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
                steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi, fail_diag=fdiag,
                wave_slots=wave_slots,
            )
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": val_acc,
            "rung1_mean": 0.0,
            "raw_overall": 0.0,
            "axes": {},
            "task_accuracy": {},
            "depth_accuracy": {},
            "memory_probe": {},
            "max_abs_psi": max_psi,
        })
        return base

    if rung == 1:
        r1 = eval_rung1_fast(net, eval_suite, probe_toks, probe_mask, device=device, batch_size=batch_size)
        val_bpt = float(r1["val_bpt"])
        max_psi = float(r1["max_abs_psi"])
        nonfin = bool(r1.get("nonfinite", False))
        if nonfin or not (math.isfinite(val_bpt) and math.isfinite(max_psi) and max_psi < MAX_SAFE_STATE_V8):
            fdiag = _probe_peak_node_diag(
                net, probe_toks, eval_suite=eval_suite,
                task_name=r1.get("peak_task"), batch_start=int(r1.get("peak_batch_start", 0)), device=device,
            )
            fdiag["peak_task"] = r1.get("peak_task")
            fdiag["failed_metric"] = (
                "nonfinite_bpt" if not math.isfinite(val_bpt)
                else ("nonfinite_eval" if (nonfin or not math.isfinite(max_psi)) else "state_exceeded_200")
            )
            return _abort_row_v8(
                job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
                solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
                steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi, fail_diag=fdiag,
                wave_slots=wave_slots,
            )
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": float(r1["val_raw64_acc"]),
            "rung1_mean": float(r1["rung1_mean"]),
            "raw_overall": float(r1["rung1_mean"]),
            "axes": {},
            "task_accuracy": r1["task_accuracy"],
            "depth_accuracy": {},
            "memory_probe": {},
            "max_abs_psi": max_psi,
        })
        return base

    # Rung 2 / Final TEST
    val_bpt, val_acc, probe_psi = eval_rung0_probe(net, probe_toks, probe_mask)
    metrics, telemetry, depth_acc, _ = evaluate_arena_v5_with_depths_and_ttc(
        net, meta["eval_genome"], eval_suite, device=device, batch_size=batch_size
    )
    t_psi = float(telemetry["max_abs_psi"])
    nonfin = bool(telemetry.get("nonfinite", False)) or (not math.isfinite(probe_psi)) or (not math.isfinite(t_psi)) or (not math.isfinite(val_bpt))
    max_psi = float("nan") if (not math.isfinite(probe_psi) or not math.isfinite(t_psi)) else max(probe_psi, t_psi)
    if nonfin or not (math.isfinite(max_psi) and max_psi < MAX_SAFE_STATE_V8):
        bad_t = telemetry.get("first_bad_task") or telemetry.get("peak_task")
        bad_s = int(telemetry.get("first_bad_batch_start", telemetry.get("peak_batch_start", 0)))
        fdiag = _probe_peak_node_diag(net, probe_toks, eval_suite=eval_suite, task_name=bad_t, batch_start=bad_s, device=device)
        fdiag["peak_task"] = telemetry.get("peak_task")
        fdiag["first_bad_task"] = telemetry.get("first_bad_task")
        fdiag["nonfinite_logits"] = bool(telemetry.get("nonfinite_logits", False))
        fdiag["nonfinite_state"] = bool(telemetry.get("nonfinite_state", False))
        fdiag["r2_eval_max_psi"] = t_psi if math.isfinite(t_psi) else None
        fdiag["failed_metric"] = (
            "nonfinite_logits" if telemetry.get("nonfinite_logits")
            else ("nonfinite_bpt" if not math.isfinite(val_bpt)
                  else ("nonfinite_state" if (nonfin or not math.isfinite(max_psi)) else "state_exceeded_200"))
        )
        return _abort_row_v8(
            job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
            solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
            steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi, fail_diag=fdiag,
            wave_slots=wave_slots,
        )

    axes = score_axes_v5(metrics, arena_mix=arena_mix)
    task_acc = {k: float(v["accuracy"]) for k, v in metrics.items()}
    ckpt_path = job.get("save_ckpt")
    if ckpt_path:
        cp = Path(ckpt_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": meta["kind"], "genome": job["genome"], "state_dict": net.state_dict()}, cp)
    mem_probe = eval_functional_memory_probes_v7(net, eval_suite, device=device)
    base.update({
        "val_bpt": val_bpt,
        "val_raw64_acc": val_acc,
        "rung1_mean": float(np.mean([task_acc[k] for k in RUNG1_FAST_TASKS if k in task_acc])),
        "raw_overall": axes["overall"],
        "axes": axes,
        "task_accuracy": task_acc,
        "depth_accuracy": depth_acc,
        "memory_probe": mem_probe,
        "max_abs_psi": max_psi,
    })
    return base


@dataclass
class SlotV8:
    job: dict
    meta: dict
    rung: int
    seed: int
    steps: int
    arena_mix: str
    stream_hash: str
    batches: torch.Tensor
    stream: torch.cuda.Stream
    net: torch.nn.Module
    params: list[torch.nn.Parameter]
    param_count: int
    init_loss: float
    tokens: torch.Tensor
    lr_buf: torch.Tensor
    loss_buf: torch.Tensor
    opt: torch.optim.Optimizer
    graph: torch.cuda.CUDAGraph
    solo_tps: float
    loss_40: float = 999.0
    loss_90: float = 999.0
    loss_mid: float = 999.0
    nan_abort: bool = False
    abort_reason: str | None = None
    steps_done: int = 0


def build_slot_v8(
    job: dict,
    batches: torch.Tensor,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
) -> SlotV8 | dict:
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net, meta = _build_organism_v8(job, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = net.forward_logits(tokens[:8])[:, :8]
        lb = net.forward_logits(other)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            del net
            return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, 0, "step0_fwd_nan")
        prefix_leak = float((la - lb).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {meta['id']}"

    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V8:
        del net
        return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

    init_weights = [p.detach().clone() for p in net.parameters()]
    stream = torch.cuda.Stream(device=device)
    lr_buf = torch.tensor(0.0, device=device, dtype=torch.float32)

    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        net.zero_grad(set_to_none=False)
        ref_loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
        ref_loss.backward()
        params = [p for p in net.parameters() if p.grad is not None]
        init_loss = float(ref_loss.item())
        if not params:
            step0_finite, grad_norm_pos = False, False
        else:
            step0_finite = math.isfinite(init_loss) and all(bool(torch.isfinite(p.grad).all().item()) for p in params)
            grad_norm_pos = step0_finite and any(float(p.grad.abs().max().item()) > 0.0 for p in params)

        if step0_finite and grad_norm_pos:
            opt = torch.optim.AdamW(params, lr=lr_buf, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)
            for _ in range(2):
                opt.zero_grad(set_to_none=False)
                loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                opt.step()
        else:
            opt = None
    stream.synchronize()

    if not step0_finite:
        del opt, net
        return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss)
    if not grad_norm_pos:
        del opt, net
        return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            opt.zero_grad(set_to_none=False)
            loss_buf = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
            loss_buf.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            opt.step()
    stream.synchronize()

    _reset_slot_state(net, opt, init_weights)
    n_burst = min(steps, 10 if rung == 0 else 30)
    torch.cuda.synchronize(device)
    t_b0 = time.monotonic()
    for step_idx in range(1, n_burst + 1):
        with torch.cuda.stream(stream):
            tokens.copy_(batches[(step_idx - 1) % batches.shape[0]], non_blocking=True)
            lr_buf.copy_(lr_sched[step_idx - 1], non_blocking=True)
            graph.replay()
    torch.cuda.synchronize(device)
    burst_elapsed = max(1e-6, time.monotonic() - t_b0)
    solo_tps = float((n_burst * B * T) / burst_elapsed)
    early_nan = not bool(torch.isfinite(loss_buf).item())

    if (not early_nan) and solo_tps < MIN_SOLO_TPS_V8 and meta["kind"] != "yardstick_v6":
        del graph, opt, net
        return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "too_slow", solo_tps=solo_tps, init_loss=init_loss, seconds=burst_elapsed)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return SlotV8(
        job=job,
        meta=meta,
        rung=rung,
        seed=seed,
        steps=steps,
        arena_mix=arena_mix,
        stream_hash=stream_hash,
        batches=batches,
        stream=stream,
        net=net,
        params=params,
        param_count=param_count,
        init_loss=init_loss,
        tokens=tokens,
        lr_buf=lr_buf,
        loss_buf=loss_buf,
        opt=opt,
        graph=graph,
        solo_tps=solo_tps,
        nan_abort=early_nan,
        abort_reason="early_nan" if early_nan else None,
    )


def finalize_slot_v8(
    slot: SlotV8,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    wave_elapsed: float,
    wave_n: int,
    device: torch.device,
) -> dict:
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")
    B, T = slot.tokens.shape
    final_loss = float(slot.loss_buf.item())
    if slot.nan_abort or not math.isfinite(final_loss):
        reason = slot.abort_reason or "nan_diverge"
        return _abort_row_v8(
            slot.job, slot.meta, slot.stream_hash, dev_name, gpu_slot, slot.param_count, reason,
            solo_tps=slot.solo_tps, init_loss=slot.init_loss, loss_40=slot.loss_40, loss_90=slot.loss_90,
            steps_done=slot.steps_done, seconds=wave_elapsed, wave_slots=wave_n,
        )

    slope = max(0.0, (slot.loss_mid - final_loss)) if math.isfinite(slot.loss_mid) else 0.0
    base = _provenance_fields(slot.job, slot.meta)
    base.update({
        "steps_done": slot.steps_done,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": slot.param_count,
        "total_state_floats": slot.meta["total_state_floats"],
        "stream_hash": slot.stream_hash,
        "seconds": float(wave_elapsed),
        "wave_slots": int(max(1, wave_n)),
        "allocated_gpu_seconds": round(float(wave_elapsed) / max(1, wave_n), 4),
        "tokens_per_second": float(slot.solo_tps),
        "wave_aggregate_tps": float((wave_n * slot.steps * B * T) / max(1e-6, wave_elapsed)),
        "init_loss": float(slot.init_loss),
        "loss_40": float(slot.loss_40) if math.isfinite(slot.loss_40) else float(final_loss),
        "loss_90": float(slot.loss_90) if math.isfinite(slot.loss_90) else float(final_loss),
        "loss_mid": float(slot.loss_mid) if math.isfinite(slot.loss_mid) else float(final_loss),
        "final_loss": float(final_loss),
        "slope": float(slope),
        "fail_diag": {},
        "stable": True,
        "abort_reason": None,
    })

    return _evaluate_and_validate_v8(
        net=slot.net,
        job=slot.job,
        meta=slot.meta,
        base=base,
        rung=slot.rung,
        arena_mix=slot.arena_mix,
        eval_suite=eval_suite,
        probe_toks=probe_toks,
        probe_mask=probe_mask,
        device=device,
        batch_size=min(256, max(64, B)),
        stream_hash=slot.stream_hash,
        dev_name=dev_name,
        gpu_slot=gpu_slot,
        param_count=slot.param_count,
        solo_tps=slot.solo_tps,
        init_loss=slot.init_loss,
        loss_40=slot.loss_40,
        loss_90=slot.loss_90,
        steps_done=slot.steps_done,
        elapsed=wave_elapsed,
        wave_slots=wave_n,
    )


def run_wave_gpu_v8(
    wave_jobs: list[dict],
    batches: torch.Tensor,
    stream_hash: str,
    lr_sched: torch.Tensor,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
) -> None:
    slots: list[SlotV8] = []
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    for job in wave_jobs:
        try:
            res = build_slot_v8(job, batches, stream_hash, lr_sched, device)
        except Exception as exc:
            if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                for s in slots:
                    del s.graph, s.opt, s.net
                slots.clear()
                torch.cuda.empty_cache()
                raise
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error(Path(job["path"]), f"BUILD_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v8")), "anatomy": {"anatomy_class": "build_error"}, "diagram": "", "total_state_floats": 0}
            res = _abort_row_v8(job, g_meta, stream_hash, dev_name, gpu_slot, 0, f"build_error:{type(exc).__name__}")
        if isinstance(res, dict):
            save_atomic(Path(job["path"]), res)
            print(f"R{res['rung']} ABORT {res['id']} | reason={res['abort_reason']}", flush=True)
        else:
            slots.append(res)

    if not slots:
        return

    steps = slots[0].steps
    rung = slots[0].rung
    check_40 = 40 if (rung == 0 and steps >= 60) else -1
    check_90 = 90 if (rung == 0 and steps >= 110) else -1
    mid_step = max(25, (steps * 2) // 3)

    torch.cuda.synchronize(device)
    t_w0 = time.monotonic()
    for step_idx in range(1, steps + 1):
        b_t = batches[(step_idx - 1) % batches.shape[0]]
        lr_t = lr_sched[step_idx - 1]
        active_any = False
        for s in slots:
            if s.nan_abort:
                continue
            active_any = True
            with torch.cuda.stream(s.stream):
                s.tokens.copy_(b_t, non_blocking=True)
                s.lr_buf.copy_(lr_t, non_blocking=True)
                s.graph.replay()
                s.steps_done = step_idx
        if not active_any:
            break

        if step_idx == check_40:
            torch.cuda.synchronize(device)
            for s in slots:
                if s.nan_abort:
                    continue
                lv = float(s.loss_buf.item())
                s.loss_40 = lv
                if (not math.isfinite(lv)) or lv > 10.0:
                    s.nan_abort = True
                    s.abort_reason = "step40_nan"
                elif (s.meta["kind"] != "yardstick_v6") and (not s.job.get("audit_panel", False)) and (lv > s.init_loss - STEP40_MIN_DROP_V8):
                    s.nan_abort = True
                    s.abort_reason = "step40_no_learn"
        elif step_idx == check_90:
            torch.cuda.synchronize(device)
            for s in slots:
                if s.nan_abort:
                    continue
                lv = float(s.loss_buf.item())
                s.loss_90 = lv
                if (not math.isfinite(lv)) or lv > 10.0:
                    s.nan_abort = True
                    s.abort_reason = "step90_nan"
                elif (s.meta["kind"] != "yardstick_v6") and (not s.job.get("audit_panel", False)):
                    if (lv > s.init_loss - STEP90_MIN_DROP_V8) or (lv > 4.65 and (s.loss_40 - lv) < 0.04):
                        s.nan_abort = True
                        s.abort_reason = "step90_stalled"
        elif step_idx == mid_step:
            torch.cuda.synchronize(device)
            for s in slots:
                if s.nan_abort:
                    continue
                lv = float(s.loss_buf.item())
                s.loss_mid = lv
                if (not math.isfinite(lv)) or lv > 12.0:
                    s.nan_abort = True
                    s.abort_reason = "mid_nan"
        elif step_idx % 200 == 0:
            torch.cuda.synchronize(device)
            for s in slots:
                if not s.nan_abort:
                    lv = float(s.loss_buf.item())
                    if (not math.isfinite(lv)) or lv > 12.0:
                        s.nan_abort = True
                        s.abort_reason = "nan_diverge"

    torch.cuda.synchronize(device)
    wave_elapsed = max(1e-6, time.monotonic() - t_w0)

    for s in slots:
        try:
            row = finalize_slot_v8(s, eval_suite, probe_toks, probe_mask, wave_elapsed, len(slots), device)
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error(Path(s.job["path"]), f"EVAL_ERR id={s.meta['id']} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            row = _abort_row_v8(s.job, s.meta, s.stream_hash, dev_name, gpu_slot, s.param_count, f"eval_error:{type(exc).__name__}", seconds=wave_elapsed)
        save_atomic(Path(s.job["path"]), row)
        print(
            f"R{row['rung']} DONE {row['id']} [{row['proposal_source']}/{row['anatomy_class']}] | "
            f"stable={row['stable']} ({row['abort_reason'] or 'ok'}) | BPT={row['val_bpt']:.3f} | "
            f"R1={100.0 * row['rung1_mean']:.1f}% | RAW={100.0 * row['raw_overall']:.2f}% | solo={row['tokens_per_second']:.0f}",
            flush=True,
        )

    for s in slots:
        del s.graph, s.opt, s.net
    slots.clear()
    torch.cuda.empty_cache()


def run_job_seq_v8(
    job: dict,
    batches_cpu: np.ndarray,
    stream_hash: str,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
) -> dict:
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = "cpu" if device.type == "cpu" else torch.cuda.get_device_name(device)
    gpu_slot = "cpu" if device.type == "cpu" else os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net, meta = _build_organism_v8(job, seed=seed, device=device)
    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V8:
        return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "param_limit")
    tokens0 = torch.as_tensor(batches_cpu[0], device=device, dtype=torch.long)
    B, T = tokens0.shape

    with torch.no_grad():
        other = tokens0[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = net.forward_logits(tokens0[:8])[:, :8]
        lb = net.forward_logits(other)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_fwd_nan")
        assert float((la - lb).abs().max().item()) == 0.0

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01)
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, torch.device("cpu"))

    t0 = time.monotonic()
    init_loss, loss_40, loss_90, loss_mid, final_loss = 999.0, 999.0, 999.0, 999.0, 999.0
    check_40 = 40 if (rung == 0 and steps >= 60) else -1
    check_90 = 90 if (rung == 0 and steps >= 110) else -1
    mid_step = max(2, (steps * 2) // 3)

    for step_idx in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = float(lr_sched[step_idx - 1].item())
        bt = torch.as_tensor(batches_cpu[(step_idx - 1) % batches_cpu.shape[0]], device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net.forward_logits(bt).flatten(0, 1), bt.flatten())
        lv = float(loss.item())
        if step_idx == 1:
            init_loss = lv
        if not math.isfinite(lv) or lv > 12.0:
            return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "nan_diverge", init_loss=init_loss, steps_done=step_idx)
        loss.backward()
        if step_idx == 1:
            g_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in params)
            g_nz = any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in params)
            if not g_ok:
                return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss, steps_done=1)
            if not g_nz:
                return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss, steps_done=1)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        final_loss = lv
        if step_idx == check_40:
            loss_40 = lv
            if meta["kind"] != "yardstick_v6" and (not job.get("audit_panel", False)) and lv > init_loss - STEP40_MIN_DROP_V8:
                return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step40_no_learn", init_loss=init_loss, loss_40=lv, steps_done=step_idx)
        if step_idx == check_90:
            loss_90 = lv
            if meta["kind"] != "yardstick_v6" and (not job.get("audit_panel", False)) and ((lv > init_loss - STEP90_MIN_DROP_V8) or (lv > 4.65 and (loss_40 - lv) < 0.04)):
                return _abort_row_v8(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step90_stalled", init_loss=init_loss, loss_40=loss_40, loss_90=lv, steps_done=step_idx)
        if step_idx == mid_step:
            loss_mid = lv

    elapsed = max(1e-6, time.monotonic() - t0)
    tps = float((steps * B * T) / elapsed)
    slope = max(0.0, loss_mid - final_loss) if math.isfinite(loss_mid) else 0.0
    row = _provenance_fields(job, meta)
    row.update({
        "steps_done": steps,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": param_count,
        "total_state_floats": meta["total_state_floats"],
        "stream_hash": stream_hash,
        "seconds": elapsed,
        "wave_slots": 1,
        "allocated_gpu_seconds": round(float(elapsed), 4),
        "tokens_per_second": tps,
        "init_loss": init_loss,
        "loss_40": loss_40 if math.isfinite(loss_40) else final_loss,
        "loss_90": loss_90 if math.isfinite(loss_90) else final_loss,
        "loss_mid": loss_mid if math.isfinite(loss_mid) else final_loss,
        "final_loss": final_loss,
        "slope": slope,
        "fail_diag": {},
        "stable": True,
        "abort_reason": None,
    })
    return _evaluate_and_validate_v8(
        net=net,
        job=job,
        meta=meta,
        base=row,
        rung=rung,
        arena_mix=arena_mix,
        eval_suite=eval_suite,
        probe_toks=probe_toks,
        probe_mask=probe_mask,
        device=device,
        batch_size=min(256, max(32, B)),
        stream_hash=stream_hash,
        dev_name=dev_name,
        gpu_slot=gpu_slot,
        param_count=param_count,
        solo_tps=tps,
        init_loss=init_loss,
        loss_40=loss_40,
        loss_90=loss_90,
        steps_done=steps,
        elapsed=elapsed,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs_json", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--streams", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    pending = [j for j in jobs if not Path(j["path"]).exists()]
    if not pending:
        return

    eval_cache: dict[tuple, tuple[dict, torch.Tensor, torch.Tensor]] = {}
    stream_cache: dict[tuple, tuple[np.ndarray, str]] = {}

    def get_eval(arena_mix: str, eval_n: int | None, final: bool = False, seed_offset: int = 0):
        k = (arena_mix, eval_n, bool(final), int(seed_offset))
        if k not in eval_cache:
            suite = build_eval_suite_v5(final=bool(final), n_per_task=eval_n, arena_mix=arena_mix, seed_offset=int(seed_offset))
            pt, pm, _ = build_rung0_probe_batch(suite, device=device)
            eval_cache[k] = (suite, pt, pm)
        return eval_cache[k]

    def get_stream(job: dict):
        k = (job["stream_cache_dir"], int(job["seed"]), int(job["steps"]), int(job.get("batch_size", 128)), str(job.get("arena_mix", "v5_reasoning")))
        if k not in stream_cache:
            arr, sha, _ = build_or_load_stream_v5(Path(k[0]), seed=k[1], steps=k[2], batch_size=k[3], arena_mix=k[4])
            stream_cache[k] = (arr, sha)
        return stream_cache[k]

    if device.type == "cpu" or args.streams <= 1:
        for job in pending:
            arr, sha = get_stream(job)
            is_f = bool(job.get("final", False))
            soff = int(job.get("test_seed_offset", 0)) if is_f else 0
            suite, pt, pm = get_eval(str(job.get("arena_mix", "v5_reasoning")), job.get("eval_n"), is_f, soff)
            try:
                row = run_job_seq_v8(job, arr, sha, suite, pt, pm, device)
            except Exception as exc:
                tb = traceback.format_exc().strip().splitlines()[-3:]
                _append_worker_error(Path(job["path"]), f"SEQ_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
                g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v8")), "anatomy": {"anatomy_class": "runtime_error"}, "diagram": "", "total_state_floats": 0}
                row = _abort_row_v8(job, g_meta, sha, "cpu", "cpu", 0, f"runtime_error:{type(exc).__name__}")
            save_atomic(Path(job["path"]), row)
        return

    groups: dict[tuple, list[dict]] = {}
    for j in pending:
        is_f = bool(j.get("final", False))
        soff = int(j.get("test_seed_offset", 0)) if is_f else 0
        gk = (int(j.get("rung", 0)), int(j["seed"]), int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v5_reasoning")), j.get("eval_n"), is_f, soff)
        groups.setdefault(gk, []).append(j)

    for gk, grp in groups.items():
        rung, seed, steps, batch_size, arena_mix, eval_n, is_final, soff = gk
        arr, sha = get_stream(grp[0])
        batches_gpu = torch.as_tensor(np.array(arr, copy=True), device=device, dtype=torch.long)
        lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
        suite, pt, pm = get_eval(arena_mix, eval_n, is_final, soff)

        grp.sort(key=lambda j: -int(j.get("est_state", 0)))
        idx = 0
        wave_sz = max(1, int(args.streams))
        while idx < len(grp):
            chunk = grp[idx : idx + wave_sz]
            try:
                run_wave_gpu_v8(chunk, batches_gpu, sha, lr_sched, suite, pt, pm, device)
                idx += len(chunk)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if wave_sz > 1:
                    wave_sz = max(1, wave_sz // 2)
                    print(f"[OOM] Shrinking Evo8 wave_size -> {wave_sz}", flush=True)
                else:
                    bad = chunk[0]
                    g_meta = {"id": str(bad.get("canonical_key", "oom")), "kind": str(bad.get("kind", "genesis_v8")), "anatomy": {"anatomy_class": "oom"}, "diagram": "", "total_state_floats": 0}
                    save_atomic(Path(bad["path"]), _abort_row_v8(bad, g_meta, sha, torch.cuda.get_device_name(device), os.environ.get("CUDA_VISIBLE_DEVICES", "cuda"), 0, "cuda_oom"))
                    idx += 1
        del batches_gpu, lr_sched
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
