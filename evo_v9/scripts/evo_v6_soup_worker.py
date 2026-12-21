"""Ultra-Fast 3-Rung Multi-Stream CUDA-Graph Worker for HilbertDelta Evolution v6 (Primordial Soup).

Rungs:
  - Rung 0 (150 steps, streams=12):
      * 10-step solo speed warmup (<80ms)
      * Step-50 dead-model early cutoff inside the concurrent wave (kills models with no compression!)
      * Single [256, 64] held-out 8-task compression probe (~12ms) -> val_bpt, val_acc, slope_75_150
  - Rung 1 (500 steps, streams=8):
      * Fast 6-task cognitive screen (bool_xor, hidden_op, expr_eval, brackets_v4, task_switch_v4, counterfactual)
      * Held-out val_bpt + extracted learned equation coefficients
  - Rung 2 (2000+ steps, streams=8):
      * Full 17-task v5_reasoning suite + per-depth accuracy + Astra's exact unbiased 2K - K TTC probe
      * Learned equation coefficients + optional .pt checkpoint save for top winners!

Includes full Evo5 fault-tolerance armor: per-mutant exception isolation, runs/<out>/error.log,
recursive OOM wave splitting, strict causality check, and |Psi|<=3.005 state bound check.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evo_v4_worker import evaluate_arena_v4, make_lr_schedule_v4, save_atomic
from evo_v5_reasoning_domains import (
    ARENA_V5_VERSION,
    EVO5_NEW_TASKS,
    build_eval_suite_v5,
    build_or_load_stream_v5,
    score_axes_v5,
)
from evo_v5_worker import evaluate_arena_v5_with_depths_and_ttc
from evo_v6_topology import (
    MAX_PARAMS_V6,
    GenomeV6,
    ascii_wiring_v6,
    build_model_v6,
    classify_topology_v6,
    extract_learned_coefficients_v6,
)

RUNG0_PROBE_TASKS: tuple[str, ...] = (
    "bool_xor",
    "brackets_v4",
    "entity_reassign",
    "scope",
    "expr_eval",
    "deduction_chain",
    "hidden_op",
    "counterfactual",
)

RUNG1_FAST_TASKS: tuple[str, ...] = (
    "bool_xor",
    "hidden_op",
    "expr_eval",
    "brackets_v4",
    "task_switch_v4",
    "counterfactual",
)

MIN_SOLO_TPS_V6 = 8_000.0
STEP50_MIN_LOSS_DROP = 0.08  # Credible compression gate at step 50!


def append_error_log_v6(run_root: Path, message: str) -> None:
    try:
        run_root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
        with (run_root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [gpu={gpu}] {message.rstrip()}\n")
    except Exception:
        pass


def build_rung0_probe_batch(eval_suite: dict[str, dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pack 32 rows from each of the 8 core tasks into ONE [256, 64] GPU tensor (~12 ms eval!)."""
    toks_l, mask_l = [], []
    for name in RUNG0_PROBE_TASKS:
        item = eval_suite[name]
        n_take = min(32, item["tokens"].shape[0])
        toks_l.append(item["tokens"][:n_take])
        mask_l.append(item["mask"][:n_take])
    toks = torch.as_tensor(np.concatenate(toks_l, axis=0), device=device, dtype=torch.long)
    mask = torch.as_tensor(np.concatenate(mask_l, axis=0), device=device, dtype=torch.bool)
    # Uniform 64-vocab chance ceiling is log2(64)=6.0 bpt
    return toks, mask, 6.0


@torch.no_grad()
def eval_rung0_probe(net, probe_toks: torch.Tensor, probe_mask: torch.Tensor) -> tuple[float, float, float]:
    """Single batched forward pass (~12 ms on H200!): returns (val_bpt, val_raw64_acc, max_abs_psi)."""
    net.eval()
    logits, diag = net.forward_logits(probe_toks, return_diag=True)
    logits_ok = bool(torch.isfinite(logits).all().item())
    flat_l = logits.reshape(-1, logits.shape[-1])
    flat_t = probe_toks.reshape(-1)
    flat_m = probe_mask.reshape(-1)
    m_f = flat_m.float()
    denom = max(1.0, float(m_f.sum().item()))
    ce = F.cross_entropy(flat_l, flat_t, reduction="none")
    val_bpt = float((ce * m_f).sum().item() / (denom * math.log(2.0))) if logits_ok else float("nan")
    val_acc = float(((flat_l.argmax(dim=-1) == flat_t) & flat_m).sum().item() / denom) if logits_ok else 0.0
    max_psi = float(diag["max_abs_psi"].item())
    return val_bpt, val_acc, max_psi


@torch.no_grad()
def eval_rung1_fast(net, eval_suite: dict[str, dict], probe_toks: torch.Tensor, probe_mask: torch.Tensor, device: torch.device, batch_size: int = 128) -> dict:
    """Fast 6-task cognitive screen (~0.3s) + held-out BPT compression."""
    val_bpt, val_acc, max_psi_p = eval_rung0_probe(net, probe_toks, probe_mask)
    sub_suite = {k: eval_suite[k] for k in RUNG1_FAST_TASKS if k in eval_suite}
    metrics, telemetry = evaluate_arena_v4(net, sub_suite, device=device, batch_size=batch_size)
    t_psi = float(telemetry["max_abs_psi"])
    nonfin = bool(telemetry.get("nonfinite", False)) or (not math.isfinite(max_psi_p)) or (not math.isfinite(t_psi))
    max_psi = float("nan") if nonfin else max(max_psi_p, t_psi)
    task_acc = {k: float(metrics[k]["accuracy"]) for k in sub_suite}
    r1_mean = float(np.mean(list(task_acc.values()))) if task_acc else 0.0
    return {
        "val_bpt": val_bpt,
        "val_raw64_acc": val_acc,
        "rung1_mean": r1_mean,
        "task_accuracy": task_acc,
        "max_abs_psi": max_psi,
        "nonfinite": nonfin,
        "peak_task": telemetry.get("first_bad_task") or telemetry.get("peak_task"),
        "peak_batch_start": int(telemetry.get("first_bad_batch_start", telemetry.get("peak_batch_start", 0))),
        "telemetry": telemetry,
    }


def _reset_slot_state(net: torch.nn.Module, opt: torch.optim.Optimizer, init_weights: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, w0 in zip(net.parameters(), init_weights):
            p.copy_(w0)
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()


def _abort_row_v6(
    g: GenomeV6,
    job: dict,
    stream_hash: str,
    dev_name: str,
    gpu_slot: str,
    param_count: int,
    reason: str,
    solo_tps: float = 0.0,
    init_loss: float = 999.0,
    loss_50: float = 999.0,
    steps_done: int = 0,
    seconds: float = 0.0,
) -> dict:
    return {
        "id": g.canonical_key,
        "rung": int(job.get("rung", 0)),
        "topology": classify_topology_v6(g),
        "wiring": ascii_wiring_v6(g),
        "genome": g.to_dict(),
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": int(steps_done),
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(param_count),
        "total_state_floats": g.total_state_floats,
        "pre_layers_parallel": int(g.first_mem_slot) if g.branch_mode == "trunk" else 0,
        "post_layers_parallel": int(len(g.layers) - g.last_mem_slot) if g.branch_mode == "trunk" else 0,
        "stream_hash": stream_hash,
        "seconds": float(seconds),
        "tokens_per_second": float(solo_tps) if reason == "too_slow" else 0.0,
        "init_loss": float(init_loss) if math.isfinite(init_loss) else 999.0,
        "loss_50": float(loss_50) if math.isfinite(loss_50) else 999.0,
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


@dataclass
class SlotV6:
    job: dict
    genome: GenomeV6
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
    loss_50: float = 999.0
    loss_mid: float = 999.0
    nan_abort: bool = False
    abort_reason: str | None = None
    steps_done: int = 0


def build_slot_v6(
    job: dict,
    batches: torch.Tensor,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
) -> SlotV6 | dict:
    g = GenomeV6.from_dict(job["genome"])
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net = build_model_v6(g, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    # 1. Strict causality check (every organism must have 0.0 future leakage!)
    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.canonical_key}"

    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V6:
        del net
        return _abort_row_v6(g, job, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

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
        step0_finite = math.isfinite(init_loss) and all(bool(torch.isfinite(p.grad).all().item()) for p in params)
        opt = torch.optim.AdamW(params, lr=lr_buf, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            opt.step()
    stream.synchronize()

    if not step0_finite:
        del opt, net
        return _abort_row_v6(g, job, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss)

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

    # Fast solo speed burst: 10 steps at Rung 0 (<80ms!), 30 steps at Rung 1/2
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

    if (not early_nan) and solo_tps < MIN_SOLO_TPS_V6:
        del graph, opt, net
        return _abort_row_v6(g, job, stream_hash, dev_name, gpu_slot, param_count, "too_slow", solo_tps=solo_tps, init_loss=init_loss, seconds=burst_elapsed)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return SlotV6(
        job=job,
        genome=g,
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
        loss_50=init_loss,
        loss_mid=init_loss,
        nan_abort=early_nan,
        abort_reason="early_nan" if early_nan else None,
        steps_done=n_burst if early_nan else 0,
    )


def _finalize_slot_v6(
    slot: SlotV6,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    wave_elapsed: float,
    wave_agg_tps: float,
    n_slots: int,
    device: torch.device,
) -> dict:
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu") if device.type == "cuda" else "cpu"
    final_loss = float(slot.loss_buf.item()) if not slot.nan_abort else float("inf")
    params_ok = (not slot.nan_abort) and math.isfinite(final_loss) and all(bool(torch.isfinite(p).all().item()) for p in slot.params)
    if not params_ok:
        return _abort_row_v6(
            slot.genome, slot.job, slot.stream_hash, dev_name, gpu_slot, slot.param_count,
            slot.abort_reason or "nan_diverge", solo_tps=slot.solo_tps,
            init_loss=slot.init_loss, loss_50=slot.loss_50, steps_done=slot.steps_done,
            seconds=wave_elapsed / max(1, n_slots),
        )

    B = int(slot.tokens.shape[0])
    slope = float(max(0.0, slot.loss_mid - final_loss)) if math.isfinite(slot.loss_mid) else 0.0
    g = slot.genome

    base = {
        "id": g.canonical_key,
        "rung": slot.rung,
        "topology": classify_topology_v6(g),
        "wiring": ascii_wiring_v6(g),
        "genome": g.to_dict(),
        "seed": slot.seed,
        "steps": slot.steps,
        "steps_done": slot.steps_done,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": slot.arena_mix,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": slot.param_count,
        "total_state_floats": g.total_state_floats,
        "pre_layers_parallel": int(g.first_mem_slot) if g.branch_mode == "trunk" else 0,
        "post_layers_parallel": int(len(g.layers) - g.last_mem_slot) if g.branch_mode == "trunk" else 0,
        "stream_hash": slot.stream_hash,
        "seconds": wave_elapsed / max(1, n_slots),
        "wave_streams": n_slots,
        "wave_agg_tps": wave_agg_tps,
        "tokens_per_second": slot.solo_tps,
        "init_loss": slot.init_loss,
        "loss_50": slot.loss_50,
        "loss_mid": slot.loss_mid,
        "final_loss": final_loss,
        "slope": slope,
        "stable": True,
        "abort_reason": None,
        "promo_role": slot.job.get("promo_role", "soup"),
    }

    if slot.rung == 0:
        val_bpt, val_acc, max_psi = eval_rung0_probe(slot.net, probe_toks, probe_mask)
        assert max_psi <= 3.005, f"State bound violated: {max_psi}"
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": val_acc,
            "rung1_mean": 0.0,
            "raw_overall": 0.0,
            "axes": {},
            "task_accuracy": {},
            "depth_accuracy": {},
            "ttc_probe": {},
            "learned_coeffs": extract_learned_coefficients_v6(slot.net),
            "max_abs_psi": max_psi,
        })
    elif slot.rung == 1:
        r1 = eval_rung1_fast(slot.net, eval_suite, probe_toks, probe_mask, device=device, batch_size=min(256, max(64, B)))
        assert r1["max_abs_psi"] <= 3.005, f"State bound violated: {r1['max_abs_psi']}"
        base.update({
            "val_bpt": r1["val_bpt"],
            "val_raw64_acc": r1["val_raw64_acc"],
            "rung1_mean": r1["rung1_mean"],
            "raw_overall": r1["rung1_mean"],
            "axes": {},
            "task_accuracy": r1["task_accuracy"],
            "depth_accuracy": {},
            "ttc_probe": {},
            "learned_coeffs": extract_learned_coefficients_v6(slot.net),
            "max_abs_psi": r1["max_abs_psi"],
        })
    else:
        val_bpt, val_acc, _ = eval_rung0_probe(slot.net, probe_toks, probe_mask)
        metrics, telemetry, depth_acc, ttc_probe = evaluate_arena_v5_with_depths_and_ttc(
            slot.net, g, eval_suite, device=device, batch_size=min(256, max(64, B))
        )
        assert telemetry["max_abs_psi"] <= 3.005, f"State bound violated: {telemetry['max_abs_psi']}"
        axes = score_axes_v5(metrics, arena_mix=slot.arena_mix)
        task_acc = {k: float(v["accuracy"]) for k, v in metrics.items()}
        ckpt_path = slot.job.get("save_ckpt")
        if ckpt_path:
            cp = Path(ckpt_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"genome": g.to_dict(), "state_dict": slot.net.state_dict()}, cp)
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": val_acc,
            "rung1_mean": float(np.mean([task_acc[k] for k in RUNG1_FAST_TASKS if k in task_acc])),
            "raw_overall": axes["overall"],
            "axes": axes,
            "task_accuracy": task_acc,
            "depth_accuracy": depth_acc,
            "ttc_probe": ttc_probe,
            "learned_coeffs": extract_learned_coefficients_v6(slot.net),
            "max_abs_psi": telemetry["max_abs_psi"],
            "metrics": metrics,
        })
    return base


def run_candidate_cpu_or_seq_v6(
    job: dict,
    batches: torch.Tensor,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    stream_hash: str,
    device: torch.device,
) -> dict:
    """CPU / single-slot fallback runner (used in unit tests and OOM 1-by-1 fallback)."""
    g = GenomeV6.from_dict(job["genome"])
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu") if device.type == "cuda" else "cpu"
    run_root = Path(job["path"]).parent.parent

    try:
        net = build_model_v6(g, seed=seed, device=device)
        tokens = batches[0].clone()
        B, T = tokens.shape
        with torch.no_grad():
            other = tokens[:8].clone()
            other[:, 7:] = (other[:, 7:] + 1) % 64
            leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
            assert leak == 0.0, f"Causality leak {leak}"
        param_count = sum(p.numel() for p in net.parameters())
        if param_count > MAX_PARAMS_V6:
            return _abort_row_v6(g, job, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

        lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01)
        step_mid = max(1, steps // 2 if rung == 0 else int(round(0.75 * steps)))
        step_50 = min(50, max(1, steps // 3))
        init_loss = 999.0
        loss_50 = 999.0
        loss_mid = 999.0
        nan_abort = False
        abort_reason = None
        t0 = time.monotonic()
        steps_done = 0

        for step_idx in range(1, steps + 1):
            b = batches[(step_idx - 1) % batches.shape[0]]
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(net.forward_logits(b).flatten(0, 1), b.flatten())
            lv = float(loss.item())
            if step_idx == 1:
                init_loss = lv
            if not math.isfinite(lv):
                nan_abort = True
                abort_reason = "nan_diverge"
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=False)
            opt.param_groups[0]["lr"] = float(lr_sched[step_idx - 1].item())
            opt.step()
            steps_done = step_idx
            if step_idx == step_50:
                loss_50 = lv
                # Step-50 dead-model cutoff in Rung 0!
                if rung == 0 and steps >= 100 and lv > (init_loss - STEP50_MIN_LOSS_DROP):
                    nan_abort = True
                    abort_reason = "step50_no_learn"
                    break
            if step_idx == step_mid:
                loss_mid = lv

        elapsed = max(1e-6, time.monotonic() - t0)
        tps = float((steps_done * B * T) / elapsed)
        slot = SlotV6(
            job=job, genome=g, rung=rung, seed=seed, steps=steps, arena_mix=arena_mix,
            stream_hash=stream_hash, batches=batches, stream=None, net=net,
            params=[p for p in net.parameters()], param_count=param_count,
            init_loss=init_loss, tokens=tokens, lr_buf=None,
            loss_buf=loss.detach() if not nan_abort else torch.tensor(float("inf")),
            opt=opt, graph=None, solo_tps=tps, loss_50=loss_50, loss_mid=loss_mid,
            nan_abort=nan_abort, abort_reason=abort_reason, steps_done=steps_done,
        )
        return _finalize_slot_v6(slot, eval_suite, probe_toks, probe_mask, elapsed, tps, 1, device)
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-3:]
        append_error_log_v6(run_root, f"FAULTY_MUTANT seq {g.canonical_key} seed={seed}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        return _abort_row_v6(g, job, stream_hash, dev_name, gpu_slot, 0, f"mutant_err:{type(exc).__name__}")


def run_wave_multistream_v6(
    wave_jobs: list[dict],
    batches_cache: dict,
    eval_cache: dict,
    probe_cache: dict,
    device: torch.device,
) -> None:
    if not wave_jobs:
        return
    rung = int(wave_jobs[0].get("rung", 0))
    steps = int(wave_jobs[0]["steps"])
    bs = int(wave_jobs[0].get("batch_size", 128))
    arena_mix = str(wave_jobs[0].get("arena_mix", "v5_reasoning"))
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")
    run_root = Path(wave_jobs[0]["path"]).parent.parent

    slots: list[SlotV6] = []
    try:
        for job in wave_jobs:
            out_path = Path(job["path"])
            seed = int(job["seed"])
            final = bool(job.get("final", False))
            eval_n = job.get("eval_n")
            cache_dir = Path(job.get("stream_cache_dir", run_root / "stream_cache"))

            bkey = (seed, steps, bs, arena_mix)
            if bkey not in batches_cache:
                mmap_arr, shash, _ = build_or_load_stream_v5(cache_dir, seed=seed, steps=steps, batch_size=bs, arena_mix=arena_mix)
                batches_cache[bkey] = (torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long), shash)
            batches_t, shash = batches_cache[bkey]

            ekey = (final, eval_n, arena_mix)
            if ekey not in eval_cache:
                eval_cache[ekey] = build_eval_suite_v5(final=final, n_per_task=eval_n, arena_mix=arena_mix)
            if ekey not in probe_cache:
                probe_cache[ekey] = build_rung0_probe_batch(eval_cache[ekey], device=device)

            g_tmp = GenomeV6.from_dict(job["genome"])
            try:
                built = build_slot_v6(job, batches_t, shash, lr_sched, device)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                tb_last = traceback.format_exc().strip().splitlines()[-3:]
                append_error_log_v6(run_root, f"FAULTY_MUTANT build {g_tmp.canonical_key}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
                built = _abort_row_v6(g_tmp, job, shash, dev_name, gpu_slot, 0, f"mutant_err:{type(exc).__name__}")
                torch.cuda.empty_cache()

            if isinstance(built, dict):
                save_atomic(out_path, built)
                print(f"R{rung} ABORT {g_tmp.canonical_key} | {built['abort_reason']}", flush=True)
            else:
                slots.append(built)

        if not slots:
            return

        active = [s for s in slots if not s.nan_abort]
        step_50 = 50
        step_mid = max(1, steps // 2 if rung == 0 else int(round(0.75 * steps)))
        check_every = 25 if rung == 0 else 50
        cur_stream = torch.cuda.current_stream(device)
        torch.cuda.synchronize(device)
        t_wave0 = time.monotonic()

        for step_idx in range(1, steps + 1):
            if not active:
                break
            lr_val = lr_sched[step_idx - 1]
            for slot in active:
                b = slot.batches[(step_idx - 1) % slot.batches.shape[0]]
                with torch.cuda.stream(slot.stream):
                    slot.tokens.copy_(b, non_blocking=True)
                    slot.lr_buf.copy_(lr_val, non_blocking=True)
                    slot.graph.replay()
                slot.steps_done = step_idx

            if (step_idx % check_every == 0) or (step_idx == step_50) or (step_idx == step_mid) or (step_idx == steps):
                for slot in active:
                    cur_stream.wait_stream(slot.stream)
                losses_vec = torch.stack([s.loss_buf for s in active]).float().tolist()
                next_active: list[SlotV6] = []
                for slot, lv in zip(active, losses_vec):
                    if not math.isfinite(lv):
                        slot.nan_abort = True
                        slot.abort_reason = "nan_diverge"
                        continue
                    if step_idx == step_50:
                        slot.loss_50 = float(lv)
                        # Ruthless Step-50 dead-model cutoff in Rung 0!
                        if rung == 0 and steps >= 100 and lv > (slot.init_loss - STEP50_MIN_LOSS_DROP):
                            slot.nan_abort = True
                            slot.abort_reason = "step50_no_learn"
                            continue
                    if step_idx == step_mid:
                        slot.loss_mid = float(lv)
                    next_active.append(slot)
                active = next_active

        torch.cuda.synchronize(device)
        wave_elapsed = max(1e-6, time.monotonic() - t_wave0)
        B, T = int(slots[0].tokens.shape[0]), int(slots[0].tokens.shape[1])
        wave_agg_tps = float(sum(s.steps_done * B * T for s in slots) / wave_elapsed)
        n_slots = len(slots)

        for slot in slots:
            out_path = Path(slot.job["path"])
            ekey = (bool(slot.job.get("final", False)), slot.job.get("eval_n"), slot.arena_mix)
            probe_toks, probe_mask, _ = probe_cache[ekey]
            try:
                row = _finalize_slot_v6(slot, eval_cache[ekey], probe_toks, probe_mask, wave_elapsed, wave_agg_tps, n_slots, device)
            except Exception as exc:
                tb_last = traceback.format_exc().strip().splitlines()[-3:]
                append_error_log_v6(run_root, f"FAULTY_MUTANT eval {slot.genome.canonical_key}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
                row = _abort_row_v6(slot.genome, slot.job, slot.stream_hash, dev_name, gpu_slot, slot.param_count, f"eval_err:{type(exc).__name__}")
            save_atomic(out_path, row)
            print(
                f"R{rung} DONE {slot.genome.canonical_key} | stable={row['stable']} ({row['abort_reason'] or 'ok'}) "
                f"| BPT={row['val_bpt']:.3f} | R1={row['rung1_mean']*100:.1f}% | RAW={row['raw_overall']*100:.2f}% "
                f"| slope={row['slope']:.3f} | solo={row['tokens_per_second']:.0f} | wave={n_slots}x ({wave_agg_tps:.0f})",
                flush=True,
            )
    except torch.cuda.OutOfMemoryError:
        del slots
        torch.cuda.empty_cache()
        if len(wave_jobs) == 1:
            j = wave_jobs[0]
            g = GenomeV6.from_dict(j["genome"])
            append_error_log_v6(run_root, f"OOM solo {g.canonical_key}")
            save_atomic(Path(j["path"]), _abort_row_v6(g, j, "", dev_name, gpu_slot, 0, "cuda_oom"))
            return
        mid = len(wave_jobs) // 2
        append_error_log_v6(run_root, f"OOM_SPLIT wave {len(wave_jobs)} -> {mid}+{len(wave_jobs)-mid}")
        run_wave_multistream_v6(wave_jobs[:mid], batches_cache, eval_cache, probe_cache, device)
        run_wave_multistream_v6(wave_jobs[mid:], batches_cache, eval_cache, probe_cache, device)
    finally:
        if "slots" in locals():
            del slots
        torch.cuda.empty_cache()


def _est_cost_v6(job: dict) -> float:
    g = GenomeV6.from_dict(job["genome"])
    core_l = max(1, g.last_mem_slot - g.first_mem_slot) if g.branch_mode == "trunk" else len(g.layers)
    return float(core_l * g.recur_iters * max(1.0, g.total_state_floats / 256.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--streams", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    n_streams = max(1, int(args.streams))
    batches_cache: dict = {}
    eval_cache: dict = {}
    probe_cache: dict = {}

    if device.type == "cuda" and n_streams > 1 and jobs:
        grouped: dict[tuple, list[dict]] = {}
        for j in jobs:
            gkey = (int(j.get("rung", 0)), int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v5_reasoning")))
            grouped.setdefault(gkey, []).append(j)
        for g_jobs in grouped.values():
            ordered = sorted(g_jobs, key=_est_cost_v6)
            idx = 0
            while idx < len(ordered):
                c0 = _est_cost_v6(ordered[idx])
                cap = n_streams if c0 < 16.0 else (max(2, n_streams // 2) if c0 < 40.0 else 2)
                wave = ordered[idx : idx + cap]
                idx += len(wave)
                run_wave_multistream_v6(wave, batches_cache, eval_cache, probe_cache, device)
        return

    for job in jobs:
        out_path = Path(job["path"])
        run_root = out_path.parent.parent
        seed = int(job["seed"])
        steps = int(job["steps"])
        bs = int(job.get("batch_size", 128))
        eval_n = job.get("eval_n")
        arena_mix = str(job.get("arena_mix", "v5_reasoning"))
        final = bool(job.get("final", False))
        cache_dir = Path(job.get("stream_cache_dir", run_root / "stream_cache"))
        bkey = (seed, steps, bs, arena_mix)
        if bkey not in batches_cache:
            mmap_arr, shash, _ = build_or_load_stream_v5(cache_dir, seed=seed, steps=steps, batch_size=bs, arena_mix=arena_mix)
            batches_cache[bkey] = (torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long), shash)
        bt, shash = batches_cache[bkey]
        ekey = (final, eval_n, arena_mix)
        if ekey not in eval_cache:
            eval_cache[ekey] = build_eval_suite_v5(final=final, n_per_task=eval_n, arena_mix=arena_mix)
        if ekey not in probe_cache:
            probe_cache[ekey] = build_rung0_probe_batch(eval_cache[ekey], device=device)
        pt, pm, _ = probe_cache[ekey]
        row = run_candidate_cpu_or_seq_v6(job, bt, eval_cache[ekey], pt, pm, shash, device=device)
        save_atomic(out_path, row)


if __name__ == "__main__":
    main()
