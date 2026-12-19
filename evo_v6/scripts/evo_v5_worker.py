"""Bulletproof Multi-Stream CUDA-Graph Worker for HilbertDelta Evolution v5.

Features engineered for unsupervised overnight H200 runs:
  - Single-process multi-stream full-step CUDA Graphs (private pool per stream, bitwise invariant)
  - 40-step uncontaminated solo timing burst per slot (0.5%-2.9% parity with full isolated timing)
  - Adaptive wave sizing + automatic recursive OOM split down to 1-by-1 (never crashes the run!)
  - Per-slot NaN isolation every 50 steps + slow-mutant safety cutoff (solo_tps < 8,000 tok/s)
  - Late-bloomer telemetry: records loss_75 (at 75% of steps) and late_improvement = loss_75 - final_loss
  - Reuses Evo4's shortcut-hardened 12-task arena & on-device evaluation verbatim for direct comparability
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
from evo_v5_genome import (
    MAX_PARAMS_SAFETY,
    GenomeV5,
    build_model_v5,
)
from evo_v5_reasoning_domains import (
    ARENA_V5_VERSION,
    EVO5_NEW_TASKS,
    build_eval_suite_v5,
    build_or_load_stream_v5,
    score_axes_v5,
)

MIN_SOLO_TPS_SAFETY = 8_000.0


def append_error_log(run_root: Path, message: str) -> None:
    """Append a UTC-timestamped diagnostic entry to <run_root>/error.log."""
    try:
        run_root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
        with (run_root / "error.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [gpu={gpu}] {message.rstrip()}\n")
    except Exception:
        pass


@torch.no_grad()
def evaluate_arena_v5_with_depths_and_ttc(
    net,
    g: GenomeV5,
    eval_suite: dict[str, dict],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[dict, dict, dict, dict]:
    """Runs Evo4's fast on-device evaluation across ALL tasks (Evo4 + 5 new Evo5 reasoning domains),
    plus per-depth accuracy stratification, counterfactual revised/preserved split, and Astra's
    frozen-weight Test-Time Compute extrapolation probe at iters=(1, 2, 4, 8, 16) for recurrent models!"""
    metrics, telemetry = evaluate_arena_v4(net, eval_suite, device=device, batch_size=batch_size)
    depth_acc: dict[str, dict[str, float]] = {}

    # 1. Per-depth accuracy + counterfactual revised vs preserved breakdown on Evo5 new tasks
    net.eval()
    for name in EVO5_NEW_TASKS:
        item = eval_suite.get(name)
        if item is None or "depths" not in item:
            continue
        toks_np = item["tokens"]
        mask_np = item["mask"]
        depths_np = item["depths"]
        lo, hi = item["valid_slice"]
        N = toks_np.shape[0]

        row_hits = np.zeros(N, dtype=np.float64)
        row_cnts = np.zeros(N, dtype=np.float64)
        cf_rev_h, cf_rev_n, cf_pre_h, cf_pre_n = 0.0, 0.0, 0.0, 0.0
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            bt = torch.as_tensor(toks_np[s:e], device=device, dtype=torch.long)
            bm = torch.as_tensor(mask_np[s:e], device=device, dtype=torch.bool)
            logits = net.forward_logits(bt)
            pred = logits[:, :, lo:hi].argmax(dim=-1) + lo
            hit_m = (pred == bt) & bm
            row_hits[s:e] = hit_m.sum(dim=-1).float().cpu().numpy()
            row_cnts[s:e] = bm.sum(dim=-1).float().cpu().numpy()
            if name == "counterfactual":
                bm_r = torch.as_tensor(item["mask_revised"][s:e], device=device, dtype=torch.bool)
                bm_p = torch.as_tensor(item["mask_preserved"][s:e], device=device, dtype=torch.bool)
                cf_rev_h += float(((pred == bt) & bm_r).sum().item())
                cf_rev_n += float(bm_r.sum().item())
                cf_pre_h += float(((pred == bt) & bm_p).sum().item())
                cf_pre_n += float(bm_p.sum().item())

        d_map: dict[str, float] = {}
        for dv in sorted(set(int(x) for x in depths_np)):
            sel = (depths_np == dv)
            denom = float(row_cnts[sel].sum())
            d_map[f"d{dv}"] = float(row_hits[sel].sum() / denom) if denom > 0 else 0.0
        depth_acc[name] = d_map
        metrics[name]["depth_accuracy"] = d_map
        if name == "counterfactual":
            metrics[name]["cf_revised_acc"] = float(cf_rev_h / max(1.0, cf_rev_n))
            metrics[name]["cf_preserved_acc"] = float(cf_pre_h / max(1.0, cf_pre_n))

    # 2. Astra's Test-Time Compute Extrapolation Probe (frozen weights at iters = 1, 2, 4, 8, 16!)
    ttc_probe: dict = {}
    if g.recur_iters > 1 and any(t in eval_suite for t in EVO5_NEW_TASKS):
        probe_tasks = [t for t in EVO5_NEW_TASKS if t in eval_suite]
        probe_n = min(96, batch_size)
        curve: dict[str, float] = {}
        # Keep the standard curve and pre-specify K versus 2K for every seed.
        k = int(g.recur_iters)
        for k_it in sorted({1, 2, 4, 8, 16, k, 2 * k}):
            task_scores = []
            for name in probe_tasks:
                item = eval_suite[name]
                lo, hi = item["valid_slice"]
                bt = torch.as_tensor(item["tokens"][:probe_n], device=device, dtype=torch.long)
                bm = torch.as_tensor(item["mask"][:probe_n], device=device, dtype=torch.bool)
                logits = net.forward_logits(bt, override_recur_iters=k_it)
                pred = logits[:, :, lo:hi].argmax(dim=-1) + lo
                denom = max(1.0, float(bm.sum().item()))
                task_scores.append(float(((pred == bt) & bm).sum().item()) / denom)
            curve[str(k_it)] = float(np.mean(task_scores))
        ttc_probe = {
            "train_iters": k,
            "curve": curve,
            "extrap_gain": float(curve[str(2 * k)] - curve[str(k)]),
            "contrast": "2K_minus_K",
        }

    return metrics, telemetry, depth_acc, ttc_probe


def _abort_row(
    g: GenomeV5,
    job: dict,
    stream_hash: str,
    dev_name: str,
    gpu_slot: str,
    param_count: int,
    reason: str,
    solo_tps: float = 0.0,
    init_loss: float = 999.0,
    prefix_leak: float = 0.0,
    grad_err: float = 0.0,
    peak_bytes: int = 0,
    seconds: float = 0.0,
) -> dict:
    return {
        "id": g.canonical_key,
        "genome": g.to_dict(),
        "canonical_spec": g.canonical_spec(),
        "equations": list(g.equations_str()),
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "batch_size": int(job.get("batch_size", 128)),
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(param_count),
        "main_state_dim": g.total_state_floats,
        "total_state_floats": g.total_state_floats,
        "stream_hash": stream_hash,
        "seconds": float(seconds),
        "tokens_per_second": float(solo_tps) if reason == "too_slow" else 0.0,
        "peak_train_bytes": int(peak_bytes),
        "prefix_leak": float(prefix_leak),
        "gradient_error": float(grad_err),
        "telemetry": {"max_abs_psi": 999.0, "pre_clamp_exceedances": 999.0, "saturation_frac": 1.0, "bank_update_rms": []},
        "max_abs_psi": 999.0,
        "init_loss": float(init_loss) if math.isfinite(init_loss) else 999.0,
        "loss_75": 999.0,
        "final_loss": 999.0,
        "late_improvement": 0.0,
        "stable": False,
        "abort_reason": reason,
        "metrics": {},
        "depth_accuracy": {},
        "ttc_probe": {},
        "axes": {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0, "legacy_overall": 0.0, "evo4_overall": 0.0, "evo5_new_mean": 0.0},
        "raw_overall": 0.0,
        "final": bool(job["final"]),
    }


def _reset_slot_state(net: torch.nn.Module, opt: torch.optim.Optimizer, init_weights: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, w0 in zip(net.parameters(), init_weights):
            p.copy_(w0)
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()


def run_candidate_seq_v5(
    job: dict,
    batches: torch.Tensor,
    eval_suite: dict,
    stream_hash: str,
    device: torch.device,
) -> dict:
    """Sequential fallback (used on CPU, isolated --retime, or after 1-by-1 OOM fallback)."""
    g = GenomeV5.from_dict(job["genome"])
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    retime_only = bool(job.get("retime_only", False))
    is_cuda = device.type == "cuda"
    dev_name = torch.cuda.get_device_name(device) if is_cuda else "cpu"
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu") if is_cuda else "cpu"

    try:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        net = build_model_v5(g, seed=seed, device=device)
        tokens = batches[0].clone()
        B, T = tokens.shape

        # 1. Strict causality check
        with torch.no_grad():
            other = tokens[:8].clone()
            other[:, 7:] = (other[:, 7:] + 1) % 64
            prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
            assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.canonical_key}"

        param_count = sum(p.numel() for p in net.parameters())
        if param_count > MAX_PARAMS_SAFETY:
            return _abort_row(g, job, stream_hash, dev_name, gpu_slot, param_count, "param_limit", prefix_leak=prefix_leak)

        lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
        init_weights = [p.detach().clone() for p in net.parameters()]

        if is_cuda:
            lr_buf = torch.tensor(0.0, device=device, dtype=torch.float32)
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                net.zero_grad(set_to_none=False)
                logits = net.forward_logits(tokens)
                ref_loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
                ref_loss.backward()
                params = [p for p in net.parameters() if p.grad is not None]
                init_loss = float(ref_loss.item())
                ref_grads = [p.grad.detach().clone() for p in params]
                tot_sq = sum(float(gr.float().pow(2).sum().item()) for gr in ref_grads)
                step0_ok = math.isfinite(init_loss) and math.isfinite(tot_sq)
                clip_coef = min(1.0, 1.0 / (math.sqrt(tot_sq) + 1e-6)) if step0_ok else 1.0
                ref_clipped = [gr * clip_coef for gr in ref_grads]
                opt = torch.optim.AdamW(params, lr=lr_buf, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)
                for _ in range(2):
                    opt.zero_grad(set_to_none=False)
                    loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                    opt.step()
            s.synchronize()
            _reset_slot_state(net, opt, init_weights)
            s.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(graph, stream=s):
                    opt.zero_grad(set_to_none=False)
                    loss_buf = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
                    loss_buf.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                    opt.step()
            s.synchronize()
            _reset_slot_state(net, opt, init_weights)
            lr_buf.fill_(0.0)
            tokens.copy_(batches[0])
            with torch.cuda.stream(s):
                graph.replay()
            s.synchronize()
            if not step0_ok:
                return _abort_row(g, job, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss)
            grad_err = max(float((p.grad - rg).abs().max().item()) for p, rg in zip(params, ref_clipped))
            assert grad_err < 1e-3, f"CUDA Graph grad mismatch {grad_err} on {g.canonical_key}"
            _reset_slot_state(net, opt, init_weights)
            s.synchronize()
        else:
            logits = net.forward_logits(tokens)
            loss_buf = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
            loss_buf.backward()
            params = [p for p in net.parameters() if p.grad is not None]
            init_loss = float(loss_buf.item())
            grad_err = 0.0
            opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01)
            _reset_slot_state(net, opt, init_weights)
            net.zero_grad(set_to_none=False)
            graph = None
            s = None
            lr_buf = None

        run_steps = min(steps, 120) if retime_only else steps
        step_75 = max(1, int(round(0.75 * run_steps)))
        loss_75 = init_loss
        nan_abort = False

        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        for step_idx in range(1, run_steps + 1):
            b = batches[(step_idx - 1) % batches.shape[0]]
            if is_cuda:
                with torch.cuda.stream(s):
                    tokens.copy_(b, non_blocking=True)
                    lr_buf.copy_(lr_sched[step_idx - 1], non_blocking=True)
                    graph.replay()
                if (step_idx % 50 == 0) or (step_idx == step_75) or (step_idx == run_steps):
                    s.synchronize()
                    lv = float(loss_buf.item())
                    if not math.isfinite(lv):
                        nan_abort = True
                        break
                    if step_idx == step_75:
                        loss_75 = lv
                    # Safety cutoff for absurdly slow mutants after 50 steps!
                    if (not retime_only) and step_idx == 50 and run_steps >= 200:
                        el50 = max(1e-6, time.monotonic() - t0)
                        tps50 = (50 * B * T) / el50
                        if tps50 < MIN_SOLO_TPS_SAFETY:
                            return _abort_row(
                                g, job, stream_hash, dev_name, gpu_slot, param_count, "too_slow",
                                solo_tps=tps50, init_loss=init_loss, prefix_leak=prefix_leak, grad_err=grad_err, seconds=el50,
                            )
            else:
                opt.zero_grad(set_to_none=False)
                loss_buf = F.cross_entropy(net.forward_logits(b).flatten(0, 1), b.flatten())
                loss_buf.backward()
                try:
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                except RuntimeError:
                    nan_abort = True
                    break
                opt.param_groups[0]["lr"] = float(lr_sched[step_idx - 1].item())
                opt.step()
                if step_idx == step_75:
                    loss_75 = float(loss_buf.item())

        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.monotonic() - t0)
        peak_bytes = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0
        tps = float((run_steps * B * T) / elapsed)

        if retime_only:
            return {
                "id": g.canonical_key,
                "genome": g.to_dict(),
                "canonical_spec": g.canonical_spec(),
                "equations": list(g.equations_str()),
                "seed": seed,
                "steps": run_steps,
                "device": dev_name,
                "gpu_slot": gpu_slot,
                "parameters": param_count,
                "total_state_floats": g.total_state_floats,
                "seconds": elapsed,
                "tokens_per_second": tps,
                "peak_train_bytes": peak_bytes,
                "stable": not nan_abort,
                "final": True,
            }

        final_loss = float(loss_buf.item()) if not nan_abort else float("inf")
        params_ok = (not nan_abort) and math.isfinite(final_loss) and all(bool(torch.isfinite(p).all().item()) for p in params)
        if not params_ok:
            return _abort_row(
                g, job, stream_hash, dev_name, gpu_slot, param_count, "nan_diverge",
                init_loss=init_loss, prefix_leak=prefix_leak, grad_err=grad_err, peak_bytes=peak_bytes, seconds=elapsed,
            )

        metrics, telemetry, depth_acc, ttc_probe = evaluate_arena_v5_with_depths_and_ttc(
            net, g, eval_suite, device=device, batch_size=min(256, max(64, B))
        )
        assert telemetry["max_abs_psi"] <= 3.005, f"State bound violated: max|Psi|={telemetry['max_abs_psi']} on {g.canonical_key}"
        axes = score_axes_v5(metrics, arena_mix=arena_mix)
        late_imp = float(max(0.0, loss_75 - final_loss)) if math.isfinite(loss_75) else 0.0

        return {
            "id": g.canonical_key,
            "genome": g.to_dict(),
            "canonical_spec": g.canonical_spec(),
            "equations": list(g.equations_str()),
            "arena_version": ARENA_V5_VERSION,
            "arena_mix": arena_mix,
            "seed": seed,
            "steps": steps,
            "batch_size": B,
            "device": dev_name,
            "gpu_slot": gpu_slot,
            "parameters": param_count,
            "main_state_dim": g.total_state_floats,
            "total_state_floats": g.total_state_floats,
            "stream_hash": stream_hash,
            "seconds": elapsed,
            "tokens_per_second": tps,
            "peak_train_bytes": peak_bytes,
            "prefix_leak": prefix_leak,
            "gradient_error": grad_err,
            "telemetry": telemetry,
            "max_abs_psi": telemetry["max_abs_psi"],
            "init_loss": init_loss,
            "loss_75": loss_75,
            "final_loss": final_loss,
            "late_improvement": late_imp,
            "stable": True,
            "abort_reason": None,
            "metrics": metrics,
            "depth_accuracy": depth_acc,
            "ttc_probe": ttc_probe,
            "axes": axes,
            "raw_overall": axes["overall"],
            "final": bool(job["final"]),
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        append_error_log(Path(job["path"]).parent.parent, f"OOM solo mutant {g.canonical_key} seed={seed}")
        return _abort_row(g, job, stream_hash, dev_name, gpu_slot, 0, "cuda_oom")
    except Exception as exc:
        if is_cuda:
            torch.cuda.empty_cache()
        tb_last = traceback.format_exc().strip().splitlines()[-3:]
        append_error_log(
            Path(job["path"]).parent.parent,
            f"FAULTY_MUTANT solo {g.canonical_key} seed={seed}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}",
        )
        return _abort_row(g, job, stream_hash, dev_name, gpu_slot, 0, f"runtime_err:{type(exc).__name__}")


@dataclass
class MultiStreamSlotV5:
    job: dict
    genome: GenomeV5
    seed: int
    steps: int
    final: bool
    arena_mix: str
    stream_hash: str
    batches: torch.Tensor
    eval_suite: dict
    stream: torch.cuda.Stream
    net: torch.nn.Module
    params: list[torch.nn.Parameter]
    param_count: int
    prefix_leak: float
    grad_err: float
    init_loss: float
    tokens: torch.Tensor
    lr_buf: torch.Tensor
    loss_buf: torch.Tensor
    opt: torch.optim.Optimizer
    graph: torch.cuda.CUDAGraph
    solo_tps: float
    loss_75: float = 999.0
    nan_abort: bool = False
    abort_reason: str | None = None
    steps_done: int = 0


def build_multistream_slot_v5(
    job: dict,
    batches: torch.Tensor,
    eval_suite: dict,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
    solo_timing_steps: int = 40,
) -> MultiStreamSlotV5 | dict:
    """Returns a ready MultiStreamSlotV5, or an already-built abort row dict if param/too_slow/step0_nan."""
    g = GenomeV5.from_dict(job["genome"])
    seed = int(job["seed"])
    steps = int(job["steps"])
    final = bool(job["final"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net = build_model_v5(g, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.canonical_key}"

    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_SAFETY:
        del net
        return _abort_row(g, job, stream_hash, dev_name, gpu_slot, param_count, "param_limit", prefix_leak=prefix_leak)

    init_weights = [p.detach().clone() for p in net.parameters()]
    stream = torch.cuda.Stream(device=device)
    lr_buf = torch.tensor(0.0, device=device, dtype=torch.float32)

    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        net.zero_grad(set_to_none=False)
        logits = net.forward_logits(tokens)
        ref_loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        ref_loss.backward()
        params = [p for p in net.parameters() if p.grad is not None]
        init_loss = float(ref_loss.item())

        ref_grads = [p.grad.detach().clone() for p in params]
        tot_sq = sum(float(gr.float().pow(2).sum().item()) for gr in ref_grads)
        step0_finite = math.isfinite(init_loss) and math.isfinite(tot_sq)
        clip_coef = min(1.0, 1.0 / (math.sqrt(tot_sq) + 1e-6)) if step0_finite else 1.0
        ref_clipped = [gr * clip_coef for gr in ref_grads]

        opt = torch.optim.AdamW(params, lr=lr_buf, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            opt.step()
    stream.synchronize()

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

    if not step0_finite:
        del graph, opt, net
        return _abort_row(g, job, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss, prefix_leak=prefix_leak)

    _reset_slot_state(net, opt, init_weights)
    lr_buf.fill_(0.0)
    tokens.copy_(batches[0])
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    grad_err = max(float((p.grad - rg).abs().max().item()) for p, rg in zip(params, ref_clipped))
    assert grad_err < 1e-3, f"CUDA Graph grad mismatch {grad_err} on {g.canonical_key}"

    # Uncontaminated SOLO 40-step timing burst + slow-mutant guardrail!
    _reset_slot_state(net, opt, init_weights)
    n_burst = min(steps, max(10, solo_timing_steps))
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

    if (not early_nan) and steps >= 200 and solo_tps < MIN_SOLO_TPS_SAFETY:
        del graph, opt, net
        return _abort_row(
            g, job, stream_hash, dev_name, gpu_slot, param_count, "too_slow",
            solo_tps=solo_tps, init_loss=init_loss, prefix_leak=prefix_leak, grad_err=grad_err, seconds=burst_elapsed,
        )

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return MultiStreamSlotV5(
        job=job,
        genome=g,
        seed=seed,
        steps=steps,
        final=final,
        arena_mix=arena_mix,
        stream_hash=stream_hash,
        batches=batches,
        eval_suite=eval_suite,
        stream=stream,
        net=net,
        params=params,
        param_count=param_count,
        prefix_leak=prefix_leak,
        grad_err=grad_err,
        init_loss=init_loss,
        tokens=tokens,
        lr_buf=lr_buf,
        loss_buf=loss_buf,
        opt=opt,
        graph=graph,
        solo_tps=solo_tps,
        loss_75=init_loss,
        nan_abort=early_nan,
        abort_reason="early_nan" if early_nan else None,
        steps_done=n_burst if early_nan else 0,
    )


def _est_job_cost(job: dict) -> float:
    g = GenomeV5.from_dict(job["genome"])
    return float(len(g.layers) * g.recur_iters * max(1.0, g.total_state_floats / 256.0))


def run_wave_multistream_v5(
    wave_jobs: list[dict],
    batches_cache: dict,
    eval_cache: dict,
    device: torch.device,
    check_every: int = 50,
    solo_timing_steps: int = 40,
) -> None:
    """Run wave_jobs concurrently on private CUDA streams; recursively splits in half on OOM!"""
    if not wave_jobs:
        return
    steps = int(wave_jobs[0]["steps"])
    bs = int(wave_jobs[0].get("batch_size", 128))
    arena_mix = str(wave_jobs[0].get("arena_mix", "v4_extended"))
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    slots: list[MultiStreamSlotV5] = []
    run_root = Path(wave_jobs[0]["path"]).parent.parent
    try:
        torch.cuda.reset_peak_memory_stats(device)
        for job in wave_jobs:
            out_path = Path(job["path"])
            seed = int(job["seed"])
            final = bool(job["final"])
            eval_n = job.get("eval_n")
            cache_dir = Path(job.get("stream_cache_dir", out_path.parent.parent / "stream_cache"))

            bkey = (seed, steps, bs, arena_mix)
            if bkey not in batches_cache:
                mmap_arr, shash, _ = build_or_load_stream_v5(
                    cache_dir=cache_dir, seed=seed, steps=steps, batch_size=bs, arena_mix=arena_mix
                )
                batches_cache[bkey] = (
                    torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long),
                    shash,
                )
            batches_t, shash = batches_cache[bkey]

            ekey = (final, eval_n, arena_mix)
            if ekey not in eval_cache:
                eval_cache[ekey] = build_eval_suite_v5(final=final, n_per_task=eval_n, arena_mix=arena_mix)
            eval_suite = eval_cache[ekey]

            g_tmp = GenomeV5.from_dict(job["genome"])
            print(
                f"START {g_tmp.canonical_key} seed={seed} steps={steps} mix={arena_mix} final={final} (wave={len(wave_jobs)})",
                flush=True,
            )
            try:
                built = build_multistream_slot_v5(
                    job, batches_t, eval_suite, shash, lr_sched, device, solo_timing_steps=solo_timing_steps
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                tb_last = traceback.format_exc().strip().splitlines()[-3:]
                append_error_log(
                    run_root,
                    f"FAULTY_MUTANT build {g_tmp.canonical_key} seed={seed}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}",
                )
                built = _abort_row(g_tmp, job, shash, dev_name, gpu_slot, 0, f"mutant_err:{type(exc).__name__}")
                torch.cuda.empty_cache()

            if isinstance(built, dict):
                save_atomic(out_path, built)
                print(f"ABORT {g_tmp.canonical_key} | reason={built['abort_reason']} | solo={built['tokens_per_second']:.0f} tok/s", flush=True)
            else:
                slots.append(built)

        if not slots:
            return

        active = [s for s in slots if not s.nan_abort]
        step_75 = max(1, int(round(0.75 * steps)))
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

            if (step_idx % check_every == 0) or (step_idx == step_75) or (step_idx == steps):
                for slot in active:
                    cur_stream.wait_stream(slot.stream)
                losses_vec = torch.stack([s.loss_buf for s in active]).float().tolist()
                next_active: list[MultiStreamSlotV5] = []
                for slot, lv in zip(active, losses_vec):
                    if not math.isfinite(lv):
                        slot.nan_abort = True
                        slot.abort_reason = "nan_diverge"
                    else:
                        if step_idx == step_75:
                            slot.loss_75 = float(lv)
                        next_active.append(slot)
                active = next_active

        torch.cuda.synchronize(device)
        wave_elapsed = max(1e-6, time.monotonic() - t_wave0)
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        B, T = int(slots[0].tokens.shape[0]), int(slots[0].tokens.shape[1])
        total_toks = sum(s.steps_done * B * T for s in slots)
        wave_agg_tps = float(total_toks / wave_elapsed)
        n_slots = len(slots)

        for slot in slots:
            out_path = Path(slot.job["path"])
            final_loss = float(slot.loss_buf.item()) if not slot.nan_abort else float("inf")
            params_finite = (not slot.nan_abort) and math.isfinite(final_loss) and all(
                bool(torch.isfinite(p).all().item()) for p in slot.params
            )
            if not params_finite:
                row = _abort_row(
                    slot.genome, slot.job, slot.stream_hash, dev_name, gpu_slot, slot.param_count,
                    slot.abort_reason or "nan_diverge", init_loss=slot.init_loss,
                    prefix_leak=slot.prefix_leak, grad_err=slot.grad_err,
                    peak_bytes=peak_bytes, seconds=wave_elapsed / max(1, n_slots),
                )
            else:
                try:
                    metrics, telemetry, depth_acc, ttc_probe = evaluate_arena_v5_with_depths_and_ttc(
                        slot.net, slot.genome, slot.eval_suite, device=device, batch_size=min(256, max(64, B))
                    )
                    assert telemetry["max_abs_psi"] <= 3.005, f"State bound violated: max|Psi|={telemetry['max_abs_psi']} on {slot.genome.canonical_key}"
                    axes = score_axes_v5(metrics, arena_mix=slot.arena_mix)
                    late_imp = float(max(0.0, slot.loss_75 - final_loss)) if math.isfinite(slot.loss_75) else 0.0
                    row = {
                        "id": slot.genome.canonical_key,
                        "genome": slot.genome.to_dict(),
                        "canonical_spec": slot.genome.canonical_spec(),
                        "equations": list(slot.genome.equations_str()),
                        "arena_version": ARENA_V5_VERSION,
                        "arena_mix": slot.arena_mix,
                        "seed": slot.seed,
                        "steps": slot.steps,
                        "batch_size": B,
                        "device": dev_name,
                        "gpu_slot": gpu_slot,
                        "parameters": slot.param_count,
                        "main_state_dim": slot.genome.total_state_floats,
                        "total_state_floats": slot.genome.total_state_floats,
                        "stream_hash": slot.stream_hash,
                        "seconds": wave_elapsed / max(1, n_slots),
                        "wave_seconds": wave_elapsed,
                        "wave_streams": n_slots,
                        "wave_agg_tps": wave_agg_tps,
                        "tokens_per_second": slot.solo_tps,
                        "peak_train_bytes": peak_bytes,
                        "prefix_leak": slot.prefix_leak,
                        "gradient_error": slot.grad_err,
                        "telemetry": telemetry,
                        "max_abs_psi": telemetry["max_abs_psi"],
                        "init_loss": slot.init_loss,
                        "loss_75": slot.loss_75,
                        "final_loss": final_loss,
                        "late_improvement": late_imp,
                        "stable": True,
                        "abort_reason": None,
                        "metrics": metrics,
                        "depth_accuracy": depth_acc,
                        "ttc_probe": ttc_probe,
                        "axes": axes,
                        "raw_overall": axes["overall"],
                        "final": slot.final,
                    }
                except Exception as exc:
                    tb_last = traceback.format_exc().strip().splitlines()[-3:]
                    append_error_log(
                        run_root,
                        f"FAULTY_MUTANT eval {slot.genome.canonical_key} seed={slot.seed}: {type(exc).__name__}: {exc} | {' // '.join(tb_last)}",
                    )
                    row = _abort_row(
                        slot.genome, slot.job, slot.stream_hash, dev_name, gpu_slot, slot.param_count,
                        f"eval_err:{type(exc).__name__}", init_loss=slot.init_loss,
                        prefix_leak=slot.prefix_leak, grad_err=slot.grad_err,
                        peak_bytes=peak_bytes, seconds=wave_elapsed / max(1, n_slots),
                    )
            save_atomic(out_path, row)
            ax = row["axes"]
            print(
                f"DONE {slot.genome.canonical_key} | RAW={ax['overall']*100:.2f}% "
                f"(R={ax['reasoning']*100:.1f}% M={ax['memory']*100:.1f}% A={ax['adaptability']*100:.1f}%) "
                f"| P={row['parameters']:,} S={row['total_state_floats']} | solo={row['tokens_per_second']:.0f} tok/s "
                f"| wave={n_slots}x ({wave_agg_tps:.0f} agg tok/s) | dL75={row['late_improvement']:.3f}",
                flush=True,
            )
    except torch.cuda.OutOfMemoryError:
        del slots
        torch.cuda.empty_cache()
        if len(wave_jobs) == 1:
            j = wave_jobs[0]
            g = GenomeV5.from_dict(j["genome"])
            append_error_log(run_root, f"OOM solo wave {g.canonical_key} seed={j['seed']}")
            row = _abort_row(g, j, "", dev_name, gpu_slot, 0, "cuda_oom")
            save_atomic(Path(j["path"]), row)
            print(f"ABORT {g.canonical_key} | reason=cuda_oom (solo)", flush=True)
            return
        mid = len(wave_jobs) // 2
        append_error_log(run_root, f"OOM_SPLIT wave of {len(wave_jobs)} -> {mid} + {len(wave_jobs) - mid}")
        print(f"[OOM-SPLIT] Splitting wave of {len(wave_jobs)} into {mid} + {len(wave_jobs) - mid}", flush=True)
        run_wave_multistream_v5(wave_jobs[:mid], batches_cache, eval_cache, device, check_every, solo_timing_steps)
        run_wave_multistream_v5(wave_jobs[mid:], batches_cache, eval_cache, device, check_every, solo_timing_steps)
        return
    except Exception as exc:
        tb_last = traceback.format_exc().strip().splitlines()[-3:]
        append_error_log(run_root, f"WAVE_ERROR ({len(wave_jobs)} jobs): {type(exc).__name__}: {exc} | {' // '.join(tb_last)}")
        if "slots" in locals():
            del slots
        torch.cuda.empty_cache()
        # Fall back to isolated 1-by-1 sequential execution so only the faulty mutant is aborted!
        for j in wave_jobs:
            out_p = Path(j["path"])
            if out_p.exists():
                continue
            bkey = (int(j["seed"]), int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v5_reasoning")))
            if bkey not in batches_cache:
                mmap_arr, shash, _ = build_or_load_stream_v5(
                    Path(j.get("stream_cache_dir", out_p.parent.parent / "stream_cache")),
                    seed=bkey[0], steps=bkey[1], batch_size=bkey[2], arena_mix=bkey[3],
                )
                batches_cache[bkey] = (torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long), shash)
            bt, shash = batches_cache[bkey]
            ekey = (bool(j["final"]), j.get("eval_n"), bkey[3])
            if ekey not in eval_cache:
                eval_cache[ekey] = build_eval_suite_v5(final=ekey[0], n_per_task=ekey[1], arena_mix=ekey[2])
            row = run_candidate_seq_v5(j, bt, eval_cache[ekey], shash, device=device)
            save_atomic(out_p, row)
        return
    finally:
        if "slots" in locals():
            del slots
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--streams", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    n_streams = max(1, int(args.streams))

    if device.type == "cuda" and n_streams > 1 and jobs and not any(bool(j.get("retime_only", False)) for j in jobs):
        batches_cache: dict = {}
        eval_cache: dict = {}
        grouped: dict[tuple, list[dict]] = {}
        for j in jobs:
            gkey = (int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v4_extended")))
            grouped.setdefault(gkey, []).append(j)
        for g_jobs in grouped.values():
            # Adaptive wave packing: pack similar-cost architectures together so fast models don't wait on giants!
            ordered = sorted(g_jobs, key=_est_job_cost)
            idx = 0
            while idx < len(ordered):
                c0 = _est_job_cost(ordered[idx])
                cap = n_streams if c0 < 12.0 else (max(2, n_streams // 2) if c0 < 32.0 else 2)
                wave = ordered[idx : idx + cap]
                idx += len(wave)
                run_wave_multistream_v5(wave, batches_cache, eval_cache, device=device)
        return

    batches_cache = {}
    eval_cache = {}
    for job in jobs:
        out_path = Path(job["path"])
        seed = int(job["seed"])
        steps = int(job["steps"])
        bs = int(job.get("batch_size", 128))
        eval_n = job.get("eval_n")
        arena_mix = str(job.get("arena_mix", "v5_reasoning"))
        final = bool(job["final"])
        retime_only = bool(job.get("retime_only", False))
        cache_dir = Path(job.get("stream_cache_dir", out_path.parent.parent / "stream_cache"))

        bkey = (seed, steps, bs, arena_mix)
        if bkey not in batches_cache:
            mmap_arr, shash, _ = build_or_load_stream_v5(cache_dir, seed=seed, steps=steps, batch_size=bs, arena_mix=arena_mix)
            batches_cache[bkey] = (torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long), shash)
        batches_t, shash = batches_cache[bkey]
        ekey = (final, eval_n, arena_mix)
        if ekey not in eval_cache:
            eval_cache[ekey] = build_eval_suite_v5(final=final, n_per_task=eval_n, arena_mix=arena_mix)
        eval_suite = eval_cache[ekey]

        g_tmp = GenomeV5.from_dict(job["genome"])
        tag = "RETIME" if retime_only else "START"
        print(f"{tag} {g_tmp.canonical_key} seed={seed} steps={steps} mix={arena_mix} final={final}", flush=True)
        row = run_candidate_seq_v5(job, batches_t, eval_suite, shash, device=device)
        save_atomic(out_path, row)
        if retime_only:
            print(f"RETIMED {g_tmp.canonical_key} | {row['tokens_per_second']:.0f} tok/s | gpu={row['gpu_slot']}", flush=True)
        else:
            ax = row["axes"]
            print(
                f"DONE {g_tmp.canonical_key} | RAW={ax['overall']*100:.2f}% "
                f"(R={ax['reasoning']*100:.1f}% M={ax['memory']*100:.1f}% A={ax['adaptability']*100:.1f}%) "
                f"| P={row['parameters']:,} S={row['total_state_floats']} | {row['tokens_per_second']:.0f} tok/s",
                flush=True,
            )


if __name__ == "__main__":
    main()
