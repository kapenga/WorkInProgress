"""Multi-Stream CUDA-Graph 3-Rung Worker for Evo7 — Neural Genesis (Zero-Template Temporal Graphs).

Evaluates arbitrary `GenesisGraphV7` circuits (and read-only reference yardsticks `yardstick_v6`)
through the ruthless 3-Rung early-cutoff funnel:
  - Rung 0 (150 steps, 12 streams/GPU): instant step-0 causality/grad check, step-50 dead-model kill,
    10-step solo speed burst, 12ms [256, 64] held-out BPT compression probe.
  - Rung 1 (500 steps, 8 streams/GPU): fast 6-task cognitive screen + val_bpt.
  - Rung 2 (2000 steps, 8 streams/GPU): full 17-task v5_reasoning suite + per-depth accuracy + .pt checkpoints.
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
from evo_v7_genesis import (
    MAX_PARAMS_V7,
    GenesisGraphV7,
    analyze_anatomy_v7,
    build_model_v7,
    graph_diagram_v7,
)

MIN_SOLO_TPS_V7 = 8_000.0
STEP50_MIN_DROP_V7 = 0.08
MAX_SAFE_STATE_V7 = 200.0  # Hardware sanity guard only — NO artificial ±3 Hilbert box!


def _append_worker_error(job_path: Path, msg: str) -> None:
    try:
        err_p = job_path.parent.parent / "error.log"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with err_p.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [worker_v7] {msg.rstrip()}\n")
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


def _build_organism(job: dict, seed: int, device: torch.device):
    kind = str(job.get("kind", "genesis_v7"))
    if kind == "yardstick_v6":
        g6 = GenomeV6.from_dict(job["genome"])
        net = build_model_v6(g6, seed=seed, device=device)
        meta = {
            "id": str(job.get("canonical_key", g6.canonical_key)),
            "kind": "yardstick_v6",
            "anatomy": {
                "anatomy_class": "yardstick_ref",
                "is_recurrent": True,
                "n_nodes": len(g6.layers) + 2,
                "n_edges": len(g6.layers) + len(g6.banks) * 2,
                "n_delayed_edges": len(g6.banks),
                "n_cycle_nodes": len(g6.banks),
                "n_recurrent_hubs": len(g6.banks),
                "max_delay": 1,
                "state_concentration": round(max(b.dim for b in g6.banks) / max(1, g6.total_state_floats), 4),
                "pre_parallel_nodes": int(g6.first_mem_slot) if g6.branch_mode == "trunk" else 0,
                "core_nodes": max(1, int(g6.last_mem_slot - g6.first_mem_slot)) if g6.branch_mode == "trunk" else len(g6.layers),
                "post_parallel_nodes": int(len(g6.layers) - g6.last_mem_slot) if g6.branch_mode == "trunk" else 0,
                "has_mul_on_recurrent": True,
                "has_sub_on_recurrent": True,
                "has_direct_rec_to_out": any(b.direct_output for b in g6.banks),
                "has_parallel_sandwich": bool(g6.first_mem_slot > 0 and g6.last_mem_slot < len(g6.layers)),
            },
            "diagram": str(job.get("diagram", g6.short_summary())),
            "total_state_floats": int(g6.total_state_floats),
            "eval_genome": g6,
        }
        return net, meta

    g7 = GenesisGraphV7.from_dict(job["genome"])
    net = build_model_v7(g7, seed=seed, device=device)
    an = analyze_anatomy_v7(g7)
    meta = {
        "id": g7.canonical_key,
        "kind": "genesis_v7",
        "anatomy": an,
        "diagram": graph_diagram_v7(g7),
        "total_state_floats": int(g7.total_state_floats),
        "eval_genome": g7,
    }
    return net, meta


def _abort_row_v7(
    job: dict,
    meta: dict,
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
        "id": meta["id"],
        "kind": meta["kind"],
        "rung": int(job.get("rung", 0)),
        "final": bool(job.get("final", False)),
        "stage": str(job.get("stage", "soup")),
        "gen": int(job.get("gen", -1)),
        "origin": str(job.get("origin", "random_soup")),
        "anatomy": meta["anatomy"],
        "anatomy_class": meta["anatomy"]["anatomy_class"],
        "diagram": meta["diagram"],
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "steps_done": int(steps_done),
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(param_count),
        "total_state_floats": int(meta["total_state_floats"]),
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
        "memory_probe": {},
        "max_abs_psi": 999.0,
        "stable": False,
        "abort_reason": reason,
        "promo_role": str(job.get("promo_role", "soup")),
    }


@dataclass
class SlotV7:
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
    loss_50: float = 999.0
    loss_mid: float = 999.0
    nan_abort: bool = False
    abort_reason: str | None = None
    steps_done: int = 0


def build_slot_v7(
    job: dict,
    batches: torch.Tensor,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
) -> SlotV7 | dict:
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net, meta = _build_organism(job, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    # 1. Strict causality check (0.0 future leakage!)
    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = net.forward_logits(tokens[:8])[:, :8]
        lb = net.forward_logits(other)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            del net
            return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, 0, "step0_fwd_nan")
        prefix_leak = float((la - lb).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {meta['id']}"

    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V7:
        del net
        return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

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
            step0_finite = False
            grad_norm_pos = False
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
        return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss)
    if not grad_norm_pos:
        del opt, net
        return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss)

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

    # Solo timing burst (10 steps at R0, 30 steps at R1/R2)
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

    if (not early_nan) and solo_tps < MIN_SOLO_TPS_V7 and meta["kind"] != "yardstick_v6":
        del graph, opt, net
        return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "too_slow", solo_tps=solo_tps, init_loss=init_loss, seconds=burst_elapsed)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return SlotV7(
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


@torch.no_grad()
def eval_functional_memory_probes_v7(
    net: torch.nn.Module,
    eval_suite: dict[str, dict],
    device: torch.device,
    max_rows: int = 64,
) -> dict:
    """Distance-resolved, per-task frozen-weight causal memory retention probes (Astra v2 P2.5):
    Splits episodes at t=31->32 (exact aligned streaming!) and measures:
      - Per-task drops & equal-task mean (prevents bool_xor from dominating aggregate!)
      - Distance retention curve across bins: d1 (offset 1), d2_4 (2..4), d5_8 (5..8), d9_16 (9..16), d17_32 (17..32)
      - Multiple derangements (roll +1 and roll +n//2) for swap intervention
      - RMS-matched noise scale (0.25 * state_rms)
      - `uses_persistent_memory`: swap_drop >= 0.02 strictly at distance >= 9 (beyond max single-edge delay 8!)
    """
    net.eval()
    probe_tasks = [k for k in ("brackets_v4", "entity_reassign", "bool_xor", "task_switch_v4") if k in eval_suite]
    if not probe_tasks:
        return {}

    dist_bins: tuple[tuple[str, int, int], ...] = (
        ("d1", 0, 1),
        ("d2_4", 1, 4),
        ("d5_8", 4, 8),
        ("d9_16", 8, 16),
        ("d17_32", 16, 32),
    )
    bin_acc: dict[str, dict[str, float]] = {bn: {"real": 0.0, "zero": 0.0, "swap": 0.0, "noise": 0.0, "n": 0.0} for bn, _, _ in dist_bins}
    per_task: dict[str, dict] = {}
    g_cpu = torch.Generator()
    g_cpu.manual_seed(7777)

    for name in probe_tasks:
        item = eval_suite[name]
        lo, hi = item["valid_slice"]
        n = min(max_rows, item["tokens"].shape[0])
        if n < 2:
            continue
        toks = torch.as_tensor(item["tokens"][:n], device=device, dtype=torch.long)
        mask = torch.as_tensor(item["mask"][:n], device=device, dtype=torch.bool)
        suf_in = toks[:, 31:63]
        suf_tgt = toks[:, 32:64]
        suf_mask = mask[:, 32:64]
        m_cnt = float(suf_mask.sum().item())
        if m_cnt <= 0:
            continue

        _, (st_real, aux_real) = net.forward_logits(toks[:, :32], return_final_state=True)

        def _hits_tensor(st_tensor: torch.Tensor) -> torch.Tensor:
            lg = net.forward_logits(suf_in, init_state=(st_tensor, aux_real))
            pred = lg[:, :, lo:hi].argmax(dim=-1) + lo
            return ((pred == suf_tgt) & suf_mask).float()

        h_real = _hits_tensor(st_real)
        if st_real.numel() == 0:
            h_zero = h_real
            h_swap = h_real
            h_noise = h_real
        else:
            h_zero = _hits_tensor(torch.zeros_like(st_real))
            # Average two distinct derangements (shift 1 and shift n//2)
            sh2 = max(1, n // 2) if n > 2 else 1
            h_swap = 0.5 * (_hits_tensor(torch.roll(st_real, shifts=1, dims=0)) + _hits_tensor(torch.roll(st_real, shifts=sh2, dims=0)))
            st_rms = float(torch.sqrt(st_real.float().pow(2).mean() + 1e-8).item())
            sigma = max(1e-3, 0.25 * st_rms)
            noise = torch.randn(st_real.shape, generator=g_cpu, dtype=torch.float32).to(device=device, dtype=st_real.dtype) * sigma
            h_noise = _hits_tensor(st_real + noise)

        r_t = float(h_real.sum().item()) / m_cnt
        z_t = float(h_zero.sum().item()) / m_cnt
        s_t = float(h_swap.sum().item()) / m_cnt
        n_t = float(h_noise.sum().item()) / m_cnt
        per_task[name] = {
            "n": int(m_cnt),
            "real_acc": round(r_t, 4),
            "zero_drop": round(r_t - z_t, 4),
            "swap_drop": round(r_t - s_t, 4),
            "noise_drop": round(r_t - n_t, 4),
        }

        for bn, i0, i1 in dist_bins:
            bm = suf_mask[:, i0:i1]
            bc = float(bm.sum().item())
            if bc > 0:
                bin_acc[bn]["real"] += float(h_real[:, i0:i1].sum().item())
                bin_acc[bn]["zero"] += float(h_zero[:, i0:i1].sum().item())
                bin_acc[bn]["swap"] += float(h_swap[:, i0:i1].sum().item())
                bin_acc[bn]["noise"] += float(h_noise[:, i0:i1].sum().item())
                bin_acc[bn]["n"] += bc

    if not per_task:
        return {}

    # Equal-task mean (prevents bool_xor from dominating!)
    eq_real = float(np.mean([v["real_acc"] for v in per_task.values()]))
    eq_zero = float(np.mean([v["zero_drop"] for v in per_task.values()]))
    eq_swap = float(np.mean([v["swap_drop"] for v in per_task.values()]))
    eq_noise = float(np.mean([v["noise_drop"] for v in per_task.values()]))

    by_distance: dict[str, dict] = {}
    for bn, _, _ in dist_bins:
        b = bin_acc[bn]
        if b["n"] > 0:
            rb = b["real"] / b["n"]
            by_distance[bn] = {
                "n": int(b["n"]),
                "real_acc": round(rb, 4),
                "zero_drop": round(rb - b["zero"] / b["n"], 4),
                "swap_drop": round(rb - b["swap"] / b["n"], 4),
                "noise_drop": round(rb - b["noise"] / b["n"], 4),
            }
        else:
            by_distance[bn] = {"n": 0, "real_acc": 0.0, "zero_drop": 0.0, "swap_drop": 0.0, "noise_drop": 0.0}

    # Persistent memory strictly at distance >= 9 (beyond max single-edge delay 8!)
    n_p = bin_acc["d9_16"]["n"] + bin_acc["d17_32"]["n"]
    if n_p > 0:
        r_p = (bin_acc["d9_16"]["real"] + bin_acc["d17_32"]["real"]) / n_p
        s_p = (bin_acc["d9_16"]["swap"] + bin_acc["d17_32"]["swap"]) / n_p
        persist_swap_drop = float(r_p - s_p)
    else:
        persist_swap_drop = 0.0

    return {
        "real_acc": round(eq_real, 4),
        "zero_drop": round(eq_zero, 4),
        "swap_drop": round(eq_swap, 4),
        "noise_drop": round(eq_noise, 4),
        "persist_d9_32_swap_drop": round(persist_swap_drop, 4),
        "uses_memory_causally": bool(eq_swap >= 0.02),
        "uses_persistent_memory": bool(persist_swap_drop >= 0.02),
        "per_task": per_task,
        "by_distance": by_distance,
    }


def finalize_slot_v7(
    slot: SlotV7,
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
        return _abort_row_v7(
            slot.job, slot.meta, slot.stream_hash, dev_name, gpu_slot, slot.param_count, reason,
            solo_tps=slot.solo_tps, init_loss=slot.init_loss, loss_50=slot.loss_50,
            steps_done=slot.steps_done, seconds=wave_elapsed,
        )

    slope = max(0.0, (slot.loss_mid - final_loss)) if math.isfinite(slot.loss_mid) else 0.0
    base = {
        "id": slot.meta["id"],
        "kind": slot.meta["kind"],
        "rung": slot.rung,
        "final": bool(slot.job.get("final", False)),
        "stage": str(slot.job.get("stage", "soup")),
        "gen": int(slot.job.get("gen", -1)),
        "origin": str(slot.job.get("origin", "random_soup")),
        "anatomy": slot.meta["anatomy"],
        "anatomy_class": slot.meta["anatomy"]["anatomy_class"],
        "diagram": slot.meta["diagram"],
        "genome": slot.job["genome"],
        "seed": slot.seed,
        "steps": slot.steps,
        "steps_done": slot.steps_done,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": slot.arena_mix,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": slot.param_count,
        "total_state_floats": slot.meta["total_state_floats"],
        "stream_hash": slot.stream_hash,
        "seconds": float(wave_elapsed),
        "tokens_per_second": float(slot.solo_tps),
        "wave_aggregate_tps": float((wave_n * slot.steps * B * T) / max(1e-6, wave_elapsed)),
        "init_loss": float(slot.init_loss),
        "loss_50": float(slot.loss_50) if math.isfinite(slot.loss_50) else float(final_loss),
        "loss_mid": float(slot.loss_mid) if math.isfinite(slot.loss_mid) else float(final_loss),
        "final_loss": float(final_loss),
        "slope": float(slope),
        "stable": True,
        "abort_reason": None,
        "promo_role": str(slot.job.get("promo_role", "soup")),
    }

    if slot.rung == 0:
        val_bpt, val_acc, max_psi = eval_rung0_probe(slot.net, probe_toks, probe_mask)
        if not (math.isfinite(val_bpt) and math.isfinite(max_psi) and max_psi < MAX_SAFE_STATE_V7):
            return _abort_row_v7(
                slot.job, slot.meta, slot.stream_hash, dev_name, gpu_slot, slot.param_count, "eval_state_blowup",
                solo_tps=slot.solo_tps, init_loss=slot.init_loss, loss_50=slot.loss_50,
                steps_done=slot.steps_done, seconds=wave_elapsed,
            )
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": val_acc,
            "rung1_mean": 0.0,
            "raw_overall": 0.0,
            "axes": {},
            "task_accuracy": {},
            "depth_accuracy": {},
            "max_abs_psi": max_psi,
        })
    elif slot.rung == 1:
        r1 = eval_rung1_fast(slot.net, eval_suite, probe_toks, probe_mask, device=device, batch_size=min(256, max(64, B)))
        if not (math.isfinite(r1["val_bpt"]) and math.isfinite(r1["max_abs_psi"]) and r1["max_abs_psi"] < MAX_SAFE_STATE_V7):
            return _abort_row_v7(
                slot.job, slot.meta, slot.stream_hash, dev_name, gpu_slot, slot.param_count, "eval_state_blowup",
                solo_tps=slot.solo_tps, init_loss=slot.init_loss, loss_50=slot.loss_50,
                steps_done=slot.steps_done, seconds=wave_elapsed,
            )
        base.update({
            "val_bpt": r1["val_bpt"],
            "val_raw64_acc": r1["val_raw64_acc"],
            "rung1_mean": r1["rung1_mean"],
            "raw_overall": r1["rung1_mean"],
            "axes": {},
            "task_accuracy": r1["task_accuracy"],
            "depth_accuracy": {},
            "max_abs_psi": r1["max_abs_psi"],
        })
    else:
        val_bpt, val_acc, _ = eval_rung0_probe(slot.net, probe_toks, probe_mask)
        metrics, telemetry, depth_acc, _ = evaluate_arena_v5_with_depths_and_ttc(
            slot.net, slot.meta["eval_genome"], eval_suite, device=device, batch_size=min(256, max(64, B))
        )
        max_psi = float(telemetry["max_abs_psi"])
        if not (math.isfinite(val_bpt) and math.isfinite(max_psi) and max_psi < MAX_SAFE_STATE_V7):
            return _abort_row_v7(
                slot.job, slot.meta, slot.stream_hash, dev_name, gpu_slot, slot.param_count, "eval_state_blowup",
                solo_tps=slot.solo_tps, init_loss=slot.init_loss, loss_50=slot.loss_50,
                steps_done=slot.steps_done, seconds=wave_elapsed,
            )
        axes = score_axes_v5(metrics, arena_mix=slot.arena_mix)
        task_acc = {k: float(v["accuracy"]) for k, v in metrics.items()}
        ckpt_path = slot.job.get("save_ckpt")
        if ckpt_path:
            cp = Path(ckpt_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"kind": slot.meta["kind"], "genome": slot.job["genome"], "state_dict": slot.net.state_dict()}, cp)
        mem_probe = eval_functional_memory_probes_v7(slot.net, eval_suite, device=device)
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


def run_wave_gpu_v7(
    wave_jobs: list[dict],
    batches: torch.Tensor,
    stream_hash: str,
    lr_sched: torch.Tensor,
    eval_suite: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
) -> None:
    slots: list[SlotV7] = []
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    for job in wave_jobs:
        try:
            res = build_slot_v7(job, batches, stream_hash, lr_sched, device)
        except Exception as exc:
            if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                for s in slots:
                    del s.graph, s.opt, s.net
                slots.clear()
                torch.cuda.empty_cache()
                raise
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error(Path(job["path"]), f"BUILD_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v7")), "anatomy": {"anatomy_class": "build_error"}, "diagram": "", "total_state_floats": 0}
            res = _abort_row_v7(job, g_meta, stream_hash, dev_name, gpu_slot, 0, f"build_error:{type(exc).__name__}")
        if isinstance(res, dict):
            save_atomic(Path(job["path"]), res)
            print(f"R{res['rung']} ABORT {res['id']} | reason={res['abort_reason']}", flush=True)
        else:
            slots.append(res)

    if not slots:
        return

    steps = slots[0].steps
    rung = slots[0].rung
    mid_step = max(25, (steps * 2) // 3)
    check_50 = 50 if (rung == 0 and steps >= 70) else -1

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

        if step_idx == check_50:
            torch.cuda.synchronize(device)
            for s in slots:
                if s.nan_abort:
                    continue
                lv = float(s.loss_buf.item())
                s.loss_50 = lv
                if (not math.isfinite(lv)) or lv > 12.0:
                    s.nan_abort = True
                    s.abort_reason = "step50_nan"
                elif (s.meta["kind"] != "yardstick_v6") and (lv > s.init_loss - STEP50_MIN_DROP_V7):
                    s.nan_abort = True
                    s.abort_reason = "step50_no_learn"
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
            row = finalize_slot_v7(s, eval_suite, probe_toks, probe_mask, wave_elapsed, len(slots), device)
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error(Path(s.job["path"]), f"EVAL_ERR id={s.meta['id']} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            row = _abort_row_v7(s.job, s.meta, s.stream_hash, dev_name, gpu_slot, s.param_count, f"eval_error:{type(exc).__name__}", seconds=wave_elapsed)
        save_atomic(Path(s.job["path"]), row)
        print(
            f"R{row['rung']} DONE {row['id']} [{row['anatomy_class']}] | stable={row['stable']} ({row['abort_reason'] or 'ok'}) | "
            f"BPT={row['val_bpt']:.3f} | R1={100.0 * row['rung1_mean']:.1f}% | RAW={100.0 * row['raw_overall']:.2f}% | "
            f"solo={row['tokens_per_second']:.0f} | wave={len(slots)}x",
            flush=True,
        )

    for s in slots:
        del s.graph, s.opt, s.net
    slots.clear()
    torch.cuda.empty_cache()


def run_job_seq_v7(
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

    net, meta = _build_organism(job, seed=seed, device=device)
    param_count = sum(p.numel() for p in net.parameters())
    tokens0 = torch.as_tensor(batches_cpu[0], device=device, dtype=torch.long)
    B, T = tokens0.shape

    with torch.no_grad():
        other = tokens0[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = net.forward_logits(tokens0[:8])[:, :8]
        lb = net.forward_logits(other)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_fwd_nan")
        assert float((la - lb).abs().max().item()) == 0.0

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01)
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, torch.device("cpu"))

    t0 = time.monotonic()
    init_loss = 999.0
    loss_50 = 999.0
    loss_mid = 999.0
    final_loss = 999.0
    mid_step = max(2, (steps * 2) // 3)
    check_50 = 50 if (rung == 0 and steps >= 70) else -1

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
            return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "nan_diverge", init_loss=init_loss, steps_done=step_idx)
        loss.backward()
        if step_idx == 1:
            g_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in params)
            g_nz = any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in params)
            if not g_ok:
                return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss, steps_done=1)
            if not g_nz:
                return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss, steps_done=1)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        final_loss = lv
        if step_idx == check_50:
            loss_50 = lv
            if meta["kind"] != "yardstick_v6" and lv > init_loss - STEP50_MIN_DROP_V7:
                return _abort_row_v7(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step50_no_learn", init_loss=init_loss, loss_50=lv, steps_done=step_idx)
        if step_idx == mid_step:
            loss_mid = lv

    elapsed = max(1e-6, time.monotonic() - t0)
    tps = float((steps * B * T) / elapsed)
    slope = max(0.0, loss_mid - final_loss) if math.isfinite(loss_mid) else 0.0
    row = {
        "id": meta["id"],
        "kind": meta["kind"],
        "rung": rung,
        "final": bool(job.get("final", False)),
        "stage": str(job.get("stage", "soup")),
        "gen": int(job.get("gen", -1)),
        "origin": str(job.get("origin", "random_soup")),
        "anatomy": meta["anatomy"],
        "anatomy_class": meta["anatomy"]["anatomy_class"],
        "diagram": meta["diagram"],
        "genome": job["genome"],
        "seed": seed,
        "steps": steps,
        "steps_done": steps,
        "arena_version": ARENA_V5_VERSION,
        "arena_mix": arena_mix,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": param_count,
        "total_state_floats": meta["total_state_floats"],
        "stream_hash": stream_hash,
        "seconds": elapsed,
        "tokens_per_second": tps,
        "init_loss": init_loss,
        "loss_50": loss_50 if math.isfinite(loss_50) else final_loss,
        "loss_mid": loss_mid if math.isfinite(loss_mid) else final_loss,
        "final_loss": final_loss,
        "slope": slope,
        "stable": True,
        "abort_reason": None,
        "promo_role": str(job.get("promo_role", "soup")),
    }
    if rung == 0:
        val_bpt, val_acc, max_psi = eval_rung0_probe(net, probe_toks, probe_mask)
        row.update({"val_bpt": val_bpt, "val_raw64_acc": val_acc, "rung1_mean": 0.0, "raw_overall": 0.0, "axes": {}, "task_accuracy": {}, "depth_accuracy": {}, "max_abs_psi": max_psi})
    elif rung == 1:
        r1 = eval_rung1_fast(net, eval_suite, probe_toks, probe_mask, device=device, batch_size=min(256, max(32, B)))
        row.update({"val_bpt": r1["val_bpt"], "val_raw64_acc": r1["val_raw64_acc"], "rung1_mean": r1["rung1_mean"], "raw_overall": r1["rung1_mean"], "axes": {}, "task_accuracy": r1["task_accuracy"], "depth_accuracy": {}, "max_abs_psi": r1["max_abs_psi"]})
    else:
        val_bpt, val_acc, _ = eval_rung0_probe(net, probe_toks, probe_mask)
        metrics, telemetry, depth_acc, _ = evaluate_arena_v5_with_depths_and_ttc(net, meta["eval_genome"], eval_suite, device=device, batch_size=min(256, max(32, B)))
        axes = score_axes_v5(metrics, arena_mix=arena_mix)
        task_acc = {k: float(v["accuracy"]) for k, v in metrics.items()}
        mem_probe = eval_functional_memory_probes_v7(net, eval_suite, device=device)
        row.update({
            "val_bpt": val_bpt, "val_raw64_acc": val_acc,
            "rung1_mean": float(np.mean([task_acc[k] for k in RUNG1_FAST_TASKS if k in task_acc])),
            "raw_overall": axes["overall"], "axes": axes, "task_accuracy": task_acc, "depth_accuracy": depth_acc,
            "memory_probe": mem_probe,
            "max_abs_psi": float(telemetry["max_abs_psi"]),
        })
    return row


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

    def get_eval(arena_mix: str, eval_n: int | None, final: bool = False):
        k = (arena_mix, eval_n, bool(final))
        if k not in eval_cache:
            suite = build_eval_suite_v5(final=bool(final), n_per_task=eval_n, arena_mix=arena_mix)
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
            suite, pt, pm = get_eval(str(job.get("arena_mix", "v5_reasoning")), job.get("eval_n"), bool(job.get("final", False)))
            try:
                row = run_job_seq_v7(job, arr, sha, suite, pt, pm, device)
            except Exception as exc:
                tb = traceback.format_exc().strip().splitlines()[-3:]
                _append_worker_error(Path(job["path"]), f"SEQ_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
                g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v7")), "anatomy": {"anatomy_class": "runtime_error"}, "diagram": "", "total_state_floats": 0}
                row = _abort_row_v7(job, g_meta, sha, "cpu", "cpu", 0, f"runtime_error:{type(exc).__name__}")
            save_atomic(Path(job["path"]), row)
        return

    # Group GPU jobs by (rung, seed, steps, batch_size, arena_mix, eval_n, final) for clean multi-stream wave execution!
    groups: dict[tuple, list[dict]] = {}
    for j in pending:
        gk = (int(j.get("rung", 0)), int(j["seed"]), int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v5_reasoning")), j.get("eval_n"), bool(j.get("final", False)))
        groups.setdefault(gk, []).append(j)

    for gk, grp in groups.items():
        rung, seed, steps, batch_size, arena_mix, eval_n, is_final = gk
        arr, sha = get_stream(grp[0])
        batches_gpu = torch.as_tensor(np.array(arr, copy=True), device=device, dtype=torch.long)
        lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
        suite, pt, pm = get_eval(arena_mix, eval_n, is_final)

        # Sort biggest state first for tighter wave packing
        grp.sort(key=lambda j: -int(j.get("est_state", 0)))
        idx = 0
        wave_sz = max(1, int(args.streams))
        while idx < len(grp):
            chunk = grp[idx : idx + wave_sz]
            try:
                run_wave_gpu_v7(chunk, batches_gpu, sha, lr_sched, suite, pt, pm, device)
                idx += len(chunk)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if wave_sz > 1:
                    wave_sz = max(1, wave_sz // 2)
                    print(f"[OOM] Shrinking Evo7 wave_size -> {wave_sz}", flush=True)
                else:
                    # Single model OOM: quarantine cleanly!
                    bad = chunk[0]
                    g_meta = {"id": str(bad.get("canonical_key", "oom")), "kind": str(bad.get("kind", "genesis_v7")), "anatomy": {"anatomy_class": "oom"}, "diagram": "", "total_state_floats": 0}
                    save_atomic(Path(bad["path"]), _abort_row_v7(bad, g_meta, sha, torch.cuda.get_device_name(device), os.environ.get("CUDA_VISIBLE_DEVICES", "cuda"), 0, "cuda_oom"))
                    idx += 1
        del batches_gpu, lr_sched
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
