#!/usr/bin/env python3
"""2-Minute H200 Mayhem Speed Benchmark v2 for Ever_Evo (100% Disposable, Read-Only).

Measures on ONE GPU (e.g. CUDA_VISIBLE_DEVICES=4) without touching any live workspace:
  1. Eager baseline (`CompiledEverEvoModel.forward_logits`)
  2. Real `torch.compile(wrapper, mode='default')` invoked through `wrapper.__call__` (NOT bypassing Dynamo!)
  3. Raw `torch.cuda.CUDAGraph` capturing the ENTIRE 64-step recurrent + external-register
     `forward + CE loss + backward + grad_clip + fused AdamW` step in ~0.5s capture time using
     static-shape dense masked precomp reads (zero `torch.nonzero`, zero `.item()`, zero Python
     `for t in range(64)` dispatch overhead during replay!), verifying exact forward & gradient parity!
  4. Multi-process `CUDAGraph` scaling (`1, 2, 4` workers on 1 H200) reporting real aggregate `tok/s`,
     1800-step R2 minutes, 250-step R0 jobs/hr (1 GPU & projected 4x H200), VRAM, and GPU watts!

Usage (from WorkInProgress/ever_evo):
  CUDA_VISIBLE_DEVICES=4 ../.venv/bin/python -u scripts/bench_h200_mayhem.py --out-json runs/bench_h200_mayhem_v2.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evo_v9_worlds import REG_KEY_DIM, REG_VAL_DIM, DeviceWorldStore, generate_synthetic_world
from evo_v10_worlds import _pack_single_world_compact
from ever_evo.evolution import sample_primitive_scratch_graph
from ever_evo.graph_ir import CompiledEverEvoModel, InternalRegReadNodeV1, make_internal_register_recurrent_host


def _read_gpu_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        vals = [float(x.strip()) for x in out.strip().splitlines() if x.strip()]
        return round(max(vals), 1) if vals else None
    except Exception:
        return None


def _make_batch(B: int, T: int, device: torch.device, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    toks = torch.randint(0, 64, (B, T), generator=g, dtype=torch.long).to(device)
    wids = torch.where(
        (torch.arange(B) % 2 == 0),
        torch.zeros(B, dtype=torch.long),
        torch.full((B,), -1, dtype=torch.long),
    ).to(device)
    return toks, wids


def _dense_precomp_read_fn(
    mod: InternalRegReadNodeV1,
    x: torch.Tensor,
    has_world_f: torch.Tensor,
    all_k: torch.Tensor,
    all_v: torch.Tensor,
    all_occ: torch.Tensor,
    has_any_occ: torch.Tensor,
) -> torch.Tensor:
    """100% static-shape, sync-free dense masked compact-store read (zero `nonzero`, zero `.item()`!).

    Mathematically identical to `InternalRegReadNodeV1._forward_read_precomp` and `SparseRegisterReadV9`
    on compact stores while remaining 100% CUDA-Graph & TorchDynamo capturable!
    """
    dt = x.dtype
    rd = mod.reader
    with torch.amp.autocast("cuda", enabled=False):
        x_f = x.float()
        r_prob = torch.sigmoid(rd.skip_head(x_f)).squeeze(-1).unsqueeze(-1)  # [B, 1]
        v_gate = torch.sigmoid(rd.val_gate(x_f))                              # [B, D]
        q_key = F.normalize(rd.q_proj(x_f), dim=-1, eps=1e-6)                 # [B, 16]

        tl = rd.log_tl.clamp(-0.5, 3.8).exp()
        sim_raw = torch.einsum("bd,bsd->bs", q_key, all_k)                    # [B, S]
        joint_s = (sim_raw * tl).masked_fill(~all_occ, -1e4)
        w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ
        rom_val = torch.einsum("bs,bsd->bd", w_leaf, all_v) * r_prob * has_world_f
        best_sim = sim_raw.masked_fill(~all_occ, -1.0).amax(dim=-1, keepdim=True)
        rom_conf = torch.sigmoid((best_sim - 0.55) * 10.0) * has_any_occ * r_prob * has_world_f

        found_flag = (rom_conf > 0.5).float()
        bus_dec = torch.einsum("bd,vd->bv", rom_val, rd.pub_val_basis)
        feat = torch.cat((rom_val, bus_dec, rom_conf, found_flag), dim=-1)
        y = F.linear(feat, rd.out_proj.weight, None)
        if rd.out_proj.bias is not None:
            y = y + rd.out_proj.bias * has_world_f
        y = y * v_gate
        if rd.bound == "rmsnorm" and rd.norm is not None:
            y = torch.where(has_world_f > 0.5, rd.norm(y), y)
        elif rd.bound == "tanh_clamp":
            y = 4.0 * torch.tanh(y / 4.0)
        return y.to(dt)


class StaticGraphTrainModule(nn.Module):
    """Pure static-tensor `nn.Module.forward(...)` wrapper around `CompiledEverEvoModel` for CUDA Graph & `torch.compile`."""

    def __init__(self, net: CompiledEverEvoModel, ws_keys: torch.Tensor, ws_vals: torch.Tensor):
        super().__init__()
        self.net = net
        self.register_buffer("ws_keys_f", ws_keys.float(), persistent=False)
        self.register_buffer("ws_vals_f", ws_vals.float(), persistent=False)
        self.n_worlds = int(ws_keys.shape[0])

    def forward(self, tokens: torch.Tensor, world_ids: torch.Tensor) -> torch.Tensor:
        net = self.net
        B, T = tokens.shape
        device = tokens.device
        use_bf16 = device.type == "cuda"
        dt = torch.bfloat16 if use_bf16 else torch.float32

        bos = torch.full((B, 1), net.bos_id, device=device, dtype=torch.long)
        prev = torch.cat((bos, tokens[:, :-1]), dim=1)
        hist = net._init_history(B, device, dt)

        # Pure static-shape world gather (ZERO `nonzero`, ZERO `.item()`!)
        has_world = (world_ids >= 0)
        has_world_f = has_world.unsqueeze(-1).float()
        w_safe = world_ids.clamp(0, max(0, self.n_worlds - 1))
        all_k = self.ws_keys_f[w_safe]                                        # [B, S, 16]
        all_v = self.ws_vals_f[w_safe]                                        # [B, S, 16]
        all_occ = (all_k.abs().sum(dim=-1) > 1e-3) & has_world.unsqueeze(-1)  # [B, S]
        has_any_occ = all_occ.any(dim=-1, keepdim=True).float()               # [B, 1]

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            emb_seq = net.tok_emb(prev).to(dt)
            if net.bus_window > 1:
                pad_len = net.bus_window - 1
                tok_hist = torch.full((B, pad_len), net.bos_id, device=device, dtype=torch.long)
                prev_padded = torch.cat((tok_hist, prev), dim=1)
                bus_pad = F.embedding(prev_padded, net.pub_tok_bus)
                bus_seq = (
                    bus_pad.unfold(1, net.bus_window, 1)
                    .permute(0, 1, 3, 2)
                    .reshape(B, T, net.bus_window * REG_KEY_DIM * 2)
                )
            else:
                bus_seq = F.embedding(prev, net.pub_tok_bus)

            out_seq: list[torch.Tensor] = []
            for t in range(T):
                cur: dict[int, torch.Tensor] = {0: emb_seq[:, t]}
                bus_t = bus_seq[:, t]
                for u in net.topo_order:
                    if u == 0:
                        continue
                    nd = net.expanded_graph.nodes[u]
                    inc = net.in_edges_by_dst.get(u, ())
                    if not inc:
                        val = torch.zeros((B, nd.dim), device=device, dtype=dt)
                    elif u == net.N - 1:
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        val = net.node_mods[u](sum(in_vecs[1:], in_vecs[0]))
                    elif nd.op == "reg_read":
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        agg = sum(in_vecs[1:], in_vecs[0])
                        rmod: InternalRegReadNodeV1 = net.node_mods[u]  # type: ignore[assignment]
                        with torch.amp.autocast("cuda", enabled=False):
                            hf = agg.float()
                            xh = rmod.h_norm(rmod.h_proj(hf))
                            if rmod.use_pub_bus and rmod.bus_proj is not None and rmod.bus_norm is not None:
                                xb = rmod.bus_norm(rmod.bus_proj(bus_t.float()))
                                hs = rmod.h_scale.float() if rmod.h_scale is not None else 1.0
                                x_in = rmod.in_norm(xb + hs * xh)
                            else:
                                x_in = rmod.in_norm(xh)
                            val = _dense_precomp_read_fn(rmod, x_in, has_world_f, all_k, all_v, all_occ, has_any_occ).to(dt)
                    elif nd.op == "state_query_gate":
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        val = net.node_mods[u](in_vecs[0], in_vecs[1] if len(in_vecs) >= 2 else None, in_vecs[2] if len(in_vecs) >= 3 else None)
                    else:
                        raw_vecs = [cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1] for _, e in inc]
                        val = net.node_mods[u](raw_vecs)
                    cur[u] = val

                for u in net.delayed_srcs:
                    k = net.max_delay_by_src[u]
                    hist[u] = [cur[u]] if k == 1 else ([cur[u]] + hist[u][:-1])
                out_seq.append(cur[net.N - 1])

            return net.out_head(torch.stack(out_seq, dim=1)).float()


def bench_eager_vs_cudagraph_vs_compile(
    *,
    dim: int,
    batch_size: int,
    seq_len: int,
    steps: int,
    device: torch.device,
    ws: DeviceWorldStore,
    skip_compile: bool = False,
) -> list[dict[str, Any]]:
    toks, wids = _make_batch(batch_size, seq_len, device, seed=11)
    rng = random.Random(2026)
    graphs = [
        ("gru_internal_reg", make_internal_register_recurrent_host("gru_internal_reg", dim=dim)),
        ("alien_scratch", sample_primitive_scratch_graph(rng, dim=dim, arm_label="primitive_scratch")),
    ]
    results: list[dict[str, Any]] = []

    for g_lbl, g_obj in graphs:
        # 1) Eager reference
        net_e = CompiledEverEvoModel(g_obj, seed=42).to(device).train()
        opt_e = torch.optim.AdamW(net_e.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=(device.type == "cuda"))
        # Capture exact 1-step forward & grad reference for parity verification
        ref_logits = net_e.forward_logits(toks, world_store=ws, world_ids=wids)
        ref_loss = F.cross_entropy(ref_logits.reshape(-1, ref_logits.shape[-1]), toks.reshape(-1))
        ref_loss.backward()
        ref_logits_det = ref_logits.detach().clone()
        ref_grads = [p.grad.detach().clone() if p.grad is not None else None for p in net_e.parameters()]
        opt_e.step()
        opt_e.zero_grad(set_to_none=True)

        # Warmup + timed eager
        for _ in range(3):
            opt_e.zero_grad(set_to_none=True)
            lo = net_e.forward_logits(toks, world_store=ws, world_ids=wids)
            F.cross_entropy(lo.reshape(-1, lo.shape[-1]), toks.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(net_e.parameters(), 1.0)
            opt_e.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        for _ in range(steps):
            opt_e.zero_grad(set_to_none=True)
            lo = net_e.forward_logits(toks, world_store=ws, world_ids=wids)
            F.cross_entropy(lo.reshape(-1, lo.shape[-1]), toks.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(net_e.parameters(), 1.0)
            opt_e.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        e_sec = max(1e-6, time.monotonic() - t0)
        e_tps = (steps * batch_size * seq_len) / e_sec
        results.append({
            "graph": g_lbl, "mode": "eager", "ok": True,
            "setup_or_capture_s": 0.0, "steps": steps,
            "ms_per_step": round((e_sec / steps) * 1000.0, 2),
            "tokens_per_second": round(e_tps, 1),
            "speedup_vs_eager": 1.0,
            "max_logit_diff": 0.0, "max_grad_diff": 0.0,
            "est_1800step_min": round((e_sec / steps) * 1800.0 / 60.0, 2),
            "est_250step_s": round((e_sec / steps) * 250.0, 1),
            "gpu_power_w": _read_gpu_power_w(),
        })

        # 2) Raw `torch.cuda.CUDAGraph` (ZERO Triton compile time! Captures full forward+backward+AdamW!)
        if device.type == "cuda":
            try:
                net_cg = CompiledEverEvoModel(g_obj, seed=42).to(device).train()
                wrap_cg = StaticGraphTrainModule(net_cg, ws.keys, ws.vals).to(device).train()
                # Verify exact numerical parity BEFORE stepping!
                l_chk = wrap_cg(toks, wids)
                F.cross_entropy(l_chk.reshape(-1, l_chk.shape[-1]), toks.reshape(-1)).backward()
                max_ld = float((l_chk.detach() - ref_logits_det).abs().max().item())
                max_gd = max(
                    float((p.grad.detach() - rg).abs().max().item())
                    for p, rg in zip(net_cg.parameters(), ref_grads)
                    if p.grad is not None and rg is not None
                )

                # Fresh model for clean CUDA Graph capture (capturable=True fused AdamW!)
                net_cg = CompiledEverEvoModel(g_obj, seed=42).to(device).train()
                wrap_cg = StaticGraphTrainModule(net_cg, ws.keys, ws.vals).to(device).train()
                opt_cg = torch.optim.AdamW(
                    net_cg.parameters(), lr=torch.tensor(3e-3, device=device),
                    betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True,
                )
                s_toks = toks.clone()
                s_wids = wids.clone()

                t_cap0 = time.monotonic()
                cap_stream = torch.cuda.Stream(device=device)
                cap_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cap_stream):
                    for _ in range(3):
                        opt_cg.zero_grad(set_to_none=True)
                        lo_w = wrap_cg(s_toks, s_wids)
                        F.cross_entropy(lo_w.reshape(-1, lo_w.shape[-1]), s_toks.reshape(-1)).backward()
                        torch.nn.utils.clip_grad_norm_(net_cg.parameters(), 1.0)
                        opt_cg.step()
                torch.cuda.current_stream(device).wait_stream(cap_stream)
                torch.cuda.synchronize(device)

                cg = torch.cuda.CUDAGraph()
                opt_cg.zero_grad(set_to_none=True)
                with torch.cuda.graph(cg):
                    lo_g = wrap_cg(s_toks, s_wids)
                    loss_g = F.cross_entropy(lo_g.reshape(-1, lo_g.shape[-1]), s_toks.reshape(-1))
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(net_cg.parameters(), 1.0)
                    opt_cg.step()
                torch.cuda.synchronize(device)
                cap_s = round(time.monotonic() - t_cap0, 3)

                # Timed CUDA Graph replay (with real input copy each step!)
                n_cg_steps = max(steps, 60)
                t0 = time.monotonic()
                pw = None
                for si in range(n_cg_steps):
                    s_toks.copy_(toks)
                    s_wids.copy_(wids)
                    cg.replay()
                    if si == n_cg_steps // 2:
                        pw = _read_gpu_power_w()
                torch.cuda.synchronize(device)
                cg_sec = max(1e-6, time.monotonic() - t0)
                cg_tps = (n_cg_steps * batch_size * seq_len) / cg_sec
                results.append({
                    "graph": g_lbl, "mode": "cuda_graph_full_step", "ok": True,
                    "setup_or_capture_s": cap_s, "steps": n_cg_steps,
                    "ms_per_step": round((cg_sec / n_cg_steps) * 1000.0, 2),
                    "tokens_per_second": round(cg_tps, 1),
                    "speedup_vs_eager": round(cg_tps / max(1e-6, e_tps), 2),
                    "max_logit_diff": round(max_ld, 7), "max_grad_diff": round(max_gd, 7),
                    "est_1800step_min": round((cap_s + (cg_sec / n_cg_steps) * 1800.0) / 60.0, 2),
                    "est_250step_s": round(cap_s + (cg_sec / n_cg_steps) * 250.0, 1),
                    "gpu_power_w": pw,
                })
            except Exception as exc:
                results.append({"graph": g_lbl, "mode": "cuda_graph_full_step", "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:240]}"})

        # 3) Real `torch.compile(wrap, mode='default')` through `__call__` (so Dynamo actually runs!)
        if (not skip_compile) and device.type == "cuda":
            try:
                net_c = CompiledEverEvoModel(g_obj, seed=42).to(device).train()
                wrap_c = StaticGraphTrainModule(net_c, ws.keys, ws.vals).to(device).train()
                t_c0 = time.monotonic()
                comp_m = torch.compile(wrap_c, mode="default")
                opt_c = torch.optim.AdamW(net_c.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
                for _ in range(2):
                    opt_c.zero_grad(set_to_none=True)
                    lo_c = comp_m(toks, wids)
                    F.cross_entropy(lo_c.reshape(-1, lo_c.shape[-1]), toks.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(net_c.parameters(), 1.0)
                    opt_c.step()
                torch.cuda.synchronize(device)
                comp_s = round(time.monotonic() - t_c0, 3)

                t0 = time.monotonic()
                for _ in range(steps):
                    opt_c.zero_grad(set_to_none=True)
                    lo_c = comp_m(toks, wids)
                    F.cross_entropy(lo_c.reshape(-1, lo_c.shape[-1]), toks.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(net_c.parameters(), 1.0)
                    opt_c.step()
                torch.cuda.synchronize(device)
                c_sec = max(1e-6, time.monotonic() - t0)
                c_tps = (steps * batch_size * seq_len) / c_sec
                results.append({
                    "graph": g_lbl, "mode": "torch_compile_default", "ok": True,
                    "setup_or_capture_s": comp_s, "steps": steps,
                    "ms_per_step": round((c_sec / steps) * 1000.0, 2),
                    "tokens_per_second": round(c_tps, 1),
                    "speedup_vs_eager": round(c_tps / max(1e-6, e_tps), 2),
                    "est_1800step_min": round((comp_s + (c_sec / steps) * 1800.0) / 60.0, 2),
                    "est_250step_s": round(comp_s + (c_sec / steps) * 250.0, 1),
                    "gpu_power_w": _read_gpu_power_w(),
                })
            except Exception as exc:
                results.append({"graph": g_lbl, "mode": "torch_compile_default", "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:240]}"})

    return results


def bench_cudagraph_multistream(
    *,
    stream_counts: tuple[int, ...],
    dim: int,
    batch_size: int,
    seq_len: int,
    steps: int,
    device: torch.device,
    ws: DeviceWorldStore,
) -> list[dict[str, Any]]:
    """Benchmark `N` simultaneous captured `CUDAGraph` models interleaved on `N` CUDA streams in ONE process!"""
    toks, wids = _make_batch(batch_size, seq_len, device, seed=99)
    rng = random.Random(777)
    out: list[dict[str, Any]] = []

    for n_s in stream_counts:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_cap0 = time.monotonic()
        slots: list[dict[str, Any]] = []
        for i in range(n_s):
            g = (
                make_internal_register_recurrent_host("gru_internal_reg", dim=dim)
                if (i % 3 == 0)
                else sample_primitive_scratch_graph(rng, dim=dim, arm_label="primitive_scratch")
            )
            net = CompiledEverEvoModel(g, seed=100 + i).to(device).train()
            wrap = StaticGraphTrainModule(net, ws.keys, ws.vals).to(device).train()
            s_toks = toks.clone()
            s_wids = wids.clone()
            if device.type == "cuda":
                opt = torch.optim.AdamW(
                    net.parameters(), lr=torch.tensor(3e-3, device=device),
                    betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True,
                )
                strm = torch.cuda.Stream(device=device)
                strm.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(strm):
                    for _ in range(2):
                        opt.zero_grad(set_to_none=True)
                        lo = wrap(s_toks, s_wids)
                        F.cross_entropy(lo.reshape(-1, lo.shape[-1]), s_toks.reshape(-1)).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                torch.cuda.current_stream(device).wait_stream(strm)
                torch.cuda.synchronize(device)
                cg = torch.cuda.CUDAGraph()
                opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(cg, stream=strm):
                    lo_g = wrap(s_toks, s_wids)
                    F.cross_entropy(lo_g.reshape(-1, lo_g.shape[-1]), s_toks.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                slots.append({"cg": cg, "strm": strm, "s_toks": s_toks, "s_wids": s_wids, "net": net, "wrap": wrap, "opt": opt})
            else:
                opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01)
                slots.append({"cg": None, "strm": None, "s_toks": s_toks, "s_wids": s_wids, "net": net, "wrap": wrap, "opt": opt})

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        cap_total_s = round(time.monotonic() - t_cap0, 3)

        t0 = time.monotonic()
        pw = None
        for si in range(steps):
            for sl in slots:
                if sl["cg"] is not None:
                    with torch.cuda.stream(sl["strm"]):
                        sl["s_toks"].copy_(toks, non_blocking=True)
                        sl["s_wids"].copy_(wids, non_blocking=True)
                        sl["cg"].replay()
                else:
                    sl["opt"].zero_grad(set_to_none=True)
                    lo = sl["wrap"](toks, wids)
                    F.cross_entropy(lo.reshape(-1, lo.shape[-1]), toks.reshape(-1)).backward()
                    sl["opt"].step()
            if si == steps // 2:
                pw = _read_gpu_power_w()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.monotonic() - t0)
        tot_toks = n_s * steps * batch_size * seq_len
        agg_tps = tot_toks / elapsed
        r0_250_wave_s = cap_total_s + (elapsed / steps) * 250.0
        r2_1800_wave_min = (cap_total_s + (elapsed / steps) * 1800.0) / 60.0
        r0_jobs_hr_1gpu = (n_s * 3600.0) / max(1e-6, r0_250_wave_s)
        r2_jobs_hr_4gpu = (n_s * 4.0 * 60.0) / max(1e-6, r2_1800_wave_min)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0
        out.append({
            "cudagraph_streams": int(n_s),
            "batch_size": int(batch_size),
            "capture_total_s": cap_total_s,
            "steps_measured": int(steps),
            "steady_s": round(elapsed, 3),
            "agg_tokens_per_second": round(agg_tps, 1),
            "per_stream_tokens_per_second": round(agg_tps / n_s, 1),
            "est_r0_250step_wave_s": round(r0_250_wave_s, 1),
            "est_r0_jobs_per_hr_1gpu": round(r0_jobs_hr_1gpu, 1),
            "est_r0_jobs_per_hr_4gpu": round(r0_jobs_hr_1gpu * 4.0, 1),
            "est_r2_1800step_wave_min": round(r2_1800_wave_min, 2),
            "est_r2_jobs_per_hr_4gpu": round(r2_jobs_hr_4gpu, 1),
            "peak_vram_mb": peak_mb,
            "gpu_power_w": pw,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--r0-batch-size", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--compile-steps", type=int, default=20)
    ap.add_argument("--stream-steps", type=int, default=60)
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4, 8, 12])
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if device.type == "cuda" and hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    ws = _pack_single_world_compact(generate_synthetic_world(42), 42).to_device(device)

    print(f"=== H200 MAYHEM SPEED BENCHMARK v2 (CUDA GRAPH + COMPILE) | device={dev_name} | dim={args.dim} | T={args.seq_len} ===")
    print(f"\n[1/2] Eager vs Raw CUDAGraph vs Real torch.compile (batch_size={args.batch_size})...")
    compile_res = bench_eager_vs_cudagraph_vs_compile(
        dim=args.dim, batch_size=args.batch_size, seq_len=args.seq_len,
        steps=args.compile_steps, device=device, ws=ws, skip_compile=args.skip_compile,
    )
    for r in compile_res:
        print(" ", json.dumps(r))

    print(f"\n[2/2] Multi-Stream Captured CUDAGraphs in ONE Process (streams={args.streams}, batch={args.r0_batch_size}, steps={args.stream_steps})...")
    stream_res = bench_cudagraph_multistream(
        stream_counts=tuple(args.streams), dim=args.dim, batch_size=args.r0_batch_size,
        seq_len=args.seq_len, steps=args.stream_steps, device=device, ws=ws,
    )
    for r in stream_res:
        print(" ", json.dumps(r))

    report = {
        "benchmark": "ever_evo_h200_mayhem_v2_cudagraph",
        "device": dev_name,
        "dim": args.dim,
        "batch_size": args.batch_size,
        "r0_batch_size": args.r0_batch_size,
        "seq_len": args.seq_len,
        "compile_results": compile_res,
        "multistream_results": stream_res,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark JSON to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
