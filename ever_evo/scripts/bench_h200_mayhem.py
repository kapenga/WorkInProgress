#!/usr/bin/env python3
"""2-Minute H200 Mayhem Speed Benchmark for Ever_Evo (100% Disposable, Read-Only).

Measures on ONE GPU (e.g. CUDA_VISIBLE_DEVICES=4) without touching any live workspace:
  1. Eager vs `torch.compile(mode='default')` vs `torch.compile(mode='reduce-overhead')`
     on `CompiledEverEvoModel` (both `gru_internal_reg` and a 6-node alien scratch graph),
     verifying forward numerical parity (`max_logit_diff`) alongside compile time and `tok/s`.
  2. In-process multi-stream CUDA co-execution (`streams = 1, 4, 8, 12` inside ONE process
     sharing ONE VRAM batch buffer, Evo8-style!) at Rung-0 scale (`250` steps, `batch_size=64/128`),
     reporting aggregate `tok/s`, Rung-0 jobs/hour (1 GPU & projected 4x H200), peak VRAM, and GPU watts!

Usage (from WorkInProgress/ever_evo):
  CUDA_VISIBLE_DEVICES=4 ../.venv/bin/python -u scripts/bench_h200_mayhem.py --out-json runs/bench_h200_mayhem.json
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evo_v9_worlds import DeviceWorldStore, generate_synthetic_world
from evo_v10_worlds import _pack_single_world_compact
from ever_evo.evolution import sample_primitive_scratch_graph
from ever_evo.graph_ir import CompiledEverEvoModel, make_internal_register_recurrent_host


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


def _make_batch(B: int, T: int, device: torch.device, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    toks = torch.randint(0, 64, (B, T), generator=g, dtype=torch.long).to(device)
    wids = torch.where(
        (torch.arange(B) % 2 == 0),
        torch.zeros(B, dtype=torch.long),
        torch.full((B,), -1, dtype=torch.long),
    ).to(device)
    mask = torch.ones((B, T), dtype=torch.float32, device=device)
    return toks, wids, mask


def _train_step(net: torch.nn.Module, opt: torch.optim.Optimizer, toks: torch.Tensor, wids: torch.Tensor, ws: DeviceWorldStore) -> torch.Tensor:
    opt.zero_grad(set_to_none=True)
    logits = net.forward_logits(toks, world_store=ws, world_ids=wids)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), toks.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss


def bench_compile_modes(
    *,
    dim: int,
    batch_size: int,
    seq_len: int,
    steps: int,
    device: torch.device,
    ws: DeviceWorldStore,
) -> list[dict[str, Any]]:
    toks, wids, _ = _make_batch(batch_size, seq_len, device, seed=11)
    rng = random.Random(2026)
    g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=dim)
    g_alien = sample_primitive_scratch_graph(rng, dim=dim, arm_label="primitive_scratch")
    graphs = [("gru_internal_reg", g_gru), ("alien_scratch", g_alien)]
    modes = ("eager", "default", "reduce-overhead")
    results: list[dict[str, Any]] = []

    for g_lbl, g_obj in graphs:
        eager_ref_logits: torch.Tensor | None = None
        for mode in modes:
            net = CompiledEverEvoModel(g_obj, seed=42).to(device).train()
            if mode == "eager":
                run_mod: Any = net
                compile_s = 0.0
            else:
                try:
                    t_c0 = time.monotonic()
                    run_mod = torch.compile(net, mode=mode)
                    compile_s = round(time.monotonic() - t_c0, 3)
                except Exception as exc:
                    results.append({"graph": g_lbl, "mode": mode, "ok": False, "error": str(exc)[:200]})
                    continue

            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=(device.type == "cuda"))
            try:
                # Parity check BEFORE stepping weights
                with torch.no_grad():
                    net.eval()
                    l_chk = run_mod.forward_logits(toks[:8], world_store=ws, world_ids=wids[:8], force_fp32=True)
                    if mode == "eager":
                        eager_ref_logits = l_chk.detach().clone()
                        max_diff = 0.0
                    else:
                        max_diff = float((l_chk - eager_ref_logits).abs().max().item()) if eager_ref_logits is not None else 0.0
                net.train()

                # Warmup (absorbs torch.compile tracing/Triton autotune)
                t_w0 = time.monotonic()
                for _ in range(3):
                    _train_step(run_mod, opt, toks, wids, ws)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                warmup_s = round(time.monotonic() - t_w0, 3)

                # Timed steady-state steps
                t0 = time.monotonic()
                for _ in range(steps):
                    _train_step(run_mod, opt, toks, wids, ws)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = max(1e-6, time.monotonic() - t0)
                tps = (steps * batch_size * seq_len) / elapsed
                results.append({
                    "graph": g_lbl,
                    "mode": mode,
                    "ok": True,
                    "compile_setup_s": compile_s,
                    "warmup_3step_s": warmup_s,
                    "steps": steps,
                    "steady_s": round(elapsed, 3),
                    "ms_per_step": round((elapsed / steps) * 1000.0, 2),
                    "tokens_per_second": round(tps, 1),
                    "max_logit_diff_vs_eager": round(max_diff, 7),
                    "est_1800step_min": round((elapsed / steps) * 1800.0 / 60.0, 2),
                    "est_250step_s": round((elapsed / steps) * 250.0, 1),
                })
            except Exception as exc:
                results.append({"graph": g_lbl, "mode": mode, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
    return results


def bench_inprocess_multistream(
    *,
    stream_counts: tuple[int, ...],
    dim: int,
    batch_size: int,
    seq_len: int,
    steps: int,
    device: torch.device,
    ws: DeviceWorldStore,
) -> list[dict[str, Any]]:
    toks, wids, _ = _make_batch(batch_size, seq_len, device, seed=99)
    rng = random.Random(777)
    out: list[dict[str, Any]] = []

    for n_s in stream_counts:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        models: list[CompiledEverEvoModel] = []
        opts: list[torch.optim.Optimizer] = []
        streams: list[torch.cuda.Stream | None] = []
        for i in range(n_s):
            g = (
                make_internal_register_recurrent_host("gru_internal_reg", dim=dim)
                if (i % 3 == 0)
                else sample_primitive_scratch_graph(rng, dim=dim, arm_label="primitive_scratch")
            )
            m = CompiledEverEvoModel(g, seed=100 + i).to(device).train()
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=(device.type == "cuda"))
            models.append(m)
            opts.append(opt)
            streams.append(torch.cuda.Stream(device=device) if device.type == "cuda" else None)

        # 2-step warmup
        for _ in range(2):
            for m, opt, strm in zip(models, opts, streams):
                if strm is not None:
                    with torch.cuda.stream(strm):
                        _train_step(m, opt, toks, wids, ws)
                else:
                    _train_step(m, opt, toks, wids, ws)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.monotonic()
        watts_samples: list[float] = []
        for st_i in range(steps):
            for m, opt, strm in zip(models, opts, streams):
                if strm is not None:
                    with torch.cuda.stream(strm):
                        _train_step(m, opt, toks, wids, ws)
                else:
                    _train_step(m, opt, toks, wids, ws)
            if st_i == steps // 2:
                pw = _read_gpu_power_w()
                if pw is not None:
                    watts_samples.append(pw)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.monotonic() - t0)
        tot_toks = n_s * steps * batch_size * seq_len
        agg_tps = tot_toks / elapsed
        r0_250_wave_s = (elapsed / steps) * 250.0
        r0_jobs_hr_1gpu = (n_s * 3600.0) / max(1e-6, r0_250_wave_s)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0
        out.append({
            "in_process_streams": int(n_s),
            "batch_size": int(batch_size),
            "steps_measured": int(steps),
            "wave_seconds": round(elapsed, 3),
            "agg_tokens_per_second": round(agg_tps, 1),
            "per_stream_tokens_per_second": round(agg_tps / n_s, 1),
            "est_r0_250step_wave_s": round(r0_250_wave_s, 1),
            "est_r0_jobs_per_hr_1gpu": round(r0_jobs_hr_1gpu, 1),
            "est_r0_jobs_per_hr_4gpu": round(r0_jobs_hr_1gpu * 4.0, 1),
            "peak_vram_mb": peak_mb,
            "gpu_power_w": watts_samples[0] if watts_samples else None,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--r0-batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--compile-steps", type=int, default=20)
    ap.add_argument("--stream-steps", type=int, default=25)
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4, 8, 12])
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    ws = _pack_single_world_compact(generate_synthetic_world(42), 42).to_device(device)

    print(f"=== H200 MAYHEM SPEED BENCHMARK | device={dev_name} | dim={args.dim} | T={args.seq_len} ===")
    compile_res: list[dict[str, Any]] = []
    if not args.skip_compile:
        print(f"\n[1/2] Benchmarking eager vs torch.compile (batch_size={args.batch_size}, steps={args.compile_steps})...")
        compile_res = bench_compile_modes(
            dim=args.dim, batch_size=args.batch_size, seq_len=args.seq_len,
            steps=args.compile_steps, device=device, ws=ws,
        )
        for r in compile_res:
            print(" ", json.dumps(r))

    print(f"\n[2/2] Benchmarking in-process multi-stream CUDA (streams={args.streams}, r0_batch={args.r0_batch_size}, steps={args.stream_steps})...")
    stream_res = bench_inprocess_multistream(
        stream_counts=tuple(args.streams), dim=args.dim, batch_size=args.r0_batch_size,
        seq_len=args.seq_len, steps=args.stream_steps, device=device, ws=ws,
    )
    for r in stream_res:
        print(" ", json.dumps(r))

    report = {
        "benchmark": "ever_evo_h200_mayhem_v1",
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
