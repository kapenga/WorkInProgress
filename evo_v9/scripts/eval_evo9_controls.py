"""Controlled GPU/CPU Ablation & Latency Verification Script for Evo9 (NM Labs).

Runs three clean, matched scientific controls on the disposable `smoke` split (dev/test untouched!):
  1. Switchboard vs Dense Control:
       - `routed_sw4`: 4-branch top-1 sparse switchboard (`identity`, `swiglu`, `reg_read`, `bilinear`)
       - `dense_param_matched`: dense graph matched to `routed_sw4` total parameters
       - `dense_active_matched`: dense graph matched to `routed_sw4` active parameters/compute
       Also verifies exact `sparse_mode=True` vs `dense_ref` (`sparse_mode=False`) parity on GPU!
  2. 2-Pass Shared-Weight Feedback vs Compute-Matched Control:
       - `fb_1pass`: 1-pass baseline (no feedback)
       - `fb_2pass_enabled`: 2-pass shared-weight hidden-subgraph feedback
       - `fb_2pass_zero_ctrl`: 2-pass compute-matched control (`disable_fb_control=True`, exact same FLOPs/reads!)
  3. Full 4 MiB Toy Register (`65,536 x 64 B = 4,194,304 B`) Real GPU Timing & Storage-Latency Model:
       Measures actual GPU batch-1 & batched sparse-tree lookup latency, bytes read/tok, and
       computes simulated ceilings at 500 ns (L3/HBM), 5 us (local NVMe/CXL), and 50 us (NVMe/remote)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v5_reasoning_domains import build_eval_suite_v5
from evo_v8_genesis import EdgeGeneV8, NodeGeneV8
from evo_v9_genesis import (
    FeedbackGeneV9,
    GenesisGraphV9,
    SwitchboardGeneV9,
    build_model_v9,
    graph_diagram_v9,
)
from evo_v9_worker import _measure_batch1_latency_ms, eval_world_swap_test_v9, evaluate_knowledge_suite_v9
from evo_v9_worlds import (
    REG_TOTAL_BYTES,
    WorldStorePack,
    build_full_4mb_world_store,
    build_knowledge_suite_v9,
    build_or_load_stream_v9,
)


def _train_and_eval(
    name: str,
    g: GenesisGraphV9,
    batches: torch.Tensor,
    wids: torch.Tensor,
    tr_store,
    know_suite: dict,
    know_store,
    swap_bench: dict,
    device: torch.device,
    steps: int,
    seed: int = 9901,
) -> dict:
    net = build_model_v9(g, seed=seed, device=device)
    act_p, tot_p = net.active_vs_total_params()
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, betas=(0.9, 0.98), weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    final_loss = 0.0
    for st in range(steps):
        bi = st % batches.shape[0]
        bt, bw = batches[bi], wids[bi]
        opt.zero_grad(set_to_none=True)
        logits = net.forward_logits(bt, world_store=tr_store, world_ids=bw)
        loss = F.cross_entropy(logits.flatten(0, 1), bt.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.monotonic() - t0)
    tps = (steps * batches.shape[1] * batches.shape[2]) / elapsed

    know_acc, reg_tel = evaluate_knowledge_suite_v9(net, know_suite, know_store, device, batch_size=64)
    ws = eval_world_swap_test_v9(net, swap_bench, device)
    b1_ms = _measure_batch1_latency_ms(net, know_store, device)

    return {
        "name": name,
        "id": g.canonical_key,
        "diagram": graph_diagram_v9(g),
        "active_params": act_p,
        "total_params": tot_p,
        "total_state_floats": g.total_state_floats,
        "steps": steps,
        "final_loss": round(final_loss, 4),
        "train_tok_per_s": round(tps, 1),
        "batch1_ms_per_tok": round(b1_ms, 4),
        "knowledge_mean": round(sum(know_acc.values()) / max(1, len(know_acc)), 4),
        "knowledge_accuracy": {k: round(v, 4) for k, v in know_acc.items()},
        "world_swap": {k: round(v, 4) for k, v in ws.items()},
        "reg_telemetry": reg_tel,
        "genome": g.to_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/evo9_ctrl_cache"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    dev_name = "cpu" if device.type == "cpu" else torch.cuda.get_device_name(device)
    print(f"[EVO9-CONTROLS] device={dev_name}, steps={args.steps}, batch={args.batch_size}", flush=True)

    arr, wids_np, tr_pack, _ = build_or_load_stream_v9(args.cache_dir, seed=9901, steps=args.steps, batch_size=args.batch_size)
    batches = torch.as_tensor(arr, device=device, dtype=torch.long)
    wids = torch.as_tensor(wids_np, device=device, dtype=torch.long)
    tr_store = tr_pack.to_device(device)
    know_suite, know_pack, swap_bench = build_knowledge_suite_v9(split="smoke", n_per_task=args.eval_n, seed_offset=0)
    know_store = know_pack.to_device(device)

    # 1) Switchboard vs Dense (Param-Matched & Active-Compute-Matched)
    g_sw4 = GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(256, "gated_add", "rmsnorm", "zeros"),
            NodeGeneV8(256, "silu", "rmsnorm", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(
            EdgeGeneV8(0, 1, 0, "linear", 0),
            EdgeGeneV8(1, 1, 1, "direct", 1),
            EdgeGeneV8(1, 2, 0, "linear", 0),
            EdgeGeneV8(2, 3, 0, "linear", 0),
        ),
        switchboards=(SwitchboardGeneV9(2, ("identity", "swiglu", "reg_read", "bilinear"), 192),),
    )
    # Dense active-matched (1 branch compute equivalent + reg_read)
    g_dense_act = GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(256, "gated_add", "rmsnorm", "zeros"),
            NodeGeneV8(256, "reg_read", "rmsnorm", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(
            EdgeGeneV8(0, 1, 0, "linear", 0),
            EdgeGeneV8(1, 1, 1, "direct", 1),
            EdgeGeneV8(1, 2, 0, "linear", 0),
            EdgeGeneV8(2, 3, 0, "linear", 0),
        ),
    )
    # Dense param-matched (wider hidden layer so total params roughly match g_sw4!)
    g_dense_pm = GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(256, "gated_add", "rmsnorm", "zeros"),
            NodeGeneV8(384, "bilinear", "rmsnorm", "zeros"),
            NodeGeneV8(256, "reg_read", "rmsnorm", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(
            EdgeGeneV8(0, 1, 0, "linear", 0),
            EdgeGeneV8(1, 1, 1, "direct", 1),
            EdgeGeneV8(1, 2, 0, "linear", 0),
            EdgeGeneV8(2, 3, 0, "linear", 0),
            EdgeGeneV8(3, 4, 0, "linear", 0),
        ),
    )

    # GPU sparse vs dense_ref parity check
    n_sp = build_model_v9(g_sw4, seed=77, device=device)
    n_dn = build_model_v9(g_sw4, seed=77, device=device)
    l_sp = n_sp.forward_logits(batches[0, :8], world_store=tr_store, world_ids=wids[0, :8], sparse_mode=True, force_fp32=True)
    l_dn = n_dn.forward_logits(batches[0, :8], world_store=tr_store, world_ids=wids[0, :8], sparse_mode=False, force_fp32=True)
    gpu_parity_diff = float((l_sp - l_dn).abs().max().item())

    sw_results = [
        _train_and_eval("routed_sw4", g_sw4, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("dense_active_matched", g_dense_act, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("dense_param_matched", g_dense_pm, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
    ]

    # 2) 1-Pass vs 2-Pass Shared-Weight Feedback vs 2-Pass Zero-Feedback Compute-Matched Control
    fb_nodes = (
        NodeGeneV8(128, "input", "none", "zeros"),
        NodeGeneV8(256, "gated_add", "rmsnorm", "zeros"),
        NodeGeneV8(256, "reg_read", "rmsnorm", "zeros"),
        NodeGeneV8(256, "bilinear", "rmsnorm", "zeros"),
        NodeGeneV8(128, "output", "rmsnorm", "zeros"),
    )
    fb_edges = (
        EdgeGeneV8(0, 1, 0, "linear", 0),
        EdgeGeneV8(1, 1, 1, "direct", 1),
        EdgeGeneV8(1, 2, 0, "linear", 0),
        EdgeGeneV8(2, 3, 0, "linear", 0),
        EdgeGeneV8(1, 3, 0, "direct", 1),
        EdgeGeneV8(3, 4, 0, "linear", 0),
    )
    g_1p = GenesisGraphV9(fb_nodes, fb_edges, feedback=None)
    g_2p = GenesisGraphV9(fb_nodes, fb_edges, feedback=FeedbackGeneV9(True, 1, 3, 3, 1, gated=True, disable_fb_control=False))
    g_2p_ctrl = GenesisGraphV9(fb_nodes, fb_edges, feedback=FeedbackGeneV9(True, 1, 3, 3, 1, gated=True, disable_fb_control=True))

    fb_results = [
        _train_and_eval("fb_1pass", g_1p, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("fb_2pass_enabled", g_2p, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("fb_2pass_zero_ctrl", g_2p_ctrl, batches, wids, tr_store, know_suite, know_store, swap_bench, device, args.steps),
    ]

    # 3) Full 4 MiB Toy Register (65,536 x 64 B = 4,194,304 B) Timing & Simulated Storage Latency
    pack_4mb_cpu = build_full_4mb_world_store([], fill_distractors=1024, seed=4242)
    pack_4mb = pack_4mb_cpu.to_device(device)
    net_4mb = build_model_v9(g_dense_act, seed=55, device=device)
    b1_4mb_ms = _measure_batch1_latency_ms(net_4mb, pack_4mb, device)
    # Measure batched 64x64 throughput against full 4 MiB store!
    bt64 = batches[0, :64]
    bw64 = torch.zeros((64,), device=device, dtype=torch.long)
    with torch.no_grad():
        _, diag_4mb = net_4mb.forward_logits(bt64, world_store=pack_4mb, world_ids=bw64, return_diag=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_4m = time.monotonic()
        for _ in range(10):
            _ = net_4mb.forward_logits(bt64, world_store=pack_4mb, world_ids=bw64)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_4m = max(1e-6, time.monotonic() - t_4m)
    toks_4mb_s = (10 * bt64.numel()) / dt_4m
    rs_4m = diag_4mb.get("reg_stats", {})
    reads_per_tok = rs_4m.get("physical_reads", 0) / max(1, bt64.numel())
    bytes_per_tok = rs_4m.get("bytes_read", 0) / max(1, bt64.numel())

    # Simulated serial batch-1 latency ceilings with 3 sparse tree hops per physical read
    hops_per_tok = 3.0 * reads_per_tok
    sim_lat = {}
    for label, hop_us in (("500ns_l3_hbm", 0.5), ("5us_cxl_fast_nvme", 5.0), ("50us_nvme_remote", 50.0)):
        added_ms = (hops_per_tok * hop_us) / 1000.0
        tot_ms = b1_4mb_ms + added_ms
        sim_lat[label] = {
            "added_ms_per_tok": round(added_ms, 5),
            "total_b1_ms_per_tok": round(tot_ms, 5),
            "implied_b1_tok_per_s": round(1000.0 / max(1e-6, tot_ms), 1),
        }

    report = {
        "device": dev_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "switchboard_gpu_sparse_vs_dense_max_diff": gpu_parity_diff,
        "switchboard_controls": sw_results,
        "feedback_controls": fb_results,
        "full_4mb_store_benchmark": {
            "store_bytes": int(pack_4mb_cpu.keys.nbytes + pack_4mb_cpu.vals.nbytes),
            "expected_bytes": REG_TOTAL_BYTES,
            "slots": 65_536,
            "batched_64x64_infer_tok_per_s": round(toks_4mb_s, 1),
            "batch1_gpu_ms_per_tok": round(b1_4mb_ms, 4),
            "reads_per_tok": round(reads_per_tok, 4),
            "bytes_read_per_tok": round(bytes_per_tok, 1),
            "simulated_storage_latency_b1": sim_lat,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "device": dev_name,
        "sw_parity_diff": gpu_parity_diff,
        "sw_summary": [{k: r[k] for k in ("name", "active_params", "total_params", "train_tok_per_s", "batch1_ms_per_tok", "knowledge_mean")} for r in sw_results],
        "fb_summary": [{k: r[k] for k in ("name", "total_params", "train_tok_per_s", "batch1_ms_per_tok", "knowledge_mean")} for r in fb_results],
        "full_4mb": report["full_4mb_store_benchmark"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
