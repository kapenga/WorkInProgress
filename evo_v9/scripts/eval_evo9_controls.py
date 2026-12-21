"""Controlled GPU/CPU Ablation, Mixed-Stream Retrieval Curve & 4 MiB Timing Script for Evo9 (NM Labs).

Runs four clean, matched scientific verifications on the disposable `smoke` split (dev/test untouched!):
  1. Mixed-Stream Production Retrieval Proof (150 / 550 / 1,800 steps):
       Trains a known capable `reg_read` graph on the EXACT production mixed stream (75% legacy + 25%
       masked knowledge answer CE, `lr_peak=1.2e-3` cosine schedule, `batch_size=128`) and logs
       matched World-Swap (`enabled`, `empty`, `shuffled`, `disabled`, `BOTH`, `unchanged_acc`,
       `unchanged_stability`) at steps 150, 550, and 1,800!
  2. Switchboard vs Dense Control (exact same masked loss & optimizer policy):
       - `routed_sw4`, `dense_active_matched`, `dense_param_matched` + GPU sparse vs `dense_ref` parity!
  3. 1-Pass vs 2-Pass Shared-Weight Feedback vs 2-Pass Compute-Matched Zero-Feedback Control:
       - `fb_1pass`, `fb_2pass_enabled`, `fb_2pass_zero_ctrl` (executes `fb_proj` + `fb_gate` then zeros!).
  4. Full 4.000 MiB (`65,536 x 64 B = 4,194,304 B`, disjoint ROM/RAM) Timing & Simulated Storage Latency:
       Measures BOTH 16-token prefill AND true batch-1 single-token stateful decode latency, logical vs
       actual materialized gather bytes, and simulated 500 ns / 5 us / 50 us storage ceilings!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v4_worker import make_lr_schedule_v4
from evo_v8_genesis import EdgeGeneV8, NodeGeneV8
from evo_v9_genesis import (
    FeedbackGeneV9,
    GenesisGraphV9,
    SwitchboardGeneV9,
    build_model_v9,
    graph_diagram_v9,
)
from evo_v9_worker import (
    _measure_batch1_latency_ms,
    build_worker_optimizer_v9,
    compute_mixed_ce_loss_v9,
    eval_world_swap_test_v9,
    evaluate_knowledge_suite_v9,
)
from evo_v9_worlds import (
    REG_TOTAL_BYTES,
    build_full_4mb_world_store,
    build_knowledge_suite_v9,
    build_or_load_stream_v9,
)


def _train_and_eval(
    name: str,
    g: GenesisGraphV9,
    batches: torch.Tensor,
    wids: torch.Tensor,
    masks: torch.Tensor,
    tr_store,
    know_suite: dict,
    know_store,
    swap_bench: dict,
    device: torch.device,
    steps: int,
    seed: int = 9901,
    lr_peak: float = 1.2e-3,
    checkpoints: tuple[int, ...] = (),
) -> dict:
    net = build_model_v9(g, seed=seed, device=device)
    act_p, tot_p = net.active_vs_total_params()
    params, opt = build_worker_optimizer_v9(net, lr=lr_peak, use_graph=False, device=device)
    lr_sched = make_lr_schedule_v4(steps, lr_peak, torch.device("cpu"))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    final_loss = 0.0
    curve: list[dict] = []
    ckpt_set = set(checkpoints)

    for st in range(1, steps + 1):
        lr_val = float(lr_sched[st - 1].item())
        for pg in opt.param_groups:
            pg["lr"] = lr_val
        bi = (st - 1) % batches.shape[0]
        bt, bw, bm = batches[bi], wids[bi], masks[bi]
        opt.zero_grad(set_to_none=True)
        logits = net.forward_logits(bt, world_store=tr_store, world_ids=bw)
        loss = compute_mixed_ce_loss_v9(logits, bt, bw, bm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        final_loss = float(loss.item())
        if st in ckpt_set:
            ka_c, rt_c = evaluate_knowledge_suite_v9(net, know_suite, know_store, device, batch_size=64)
            ws_c = eval_world_swap_test_v9(net, swap_bench, device)
            net.train()
            curve.append({
                "step": st,
                "loss": round(final_loss, 4),
                "know_mean": round(sum(ka_c.values()) / max(1, len(ka_c)), 4),
                "know_direct": round(ka_c.get("know_direct", 0.0), 4),
                "world_swap": ws_c,
                "phys_read_frac": rt_c.get("physical_read_frac", 0.0),
                "mat_gather_bytes_per_tok": rt_c.get("materialized_gather_bytes_per_tok", 0.0),
            })
            print(
                f"  [{name}] step={st:4d} loss={final_loss:.3f} know={100*curve[-1]['know_mean']:.1f}% "
                f"swap_A={100*ws_c['world_a_acc']:.1f}% B={100*ws_c['world_b_acc']:.1f}% "
                f"BOTH={100*ws_c['both_correct_frac']:.1f}% dis={100*ws_c['disabled_reads_acc']:.1f}% "
                f"unch={100*ws_c['unchanged_acc_a']:.1f}%/{100*ws_c['unchanged_stability']:.1f}%",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.monotonic() - t0)
    tps = (steps * batches.shape[1] * batches.shape[2]) / elapsed
    useful_tps = tps * float(masks[0].float().mean().item())

    know_acc, reg_tel = evaluate_knowledge_suite_v9(net, know_suite, know_store, device, batch_size=64)
    ws = eval_world_swap_test_v9(net, swap_bench, device)
    lat = _measure_batch1_latency_ms(net, know_store, device)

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
        "useful_tok_per_s": round(useful_tps, 1),
        "batch1_decode_ms_per_tok": lat["batch1_decode_ms_per_tok"],
        "prefill_16tok_ms_per_tok": lat["prefill_16tok_ms_per_tok"],
        "knowledge_mean": round(sum(know_acc.values()) / max(1, len(know_acc)), 4),
        "knowledge_accuracy": {k: round(v, 4) for k, v in know_acc.items()},
        "world_swap": {k: round(v, 4) for k, v in ws.items()},
        "reg_telemetry": reg_tel,
        "curve": curve,
        "genome": g.to_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/evo9_ctrl_v2_cache"))
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--retrieval-steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    dev_name = "cpu" if device.type == "cpu" else torch.cuda.get_device_name(device)
    print(f"[EVO9-CONTROLS-V2] device={dev_name}, ctrl_steps={args.steps}, retr_steps={args.retrieval_steps}, batch={args.batch_size}", flush=True)

    max_st = max(args.steps, args.retrieval_steps)
    arr, wids_np, msk_np, tr_pack, sha = build_or_load_stream_v9(args.cache_dir, seed=9901, steps=max_st, batch_size=args.batch_size)
    batches = torch.as_tensor(arr, device=device, dtype=torch.long)
    wids = torch.as_tensor(wids_np, device=device, dtype=torch.long)
    masks = torch.as_tensor(msk_np, device=device, dtype=torch.bool)
    tr_store = tr_pack.to_device(device)
    know_suite, know_pack, swap_bench = build_knowledge_suite_v9(split="smoke", n_per_task=args.eval_n, seed_offset=0)
    know_store = know_pack.to_device(device)

    # 1) Production Mixed-Stream Retrieval Proof (150 / 550 / 1,800 steps, exact worker LR & masked loss!)
    g_reader = GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(192, "add", "rmsnorm", "zeros"),
            NodeGeneV8(192, "reg_read", "rmsnorm", "zeros"),
            NodeGeneV8(192, "gated_add", "rmsnorm", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(
            EdgeGeneV8(0, 1, 0, "linear", 0),
            EdgeGeneV8(0, 1, 1, "linear", 0),
            EdgeGeneV8(0, 1, 2, "linear", 0),
            EdgeGeneV8(1, 2, 0, "linear", 0),
            EdgeGeneV8(2, 3, 0, "linear", 0),
            EdgeGeneV8(1, 3, 0, "linear", 1),
            EdgeGeneV8(3, 3, 1, "direct", 2),
            EdgeGeneV8(3, 4, 0, "linear", 0),
            EdgeGeneV8(2, 4, 0, "linear", 0),
        ),
    )
    ckpts = tuple(s for s in (150, 550, 1800) if s <= args.retrieval_steps)
    retr_res = _train_and_eval(
        "prod_mixed_reader", g_reader, batches, wids, masks, tr_store,
        know_suite, know_store, swap_bench, device, args.retrieval_steps,
        seed=3201, lr_peak=1.2e-3, checkpoints=ckpts,
    )

    # 2) Switchboard vs Dense Controls (same masked loss & optimizer policy!)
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

    n_sp = build_model_v9(g_sw4, seed=77, device=device)
    n_dn = build_model_v9(g_sw4, seed=77, device=device)
    l_sp = n_sp.forward_logits(batches[0, -8:], world_store=tr_store, world_ids=wids[0, -8:], sparse_mode=True, force_fp32=True)
    l_dn = n_dn.forward_logits(batches[0, -8:], world_store=tr_store, world_ids=wids[0, -8:], sparse_mode=False, force_fp32=True)
    gpu_parity_diff = float((l_sp - l_dn).abs().max().item())

    sw_results = [
        _train_and_eval("routed_sw4", g_sw4, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("dense_active_matched", g_dense_act, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("dense_param_matched", g_dense_pm, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
    ]

    # 3) 1-Pass vs 2-Pass Shared-Weight Feedback vs 2-Pass Compute-Matched Zero-Feedback Control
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
        _train_and_eval("fb_1pass", g_1p, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("fb_2pass_enabled", g_2p, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
        _train_and_eval("fb_2pass_fwd_matched_zero_ctrl", g_2p_ctrl, batches, wids, masks, tr_store, know_suite, know_store, swap_bench, device, args.steps),
    ]

    # 4) Full 4.000 MiB (65,536 x 64 B, disjoint ROM/RAM) vs 512-slot Active-Cost & True Batch-1 Decode Timing!
    pack_4mb_cpu = build_full_4mb_world_store([], fill_distractors=1024, seed=4242)
    ram_tail_nz = int((pack_4mb_cpu.keys[0, -4096:].astype("float32") != 0.0).any(axis=-1).sum())
    pack_4mb = pack_4mb_cpu.to_device(device)
    net_4mb = build_model_v9(g_dense_act, seed=55, device=device)
    lat_4mb = _measure_batch1_latency_ms(net_4mb, pack_4mb, device)
    lat_512 = _measure_batch1_latency_ms(net_4mb, know_store, device)

    bt64 = batches[0, :64]
    bw64 = torch.zeros((64,), device=device, dtype=torch.long)
    with torch.no_grad():
        _, diag_4mb = net_4mb.forward_logits(bt64, world_store=pack_4mb, world_ids=bw64, return_diag=True)
        _, diag_512 = net_4mb.forward_logits(bt64, world_store=know_store, world_ids=bw64, return_diag=True)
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
    rs_512 = diag_512.get("reg_stats", {})
    reads_per_tok = rs_4m.get("physical_reads", 0) / max(1, bt64.numel())
    logical_bytes_per_tok = rs_4m.get("bytes_read", 0) / max(1, bt64.numel())
    mat_bytes_4mb = rs_4m.get("materialized_gather_bytes", 0) / max(1, bt64.numel())
    mat_bytes_512 = rs_512.get("materialized_gather_bytes", 0) / max(1, bt64.numel())

    b1_dec_ms = lat_4mb["batch1_decode_ms_per_tok"]
    hops_per_tok = 3.0 * reads_per_tok
    sim_lat = {}
    for label, hop_us in (("500ns_l3_hbm", 0.5), ("5us_cxl_fast_nvme", 5.0), ("50us_nvme_remote", 50.0)):
        added_ms = (hops_per_tok * hop_us) / 1000.0
        tot_ms = b1_dec_ms + added_ms
        sim_lat[label] = {
            "added_ms_per_tok": round(added_ms, 5),
            "total_b1_decode_ms_per_tok": round(tot_ms, 5),
            "implied_b1_decode_tok_per_s": round(1000.0 / max(1e-6, tot_ms), 1),
        }

    report = {
        "device": dev_name,
        "stream_hash": sha,
        "ctrl_steps": args.steps,
        "retrieval_steps": args.retrieval_steps,
        "batch_size": args.batch_size,
        "switchboard_gpu_sparse_vs_dense_max_diff": gpu_parity_diff,
        "production_mixed_stream_retrieval": retr_res,
        "switchboard_controls": sw_results,
        "feedback_controls": fb_results,
        "full_4mb_store_benchmark": {
            "store_bytes": int(pack_4mb_cpu.keys.nbytes + pack_4mb_cpu.vals.nbytes),
            "expected_bytes": REG_TOTAL_BYTES,
            "slots": 65_536,
            "rom_records_in_ram_tail": ram_tail_nz,
            "batched_64x64_infer_tok_per_s": round(toks_4mb_s, 1),
            "batch1_decode_ms_per_tok_4mb": lat_4mb["batch1_decode_ms_per_tok"],
            "prefill_16tok_ms_per_tok_4mb": lat_4mb["prefill_16tok_ms_per_tok"],
            "batch1_decode_ms_per_tok_512": lat_512["batch1_decode_ms_per_tok"],
            "reads_per_tok": round(reads_per_tok, 4),
            "logical_bytes_read_per_tok_4mb": round(logical_bytes_per_tok, 1),
            "materialized_gather_bytes_per_tok_4mb": round(mat_bytes_4mb, 1),
            "materialized_gather_bytes_per_tok_512": round(mat_bytes_512, 1),
            "simulated_storage_latency_b1_decode": sim_lat,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "device": dev_name,
        "sw_parity_diff": gpu_parity_diff,
        "retr_curve": retr_res["curve"],
        "sw_summary": [{k: r[k] for k in ("name", "active_params", "total_params", "train_tok_per_s", "useful_tok_per_s", "batch1_decode_ms_per_tok", "knowledge_mean")} for r in sw_results],
        "fb_summary": [{k: r[k] for k in ("name", "total_params", "train_tok_per_s", "batch1_decode_ms_per_tok", "knowledge_mean")} for r in fb_results],
        "full_4mb": report["full_4mb_store_benchmark"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
