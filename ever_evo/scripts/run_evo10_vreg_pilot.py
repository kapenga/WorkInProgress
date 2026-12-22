"""Evo10 Vector-to-Register Pilot Runner (Astra Experiment Order #2 — Disposable `smoke` Worlds).

Compares on the fast verified-recurrent `host_evo8_d17194ce` (or any search host) under IDENTICAL
masked 75/25 streams, raw facts/conflicts/distractors, prompts, seeds, and schedules:
  1. Baseline Evo9 BSP Associative Reader (`access_disabled` + `learned_access` + `eval_oracle`)
  2. Wybren's 256-wide FP32 Vector Table `R[4096, 256]` (`4,194,304 B`) on `vreg_v1_struct`:
       - Matched `access_disabled` control (identical parameter count across G=256/16/1!)
       - `G = 256` (256 independent coordinate addresses, `W = 1`)
       - `G = 16`  (16 group addresses, `W = 16`)
       - `G = 1`   (1 whole-row address, `W = 256`)
     Each vector arm reports BOTH interpolated (`interp`) AND nearest-row (`nearest`, hard `round(u)`)
     metrics on the EXACT SAME trained weights, plus `eval_oracle` and separate byte/latency telemetry!
  3. Permuted layout control (`vreg_v1_perm`) across `G in {256, 16, 1}` measuring layout dependence!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v4_worker import make_lr_schedule_v4
from evo_v5_reasoning_domains import build_eval_suite_v5, score_axes_v5
from evo_v5_worker import evaluate_arena_v5_with_depths_and_ttc
from evo_v6_soup_worker import build_rung0_probe_batch, eval_rung0_probe
from evo_v9_worker import (
    _measure_batch1_latency_ms,
    build_worker_optimizer_v9,
    compute_mixed_ce_loss_v9,
    evaluate_knowledge_suite_v9,
)
from evo_v9_worlds import KNOWLEDGE_TASKS_V9, compute_evo9_fitness
from evo_v10_hosts import RegisterInterfaceGeneV10, build_evo10_host_catalog
from evo_v10_vector_register import (
    VREG_PILOT_GROUPS,
    VREG_STORE_BYTES,
    Evo10VectorHostedModel,
    VectorRegisterGeneV10,
    build_empty_and_shuffled_vector_packs_v10,
    build_vector_table_from_worlds_v10,
    verify_host_has_feedback_cycle_v10,
)
from evo_v10_worker import (
    ProgressReporterV10,
    compute_legacy_eval_offset_v10,
    eval_direct_store_vs_inline_v10,
    eval_memory_interventions_v10,
    eval_second_hop_counterfactual_v10,
    eval_world_swap_extended_v10,
    run_evo10_job,
)
from evo_v10_worlds import (
    build_knowledge_suite_v10,
    build_or_load_stream_v10,
    build_train_worlds_v10,
)


def _eval_vreg_model_mode(
    net: Evo10VectorHostedModel,
    eval_bundle: dict,
    vec_eval_dev,
    vec_swap_bench: dict,
    vec_hop2_cf: dict,
    device: torch.device,
    eval_bs: int,
    lookup_mode: str,
) -> dict:
    """Evaluate a trained Evo10VectorHostedModel under a specific `lookup_mode` (`interp` or `nearest`)."""
    orig_mode = net.vgene.lookup_mode
    object.__setattr__(net.vgene, "lookup_mode", lookup_mode)
    try:
        k_acc, k_tel = evaluate_knowledge_suite_v9(
            net, eval_bundle["suite"], vec_eval_dev, device, batch_size=eval_bs, tasks=KNOWLEDGE_TASKS_V9
        )
        direct_split = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], vec_eval_dev, device)
        swap_probe = eval_world_swap_extended_v10(net, vec_swap_bench, device)
        hop2_probe = eval_second_hop_counterfactual_v10(net, vec_hop2_cf, device)
        lat_d = _measure_batch1_latency_ms(net, vec_eval_dev, device)
    finally:
        object.__setattr__(net.vgene, "lookup_mode", orig_mode)
    return {
        "lookup_mode": lookup_mode,
        "know_task_accuracy": k_acc,
        "reg_telemetry": k_tel,
        "direct_split": direct_split,
        "world_swap_probe": swap_probe,
        "hop2_cf_probe": hop2_probe,
        "batch1_decode_ms_per_tok": lat_d["batch1_decode_ms_per_tok"],
        "prefill_16tok_ms_per_tok": lat_d["prefill_16tok_ms_per_tok"],
    }


def run_vreg_arm(
    host_id: str,
    vgene: VectorRegisterGeneV10,
    access_disabled: bool,
    seed: int,
    steps: int,
    batches_cpu: np.ndarray,
    wids_cpu: np.ndarray,
    masks_cpu: np.ndarray,
    vec_train_dev,
    leg_suite: dict,
    eval_bundle: dict,
    vec_eval_dev,
    vec_swap_bench: dict,
    vec_hop2_cf: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
) -> dict:
    hspec = build_evo10_host_catalog()[host_id]
    lr_peak = float(hspec.get("lr_peak", 1.2e-3))
    net = Evo10VectorHostedModel(host_id, vgene, seed=seed, access_disabled=access_disabled).to(device)
    pb = net.param_breakdown()

    net.train()
    params, opt = build_worker_optimizer_v9(net, lr=lr_peak, use_graph=False, device=device)
    lr_sched = make_lr_schedule_v4(steps, lr_peak, torch.device("cpu"))
    B, T = batches_cpu.shape[1], batches_cpu.shape[2]
    useful_frac = float(masks_cpu[0].mean())

    ckpt_steps = {150, 550} if steps >= 1000 else set()
    telemetry_curve: list[dict] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    init_loss = 999.0
    final_loss = 999.0
    steps_done = 0
    nonfin_grad_skips = 0
    abort_reason = None

    for st in range(1, steps + 1):
        lr_val = float(lr_sched[st - 1].item())
        for pg in opt.param_groups:
            pg["lr"] = lr_val
        bi = (st - 1) % batches_cpu.shape[0]
        bt = torch.as_tensor(batches_cpu[bi], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids_cpu[bi], device=device, dtype=torch.long)
        bm = torch.as_tensor(masks_cpu[bi], device=device, dtype=torch.bool)

        opt.zero_grad(set_to_none=True)
        logits = net.forward_logits(bt, world_store=vec_train_dev, world_ids=bw)
        loss = compute_mixed_ce_loss_v9(logits, bt, bw, bm)
        lv = float(loss.item())
        if st == 1:
            init_loss = lv
        if not math.isfinite(lv) or lv > 50.0:
            abort_reason = "step0_nan" if st == 1 else "nan_diverge"
            break
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not bool(torch.isfinite(grad_norm).item()):
            nonfin_grad_skips += 1
            opt.zero_grad(set_to_none=True)
            if nonfin_grad_skips >= 8:
                abort_reason = "nan_grad_repeated"
                break
            steps_done = st
            continue
        opt.step()
        final_loss = lv
        steps_done = st

        if st in ckpt_steps:
            net.eval()
            ws_c = eval_world_swap_extended_v10(net, vec_swap_bench, device)
            ds_c = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], vec_eval_dev, device)
            net.train()
            telemetry_curve.append({
                "step": st, "loss": round(lv, 4),
                "store_required_acc": ds_c["store_required_acc"], "inline_acc": ds_c["inline_acc"],
                "swap_world_a": ws_c["world_a_acc"], "swap_both": ws_c["both_correct_frac"],
                "swap_unchanged_acc": ws_c["unchanged_acc_mean"], "swap_unchanged_stab": ws_c["unchanged_stability"],
            })

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = max(1e-6, time.monotonic() - t0)
    tps = float((steps_done * B * T) / train_sec)

    if abort_reason is not None:
        return {
            "host_id": host_id, "vgene": vgene.to_dict(), "access_disabled": access_disabled,
            "stable": False, "abort_reason": abort_reason, "steps_done": steps_done,
            "init_loss": init_loss, "final_loss": final_loss, "seconds": round(train_sec, 3),
        }

    eval_bs = min(128, max(32, B))
    net.eval()
    val_bpt, val_acc, _ = eval_rung0_probe(net, probe_toks, probe_mask)
    leg_metrics, _, _, _ = evaluate_arena_v5_with_depths_and_ttc(net, hspec["genome_obj"], leg_suite, device=device, batch_size=eval_bs)
    leg_axes = score_axes_v5(leg_metrics, arena_mix="v5_reasoning")

    interp_eval = _eval_vreg_model_mode(net, eval_bundle, vec_eval_dev, vec_swap_bench, vec_hop2_cf, device, eval_bs, "interp")
    nearest_eval = _eval_vreg_model_mode(net, eval_bundle, vec_eval_dev, vec_swap_bench, vec_hop2_cf, device, eval_bs, "nearest")
    ora_direct = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], vec_eval_dev, device, disable_reads=False, oracle_direct_mode=True) if not access_disabled else None
    mem_probe = eval_memory_interventions_v10(net, leg_suite, device=device, max_rows=64)

    fit_interp = compute_evo9_fitness(leg_axes, interp_eval["know_task_accuracy"], solo_tps=tps)
    fit_nearest = compute_evo9_fitness(leg_axes, nearest_eval["know_task_accuracy"], solo_tps=tps)

    return {
        "host_id": host_id,
        "backend": "vector_table",
        "vgene": vgene.to_dict(),
        "label": ("vec_disabled" if access_disabled else vgene.short_label()),
        "access_disabled": access_disabled,
        "seed": seed,
        "steps": steps,
        "steps_done": steps_done,
        "nonfin_grad_skips": nonfin_grad_skips,
        "param_breakdown": pb,
        "store_payload_bytes": VREG_STORE_BYTES,
        "store_index_overhead_bytes": 0,
        "tokens_per_second": round(tps, 1),
        "useful_tokens_per_second": round(tps * useful_frac, 1),
        "val_bpt": round(float(val_bpt), 4),
        "quality_q_interp": fit_interp["quality_q"],
        "quality_q_nearest": fit_nearest["quality_q"],
        "fitness_interp": fit_interp["fitness"],
        "fitness_nearest": fit_nearest["fitness"],
        "evo8_legacy_overall": fit_interp["evo8_legacy_overall"],
        "knowledge_mean_interp": fit_interp["knowledge_mean"],
        "knowledge_mean_nearest": fit_nearest["knowledge_mean"],
        "interp_eval": interp_eval,
        "nearest_eval": nearest_eval,
        "interp_minus_nearest_both": round(
            float(interp_eval["world_swap_probe"]["both_correct_frac"]) - float(nearest_eval["world_swap_probe"]["both_correct_frac"]),
            4,
        ),
        "eval_oracle_direct": ora_direct,
        "memory_probe": mem_probe,
        "telemetry_curve": telemetry_curve,
        "stable": True,
        "seconds": round(time.monotonic() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--host-id", type=str, default="host_evo8_d17194ce")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/evo10_gate0_cache"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--addr-mode", type=str, default="scalar_interp", choices=("scalar_interp", "hier64x64"))
    ap.add_argument("--skip-bsp", action="store_true")
    ap.add_argument("--skip-perm", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    cyc = verify_host_has_feedback_cycle_v10(args.host_id)
    assert cyc["has_feedback_cycle"], f"Host lacks feedback cycle: {cyc}"
    print(f"[EVO10-VREG-PILOT] device={dev_name} host={args.host_id} addr_mode={args.addr_mode} cyc={cyc['cycle_delayed_edges']} steps={args.steps}", flush=True)

    # Identical stream, worlds & prompts across BSP and ALL Vector-Table arms!
    batches, wids, masks, bsp_tr_pack, sha = build_or_load_stream_v10(args.cache_dir, seed=args.seed, steps=args.steps, batch_size=args.batch_size)
    tr_worlds = build_train_worlds_v10(seed=args.seed, n_train_worlds=32)
    leg_suite = build_eval_suite_v5(final=False, n_per_task=args.eval_n, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v10("smoke", False, 0))
    pt, pm, _ = build_rung0_probe_batch(leg_suite, device=device)
    eb = build_knowledge_suite_v10(split="smoke", n_per_task=args.eval_n, seed_offset=0, include_4mb=False)

    # 1) Baseline Evo9 BSP Associative Reader (access_disabled + learned_access)
    bsp_arms: dict[str, dict] = {}
    if not args.skip_bsp:
        bsp_tr_dev = bsp_tr_pack.to_device(device)
        bsp_ev_dev = eb["pack"].to_device(device)
        rep = ProgressReporterV10(None, "vreg_pilot", 0, 0)
        iface_bsp = RegisterInterfaceGeneV10(query_source="recent_tokens", return_path="output_residual", n_reads=1, query_window=4, adapter_dim=128)
        for mode in ("access_disabled", "learned_access"):
            job = {
                "job_id": f"pilot_bsp_{mode}", "host_id": args.host_id, "mode": mode,
                "interface": iface_bsp.to_dict(), "seed": args.seed, "steps": args.steps,
                "eval_n": args.eval_n, "split": "smoke", "run_eval_oracle": (mode == "learned_access"),
                "telemetry_steps": [150, 550] if args.steps >= 1000 else [],
            }
            r = run_evo10_job(job, batches, wids, masks, bsp_tr_dev, sha, leg_suite, eb, bsp_ev_dev, pt, pm, device, rep)
            bsp_arms[mode] = r
            ws = r.get("world_swap_probe", {})
            ds = r.get("direct_split", {})
            ora = r.get("eval_oracle_direct") or {}
            print(
                f"  [bsp:{mode}] Q={100*r['quality_q']:.2f}% Leg={100*r['evo8_legacy_overall']:.2f}% Know={100*r['knowledge_mean']:.1f}% "
                f"DirSt={100*ds.get('store_required_acc',0):.1f}% BOTH={100*ws.get('both_correct_frac',0):.1f}% "
                f"Unch={100*ws.get('unchanged_acc_mean',0):.1f}%/{100*ws.get('unchanged_stability',0):.1f}% "
                f"OraSt={100*ora.get('store_required_acc',0):.1f}% tps={r['tokens_per_second']:.0f}",
                flush=True,
            )

    # 2) Vector-to-Register arms: vreg_v1_struct (disabled + G=256/16/1) & vreg_v1_perm (G=256/16/1)
    codecs = ("vreg_v1_struct",) if args.skip_perm else ("vreg_v1_struct", "vreg_v1_perm")
    vreg_arms: dict[str, dict] = {}
    for codec in codecs:
        v_tr_dev = build_vector_table_from_worlds_v10(tr_worlds, codec=codec).to_device(device)
        v_ev_dev = build_vector_table_from_worlds_v10(eb["worlds"], codec=codec).to_device(device)

        sw = eb["swap_bench"]
        v_pk_a = build_vector_table_from_worlds_v10([sw["world_a"]], codec=codec)
        v_pk_b = build_vector_table_from_worlds_v10([sw["world_b"]], codec=codec)
        v_pk_emp, v_pk_shuf = build_empty_and_shuffled_vector_packs_v10(v_pk_a, seed=args.seed + 722)
        v_swap_bench = dict(sw)
        v_swap_bench.update({"pack_a": v_pk_a, "pack_b": v_pk_b, "pack_empty": v_pk_emp, "pack_shuf": v_pk_shuf})

        h2 = eb["hop2_cf"]
        v_hop2_cf = dict(h2)
        v_hop2_cf.update({
            "pack_a": build_vector_table_from_worlds_v10([h2["world_a"]], codec=codec),
            "pack_b_hop1": build_vector_table_from_worlds_v10([h2["world_b_hop1"]], codec=codec),
            "pack_b_hop2": build_vector_table_from_worlds_v10([h2["world_b_hop2"]], codec=codec),
        })

        # Matched disabled control once on struct (identical parameter count for G=256/16/1!)
        arm_list = ([("disabled", 256, True)] if codec == "vreg_v1_struct" else []) + [(f"G{g}", g, False) for g in VREG_PILOT_GROUPS]
        for tag, g_val, is_dis in arm_list:
            vg = VectorRegisterGeneV10(addr_mode=args.addr_mode, n_groups=g_val, codec=codec, lookup_mode="interp", query_source="recent_tokens", return_path="output_residual", n_reads=1, query_window=4, adapter_dim=128)
            res = run_vreg_arm(
                args.host_id, vg, is_dis, args.seed, args.steps,
                batches, wids, masks, v_tr_dev, leg_suite, eb, v_ev_dev, v_swap_bench, v_hop2_cf, pt, pm, device,
            )
            key = f"{codec}:{tag}"
            vreg_arms[key] = res
            if not res.get("stable"):
                print(f"  [{key}] FAILED: {res.get('abort_reason')}", flush=True)
                continue
            wi = res["interp_eval"]["world_swap_probe"]
            wn = res["nearest_eval"]["world_swap_probe"]
            di = res["interp_eval"]["direct_split"]
            ora = res.get("eval_oracle_direct") or {}
            print(
                f"  [{key}] Q={100*res['quality_q_interp']:.2f}% (near={100*res['quality_q_nearest']:.2f}%) "
                f"Leg={100*res['evo8_legacy_overall']:.2f}% Know={100*res['knowledge_mean_interp']:.1f}% "
                f"DirSt={100*di['store_required_acc']:.1f}% BOTH(i/n)={100*wi['both_correct_frac']:.1f}%/{100*wn['both_correct_frac']:.1f}% "
                f"Unch(i)={100*wi['unchanged_acc_mean']:.1f}%/{100*wi['unchanged_stability']:.1f}% "
                f"OraSt={100*ora.get('store_required_acc',0):.1f}% P={res['param_breakdown']['total_parameters']} tps={res['tokens_per_second']:.0f}",
                flush=True,
            )

    payload = {
        "device": dev_name,
        "host_id": args.host_id,
        "addr_mode": args.addr_mode,
        "recurrence_check": cyc,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_n": args.eval_n,
        "seed": args.seed,
        "stream_hash": sha,
        "bsp_assoc": bsp_arms,
        "vector_table": vreg_arms,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[EVO10-VREG-PILOT] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
