"""Audited Multi-Stream GPU/CPU Worker for Evo9 (NM Labs).

Features:
  - Unified post-evaluation stability guard across ALL paths (`MAX_SAFE_STATE_V9 = 1000.0`, sticky NaN/Inf
    checks on logits, loss, and state, exact failing-task replay!).
  - Full Evo9 evaluation:
      * Preserves Evo8's exact 19-task legacy suite (`world_store=None`, zero external answers!)
      * Evaluates all 5 interchangeable knowledge worlds (`know_direct`, `know_assoc`, `know_multihop`,
        `know_apply`, `know_conflict`) with exact agreed Evo9 weighted quality `Q` and `250k tok/s`
        soft-target `fitness`!
      * Runs the Decisive Paired World-Swap Test (changed-fact both-correct, unchanged-fact stability,
        empty-store, shuffled-binding, disabled-read controls + oracle verification!) on R2 & Final TEST!
      * Preserves Evo8's distance-resolved recurrent state interventions separately!
  - True sparse execution for switchboard & register-using graphs (no CUDA Graph capture host-syncs,
    ZERO dropped tokens, real register & router dispatch included in solo timing!), plus multi-stream
    CUDA Graphs for dense/register-free graphs!
  - Late-bloomer audit bypass (`audit_panel=True` skips `step40_no_learn` / `step90_stalled`, keeps all
    numerical safety!) and exact shared-wave `allocated_gpu_seconds` accounting!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
    build_eval_suite_v5,
    score_axes_v5,
)
from evo_v5_worker import evaluate_arena_v5_with_depths_and_ttc
from evo_v6_soup_worker import RUNG1_FAST_TASKS, build_rung0_probe_batch, eval_rung0_probe, eval_rung1_fast
from evo_v6_topology import GenomeV6, build_model_v6
from evo_v7_worker import eval_functional_memory_probes_v7
from evo_v8_genesis import MAX_PARAMS_V8
from evo_v9_genesis import (
    GenesisGraphV9,
    analyze_anatomy_v9,
    build_model_v9,
    graph_diagram_v9,
)
from evo_v9_worlds import (
    ARENA_V9_VERSION,
    KNOWLEDGE_TASKS_V9,
    DeviceWorldStore,
    WorldStorePack,
    build_knowledge_suite_v9,
    build_or_load_stream_v9,
    compute_evo9_fitness,
)

MIN_SOLO_TPS_V9 = 6_000.0
STEP40_MIN_DROP_V9 = 0.05
STEP90_MIN_DROP_V9 = 0.16
# Raised from 200 -> 1000 based on Evo8 H200 telemetry (healthy 1.63 BPT models peaked at 211/216); strict NaN/Inf still enforced!
MAX_SAFE_STATE_V9 = 1000.0

RUNG1_KNOW_TASKS_V9: tuple[str, ...] = ("know_direct", "know_multihop", "know_conflict")


def _append_worker_error_v9(job_path: Path, msg: str) -> None:
    try:
        err_p = job_path.parent.parent / "error.log"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        with err_p.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [worker_v9] {msg.rstrip()}\n")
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


def _call_forward_v9(net: torch.nn.Module, tokens: torch.Tensor, world_store: DeviceWorldStore | None, world_ids: torch.Tensor | None, **kwargs):
    """Uniform forward wrapper supporting BOTH Evo9 register-capable nets AND legacy GenomeV6 yardsticks."""
    if getattr(net, "uses_register", False) or hasattr(net, "switchboard_mods"):
        return net.forward_logits(tokens, world_store=world_store, world_ids=world_ids, **kwargs)
    # Strip Evo9-only kwargs for legacy v6 yardsticks
    clean_kw = {k: v for k, v in kwargs.items() if k in ("init_state", "return_final_state", "return_diag", "force_fp32", "override_recur_iters")}
    return net.forward_logits(tokens, **clean_kw)


def _build_organism_v9(job: dict, seed: int, device: torch.device):
    kind = str(job.get("kind", "genesis_v9"))
    if kind == "yardstick_v6":
        g6 = GenomeV6.from_dict(job["genome"])
        net = build_model_v6(g6, seed=seed, device=device)
        p_tot = sum(p.numel() for p in net.parameters())
        meta = {
            "id": str(job.get("canonical_key", g6.canonical_key)),
            "kind": "yardstick_v6",
            "uses_register": False,
            "has_switchboard": False,
            "has_2pass_feedback": False,
            "active_params": p_tot,
            "total_params": p_tot,
            "anatomy": {
                "anatomy_class": "yardstick_ref",
                "is_strict_single_vector": False,
                "is_recurrent": True,
                "uses_register": False,
                "has_2pass_feedback": False,
                "has_switchboard": False,
                "n_nodes": len(g6.layers) + 2,
                "n_edges": len(g6.layers) + len(g6.banks) * 2,
                "structural_signature": f"yardstick|{job.get('promo_role', 'v6')}",
            },
            "diagram": str(job.get("diagram", g6.short_summary())),
            "total_state_floats": int(g6.total_state_floats),
            "delay_state_floats": int(g6.total_state_floats),
            "scratch_state_floats": 0,
            "scratch_state_bytes": 0,
            "combined_live_state_bytes": int(g6.total_state_floats) * 4,
            "eval_genome": g6,
        }
        return net, meta

    g9 = GenesisGraphV9.from_dict(job["genome"])
    net = build_model_v9(g9, seed=seed, device=device)
    an = analyze_anatomy_v9(g9)
    act_p, tot_p = net.active_vs_total_params()
    meta = {
        "id": str(job.get("canonical_key", g9.canonical_key)) if kind == "yardstick_evo8" else g9.canonical_key,
        "kind": kind,
        "uses_register": bool(g9.uses_register),
        "has_switchboard": bool(g9.has_switchboard),
        "has_2pass_feedback": bool(g9.has_2pass_feedback),
        "active_params": act_p,
        "total_params": tot_p,
        "anatomy": an,
        "diagram": graph_diagram_v9(g9),
        "total_state_floats": int(g9.total_state_floats),
        "delay_state_floats": int(g9.delay_state_floats),
        "scratch_state_floats": int(g9.scratch_state_floats),
        "scratch_state_bytes": int(g9.scratch_state_bytes),
        "combined_live_state_bytes": int(g9.combined_live_state_bytes),
        "eval_genome": g9,
    }
    return net, meta


def _provenance_fields_v9(job: dict, meta: dict) -> dict:
    return {
        "id": meta["id"],
        "kind": meta["kind"],
        "rung": int(job.get("rung", 0)),
        "final": bool(job.get("final", False)),
        "split": str(job.get("split", "test" if job.get("final", False) else "dev")),
        "stage": str(job.get("stage", "soup")),
        "gen": int(job.get("gen", -1)),
        "proposal_source": str(job.get("proposal_source", "soup")),
        "markov_tier": str(job.get("markov_tier", "")),
        "origin": str(job.get("origin", "random_soup")),
        "parent_ids": list(job.get("parent_ids", [])),
        "root_founders": list(job.get("root_founders", [meta["id"]])),
        "fallback_mut": bool(job.get("fallback_mut", False)),
        "proposal_meta": dict(job.get("proposal_meta", {})),
        "promo_role": str(job.get("promo_role", "soup")),
        "audit_panel": bool(job.get("audit_panel", False)),
        "audit_arm": str(job.get("audit_arm", "")),
        "audit_round": int(job.get("audit_round", 0)),
        "uses_register": bool(meta["uses_register"]),
        "has_switchboard": bool(meta["has_switchboard"]),
        "has_2pass_feedback": bool(meta["has_2pass_feedback"]),
        "anatomy": meta["anatomy"],
        "anatomy_class": meta["anatomy"]["anatomy_class"],
        "diagram": meta["diagram"],
        "genome": job["genome"],
        "seed": int(job["seed"]),
        "steps": int(job["steps"]),
        "arena_version": ARENA_V9_VERSION,
        "arena_mix": str(job.get("arena_mix", "v5_reasoning")),
        "test_seed_offset": int(job.get("test_seed_offset", 0)),
    }


def _abort_row_v9(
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
    row = _provenance_fields_v9(job, meta)
    row.update({
        "steps_done": int(steps_done),
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(param_count),
        "active_parameters": int(meta.get("active_params", param_count)),
        "total_state_floats": int(meta["total_state_floats"]),
        "delay_state_floats": int(meta.get("delay_state_floats", meta["total_state_floats"])),
        "scratch_state_floats": int(meta.get("scratch_state_floats", 0)),
        "scratch_state_bytes": int(meta.get("scratch_state_bytes", 0)),
        "combined_live_state_bytes": int(meta.get("combined_live_state_bytes", int(meta["total_state_floats"]) * 4)),
        "stream_hash": stream_hash,
        "seconds": float(seconds),
        "wave_slots": int(max(1, wave_slots)),
        "allocated_gpu_seconds": round(float(seconds) / max(1, wave_slots), 4),
        "tokens_per_second": float(solo_tps) if reason in ("too_slow", "eval_state_blowup") else 0.0,
        "init_loss": float(init_loss) if math.isfinite(init_loss) else 999.0,
        "loss_40": float(loss_40) if math.isfinite(loss_40) else 999.0,
        "loss_90": float(loss_90) if math.isfinite(loss_90) else 999.0,
        "loss_mid": 999.0,
        "final_loss": 999.0,
        "slope": 0.0,
        "val_bpt": float(actual_val_bpt) if (actual_val_bpt is not None and math.isfinite(actual_val_bpt)) else 99.0,
        "know_probe_bpt": 99.0,
        "know_probe_acc": 0.0,
        "rung1_legacy_mean": 0.0,
        "rung1_know_mean": 0.0,
        "rung1_mean": 0.0,
        "quality_q": 0.0,
        "fitness": 0.0,
        "speed_adj": 0.0,
        "evo8_legacy_overall": 0.0,
        "raw_overall": 0.0,
        "axes": {},
        "task_accuracy": {},
        "know_task_accuracy": {},
        "world_swap_probe": {},
        "memory_probe": {},
        "reg_telemetry": {},
        "max_abs_psi": float(actual_max_psi) if (actual_max_psi is not None and math.isfinite(actual_max_psi)) else 999.0,
        "fail_diag": fail_diag or {},
        "stable": False,
        "abort_reason": reason,
    })
    return row


# ---------------------------------------------------------------------------
# Knowledge Evaluation & Decisive Paired World-Swap Test
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_knowledge_suite_v9(
    net: torch.nn.Module,
    know_suite: dict[str, dict],
    world_store: DeviceWorldStore,
    device: torch.device,
    batch_size: int = 128,
    tasks: tuple[str, ...] = KNOWLEDGE_TASKS_V9,
    disable_reads: bool = False,
    disable_feedback: bool = False,
) -> tuple[dict[str, float], dict]:
    """Evaluate Evo9 knowledge tasks with exact masked valid-token accuracy + register & switchboard telemetry."""
    net.eval()
    task_acc: dict[str, float] = {}
    max_psi = 0.0
    nonfin = False
    first_bad: str | None = None
    agg_reg: dict[str, float] = defaultdict(float)
    pre_reg: dict[str, float] = defaultdict(float)
    sw_counts_sum: list[int] | None = None
    tot_bpt_nats = 0.0
    tot_bpt_n = 0
    total_eval_positions = 0
    pre_answer_positions = 0

    for name in tasks:
        item = know_suite.get(name)
        if item is None:
            continue
        toks_np = item["tokens"]
        mask_np = item["mask"]
        wids_np = item["world_ids"]
        valid_toks = list(item["valid_tokens"])
        vt_t = torch.tensor(valid_toks, device=device, dtype=torch.long)
        N = toks_np.shape[0]
        hits = 0
        cnt = 0

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            bt = torch.as_tensor(toks_np[s:e], device=device, dtype=torch.long)
            bm = torch.as_tensor(mask_np[s:e], device=device, dtype=torch.bool)
            bw = torch.as_tensor(wids_np[s:e], device=device, dtype=torch.long)
            total_eval_positions += int(bt.numel())
            logits, diag = _call_forward_v9(
                net, bt, world_store, bw, return_diag=True,
                disable_reads=disable_reads, disable_feedback=disable_feedback,
            )
            cur_psi = float(diag["max_abs_psi"].item())
            if (not math.isfinite(cur_psi)) or (not bool(torch.isfinite(logits).all().item())):
                nonfin = True
                max_psi = float("nan")
                if first_bad is None:
                    first_bad = name
            elif math.isfinite(max_psi):
                max_psi = max(max_psi, cur_psi)

            # Aggregate register & switchboard telemetry (full 64-tok evaluated sequences)
            rstat = diag.get("reg_stats", {})
            for rk, rv in rstat.items():
                if rk == "sw_branch_counts" and isinstance(rv, list):
                    if sw_counts_sum is None or len(sw_counts_sum) != len(rv):
                        sw_counts_sum = list(rv)
                    else:
                        sw_counts_sum = [a + b for a, b in zip(sw_counts_sum, rv)]
                elif isinstance(rv, (int, float)):
                    agg_reg[rk] += float(rv)

            # Separate pre-answer work from trailing PAD work (exact causal prefix up through answer token!)
            nz_pos = bm.nonzero(as_tuple=False)
            if nz_pos.numel() > 0:
                ans_cut = int(nz_pos[:, 1].max().item()) + 1
                pre_answer_positions += int(bt.shape[0] * ans_cut)
                if getattr(net, "uses_register", False) and ans_cut < bt.shape[1]:
                    _, pre_diag = _call_forward_v9(
                        net, bt[:, :ans_cut], world_store, bw, return_diag=True,
                        disable_reads=disable_reads, disable_feedback=disable_feedback,
                    )
                    pr = pre_diag.get("reg_stats", {})
                    for rk in ("physical_reads", "bytes_read", "materialized_gather_bytes", "total_read_sites"):
                        if isinstance(pr.get(rk), (int, float)):
                            pre_reg[rk] += float(pr[rk])
                else:
                    for rk in ("physical_reads", "bytes_read", "materialized_gather_bytes", "total_read_sites"):
                        if isinstance(rstat.get(rk), (int, float)):
                            pre_reg[rk] += float(rstat[rk])

            # Restricted-token accuracy & full-vocab NLL on target mask
            flat_l = logits.reshape(-1, logits.shape[-1])
            flat_t = bt.reshape(-1)
            flat_m = bm.reshape(-1)
            if int(flat_m.sum().item()) > 0:
                sel_l = flat_l[flat_m]
                sel_t = flat_t[flat_m]
                ce = F.cross_entropy(sel_l, sel_t, reduction="sum")
                tot_bpt_nats += float(ce.item())
                tot_bpt_n += int(sel_t.numel())
                cand_l = sel_l.index_select(-1, vt_t)
                pred_tok = vt_t[cand_l.argmax(dim=-1)]
                hits += int((pred_tok == sel_t).sum().item())
                cnt += int(sel_t.numel())

        task_acc[name] = float(hits / max(1, cnt))

    tot_pos = max(1.0, float(total_eval_positions))
    pre_pos = max(1.0, float(pre_answer_positions))
    pad_pos = max(1.0, float(max(0, total_eval_positions - pre_answer_positions)))
    tot_sites = max(1.0, agg_reg.get("total_read_sites", 0.0))
    phys = agg_reg.get("physical_reads", 0.0)
    tot_bytes = agg_reg.get("bytes_read", 0.0)
    tot_mat = agg_reg.get("materialized_gather_bytes", 0.0)
    pre_bytes = pre_reg.get("bytes_read", 0.0)
    pad_bytes = max(0.0, tot_bytes - pre_bytes)
    reg_telem = {
        "max_abs_psi": max_psi,
        "nonfinite": nonfin,
        "first_bad_task": first_bad,
        "know_bpt": float(tot_bpt_nats / (max(1, tot_bpt_n) * math.log(2.0))),
        "total_eval_positions": int(total_eval_positions),
        "pre_answer_positions": int(pre_answer_positions),
        "post_answer_pad_positions": int(max(0, total_eval_positions - pre_answer_positions)),
        "total_read_sites": int(agg_reg.get("total_read_sites", 0.0)),
        "physical_reads": int(phys),
        "skipped_reads": int(agg_reg.get("skipped_reads", 0.0)),
        "value_gated_reads": int(agg_reg.get("value_gated_reads", 0.0)),
        "bytes_read": int(tot_bytes),
        "materialized_gather_bytes": int(tot_mat),
        "pre_answer_bytes_read": int(pre_bytes),
        "post_answer_pad_bytes_read": int(pad_bytes),
        "scratch_writes": int(agg_reg.get("scratch_writes", 0.0)),
        "physical_read_frac": round(float(phys / tot_sites), 4) if agg_reg.get("total_read_sites", 0.0) > 0 else 0.0,
        "reads_per_eval_pos": round(float(phys / tot_pos), 4) if total_eval_positions > 0 else 0.0,
        "skipped_read_frac": round(float(agg_reg.get("skipped_reads", 0.0) / tot_sites), 4) if agg_reg.get("total_read_sites", 0.0) > 0 else 0.0,
        "value_gated_frac": round(float(agg_reg.get("value_gated_reads", 0.0) / max(1.0, phys)), 4) if phys > 0 else 0.0,
        # Exact per-evaluated-position costs (scales properly with multiple read heads, 2-pass feedback & bypasses!)
        "bytes_read_per_tok": round(float(tot_bytes / tot_pos), 1) if total_eval_positions > 0 else 0.0,
        "materialized_gather_bytes_per_tok": round(float(tot_mat / tot_pos), 1) if total_eval_positions > 0 else 0.0,
        "pre_answer_bytes_per_pos": round(float(pre_bytes / pre_pos), 1) if pre_answer_positions > 0 else 0.0,
        "post_answer_pad_bytes_per_pos": round(float(pad_bytes / pad_pos), 1) if total_eval_positions > pre_answer_positions else 0.0,
        # Per-invocation-site costs preserved separately!
        "bytes_read_per_site": round(float(tot_bytes / tot_sites), 1) if agg_reg.get("total_read_sites", 0.0) > 0 else 0.0,
        "materialized_gather_bytes_per_site": round(float(tot_mat / tot_sites), 1) if agg_reg.get("total_read_sites", 0.0) > 0 else 0.0,
        "store_logical_bytes": int(world_store.logical_bytes),
        "store_active_bytes": int(world_store.active_bytes),
        "store_index_bytes": int(world_store.index_bytes),
    }
    if sw_counts_sum is not None:
        s_tot = max(1, sum(sw_counts_sum))
        fracs = [round(c / s_tot, 4) for c in sw_counts_sum]
        ent = -sum(f * math.log(max(1e-9, f)) for f in fracs if f > 0)
        reg_telem["sw_branch_usage"] = fracs
        reg_telem["sw_route_entropy"] = round(float(ent), 4)
        reg_telem["sw_bypass_frac"] = round(float(agg_reg.get("sw_bypass_toks", 0.0) / max(1.0, agg_reg.get("sw_total_toks", 1.0))), 4)
        reg_telem["sw_skipped_reg_reads"] = int(agg_reg.get("sw_skipped_reg_reads", 0.0))
    return task_acc, reg_telem


@torch.no_grad()
def eval_world_swap_test_v9(
    net: torch.nn.Module,
    swap_bench: dict,
    device: torch.device,
) -> dict:
    """DECISIVE INTERCHANGEABLE-WORLD SWAP TEST:
    Freezes weights, resets recurrent & scratch state identically, holds prompt fixed, swaps ONLY the store!
    Measures:
      - `world_a_acc`, `world_b_acc`, `both_correct_frac` on changed-answer pairs
      - `unchanged_stability` & `unchanged_acc_a/b` on unrelated-change controls
      - `empty_store_acc`, `shuffled_store_acc`, `disabled_reads_acc` controls
      - `oracle_world_a_acc`, `oracle_world_b_acc` generator validation!
    """
    net.eval()
    dev_a = swap_bench["pack_a"].to_device(device)
    dev_b = swap_bench["pack_b"].to_device(device)
    dev_shuf = swap_bench["pack_shuf"].to_device(device)
    dev_empty = swap_bench["pack_empty"].to_device(device)

    toks_a = torch.as_tensor(swap_bench["changed_tokens_a"], device=device, dtype=torch.long)
    toks_b = torch.as_tensor(swap_bench["changed_tokens_b"], device=device, dtype=torch.long)
    mask_ch = torch.as_tensor(swap_bench["changed_mask"], device=device, dtype=torch.bool)
    toks_un = torch.as_tensor(swap_bench["unchanged_tokens"], device=device, dtype=torch.long)
    mask_un = torch.as_tensor(swap_bench["unchanged_mask"], device=device, dtype=torch.bool)

    vt = torch.arange(0, 16, device=device, dtype=torch.long)
    w0_ch = torch.zeros((toks_a.shape[0],), device=device, dtype=torch.long)
    w0_un = torch.zeros((toks_un.shape[0],), device=device, dtype=torch.long)

    def _preds(toks, mask, store, wids, dis_r=False):
        # Strictly identical prompt prefix (zero out target slot before forward — causal shift already hides it,
        # and passing toks_a with store_b guarantees 100% identical input sequence!)
        logits = _call_forward_v9(net, toks, store, wids, disable_reads=dis_r)
        pos = mask.long().argmax(dim=-1)
        ar = torch.arange(toks.shape[0], device=device)
        sel = logits[ar, pos].index_select(-1, vt)
        return vt[sel.argmax(dim=-1)]

    # Use IDENTICAL prompt tensor `toks_a` for BOTH W_A and W_B (target at `pos` is masked/future to `pos`!)
    tgt_a = toks_a[torch.arange(toks_a.shape[0], device=device), mask_ch.long().argmax(dim=-1)]
    tgt_b = toks_b[torch.arange(toks_b.shape[0], device=device), mask_ch.long().argmax(dim=-1)]
    tgt_un = toks_un[torch.arange(toks_un.shape[0], device=device), mask_un.long().argmax(dim=-1)]

    pa = _preds(toks_a, mask_ch, dev_a, w0_ch)
    pb = _preds(toks_a, mask_ch, dev_b, w0_ch)
    p_shuf = _preds(toks_a, mask_ch, dev_shuf, w0_ch)
    p_empty = _preds(toks_a, mask_ch, dev_empty, w0_ch)
    p_dis = _preds(toks_a, mask_ch, dev_a, w0_ch, dis_r=True)

    pu_a = _preds(toks_un, mask_un, dev_a, w0_un)
    pu_b = _preds(toks_un, mask_un, dev_b, w0_un)

    hit_a = (pa == tgt_a)
    hit_b = (pb == tgt_b)
    return {
        "world_a_acc": round(float(hit_a.float().mean().item()), 4),
        "world_b_acc": round(float(hit_b.float().mean().item()), 4),
        "both_correct_frac": round(float((hit_a & hit_b).float().mean().item()), 4),
        "answer_followed_swap_frac": round(float((pa != pb).float().mean().item()), 4),
        "unchanged_acc_a": round(float((pu_a == tgt_un).float().mean().item()), 4),
        "unchanged_acc_b": round(float((pu_b == tgt_un).float().mean().item()), 4),
        "unchanged_stability": round(float((pu_a == pu_b).float().mean().item()), 4),
        "empty_store_acc": round(float((p_empty == tgt_a).float().mean().item()), 4),
        "shuffled_store_acc": round(float((p_shuf == tgt_a).float().mean().item()), 4),
        "disabled_reads_acc": round(float((p_dis == tgt_a).float().mean().item()), 4),
        "enabled_a_minus_disabled_a": round(float((pa == tgt_a).float().mean().item() - (p_dis == tgt_a).float().mean().item()), 4),
        "oracle_world_a_acc": round(float(swap_bench["oracle_world_a_acc"]), 4),
        "oracle_world_b_acc": round(float(swap_bench["oracle_world_b_acc"]), 4),
    }


@torch.no_grad()
def eval_memory_interventions_v9(
    net: torch.nn.Module,
    eval_suite: dict[str, dict],
    device: torch.device,
    max_rows: int = 64,
) -> dict:
    """Separate delay-only, scratch-only, and joint-all-state causal memory interventions!"""
    base = dict(eval_functional_memory_probes_v7(net, eval_suite, device=device, max_rows=max_rows))
    delay_swap = float(base.get("swap_drop", 0.0))
    delay_zero = float(base.get("zero_drop", 0.0))
    base["intervention_scope"] = "delay_only_plus_scratch_and_joint"
    base["delay_swap_drop"] = delay_swap
    base["delay_zero_drop"] = delay_zero

    has_scratch = int(getattr(net, "scratch_state_floats", 0)) > 0
    if not has_scratch:
        base["scratch_swap_drop"] = 0.0
        base["scratch_zero_drop"] = 0.0
        base["joint_swap_drop"] = delay_swap
        base["joint_zero_drop"] = delay_zero
        return base

    probe_tasks = [k for k in ("entity_reassign", "bracket_depth", "counterfactual", "bool_xor_unseen") if k in eval_suite]
    tot_n = 0.0
    real_sum = scr_z_sum = scr_s_sum = jnt_z_sum = jnt_s_sum = 0.0

    def _zero_aux(aux):
        if isinstance(aux, dict):
            return {k: torch.zeros_like(v) for k, v in aux.items()}
        return torch.zeros_like(aux) if aux is not None else None

    def _roll_aux(aux, shift: int):
        if isinstance(aux, dict):
            return {k: torch.roll(v, shifts=shift, dims=0) for k, v in aux.items()}
        return torch.roll(aux, shifts=shift, dims=0) if aux is not None else None

    net.eval()
    for name in probe_tasks:
        item = eval_suite[name]
        lo, hi = item["valid_slice"]
        n = min(max_rows, item["tokens"].shape[0])
        if n < 2:
            continue
        toks = torch.as_tensor(item["tokens"][:n], device=device, dtype=torch.long)
        mask = torch.as_tensor(item["mask"][:n], device=device, dtype=torch.bool)
        suf_in, suf_tgt, suf_mask = toks[:, 31:63], toks[:, 32:64], mask[:, 32:64]
        mc = float(suf_mask.sum().item())
        if mc <= 0:
            continue
        _, (st_real, aux_real) = net.forward_logits(toks[:, :32], return_final_state=True)

        def _hits(st_t, aux_t) -> float:
            lg = net.forward_logits(suf_in, init_state=(st_t, aux_t))
            pred = lg[:, :, lo:hi].argmax(dim=-1) + lo
            return float(((pred == suf_tgt) & suf_mask).float().sum().item())

        sh2 = max(1, n // 2) if n > 2 else 1
        h_r = _hits(st_real, aux_real)
        h_sz = _hits(st_real, _zero_aux(aux_real))
        h_ss = 0.5 * (_hits(st_real, _roll_aux(aux_real, 1)) + _hits(st_real, _roll_aux(aux_real, sh2)))
        st_z = torch.zeros_like(st_real) if st_real.numel() > 0 else st_real
        st_s1 = torch.roll(st_real, shifts=1, dims=0) if st_real.numel() > 0 else st_real
        st_s2 = torch.roll(st_real, shifts=sh2, dims=0) if st_real.numel() > 0 else st_real
        h_jz = _hits(st_z, _zero_aux(aux_real))
        h_js = 0.5 * (_hits(st_s1, _roll_aux(aux_real, 1)) + _hits(st_s2, _roll_aux(aux_real, sh2)))

        tot_n += mc
        real_sum += h_r
        scr_z_sum += h_sz
        scr_s_sum += h_ss
        jnt_z_sum += h_jz
        jnt_s_sum += h_js

    if tot_n > 0:
        r_m = real_sum / tot_n
        base["scratch_zero_drop"] = round(r_m - scr_z_sum / tot_n, 4)
        base["scratch_swap_drop"] = round(r_m - scr_s_sum / tot_n, 4)
        base["joint_zero_drop"] = round(r_m - jnt_z_sum / tot_n, 4)
        base["joint_swap_drop"] = round(r_m - jnt_s_sum / tot_n, 4)
    else:
        base["scratch_zero_drop"] = 0.0
        base["scratch_swap_drop"] = 0.0
        base["joint_zero_drop"] = delay_zero
        base["joint_swap_drop"] = delay_swap
    return base


def compute_mixed_ce_loss_v9(
    logits: torch.Tensor,
    targets: torch.Tensor,
    wids: torch.Tensor,
    loss_mask: torch.Tensor,
    know_loss_weight: float = 0.25,
) -> torch.Tensor:
    """Separately normalized causal next-token CE: 75% legacy full-seq CE + 25% knowledge answer-only CE!
    Ignores all 52–58 PAD tokens on knowledge rows; branch-free and CUDA-Graph capturable."""
    ce_all = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
    is_know_row = (wids >= 0).unsqueeze(1).expand_as(targets)
    leg_m = ((~is_know_row) & loss_mask).float()
    know_m = (is_know_row & loss_mask).float()
    leg_cnt = leg_m.sum()
    know_cnt = know_m.sum()
    leg_ce = (ce_all * leg_m).sum() / leg_cnt.clamp_min(1.0)
    know_ce = (ce_all * know_m).sum() / know_cnt.clamp_min(1.0)
    has_leg = (leg_cnt > 0.5).float()
    has_know = (know_cnt > 0.5).float()
    w_leg = (1.0 - know_loss_weight) * has_leg
    w_know = know_loss_weight * has_know
    return (w_leg * leg_ce + w_know * know_ce) / (w_leg + w_know).clamp_min(1e-6)


def build_worker_optimizer_v9(
    net: torch.nn.Module,
    lr,
    use_graph: bool,
    device: torch.device,
) -> tuple[list[torch.nn.Parameter], torch.optim.Optimizer]:
    """Construct worker AdamW registering ALL trainable parameters (never drops late-activating experts!)."""
    if use_graph:
        # Plain non-routed graph captured into CUDA Graph: params with active grad path on batch 0
        params = [p for p in net.parameters() if p.requires_grad and p.grad is not None]
        if not params:
            params = [p for p in net.parameters() if p.requires_grad]
    else:
        # Dynamic-sparse eager execution (switchboard/register/CPU): ALWAYS include every trainable parameter!
        params = [p for p in net.parameters() if p.requires_grad]
    use_fused = (device.type == "cuda")
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=use_fused,
        capturable=(use_graph and use_fused),
    )
    return params, opt


@torch.no_grad()
def _measure_batch1_latency_ms(net: torch.nn.Module, world_store: DeviceWorldStore | None, device: torch.device) -> dict[str, float]:
    """Measure BOTH true stateful batch-1 single-token autoregressive decode AND 16-token prefill latency."""
    net.eval()
    w1 = torch.zeros((1,), device=device, dtype=torch.long)

    # 1) 16-token parallel prefill (explicitly labelled prefill!)
    t16 = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)
    for _ in range(3):
        _call_forward_v9(net, t16, world_store, w1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_p0 = time.monotonic()
    for _ in range(10):
        _call_forward_v9(net, t16, world_store, w1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_ms_tok = (time.monotonic() - t_p0) * 1000.0 / (10.0 * 16.0)

    # 2) True batch-1 single-token stateful decode (1 token per forward carrying recurrent + scratch state!)
    t_tok = torch.randint(0, 64, (1, 1), device=device, dtype=torch.long)
    st = None
    for _ in range(4):
        _, st = _call_forward_v9(net, t_tok, world_store, w1, init_state=st, return_final_state=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    n_dec = 32
    t_d0 = time.monotonic()
    for _ in range(n_dec):
        _, st = _call_forward_v9(net, t_tok, world_store, w1, init_state=st, return_final_state=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_ms_tok = (time.monotonic() - t_d0) * 1000.0 / float(n_dec)

    return {
        "batch1_decode_ms_per_tok": round(float(decode_ms_tok), 4),
        "prefill_16tok_ms_per_tok": round(float(prefill_ms_tok), 4),
    }


def _evaluate_and_validate_v9(
    net: torch.nn.Module,
    job: dict,
    meta: dict,
    base: dict,
    rung: int,
    arena_mix: str,
    legacy_suite: dict,
    know_suite: dict,
    know_store_dev: DeviceWorldStore,
    swap_bench: dict,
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
    """UNIFIED post-evaluation stability & scoring pipeline shared across ALL GPU & CPU worker paths."""
    if rung == 0:
        val_bpt, val_acc, max_psi_l = eval_rung0_probe(net, probe_toks, probe_mask)
        k_acc, k_tel = evaluate_knowledge_suite_v9(net, know_suite, know_store_dev, device, batch_size=batch_size, tasks=("know_direct", "know_multihop"))
        nonfin = bool(k_tel.get("nonfinite", False)) or (not math.isfinite(val_bpt)) or (not math.isfinite(max_psi_l)) or (not math.isfinite(k_tel["max_abs_psi"]))
        max_psi = float("nan") if nonfin else max(max_psi_l, float(k_tel["max_abs_psi"]))
        if nonfin or not (max_psi < MAX_SAFE_STATE_V9):
            return _abort_row_v9(
                job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
                solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
                steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi,
                fail_diag={"failed_metric": "nonfinite" if nonfin else f"state_exceeded_{int(MAX_SAFE_STATE_V9)}", "first_bad_task": k_tel.get("first_bad_task")},
                wave_slots=wave_slots,
            )
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": val_acc,
            "know_probe_bpt": float(k_tel["know_bpt"]),
            "know_probe_acc": float(np.mean(list(k_acc.values()))) if k_acc else 0.0,
            "rung1_legacy_mean": 0.0,
            "rung1_know_mean": 0.0,
            "rung1_mean": 0.0,
            "quality_q": 0.0,
            "fitness": 0.0,
            "speed_adj": 0.0,
            "evo8_legacy_overall": 0.0,
            "raw_overall": 0.0,
            "axes": {},
            "task_accuracy": {},
            "know_task_accuracy": k_acc,
            "world_swap_probe": {},
            "memory_probe": {},
            "reg_telemetry": k_tel,
            "max_abs_psi": max_psi,
        })
        return base

    if rung == 1:
        r1_leg = eval_rung1_fast(net, legacy_suite, probe_toks, probe_mask, device=device, batch_size=batch_size)
        k_acc, k_tel = evaluate_knowledge_suite_v9(net, know_suite, know_store_dev, device, batch_size=batch_size, tasks=RUNG1_KNOW_TASKS_V9)
        val_bpt = float(r1_leg["val_bpt"])
        nonfin = bool(r1_leg.get("nonfinite", False)) or bool(k_tel.get("nonfinite", False)) or (not math.isfinite(val_bpt)) or (not math.isfinite(r1_leg["max_abs_psi"])) or (not math.isfinite(k_tel["max_abs_psi"]))
        max_psi = float("nan") if nonfin else max(float(r1_leg["max_abs_psi"]), float(k_tel["max_abs_psi"]))
        if nonfin or not (max_psi < MAX_SAFE_STATE_V9):
            return _abort_row_v9(
                job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
                solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
                steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi,
                fail_diag={"failed_metric": "nonfinite" if nonfin else f"state_exceeded_{int(MAX_SAFE_STATE_V9)}", "peak_task": r1_leg.get("peak_task") or k_tel.get("first_bad_task")},
                wave_slots=wave_slots,
            )
        r1_k_mean = float(np.mean(list(k_acc.values()))) if k_acc else 0.0
        r1_l_mean = float(r1_leg["rung1_mean"])
        r1_comb = 0.75 * r1_l_mean + 0.25 * r1_k_mean
        base.update({
            "val_bpt": val_bpt,
            "val_raw64_acc": float(r1_leg["val_raw64_acc"]),
            "know_probe_bpt": float(k_tel["know_bpt"]),
            "know_probe_acc": r1_k_mean,
            "rung1_legacy_mean": r1_l_mean,
            "rung1_know_mean": r1_k_mean,
            "rung1_mean": r1_comb,
            "quality_q": r1_comb,
            "fitness": r1_comb,
            "speed_adj": 0.0,
            "evo8_legacy_overall": r1_l_mean,
            "raw_overall": r1_comb,
            "axes": {},
            "task_accuracy": r1_leg["task_accuracy"],
            "know_task_accuracy": k_acc,
            "world_swap_probe": {},
            "memory_probe": {},
            "reg_telemetry": k_tel,
            "max_abs_psi": max_psi,
        })
        return base

    # Rung 2 / Final Confirmation TEST
    val_bpt, val_acc, probe_psi = eval_rung0_probe(net, probe_toks, probe_mask)
    # 1. Exact Evo8 19-task legacy evaluation (ZERO external store!)
    leg_metrics, leg_telem, depth_acc, _ = evaluate_arena_v5_with_depths_and_ttc(
        net, meta["eval_genome"], legacy_suite, device=device, batch_size=batch_size
    )
    # 2. All 5 Evo9 interchangeable knowledge domains
    k_acc, k_tel = evaluate_knowledge_suite_v9(
        net, know_suite, know_store_dev, device, batch_size=batch_size, tasks=KNOWLEDGE_TASKS_V9
    )
    nonfin = (
        bool(leg_telem.get("nonfinite", False)) or bool(k_tel.get("nonfinite", False))
        or (not math.isfinite(val_bpt)) or (not math.isfinite(probe_psi))
        or (not math.isfinite(leg_telem["max_abs_psi"])) or (not math.isfinite(k_tel["max_abs_psi"]))
    )
    max_psi = float("nan") if nonfin else max(probe_psi, float(leg_telem["max_abs_psi"]), float(k_tel["max_abs_psi"]))
    if nonfin or not (max_psi < MAX_SAFE_STATE_V9):
        return _abort_row_v9(
            job, meta, stream_hash, dev_name, gpu_slot, param_count, "eval_state_blowup",
            solo_tps=solo_tps, init_loss=init_loss, loss_40=loss_40, loss_90=loss_90,
            steps_done=steps_done, seconds=elapsed, actual_val_bpt=val_bpt, actual_max_psi=max_psi,
            fail_diag={
                "failed_metric": "nonfinite" if nonfin else f"state_exceeded_{int(MAX_SAFE_STATE_V9)}",
                "peak_task": leg_telem.get("first_bad_task") or leg_telem.get("peak_task") or k_tel.get("first_bad_task"),
            },
            wave_slots=wave_slots,
        )

    leg_axes = score_axes_v5(leg_metrics, arena_mix=arena_mix)
    leg_task_acc = {k: float(v["accuracy"]) for k, v in leg_metrics.items()}
    fit_pack = compute_evo9_fitness(leg_axes, k_acc, solo_tps=solo_tps)

    ckpt_path = job.get("save_ckpt")
    if ckpt_path:
        cp = Path(ckpt_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": meta["kind"], "genome": job["genome"], "state_dict": net.state_dict()}, cp)

    # 3. Decisive Paired World-Swap Test + Separate Delay/Scratch/Joint Causal Memory Interventions!
    swap_probe = eval_world_swap_test_v9(net, swap_bench, device=device)
    mem_probe = eval_memory_interventions_v9(net, legacy_suite, device=device)
    if job.get("final", False) or meta["has_switchboard"] or meta["uses_register"] or str(meta["kind"]).startswith("yardstick"):
        lat_d = _measure_batch1_latency_ms(net, know_store_dev, device)
        k_tel["batch1_decode_ms_per_tok"] = lat_d["batch1_decode_ms_per_tok"]
        k_tel["prefill_16tok_ms_per_tok"] = lat_d["prefill_16tok_ms_per_tok"]
        k_tel["batch1_latency_ms"] = lat_d["batch1_decode_ms_per_tok"]

    r1_l_mean = float(np.mean([leg_task_acc[k] for k in RUNG1_FAST_TASKS if k in leg_task_acc]))
    r1_k_mean = float(np.mean([k_acc[k] for k in RUNG1_KNOW_TASKS_V9 if k in k_acc])) if k_acc else 0.0
    base.update({
        "val_bpt": val_bpt,
        "val_raw64_acc": val_acc,
        "know_probe_bpt": float(k_tel["know_bpt"]),
        "know_probe_acc": r1_k_mean,
        "rung1_legacy_mean": r1_l_mean,
        "rung1_know_mean": r1_k_mean,
        "rung1_mean": 0.75 * r1_l_mean + 0.25 * r1_k_mean,
        "quality_q": fit_pack["quality_q"],
        "fitness": fit_pack["fitness"],
        "speed_adj": fit_pack["speed_adj"],
        "evo8_legacy_overall": fit_pack["evo8_legacy_overall"],
        "raw_overall": fit_pack["quality_q"],  # Q = raw weighted quality; fitness = soft-250k adjusted!
        "axes": fit_pack,
        "task_accuracy": leg_task_acc,
        "know_task_accuracy": k_acc,
        "depth_accuracy": depth_acc,
        "world_swap_probe": swap_probe,
        "memory_probe": mem_probe,
        "reg_telemetry": k_tel,
        "max_abs_psi": max_psi,
    })
    return base


# ---------------------------------------------------------------------------
# Multi-Stream GPU Training (Exact Dynamic-Sparse Streams for Switchboards/Registers + CUDA Graphs for Plain!)
# ---------------------------------------------------------------------------
@dataclass
class SlotV9:
    job: dict
    meta: dict
    rung: int
    seed: int
    steps: int
    arena_mix: str
    stream_hash: str
    stream: torch.cuda.Stream
    net: torch.nn.Module
    params: list[torch.nn.Parameter]
    param_count: int
    init_loss: float
    tokens: torch.Tensor
    wids: torch.Tensor
    loss_mask: torch.Tensor
    lr_buf: torch.Tensor
    loss_buf: torch.Tensor
    opt: torch.optim.Optimizer
    graph: torch.cuda.CUDAGraph | None  # None = dynamic-sparse stream mode (switchboard/register!)
    solo_tps: float
    useful_tps: float = 0.0
    loss_40: float = 999.0
    loss_90: float = 999.0
    loss_mid: float = 999.0
    nan_abort: bool = False
    abort_reason: str | None = None
    steps_done: int = 0


def build_slot_v9(
    job: dict,
    batches_gpu: torch.Tensor,
    wids_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    train_store_dev: DeviceWorldStore,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
) -> SlotV9 | dict:
    rung = int(job.get("rung", 0))
    seed = int(job["seed"])
    steps = int(job["steps"])
    arena_mix = str(job.get("arena_mix", "v5_reasoning"))
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    net, meta = _build_organism_v9(job, seed=seed, device=device)
    tokens = batches_gpu[0].clone()
    wids = wids_gpu[0].clone()
    loss_mask = masks_gpu[0].clone()
    B, T = tokens.shape

    # Strict prefix causality check on BOTH legacy rows ([:4]) AND actual knowledge rows ([-4:])!
    with torch.no_grad():
        chk_t = torch.cat((tokens[:4], tokens[-4:]), dim=0)
        chk_w = torch.cat((wids[:4], wids[-4:]), dim=0)
        other = chk_t.clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = _call_forward_v9(net, chk_t, train_store_dev, chk_w)[:, :8]
        lb = _call_forward_v9(net, other, train_store_dev, chk_w)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            del net
            return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, 0, "step0_fwd_nan")
        prefix_leak = float((la - lb).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {meta['id']}"

    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V8:
        del net
        return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

    init_weights = [p.detach().clone() for p in net.parameters()]
    stream = torch.cuda.Stream(device=device)
    lr_buf = torch.tensor(0.0, device=device, dtype=torch.float32)

    # Routed switchboard / register-using graphs use dynamic-sparse eager CUDA stream (ZERO host-sync graph errors,
    # ZERO dropped tokens, TRUE sparse execution!); plain dense graphs use full-step CUDA Graph replay!
    use_graph = (not meta["has_switchboard"]) and (not meta["uses_register"])

    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        net.zero_grad(set_to_none=True)
        ref_loss = compute_mixed_ce_loss_v9(_call_forward_v9(net, tokens, train_store_dev, wids), tokens, wids, loss_mask)
        ref_loss.backward()
        present_grads = [p for p in net.parameters() if p.requires_grad and p.grad is not None]
        init_loss = float(ref_loss.item())
        if not present_grads:
            step0_finite, grad_norm_pos = False, False
        else:
            step0_finite = math.isfinite(init_loss) and all(bool(torch.isfinite(p.grad).all().item()) for p in present_grads)
            grad_norm_pos = step0_finite and any(float(p.grad.abs().max().item()) > 0.0 for p in present_grads)

        if step0_finite and grad_norm_pos:
            params, opt = build_worker_optimizer_v9(net, lr=lr_buf if use_graph else 1.2e-3, use_graph=use_graph, device=device)
            if use_graph:
                for _ in range(2):
                    opt.zero_grad(set_to_none=False)
                    loss = compute_mixed_ce_loss_v9(_call_forward_v9(net, tokens, train_store_dev, wids), tokens, wids, loss_mask)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                    opt.step()
        else:
            params, opt = [], None
    stream.synchronize()

    if not step0_finite:
        del opt, net
        return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss)
    if not grad_norm_pos:
        del opt, net
        return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    graph = None
    loss_buf = torch.tensor(init_loss, device=device, dtype=torch.float32)
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                opt.zero_grad(set_to_none=False)
                loss_buf = compute_mixed_ce_loss_v9(_call_forward_v9(net, tokens, train_store_dev, wids), tokens, wids, loss_mask)
                loss_buf.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                opt.step()
        stream.synchronize()
        _reset_slot_state(net, opt, init_weights)

    # Uncontaminated solo training burst (INCLUDES real register & switchboard work!)
    n_burst = min(steps, 10 if rung == 0 else 25)
    torch.cuda.synchronize(device)
    t_b0 = time.monotonic()
    for step_idx in range(1, n_burst + 1):
        bi = (step_idx - 1) % batches_gpu.shape[0]
        with torch.cuda.stream(stream):
            if graph is not None:
                tokens.copy_(batches_gpu[bi], non_blocking=True)
                wids.copy_(wids_gpu[bi], non_blocking=True)
                loss_mask.copy_(masks_gpu[bi], non_blocking=True)
                lr_buf.copy_(lr_sched[step_idx - 1], non_blocking=True)
                graph.replay()
            else:
                for pg in opt.param_groups:
                    pg["lr"] = float(lr_sched[step_idx - 1].item())
                opt.zero_grad(set_to_none=True)
                loss_b = compute_mixed_ce_loss_v9(
                    _call_forward_v9(net, batches_gpu[bi], train_store_dev, wids_gpu[bi]),
                    batches_gpu[bi], wids_gpu[bi], masks_gpu[bi],
                )
                loss_b.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                opt.step()
                loss_buf = loss_b.detach()
    torch.cuda.synchronize(device)
    burst_elapsed = max(1e-6, time.monotonic() - t_b0)
    solo_tps = float((n_burst * B * T) / burst_elapsed)
    useful_frac = float(masks_gpu[0].float().mean().item())
    useful_tps = solo_tps * useful_frac
    early_nan = not bool(torch.isfinite(loss_buf).item())

    is_ref = meta["kind"] in ("yardstick_v6", "yardstick_evo8")
    if (not early_nan) and solo_tps < MIN_SOLO_TPS_V9 and (not is_ref):
        del graph, opt, net
        return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "too_slow", solo_tps=solo_tps, init_loss=init_loss, seconds=burst_elapsed)

    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return SlotV9(
        job=job, meta=meta, rung=rung, seed=seed, steps=steps, arena_mix=arena_mix, stream_hash=stream_hash,
        stream=stream, net=net, params=params, param_count=param_count, init_loss=init_loss,
        tokens=tokens, wids=wids, loss_mask=loss_mask, lr_buf=lr_buf, loss_buf=loss_buf, opt=opt, graph=graph,
        solo_tps=solo_tps, useful_tps=useful_tps, nan_abort=early_nan, abort_reason="early_nan" if early_nan else None,
    )


def run_wave_gpu_v9(
    wave_jobs: list[dict],
    batches_gpu: torch.Tensor,
    wids_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    train_store_dev: DeviceWorldStore,
    stream_hash: str,
    lr_sched: torch.Tensor,
    legacy_suite: dict,
    know_suite: dict,
    know_store_dev: DeviceWorldStore,
    swap_bench: dict,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
) -> None:
    slots: list[SlotV9] = []
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    for job in wave_jobs:
        try:
            res = build_slot_v9(job, batches_gpu, wids_gpu, masks_gpu, train_store_dev, stream_hash, lr_sched, device)
        except Exception as exc:
            if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                for s in slots:
                    del s.graph, s.opt, s.net
                slots.clear()
                torch.cuda.empty_cache()
                raise
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error_v9(Path(job["path"]), f"BUILD_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v9")), "uses_register": False, "has_switchboard": False, "has_2pass_feedback": False, "active_params": 0, "anatomy": {"anatomy_class": "build_error"}, "diagram": "", "total_state_floats": 0}
            res = _abort_row_v9(job, g_meta, stream_hash, dev_name, gpu_slot, 0, f"build_error:{type(exc).__name__}")
        if isinstance(res, dict):
            save_atomic(Path(job["path"]), res)
        else:
            slots.append(res)

    if not slots:
        return

    steps = slots[0].steps
    rung = slots[0].rung
    check_40 = 40 if (rung == 0 and steps >= 60) else -1
    check_90 = 90 if (rung == 0 and steps >= 110) else -1
    mid_step = max(25, (steps * 2) // 3)
    B, T = slots[0].tokens.shape
    wave_n = len(slots)

    torch.cuda.synchronize(device)
    t_w0 = time.monotonic()
    for step_idx in range(1, steps + 1):
        bi = (step_idx - 1) % batches_gpu.shape[0]
        b_t = batches_gpu[bi]
        w_t = wids_gpu[bi]
        m_t = masks_gpu[bi]
        lr_t = lr_sched[step_idx - 1]
        lr_val = float(lr_t.item()) if any(s.graph is None for s in slots) else 0.0
        active_any = False
        for s in slots:
            if s.nan_abort:
                continue
            active_any = True
            with torch.cuda.stream(s.stream):
                if s.graph is not None:
                    s.tokens.copy_(b_t, non_blocking=True)
                    s.wids.copy_(w_t, non_blocking=True)
                    s.loss_mask.copy_(m_t, non_blocking=True)
                    s.lr_buf.copy_(lr_t, non_blocking=True)
                    s.graph.replay()
                else:
                    for pg in s.opt.param_groups:
                        pg["lr"] = lr_val
                    s.opt.zero_grad(set_to_none=True)
                    lb = compute_mixed_ce_loss_v9(_call_forward_v9(s.net, b_t, train_store_dev, w_t), b_t, w_t, m_t)
                    lb.backward()
                    torch.nn.utils.clip_grad_norm_(s.params, 1.0, error_if_nonfinite=False)
                    s.opt.step()
                    s.loss_buf = lb.detach()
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
                is_prot = s.meta["kind"] in ("yardstick_v6", "yardstick_evo8") or bool(s.job.get("audit_panel", False))
                if (not math.isfinite(lv)) or lv > 10.0:
                    s.nan_abort = True
                    s.abort_reason = "step40_nan"
                elif (not is_prot) and (lv > s.init_loss - STEP40_MIN_DROP_V9):
                    s.nan_abort = True
                    s.abort_reason = "step40_no_learn"
        elif step_idx == check_90:
            torch.cuda.synchronize(device)
            for s in slots:
                if s.nan_abort:
                    continue
                lv = float(s.loss_buf.item())
                s.loss_90 = lv
                is_prot = s.meta["kind"] in ("yardstick_v6", "yardstick_evo8") or bool(s.job.get("audit_panel", False))
                if (not math.isfinite(lv)) or lv > 10.0:
                    s.nan_abort = True
                    s.abort_reason = "step90_nan"
                elif not is_prot:
                    if (lv > s.init_loss - STEP90_MIN_DROP_V9) or (lv > 4.65 and (s.loss_40 - lv) < 0.04):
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
            final_loss = float(s.loss_buf.item())
            if s.nan_abort or not math.isfinite(final_loss):
                row = _abort_row_v9(
                    s.job, s.meta, s.stream_hash, dev_name, gpu_slot, s.param_count, s.abort_reason or "nan_diverge",
                    solo_tps=s.solo_tps, init_loss=s.init_loss, loss_40=s.loss_40, loss_90=s.loss_90,
                    steps_done=s.steps_done, seconds=wave_elapsed, wave_slots=wave_n,
                )
            else:
                slope = max(0.0, s.loss_mid - final_loss) if math.isfinite(s.loss_mid) else 0.0
                base = _provenance_fields_v9(s.job, s.meta)
                base.update({
                    "steps_done": s.steps_done,
                    "device": dev_name,
                    "gpu_slot": gpu_slot,
                    "parameters": s.param_count,
                    "active_parameters": int(s.meta["active_params"]),
                    "total_state_floats": s.meta["total_state_floats"],
                    "delay_state_floats": int(s.meta.get("delay_state_floats", s.meta["total_state_floats"])),
                    "scratch_state_floats": int(s.meta.get("scratch_state_floats", 0)),
                    "scratch_state_bytes": int(s.meta.get("scratch_state_bytes", 0)),
                    "combined_live_state_bytes": int(s.meta.get("combined_live_state_bytes", int(s.meta["total_state_floats"]) * 4)),
                    "stream_hash": s.stream_hash,
                    "seconds": float(wave_elapsed),
                    "wave_slots": wave_n,
                    "allocated_gpu_seconds": round(float(wave_elapsed) / max(1, wave_n), 4),
                    "tokens_per_second": float(s.solo_tps),
                    "useful_tokens_per_second": float(s.useful_tps),
                    "init_loss": float(s.init_loss),
                    "loss_40": float(s.loss_40) if math.isfinite(s.loss_40) else final_loss,
                    "loss_90": float(s.loss_90) if math.isfinite(s.loss_90) else final_loss,
                    "loss_mid": float(s.loss_mid) if math.isfinite(s.loss_mid) else final_loss,
                    "final_loss": final_loss,
                    "slope": slope,
                    "fail_diag": {},
                    "stable": True,
                    "abort_reason": None,
                })
                row = _evaluate_and_validate_v9(
                    s.net, s.job, s.meta, base, s.rung, s.arena_mix,
                    legacy_suite, know_suite, know_store_dev, swap_bench, probe_toks, probe_mask,
                    device, min(256, max(64, B)), s.stream_hash, dev_name, gpu_slot, s.param_count,
                    s.solo_tps, s.init_loss, s.loss_40, s.loss_90, s.steps_done, wave_elapsed, wave_slots=wave_n,
                )
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()[-3:]
            _append_worker_error_v9(Path(s.job["path"]), f"EVAL_ERR id={s.meta['id']} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
            row = _abort_row_v9(s.job, s.meta, s.stream_hash, dev_name, gpu_slot, s.param_count, f"eval_error:{type(exc).__name__}", seconds=wave_elapsed, wave_slots=wave_n)
        save_atomic(Path(s.job["path"]), row)
        print(
            f"R{row['rung']} DONE {row['id']} [{row['proposal_source']}] | ok={row['stable']} ({row['abort_reason'] or 'ok'}) | "
            f"BPT={row['val_bpt']:.3f} | Q={100.0 * row['quality_q']:.2f}% | Fit={100.0 * row['fitness']:.2f}% | solo={row['tokens_per_second']:.0f}",
            flush=True,
        )

    for s in slots:
        del s.graph, s.opt, s.net
    slots.clear()
    torch.cuda.empty_cache()


def run_job_seq_v9(
    job: dict,
    batches_cpu: np.ndarray,
    wids_cpu: np.ndarray,
    masks_cpu: np.ndarray,
    train_store_dev: DeviceWorldStore,
    stream_hash: str,
    legacy_suite: dict,
    know_suite: dict,
    know_store_dev: DeviceWorldStore,
    swap_bench: dict,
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

    net, meta = _build_organism_v9(job, seed=seed, device=device)
    param_count = sum(p.numel() for p in net.parameters())
    if param_count > MAX_PARAMS_V8:
        return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "param_limit")

    tokens0 = torch.as_tensor(batches_cpu[0], device=device, dtype=torch.long)
    wids0 = torch.as_tensor(wids_cpu[0], device=device, dtype=torch.long)
    B, T = tokens0.shape

    # Strict prefix causality check on BOTH legacy rows ([:4]) AND knowledge rows ([-4:])!
    with torch.no_grad():
        chk_t = torch.cat((tokens0[:4], tokens0[-4:]), dim=0)
        chk_w = torch.cat((wids0[:4], wids0[-4:]), dim=0)
        other = chk_t.clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        la = _call_forward_v9(net, chk_t, train_store_dev, chk_w)[:, :8]
        lb = _call_forward_v9(net, other, train_store_dev, chk_w)[:, :8]
        if not (bool(torch.isfinite(la).all().item()) and bool(torch.isfinite(lb).all().item())):
            return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_fwd_nan")
        assert float((la - lb).abs().max().item()) == 0.0

    params, opt = build_worker_optimizer_v9(net, lr=1.2e-3, use_graph=False, device=device)
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, torch.device("cpu"))

    t0 = time.monotonic()
    init_loss, loss_40, loss_90, loss_mid, final_loss = 999.0, 999.0, 999.0, 999.0, 999.0
    check_40 = 40 if (rung == 0 and steps >= 60) else -1
    check_90 = 90 if (rung == 0 and steps >= 110) else -1
    mid_step = max(2, (steps * 2) // 3)
    is_prot = meta["kind"] in ("yardstick_v6", "yardstick_evo8") or bool(job.get("audit_panel", False))

    for step_idx in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = float(lr_sched[step_idx - 1].item())
        bi = (step_idx - 1) % batches_cpu.shape[0]
        bt = torch.as_tensor(batches_cpu[bi], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids_cpu[bi], device=device, dtype=torch.long)
        bm = torch.as_tensor(masks_cpu[bi], device=device, dtype=torch.bool)
        opt.zero_grad(set_to_none=True)
        loss = compute_mixed_ce_loss_v9(_call_forward_v9(net, bt, train_store_dev, bw), bt, bw, bm)
        lv = float(loss.item())
        if step_idx == 1:
            init_loss = lv
        if not math.isfinite(lv) or lv > 12.0:
            return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "nan_diverge", init_loss=init_loss, steps_done=step_idx)
        loss.backward()
        if step_idx == 1:
            g_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in params)
            g_nz = any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in params)
            if not g_ok:
                return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step0_nan", init_loss=init_loss, steps_done=1)
            if not g_nz:
                return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "zero_grad_step0", init_loss=init_loss, steps_done=1)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        final_loss = lv
        if step_idx == check_40:
            loss_40 = lv
            if (not is_prot) and lv > init_loss - STEP40_MIN_DROP_V9:
                return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step40_no_learn", init_loss=init_loss, loss_40=lv, steps_done=step_idx)
        if step_idx == check_90:
            loss_90 = lv
            if (not is_prot) and ((lv > init_loss - STEP90_MIN_DROP_V9) or (lv > 4.65 and (loss_40 - lv) < 0.04)):
                return _abort_row_v9(job, meta, stream_hash, dev_name, gpu_slot, param_count, "step90_stalled", init_loss=init_loss, loss_40=loss_40, loss_90=lv, steps_done=step_idx)
        if step_idx == mid_step:
            loss_mid = lv

    elapsed = max(1e-6, time.monotonic() - t0)
    tps = float((steps * B * T) / elapsed)
    useful_tps = tps * float(masks_cpu[0].mean())
    slope = max(0.0, loss_mid - final_loss) if math.isfinite(loss_mid) else 0.0
    row = _provenance_fields_v9(job, meta)
    row.update({
        "steps_done": steps,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": param_count,
        "active_parameters": int(meta["active_params"]),
        "total_state_floats": meta["total_state_floats"],
        "delay_state_floats": int(meta.get("delay_state_floats", meta["total_state_floats"])),
        "scratch_state_floats": int(meta.get("scratch_state_floats", 0)),
        "scratch_state_bytes": int(meta.get("scratch_state_bytes", 0)),
        "combined_live_state_bytes": int(meta.get("combined_live_state_bytes", int(meta["total_state_floats"]) * 4)),
        "stream_hash": stream_hash,
        "seconds": elapsed,
        "wave_slots": 1,
        "allocated_gpu_seconds": round(float(elapsed), 4),
        "tokens_per_second": tps,
        "useful_tokens_per_second": useful_tps,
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
    return _evaluate_and_validate_v9(
        net, job, meta, row, rung, arena_mix,
        legacy_suite, know_suite, know_store_dev, swap_bench, probe_toks, probe_mask,
        device, min(256, max(32, B)), stream_hash, dev_name, gpu_slot, param_count,
        tps, init_loss, loss_40, loss_90, steps, elapsed, wave_slots=1,
    )


def compute_legacy_eval_offset_v9(split: str, is_final: bool, seed_offset: int) -> int:
    """Strictly separate disposable `smoke` legacy eval seeds from production `dev` and `test`."""
    if split == "smoke":
        return (750_000 if is_final else 700_000) + int(seed_offset)
    return int(seed_offset)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs_json", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--streams", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    pending = [j for j in jobs if not Path(j["path"]).exists()]
    if not pending:
        return

    eval_cache: dict[tuple, tuple] = {}
    stream_cache: dict[tuple, tuple] = {}

    def get_eval(arena_mix: str, eval_n: int | None, is_final: bool, seed_offset: int, split: str):
        k = (arena_mix, eval_n, bool(is_final), int(seed_offset), split)
        if k not in eval_cache:
            leg_offset = compute_legacy_eval_offset_v9(split, bool(is_final), int(seed_offset))
            leg = build_eval_suite_v5(final=bool(is_final), n_per_task=eval_n, arena_mix=arena_mix, seed_offset=leg_offset)
            pt, pm, _ = build_rung0_probe_batch(leg, device=device)
            kn_n = eval_n if eval_n is not None else 128
            k_suite, k_pack, sw_bench = build_knowledge_suite_v9(split=split, n_per_task=kn_n, seed_offset=int(seed_offset))
            eval_cache[k] = (leg, pt, pm, k_suite, k_pack.to_device(device), sw_bench)
        return eval_cache[k]

    def get_stream(job: dict):
        k = (job["stream_cache_dir"], int(job["seed"]), int(job["steps"]), int(job.get("batch_size", 128)), str(job.get("arena_mix", "v5_reasoning")))
        if k not in stream_cache:
            arr, wids, msks, pack, sha = build_or_load_stream_v9(Path(k[0]), seed=k[1], steps=k[2], batch_size=k[3], arena_mix=k[4])
            stream_cache[k] = (arr, wids, msks, pack.to_device(device), sha)
        return stream_cache[k]

    if device.type == "cpu" or args.streams <= 1:
        for job in pending:
            arr, wids, msks, tstore, sha = get_stream(job)
            is_f = bool(job.get("final", False))
            soff = int(job.get("test_seed_offset", 0)) if is_f else 0
            spl = str(job.get("split", "test" if is_f else "dev"))
            leg, pt, pm, ks, kdev, swb = get_eval(str(job.get("arena_mix", "v5_reasoning")), job.get("eval_n"), is_f, soff, spl)
            try:
                row = run_job_seq_v9(job, arr, wids, msks, tstore, sha, leg, ks, kdev, swb, pt, pm, device)
            except Exception as exc:
                tb = traceback.format_exc().strip().splitlines()[-3:]
                _append_worker_error_v9(Path(job["path"]), f"SEQ_ERR id={job.get('canonical_key')} | {type(exc).__name__}: {exc} | {' // '.join(tb)}")
                g_meta = {"id": str(job.get("canonical_key", "err")), "kind": str(job.get("kind", "genesis_v9")), "uses_register": False, "has_switchboard": False, "has_2pass_feedback": False, "active_params": 0, "anatomy": {"anatomy_class": "runtime_error"}, "diagram": "", "total_state_floats": 0}
                row = _abort_row_v9(job, g_meta, sha, "cpu", "cpu", 0, f"runtime_error:{type(exc).__name__}")
            save_atomic(Path(job["path"]), row)
        return

    groups: dict[tuple, list[dict]] = {}
    for j in pending:
        is_f = bool(j.get("final", False))
        soff = int(j.get("test_seed_offset", 0)) if is_f else 0
        spl = str(j.get("split", "test" if is_f else "dev"))
        gk = (int(j.get("rung", 0)), int(j["seed"]), int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v5_reasoning")), j.get("eval_n"), is_f, soff, spl)
        groups.setdefault(gk, []).append(j)

    for gk, grp in groups.items():
        rung, seed, steps, batch_size, arena_mix, eval_n, is_final, soff, spl = gk
        arr, wids, msks, tstore, sha = get_stream(grp[0])
        batches_gpu = torch.as_tensor(np.array(arr, copy=True), device=device, dtype=torch.long)
        wids_gpu = torch.as_tensor(np.array(wids, copy=True), device=device, dtype=torch.long)
        masks_gpu = torch.as_tensor(np.array(msks, copy=True), device=device, dtype=torch.bool)
        lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)
        leg, pt, pm, ks, kdev, swb = get_eval(arena_mix, eval_n, is_final, soff, spl)

        grp.sort(key=lambda j: -int(j.get("est_state", 0)))
        idx = 0
        wave_sz = max(1, int(args.streams))
        while idx < len(grp):
            chunk = grp[idx : idx + wave_sz]
            try:
                run_wave_gpu_v9(chunk, batches_gpu, wids_gpu, masks_gpu, tstore, sha, lr_sched, leg, ks, kdev, swb, pt, pm, device)
                idx += len(chunk)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if wave_sz > 1:
                    wave_sz = max(1, wave_sz // 2)
                    print(f"[OOM] Shrinking Evo9 wave_size -> {wave_sz}", flush=True)
                else:
                    bad = chunk[0]
                    g_meta = {"id": str(bad.get("canonical_key", "oom")), "kind": str(bad.get("kind", "genesis_v9")), "uses_register": False, "has_switchboard": False, "has_2pass_feedback": False, "active_params": 0, "anatomy": {"anatomy_class": "oom"}, "diagram": "", "total_state_floats": 0}
                    save_atomic(Path(bad["path"]), _abort_row_v9(bad, g_meta, sha, torch.cuda.get_device_name(device), os.environ.get("CUDA_VISIBLE_DEVICES", "cuda"), 0, "cuda_oom"))
                    idx += 1
        del batches_gpu, wids_gpu, masks_gpu, lr_sched
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
