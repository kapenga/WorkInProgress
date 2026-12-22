"""Evo10 (NM Labs) Progress-Tracked Worker & Comprehensive Behavioral Evaluator.

Key Reliability Upgrades (solving Evo9's live timeout incident permanently):
  - Writes atomic, dispatch-scoped progress files (`progress_{tag}_a{attempt}_w{wi}.json`) with a
    strictly MONOTONIC `work_units` counter updated ONLY after actual completed optimizer steps
    (post-CUDA sync every `progress_every` steps) and explicit evaluation phase transitions.
  - NEVER uses a blind background timer thread; a genuinely stuck GPU stops advancing `work_units`
    and is caught cleanly by the orchestrator's inactivity watchdog, while a slow healthy model
    advancing steps is NEVER falsely killed!
  - Preserves the EXACT same GPU execution path regardless of `--streams` (`streams=1` isolated
    final retry runs the exact same training/optimizer loop, NEVER silently switching numerics!).
  - Matched Memory Interventions (`eval_memory_interventions_v10`): uses the EXACT same task list,
    prefix states, suffix masks, row permutations, and equal per-task averaging across `delay_only`,
    `adapter_only`, and `joint_all_state`!
  - Comprehensive Behavioral Metrics:
      * `Q` + full breakdown (`R/M/A`, `evo8_legacy_overall`, all 5 knowledge domains)
      * `know_direct` split into `store_required_acc` vs `inline_acc`
      * Direct World-Swap (`world_a_acc`, `world_b_acc`, `both_correct_frac`, `enabled_a_minus_disabled_a`,
        `unchanged_acc_a/b`, `unchanged_stability`, `unchanged_incorrect_flip_rate`, `empty`, `shuffled`, `disabled`)
      * Second-Hop Counterfactual (`hop1_only_cf` & `hop2_only_cf`: paired BOTH, World-A, World-B, follow_swap)
      * Optional eval-only `eval_oracle` on direct store-required prompts (Gate 0 answer-pathway test!)
      * Optional full 65,536-slot 4.000 MiB strict sparse transfer verification (asserts 100% oracle recall first!)
      * Position-normalized register cost (`bytes_read_per_tok`, `pre_answer_bytes_per_pos`, `bytes_read_per_site`)
      * True stateful batch-1 decode latency vs 16-token prefill latency
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from evo_v4_worker import make_lr_schedule_v4
from evo_v5_reasoning_domains import build_eval_suite_v5, score_axes_v5
from evo_v5_worker import evaluate_arena_v5_with_depths_and_ttc
from evo_v6_soup_worker import build_rung0_probe_batch, eval_rung0_probe
from evo_v9_worker import (
    MAX_SAFE_STATE_V9,
    _measure_batch1_latency_ms,
    build_worker_optimizer_v9,
    compute_mixed_ce_loss_v9,
    eval_world_swap_test_v9,
    evaluate_knowledge_suite_v9,
    save_atomic,
)
from evo_v9_worlds import KNOWLEDGE_TASKS_V9, DeviceWorldStore, compute_evo9_fitness
from evo_v10_hosts import (
    Evo10HostedModel,
    RegisterInterfaceGeneV10,
    build_evo10_host_catalog,
    build_evo10_model,
    disabled_control_key_v10,
)
from evo_v10_worlds import (
    ARENA_V10_VERSION,
    build_knowledge_suite_v10,
    build_or_load_stream_v10,
)


def compute_legacy_eval_offset_v10(split: str, is_final: bool, seed_offset: int) -> int:
    """Strictly separate Evo10 smoke/dev/test legacy eval offsets from Evo9 and each other!"""
    if split == "smoke":
        return (850_000 if is_final else 800_000) + int(seed_offset)
    if is_final:
        return 100_000 + int(seed_offset)
    return 50_000 + int(seed_offset)


class ProgressReporterV10:
    """Monotonic, dispatch-scoped progress reporter (advances ONLY on real completed work!)."""

    def __init__(self, progress_path: Path | None, dispatch_tag: str, attempt: int, worker_idx: int):
        self.path = progress_path
        self.dispatch_tag = str(dispatch_tag)
        self.attempt = int(attempt)
        self.worker_idx = int(worker_idx)
        self.work_units = 0
        self.phase = "init"
        self.current_job = ""
        self.completed_jobs = 0

    def advance(self, delta: int, phase: str, current_job: str = "", extra: dict | None = None) -> None:
        if delta > 0:
            self.work_units += int(delta)
        self.phase = str(phase)
        if current_job:
            self.current_job = str(current_job)
        if self.path is None:
            return
        payload = {
            "dispatch_tag": self.dispatch_tag,
            "attempt": self.attempt,
            "worker_idx": self.worker_idx,
            "pid": os.getpid(),
            "work_units": int(self.work_units),
            "phase": self.phase,
            "current_job": self.current_job,
            "completed_jobs": int(self.completed_jobs),
            "updated_epoch": time.time(),
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        }
        if extra:
            payload.update(extra)
        try:
            save_atomic(self.path, payload)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Matched Causal Memory Interventions (Exact Same Tasks, Masks, Permutations & Averaging!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_memory_interventions_v10(
    net: torch.nn.Module,
    eval_suite: dict[str, dict],
    device: torch.device,
    max_rows: int = 64,
    know_suite: dict[str, dict] | None = None,
    know_store_dev: DeviceWorldStore | None = None,
) -> dict:
    """Matched delay-only, adapter-only, tok_hist-only, and joint-all-state causal memory interventions.

    GUARANTEE: Every intervention evaluates the EXACT same real task list (all available memory-bearing
    legacy tasks), exact same per-task prefix cut, exact same suffix masks, exact same row permutations,
    and exact same equal per-task averaging!
    Optionally runs a store-bearing prefix adapter-state probe (`store_prefix_adapter_probe`) where the
    prefix has live external store reads and subsequent reads are disabled on the suffix!
    """
    net.eval()
    candidate_tasks = (
        "entity_reassign", "brackets_v4", "contradiction", "repeat_stab",
        "bool_xor", "deduction_chain", "spatial_nav", "counterfactual",
    )
    per_task: dict[str, dict] = {}
    has_adapter_state = int(getattr(net, "adapter_state_floats", 0)) > 0
    bos_id = int(getattr(net, "bos_id", 64))

    def _mod_aux(aux, zero_a: bool = False, roll_a: int = 0, zero_h: bool = False, roll_h: int = 0):
        if not isinstance(aux, dict):
            return aux
        out = dict(aux)
        if "a_state" in out and torch.is_tensor(out["a_state"]):
            if zero_a:
                out["a_state"] = torch.zeros_like(out["a_state"])
            elif roll_a:
                out["a_state"] = torch.roll(out["a_state"], shifts=roll_a, dims=0)
        if "tok_hist" in out and torch.is_tensor(out["tok_hist"]):
            if zero_h:
                out["tok_hist"] = torch.full_like(out["tok_hist"], bos_id)
            elif roll_h:
                out["tok_hist"] = torch.roll(out["tok_hist"], shifts=roll_h, dims=0)
        return out

    for name in candidate_tasks:
        item = eval_suite.get(name)
        if item is None:
            continue
        lo, hi = item["valid_slice"]
        n = min(max_rows, int(item["tokens"].shape[0]))
        if n < 2:
            continue
        toks = torch.as_tensor(item["tokens"][:n], device=device, dtype=torch.long)
        mask = torch.as_tensor(item["mask"][:n], device=device, dtype=torch.bool)
        # Adaptive per-task prefix cut before first scored position (capped at 32, min 4)!
        nz_cols = mask.any(dim=0).nonzero(as_tuple=False)
        if nz_cols.numel() == 0:
            continue
        first_pos = int(nz_cols[0].item())
        cut = max(4, min(32, first_pos))
        suf_in, suf_tgt, suf_mask = toks[:, cut - 1 : 63], toks[:, cut:64], mask[:, cut:64]
        mc = float(suf_mask.sum().item())
        if mc <= 0.0:
            continue

        _, (st_real, aux_real) = net.forward_logits(toks[:, :cut], return_final_state=True)
        sh2 = max(1, n // 2) if n > 2 else 1

        def _acc(st_t, aux_t) -> float:
            lg = net.forward_logits(suf_in, init_state=(st_t, aux_t))
            pred = lg[:, :, lo:hi].argmax(dim=-1) + lo
            return float(((pred == suf_tgt) & suf_mask).float().sum().item()) / mc

        r_acc = _acc(st_real, aux_real)

        # 1) Delay-only intervention (exact same prefix, keeps aux intact)
        if st_real.numel() > 0:
            dz_acc = _acc(torch.zeros_like(st_real), aux_real)
            ds_acc = 0.5 * (_acc(torch.roll(st_real, 1, 0), aux_real) + _acc(torch.roll(st_real, sh2, 0), aux_real))
        else:
            dz_acc = ds_acc = r_acc

        # 2) Adapter-only intervention (`a_state` only; keeps delay & tok_hist intact)
        if has_adapter_state and isinstance(aux_real, dict) and "a_state" in aux_real:
            az_acc = _acc(st_real, _mod_aux(aux_real, zero_a=True))
            as_acc = 0.5 * (_acc(st_real, _mod_aux(aux_real, roll_a=1)) + _acc(st_real, _mod_aux(aux_real, roll_a=sh2)))
        else:
            az_acc = as_acc = r_acc

        # 3) Token-history-only intervention (`tok_hist` only; keeps delay & a_state intact)
        if isinstance(aux_real, dict) and "tok_hist" in aux_real:
            hz_acc = _acc(st_real, _mod_aux(aux_real, zero_h=True))
            hs_acc = 0.5 * (_acc(st_real, _mod_aux(aux_real, roll_h=1)) + _acc(st_real, _mod_aux(aux_real, roll_h=sh2)))
        else:
            hz_acc = hs_acc = r_acc

        # 4) Joint-all-state intervention (delay + a_state + tok_hist perturbed simultaneously!)
        if st_real.numel() > 0 or isinstance(aux_real, dict):
            st_z = torch.zeros_like(st_real) if st_real.numel() > 0 else st_real
            st_s1 = torch.roll(st_real, 1, 0) if st_real.numel() > 0 else st_real
            st_s2 = torch.roll(st_real, sh2, 0) if st_real.numel() > 0 else st_real
            jz_acc = _acc(st_z, _mod_aux(aux_real, zero_a=True, zero_h=True))
            js_acc = 0.5 * (
                _acc(st_s1, _mod_aux(aux_real, roll_a=1, roll_h=1))
                + _acc(st_s2, _mod_aux(aux_real, roll_a=sh2, roll_h=sh2))
            )
        else:
            jz_acc = js_acc = r_acc

        per_task[name] = {
            "n": int(mc),
            "cut": int(cut),
            "real_acc": round(r_acc, 4),
            "delay_zero_drop": round(r_acc - dz_acc, 4),
            "delay_swap_drop": round(r_acc - ds_acc, 4),
            "adapter_zero_drop": round(r_acc - az_acc, 4),
            "adapter_swap_drop": round(r_acc - as_acc, 4),
            "tok_hist_zero_drop": round(r_acc - hz_acc, 4),
            "tok_hist_swap_drop": round(r_acc - hs_acc, 4),
            "joint_zero_drop": round(r_acc - jz_acc, 4),
            "joint_swap_drop": round(r_acc - js_acc, 4),
        }

    # Optional store-bearing prefix probe: run prefix WITH live world_store, disable reads on suffix, swap `a_state`!
    store_probe: dict | None = None
    if know_suite is not None and know_store_dev is not None and hasattr(net, "zero_adapter_gates_") and ("know_direct" in know_suite):
        kd = know_suite["know_direct"]
        st_rows = np.flatnonzero(kd["needs_store"])[:max_rows]
        if len(st_rows) >= 2:
            kt = torch.as_tensor(kd["tokens"][st_rows], device=device, dtype=torch.long)
            km = torch.as_tensor(kd["mask"][st_rows], device=device, dtype=torch.bool)
            kw = torch.as_tensor(kd["world_ids"][st_rows], device=device, dtype=torch.long)
            ans_p = int(km[0].int().argmax().item())
            if ans_p >= 2:
                # Feed prefix up through EQ (where store read executes if recurrent), then disable reads on suffix!
                _, (ks_r, ka_r) = net.forward_logits(kt[:, :ans_p], world_store=know_store_dev, world_ids=kw, return_final_state=True)
                s_in = kt[:, ans_p - 1 : ans_p + 1]
                s_tgt = kt[:, ans_p]
                sh2_k = max(1, len(st_rows) // 2)

                def _kacc(st_t, aux_t) -> float:
                    lg = net.forward_logits(s_in, init_state=(st_t, aux_t), world_store=know_store_dev, world_ids=kw, disable_reads=True)
                    return float((lg[:, 0, :16].argmax(dim=-1) == s_tgt).float().mean().item())

                kr = _kacc(ks_r, ka_r)
                ka_z = _kacc(ks_r, _mod_aux(ka_r, zero_a=True))
                ka_s = 0.5 * (_kacc(ks_r, _mod_aux(ka_r, roll_a=1)) + _kacc(ks_r, _mod_aux(ka_r, roll_a=sh2_k)))
                store_probe = {
                    "n": int(len(st_rows)),
                    "prefix_len": int(ans_p),
                    "real_acc_reads_disabled_on_suffix": round(kr, 4),
                    "adapter_zero_drop": round(kr - ka_z, 4),
                    "adapter_swap_drop": round(kr - ka_s, 4),
                }

    def _mean(k: str) -> float:
        return round(float(np.mean([v[k] for v in per_task.values()])), 4) if per_task else 0.0

    return {
        "intervention_scope": "matched_equal_task_delay_adapter_tokhist_joint",
        "matched_tasks": sorted(per_task.keys()),
        "n_matched_tasks": len(per_task),
        "delay_zero_drop": _mean("delay_zero_drop"),
        "delay_swap_drop": _mean("delay_swap_drop"),
        "adapter_zero_drop": _mean("adapter_zero_drop"),
        "adapter_swap_drop": _mean("adapter_swap_drop"),
        "tok_hist_zero_drop": _mean("tok_hist_zero_drop"),
        "tok_hist_swap_drop": _mean("tok_hist_swap_drop"),
        "joint_zero_drop": _mean("joint_zero_drop"),
        "joint_swap_drop": _mean("joint_swap_drop"),
        "per_task": per_task,
        "store_prefix_adapter_probe": store_probe,
    }


# ---------------------------------------------------------------------------
# Direct Store-Required vs Inline Breakdown, Second-Hop Counterfactual & Eval Oracle
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_direct_store_vs_inline_v10(
    net: torch.nn.Module,
    know_suite: dict[str, dict],
    world_store: DeviceWorldStore,
    device: torch.device,
    disable_reads: bool | None = None,
    oracle_direct_mode: bool = False,
) -> dict:
    """Separate `know_direct` accuracy strictly into `store_required_acc` vs `inline_acc`!"""
    net.eval()
    item = know_suite["know_direct"]
    toks = torch.as_tensor(item["tokens"], device=device, dtype=torch.long)
    mask = torch.as_tensor(item["mask"], device=device, dtype=torch.bool)
    wids = torch.as_tensor(item["world_ids"], device=device, dtype=torch.long)
    needs_store = torch.as_tensor(item["needs_store"], device=device, dtype=torch.bool)

    kw: dict = {"world_store": world_store, "world_ids": wids}
    if disable_reads is not None:
        kw["disable_reads"] = disable_reads
    if hasattr(net, "zero_adapter_gates_"):
        kw["oracle_direct_mode"] = oracle_direct_mode
        logits = net.forward_logits(toks, **kw)
    elif getattr(net, "uses_register", False):
        logits = net.forward_logits(toks, world_store=world_store, world_ids=wids, disable_reads=bool(disable_reads or False))
    else:
        logits = net.forward_logits(toks)

    ans_pos = mask.int().argmax(dim=-1)
    b_ar = torch.arange(toks.shape[0], device=device)
    pred = logits[b_ar, ans_pos, :16].argmax(dim=-1)
    tgt = toks[b_ar, ans_pos]
    ok = (pred == tgt).float()

    n_st = int(needs_store.sum().item())
    n_in = int((~needs_store).sum().item())
    return {
        "know_direct_overall": round(float(ok.mean().item()), 4),
        "store_required_acc": round(float(ok[needs_store].mean().item()), 4) if n_st > 0 else 0.0,
        "inline_acc": round(float(ok[~needs_store].mean().item()), 4) if n_in > 0 else 0.0,
        "n_store_required": n_st,
        "n_inline": n_in,
    }


@torch.no_grad()
def eval_second_hop_counterfactual_v10(
    net: torch.nn.Module,
    hop2_cf: dict,
    device: torch.device,
) -> dict:
    """Evaluate identical 2-hop prompts across paired worlds where ONLY hop-1 OR ONLY hop-2 changes!"""
    net.eval()
    st_a = hop2_cf["pack_a"].to_device(device)
    st_b1 = hop2_cf["pack_b_hop1"].to_device(device)
    st_b2 = hop2_cf["pack_b_hop2"].to_device(device)

    def _run_pair(sub: dict, store_b: DeviceWorldStore) -> dict:
        n = int(sub["n_pairs"])
        if n <= 0:
            return {"n_pairs": 0, "world_a_acc": 0.0, "world_b_acc": 0.0, "both_correct_frac": 0.0, "follow_swap_frac": 0.0}
        ta = torch.as_tensor(sub["tokens_a"], device=device, dtype=torch.long)
        tb = torch.as_tensor(sub["tokens_b"], device=device, dtype=torch.long)
        mk = torch.as_tensor(sub["mask"], device=device, dtype=torch.bool)
        w0 = torch.zeros((n,), device=device, dtype=torch.long)
        ans_pos = mk.int().argmax(dim=-1)
        b_ar = torch.arange(n, device=device)

        def _pred(st_dev, dis: bool = False) -> torch.Tensor:
            if hasattr(net, "zero_adapter_gates_") or getattr(net, "uses_register", False):
                # Never pass disable_reads=False to override an access_disabled=True model!
                lg = net.forward_logits(ta, world_store=st_dev, world_ids=w0, disable_reads=(True if dis else None))
            else:
                lg = net.forward_logits(ta)
            return lg[b_ar, ans_pos, :16].argmax(dim=-1)

        pa = _pred(st_a, False)
        pb = _pred(store_b, False)
        p_dis = _pred(st_a, True)
        tg_a = ta[b_ar, ans_pos]
        tg_b = tb[b_ar, ans_pos]
        return {
            "n_pairs": n,
            "world_a_acc": round(float((pa == tg_a).float().mean().item()), 4),
            "world_b_acc": round(float((pb == tg_b).float().mean().item()), 4),
            "both_correct_frac": round(float(((pa == tg_a) & (pb == tg_b)).float().mean().item()), 4),
            "follow_swap_frac": round(float((pa != pb).float().mean().item()), 4),
            "disabled_a_acc": round(float((p_dis == tg_a).float().mean().item()), 4),
            "oracle_a_acc": round(float(sub["oracle_a_acc"]), 4),
            "oracle_b_acc": round(float(sub["oracle_b_acc"]), 4),
        }

    return {
        "hop1_only_cf": _run_pair(hop2_cf["hop1_only_cf"], st_b1),
        "hop2_only_cf": _run_pair(hop2_cf["hop2_only_cf"], st_b2),
    }


EXPECTED_SWAP_PAIRS_V10 = 3

WORLD_SWAP_CANONICAL_FIELDS_V10: tuple[str, ...] = (
    "world_a_acc",
    "world_b_acc",
    "both_correct_frac",
    "answer_followed_swap_frac",
    "unchanged_acc_a",
    "unchanged_acc_b",
    "unchanged_acc_mean",
    "unchanged_stability",
    "unchanged_incorrect_flip_rate",
    "empty_store_acc",
    "shuffled_store_acc",
    "disabled_reads_acc",
    "enabled_a_minus_disabled_a",
)


def canonicalize_world_swap_probe_v10(
    swap_per_pair: list[dict],
    expected_n: int = EXPECTED_SWAP_PAIRS_V10,
) -> dict:
    """Validate `expected_n` distinct planned world pairs and produce canonical within-seed means.

    Stores COMPLETE per-pair observations in `per_pair`, populates all canonical top-level fields
    with exact means across all `expected_n` pairs, and explicitly separates `pair0_interim` for
    cheap interim comparison only.
    """
    if len(swap_per_pair) != int(expected_n):
        raise ValueError(f"Expected {expected_n} planned world-swap pairs, got {len(swap_per_pair)}")
    pair_ids: list[int] = []
    full_per_pair: list[dict] = []
    for idx_p, x in enumerate(swap_per_pair):
        pid = int(x.get("pair_id", idx_p))
        pair_ids.append(pid)
        rec = {"pair_id": pid}
        for fk in WORLD_SWAP_CANONICAL_FIELDS_V10:
            if fk not in x or not math.isfinite(float(x[fk])):
                raise ValueError(f"World-swap pair {pid} missing finite field '{fk}'")
            rec[fk] = round(float(x[fk]), 4)
        for extra_k in ("n_changed", "n_unchanged", "shuffled_queried_changed_frac"):
            if extra_k in x:
                rec[extra_k] = x[extra_k]
        full_per_pair.append(rec)
    if len(set(pair_ids)) != int(expected_n):
        raise ValueError(f"Expected {expected_n} distinct pair_ids, got {pair_ids}")

    canon: dict = {
        "canonical_source": "per_pair_mean",
        "multi_pair_n": int(expected_n),
        "pair_ids": sorted(pair_ids),
    }
    for fk in WORLD_SWAP_CANONICAL_FIELDS_V10:
        canon[fk] = round(float(np.mean([float(p[fk]) for p in full_per_pair])), 4)
    canon["multi_pair_both_mean"] = canon["both_correct_frac"]
    canon["multi_pair_both_std"] = round(float(np.std([float(p["both_correct_frac"]) for p in full_per_pair])), 4)
    canon["multi_pair_unchanged_acc_mean"] = canon["unchanged_acc_mean"]
    canon["pair0_interim"] = dict(full_per_pair[0])
    canon["per_pair"] = full_per_pair
    return canon


@torch.no_grad()
def eval_world_swap_extended_v10(
    net: torch.nn.Module,
    swap_bench: dict,
    device: torch.device,
) -> dict:
    """Extends `eval_world_swap_test_v9` with explicit `unchanged_incorrect_flip_rate` and `unchanged_acc_mean`."""
    ws = dict(eval_world_swap_test_v9(net, swap_bench, device))
    if "pair_id" in swap_bench:
        ws["pair_id"] = int(swap_bench["pair_id"])
    if isinstance(swap_bench.get("shuffled_stats"), dict):
        ws["shuffled_queried_changed_frac"] = float(swap_bench["shuffled_stats"].get("queried_changed_frac", 0.0))
    ws["unchanged_acc_mean"] = round(0.5 * (ws["unchanged_acc_a"] + ws["unchanged_acc_b"]), 4)
    # Explicitly measure incorrect answer changes on unaffected prompts!
    net.eval()
    st_a = swap_bench["pack_a"].to_device(device)
    st_b = swap_bench["pack_b"].to_device(device)
    un_a = torch.as_tensor(swap_bench["unchanged_tokens_a"], device=device, dtype=torch.long)
    un_m = torch.as_tensor(swap_bench["unchanged_mask"], device=device, dtype=torch.bool)
    w0 = torch.zeros((un_a.shape[0],), device=device, dtype=torch.long)
    ans_p = un_m.int().argmax(dim=-1)
    b_ar = torch.arange(un_a.shape[0], device=device)

    def _p(st_d):
        if hasattr(net, "zero_adapter_gates_") or getattr(net, "uses_register", False):
            return net.forward_logits(un_a, world_store=st_d, world_ids=w0)[b_ar, ans_p, :16].argmax(dim=-1)
        return net.forward_logits(un_a)[b_ar, ans_p, :16].argmax(dim=-1)

    pu_a = _p(st_a)
    pu_b = _p(st_b)
    tgt = un_a[b_ar, ans_p]
    # Fraction of unchanged prompts where prediction flipped AND landed on a wrong answer in at least one world
    bad_flip = ((pu_a != pu_b) & ((pu_a != tgt) | (pu_b != tgt))).float().mean().item()
    ws["unchanged_incorrect_flip_rate"] = round(float(bad_flip), 4)
    return ws


# ---------------------------------------------------------------------------
# Unified Single-Job Execution (Identical GPU Path at streams=1 or streams>1!)
# ---------------------------------------------------------------------------
def run_evo10_job(
    job: dict,
    batches_cpu: np.ndarray,
    wids_cpu: np.ndarray,
    masks_cpu: np.ndarray,
    train_store_dev: DeviceWorldStore,
    stream_hash: str,
    legacy_suite: dict,
    eval_bundle: dict,
    know_store_dev: DeviceWorldStore,
    probe_toks: torch.Tensor,
    probe_mask: torch.Tensor,
    device: torch.device,
    reporter: ProgressReporterV10,
    progress_every: int = 25,
) -> dict:
    job_id = str(job["job_id"])
    host_id = str(job["host_id"])
    mode = str(job.get("mode", "learned_access"))
    seed = int(job["seed"])
    steps = int(job["steps"])
    hspec = build_evo10_host_catalog()[host_id]
    lr_peak = float(job.get("lr_peak", hspec.get("lr_peak", 1.2e-3)))
    host_force_fp32 = bool(job.get("force_fp32", hspec.get("force_fp32", False)))
    iface_dict = job.get("interface")
    iface = RegisterInterfaceGeneV10.from_dict(iface_dict) if iface_dict else None
    iface_id = str(job.get("interface_id", iface.canonical_key if iface else mode))
    iface_lbl = str(job.get("interface_label", iface.short_label() if iface else mode))
    dis_ctrl_key = str(job.get("disabled_ctrl_key", disabled_control_key_v10(iface) if iface else ""))
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_slot = os.getenv("CUDA_VISIBLE_DEVICES", "cpu") if device.type == "cuda" else "cpu"

    def _fail_row(failure_kind: str, abort_reason: str, **extra) -> dict:
        row = {
            "job_id": job_id, "host_id": host_id, "mode": mode, "seed": seed, "steps": steps,
            "stage": str(job.get("stage", "panel")), "gen": int(job.get("gen", 0)),
            "origin": str(job.get("origin", "panel")),
            "interface": iface_dict, "interface_id": iface_id, "interface_label": iface_lbl,
            "disabled_ctrl_key": dis_ctrl_key,
            "stable": False, "failure_kind": failure_kind, "abort_reason": abort_reason,
        }
        row.update(extra)
        return row

    reporter.advance(1, "build", current_job=job_id)
    try:
        net = build_evo10_model(host_id, iface, seed=seed, device=device, mode=mode)
    except Exception as exc:
        tb = traceback.format_exc().strip().splitlines()[-3:]
        return _fail_row("build_error", f"build_error:{type(exc).__name__}", fail_diag={"tb": tb})

    tot_p = sum(p.numel() for p in net.parameters())
    host_p, adap_p = net.host_vs_adapter_params() if isinstance(net, Evo10HostedModel) else (tot_p, 0)
    native_s = int(getattr(net, "native_state_floats", getattr(net, "total_state_floats", 0)))
    adap_s = int(getattr(net, "adapter_state_floats", 0))
    comb_bytes = int(getattr(net, "combined_live_state_bytes", (native_s + adap_s) * 4))

    # Prefix causality check on BOTH legacy & knowledge rows before training!
    try:
        net.eval()
        with torch.no_grad():
            t_chk = torch.as_tensor(batches_cpu[0, [0, 1, -2, -1], :16], device=device, dtype=torch.long)
            w_chk = torch.as_tensor(wids_cpu[0, [0, 1, -2, -1]], device=device, dtype=torch.long)
            t_chk2 = t_chk.clone()
            t_chk2[:, 7:] = (t_chk2[:, 7:] + 1) % 64
            if isinstance(net, Evo10HostedModel) or getattr(net, "uses_register", False):
                la = net.forward_logits(t_chk, world_store=train_store_dev, world_ids=w_chk, force_fp32=True)[:, :8]
                lb = net.forward_logits(t_chk2, world_store=train_store_dev, world_ids=w_chk, force_fp32=True)[:, :8]
            else:
                la = net.forward_logits(t_chk, force_fp32=True)[:, :8]
                lb = net.forward_logits(t_chk2, force_fp32=True)[:, :8]
            if float((la - lb).abs().max().item()) > 1e-4:
                return _fail_row("causality_violation", "causality_violation", fail_diag={"max_diff": float((la - lb).abs().max().item())})
    except Exception as exc:
        return _fail_row("build_error", f"causality_err:{type(exc).__name__}")

    net.train()
    params, opt = build_worker_optimizer_v9(net, lr=lr_peak, use_graph=False, device=device)
    lr_sched = make_lr_schedule_v4(steps, lr_peak, torch.device("cpu"))
    B, T = batches_cpu.shape[1], batches_cpu.shape[2]
    useful_frac = float(masks_cpu[0].mean())

    # Optional checkpoint telemetry steps (e.g. 150, 550) without early culling!
    ckpt_steps = set(int(x) for x in job.get("telemetry_steps", []))
    telemetry_curve: list[dict] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    init_loss = 999.0
    final_loss = 999.0
    steps_done = 0
    nonfin_grad_skips = 0
    abort_reason: str | None = None

    for st in range(1, steps + 1):
        lr_val = float(lr_sched[st - 1].item())
        for pg in opt.param_groups:
            pg["lr"] = lr_val
        bi = (st - 1) % batches_cpu.shape[0]
        bt = torch.as_tensor(batches_cpu[bi], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids_cpu[bi], device=device, dtype=torch.long)
        bm = torch.as_tensor(masks_cpu[bi], device=device, dtype=torch.bool)

        opt.zero_grad(set_to_none=True)
        if isinstance(net, Evo10HostedModel) or getattr(net, "uses_register", False):
            logits = net.forward_logits(bt, world_store=train_store_dev, world_ids=bw, force_fp32=host_force_fp32)
        else:
            logits = net.forward_logits(bt, force_fp32=host_force_fp32)
        loss = compute_mixed_ce_loss_v9(logits, bt, bw, bm)
        lv = float(loss.item())
        if st == 1:
            init_loss = lv
        if not math.isfinite(lv) or lv > 50.0:
            abort_reason = "step0_nan" if st == 1 else "nan_diverge"
            break
        loss.backward()
        if st == 1:
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item()) for p in params):
                abort_reason = "step0_grad_nan"
                break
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

        if (st % progress_every == 0) or (st == steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            reporter.advance(progress_every if st % progress_every == 0 else (st % progress_every), f"train_step_{st}", current_job=job_id, extra={"loss": round(lv, 4), "steps_done": st, "steps_total": steps})

        if st in ckpt_steps:
            ws_c = eval_world_swap_extended_v10(net, eval_bundle["swap_bench"], device)
            ds_c = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], know_store_dev, device)
            net.train()
            telemetry_curve.append({
                "step": st, "loss": round(lv, 4),
                "swap_scope": "pair0_interim_only",
                "store_required_acc": ds_c["store_required_acc"], "inline_acc": ds_c["inline_acc"],
                "pair0_swap_world_a": ws_c["world_a_acc"], "pair0_swap_both": ws_c["both_correct_frac"],
                "pair0_swap_unchanged_acc": ws_c["unchanged_acc_mean"], "pair0_swap_unchanged_stab": ws_c["unchanged_stability"],
            })

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = max(1e-6, time.monotonic() - t0)
    tps = float((steps_done * B * T) / train_sec)
    useful_tps = tps * useful_frac

    if abort_reason is not None:
        return _fail_row(
            "model_unstable", abort_reason, steps_done=steps_done,
            init_loss=init_loss, final_loss=final_loss, seconds=round(train_sec, 3),
        )

    # --- Evaluation Phases (each advances monotonic work_units!) ---
    eval_bs = min(128, max(32, B))
    net.eval()

    reporter.advance(1, "eval_legacy", current_job=job_id)
    val_bpt, val_acc, probe_psi = eval_rung0_probe(net, probe_toks, probe_mask)
    eval_genome = build_evo10_host_catalog()[host_id]["genome_obj"]
    leg_metrics, leg_telem, depth_acc, _ = evaluate_arena_v5_with_depths_and_ttc(
        net, eval_genome, legacy_suite, device=device, batch_size=eval_bs
    )

    reporter.advance(1, "eval_know", current_job=job_id)
    k_acc, k_tel = evaluate_knowledge_suite_v9(
        net, eval_bundle["suite"], know_store_dev, device, batch_size=eval_bs, tasks=KNOWLEDGE_TASKS_V9
    )
    direct_split = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], know_store_dev, device)

    # Eval-only Gate 0 direct-prompt oracle (NEVER active during training!)
    eval_oracle_direct = None
    if job.get("run_eval_oracle", False) and isinstance(net, Evo10HostedModel):
        eval_oracle_direct = eval_direct_store_vs_inline_v10(
            net, eval_bundle["suite"], know_store_dev, device, disable_reads=False, oracle_direct_mode=True
        )

    nonfin = (
        bool(leg_telem.get("nonfinite", False)) or bool(k_tel.get("nonfinite", False))
        or (not math.isfinite(val_bpt)) or (not math.isfinite(probe_psi))
        or (not math.isfinite(leg_telem["max_abs_psi"])) or (not math.isfinite(k_tel["max_abs_psi"]))
    )
    max_psi = float("nan") if nonfin else max(probe_psi, float(leg_telem["max_abs_psi"]), float(k_tel["max_abs_psi"]))
    if nonfin or not (max_psi < MAX_SAFE_STATE_V9):
        return _fail_row(
            "model_unstable", "eval_state_blowup", steps_done=steps_done,
            max_abs_psi=(max_psi if math.isfinite(max_psi) else 999.0), seconds=round(time.monotonic() - t0, 3),
        )

    reporter.advance(1, "eval_swap", current_job=job_id)
    swap_pairs_in = eval_bundle.get("swap_bench_pairs")
    if not isinstance(swap_pairs_in, list) or len(swap_pairs_in) != EXPECTED_SWAP_PAIRS_V10:
        raise RuntimeError(
            f"Expected {EXPECTED_SWAP_PAIRS_V10} planned world-swap pairs in eval_bundle, got {len(swap_pairs_in) if isinstance(swap_pairs_in, list) else None}"
        )
    swap_per_pair = [eval_world_swap_extended_v10(net, sp, device) for sp in swap_pairs_in]
    swap_probe = canonicalize_world_swap_probe_v10(swap_per_pair, expected_n=EXPECTED_SWAP_PAIRS_V10)

    reporter.advance(1, "eval_hop2_cf", current_job=job_id)
    hop2_probe = eval_second_hop_counterfactual_v10(net, eval_bundle["hop2_cf"], device)

    # Optional full 65,536-slot 4.000 MiB strict sparse transfer verification!
    swap_4mb_probe = None
    if eval_bundle.get("swap_4mb") is not None:
        reporter.advance(1, "eval_4mb_sparse", current_job=job_id)
        s4 = eval_bundle["swap_4mb"]
        assert s4["oracle_world_a_acc"] >= 0.999 and s4["oracle_world_b_acc"] >= 0.999, "4 MiB oracle recall < 100%!"
        assert s4["ram_tail_nonzero_a"] == 0 and s4["ram_tail_nonzero_b"] == 0, "ROM leaked into 4 MiB RAM tail!"
        swap_4mb_probe = eval_world_swap_extended_v10(net, s4, device)
        swap_4mb_probe["store_bytes"] = s4["store_bytes"]
        swap_4mb_probe["n_distractors"] = s4["n_distractors"]

    reporter.advance(1, "eval_mem", current_job=job_id)
    mem_probe = eval_memory_interventions_v10(
        net, legacy_suite, device=device, max_rows=min(64, int(job.get("eval_n") or 64)),
        know_suite=eval_bundle["suite"], know_store_dev=know_store_dev,
    )
    lat_d = _measure_batch1_latency_ms(net, know_store_dev, device)
    k_tel["batch1_decode_ms_per_tok"] = lat_d["batch1_decode_ms_per_tok"]
    k_tel["prefill_16tok_ms_per_tok"] = lat_d["prefill_16tok_ms_per_tok"]

    leg_axes = score_axes_v5(leg_metrics, arena_mix=str(job.get("arena_mix", "v5_reasoning")))
    leg_task_acc = {k: float(v["accuracy"]) for k, v in leg_metrics.items()}
    fit_pack = compute_evo9_fitness(leg_axes, k_acc, solo_tps=tps)

    ckpt_path = job.get("save_ckpt")
    if ckpt_path:
        cp = Path(ckpt_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"host_id": host_id, "mode": mode, "interface": iface_dict, "state_dict": net.state_dict()}, cp)

    total_sec = max(1e-6, time.monotonic() - t0)
    return {
        "job_id": job_id,
        "host_id": host_id,
        "mode": mode,
        "stage": str(job.get("stage", "panel")),
        "gen": int(job.get("gen", 0)),
        "parent_id": str(job.get("parent_id", "")),
        "origin": str(job.get("origin", "panel")),
        "interface": iface_dict,
        "interface_id": iface_id,
        "interface_label": iface_lbl,
        "disabled_ctrl_key": dis_ctrl_key,
        "seed": seed,
        "steps": steps,
        "steps_done": steps_done,
        "nonfin_grad_skips": nonfin_grad_skips,
        "lr_peak": lr_peak,
        "train_precision": "fp32" if (host_force_fp32 or device.type != "cuda") else "bf16_amp",
        "eval_precision": "fp32" if (host_force_fp32 or device.type != "cuda") else "bf16_amp",
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False,
        "tok_hist_state_bytes": int(getattr(net, "tok_hist_state_bytes", 0)),
        "split": str(job.get("split", "dev")),
        "final": bool(job.get("final", False)),
        "test_seed_offset": int(job.get("test_seed_offset", 0)),
        "include_4mb": bool(job.get("include_4mb", False)),
        "arena_version": ARENA_V10_VERSION,
        "stream_hash": stream_hash,
        "device": dev_name,
        "gpu_slot": gpu_slot,
        "parameters": int(tot_p),
        "host_parameters": int(host_p),
        "adapter_parameters": int(adap_p),
        "native_state_floats": native_s,
        "adapter_state_floats": adap_s,
        "combined_live_state_bytes": comb_bytes,
        "seconds": round(float(total_sec), 3),
        "train_seconds": round(float(train_sec), 3),
        "tokens_per_second": round(tps, 1),
        "useful_tokens_per_second": round(useful_tps, 1),
        "batch1_decode_ms_per_tok": lat_d["batch1_decode_ms_per_tok"],
        "prefill_16tok_ms_per_tok": lat_d["prefill_16tok_ms_per_tok"],
        "init_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "val_bpt": round(float(val_bpt), 4),
        "val_raw64_acc": round(float(val_acc), 4),
        "quality_q": fit_pack["quality_q"],
        "fitness": fit_pack["fitness"],
        "speed_adj": fit_pack["speed_adj"],
        "evo8_legacy_overall": fit_pack["evo8_legacy_overall"],
        "knowledge_mean": fit_pack["knowledge_mean"],
        "axes": fit_pack,
        "task_accuracy": leg_task_acc,
        "know_task_accuracy": k_acc,
        "direct_split": direct_split,
        "eval_oracle_direct": eval_oracle_direct,
        "world_swap_probe": swap_probe,
        "hop2_cf_probe": hop2_probe,
        "swap_4mb_probe": swap_4mb_probe,
        "memory_probe": mem_probe,
        "reg_telemetry": k_tel,
        "telemetry_curve": telemetry_curve,
        "max_abs_psi": round(float(max_psi), 4),
        "stable": True,
        "failure_kind": None,
        "abort_reason": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs_json", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--dispatch-tag", type=str, default="manual")
    ap.add_argument("--attempt", type=int, default=0)
    ap.add_argument("--worker-idx", type=int, default=0)
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    pending = [j for j in jobs if not Path(j["path"]).exists()]
    reporter = ProgressReporterV10(args.progress_file, args.dispatch_tag, args.attempt, args.worker_idx)
    reporter.advance(1, "start", extra={"pending": len(pending)})
    if not pending:
        reporter.advance(1, "done")
        return

    stream_cache: dict[tuple, tuple] = {}
    eval_cache: dict[tuple, tuple] = {}

    for job in pending:
        sk = (job["stream_cache_dir"], int(job["seed"]), int(job["steps"]), int(job.get("batch_size", 128)), str(job.get("arena_mix", "v5_reasoning")))
        if sk not in stream_cache:
            reporter.advance(1, "stream_load", current_job=str(job["job_id"]))
            arr, wids, msks, pack, sha = build_or_load_stream_v10(Path(sk[0]), seed=sk[1], steps=sk[2], batch_size=sk[3], arena_mix=sk[4])
            stream_cache[sk] = (arr, wids, msks, pack.to_device(device), sha)
        arr, wids, msks, tr_store, sha = stream_cache[sk]

        is_f = bool(job.get("final", False))
        soff = int(job.get("test_seed_offset", 0)) if is_f else 0
        spl = str(job.get("split", "test" if is_f else "dev"))
        inc_4mb = bool(job.get("include_4mb", False))
        eval_n = job.get("eval_n")
        ek = (str(job.get("arena_mix", "v5_reasoning")), eval_n, is_f, soff, spl, inc_4mb)
        if ek not in eval_cache:
            leg_off = compute_legacy_eval_offset_v10(spl, is_f, soff)
            leg = build_eval_suite_v5(final=is_f, n_per_task=eval_n, arena_mix=ek[0], seed_offset=leg_off)
            pt, pm, _ = build_rung0_probe_batch(leg, device=device)
            kn_n = eval_n if eval_n is not None else 128
            eb = build_knowledge_suite_v10(split=spl, n_per_task=kn_n, seed_offset=soff, include_4mb=inc_4mb)
            eval_cache[ek] = (leg, pt, pm, eb, eb["pack"].to_device(device))
        leg, pt, pm, eb, k_dev = eval_cache[ek]

        try:
            row = run_evo10_job(
                job, arr, wids, msks, tr_store, sha, leg, eb, k_dev, pt, pm, device, reporter,
                progress_every=max(1, int(args.progress_every)),
            )
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()[-4:]
            row = {
                "job_id": str(job["job_id"]), "host_id": str(job["host_id"]), "mode": str(job.get("mode", "")),
                "seed": int(job["seed"]), "steps": int(job["steps"]), "interface": job.get("interface"),
                "stable": False, "failure_kind": "runtime_error", "abort_reason": f"runtime_error:{type(exc).__name__}",
                "fail_diag": {"tb": tb},
            }
        save_atomic(Path(job["path"]), row)
        reporter.completed_jobs += 1
        reporter.advance(1, "job_saved", current_job=str(job["job_id"]))
        if row.get("stable"):
            ws = row.get("world_swap_probe", {})
            print(
                f"DONE {row['job_id']} | Q={100*row['quality_q']:.2f}% | Leg={100*row['evo8_legacy_overall']:.2f}% | "
                f"Know={100*row['knowledge_mean']:.1f}% | Swap BOTH={100*ws.get('both_correct_frac',0):.1f}% "
                f"A={100*ws.get('world_a_acc',0):.1f}% Unch={100*ws.get('unchanged_acc_mean',0):.1f}% | tps={row['tokens_per_second']:.0f}",
                flush=True,
            )
        else:
            print(f"FAIL {row['job_id']} | {row.get('failure_kind')} ({row.get('abort_reason')})", flush=True)

    reporter.advance(1, "done")


if __name__ == "__main__":
    main()
