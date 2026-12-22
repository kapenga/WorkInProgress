"""Concrete First Scientific Experiment (v2): `d17194ce` Query-Only `a_state` Causal Probe & True In-Eval BSP Trace.

Upgrades in v2:
  1. Instruments `_OracleAwareSparseReadV10.forward_read_rich` DURING THE ACTUAL EVALUATION PASS —
     recording actual per-example `skip_prob`, `phys_mask` (`executed_read`), `world_id`, `donor_row_idx`,
     selected `pages_gathered`, gathered leaf indices, actual leaf softmax weights (`w_leaf`), and
     decoded values. When a read is skipped (`r_prob < 0.25` or `disable_reads`), reports ZERO records (`[]`).
  2. Runs evaluation and trace on the EXACT SAME full batch so `shuffle_query_a_state` donor indices
     match identically between aggregate scores and per-example traces.
  3. Verifies FULL output logit parity (`sham_max_abs_logit_diff == 0.0`) between `intact` and `sham`,
     not just two aggregate numbers.
  4. Counts on fresh disposable 2-hop prompts how often BOTH intended Hop-1 and Hop-2 records were
     actually gathered & top-weighted, while keeping `aggregate_interventions` cleanly separated from
     `slot_level_trace_interpretation`.
  5. Uses strictly disjoint `ever_evo:feedback_probe` seed namespaces validated against protected ranges.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

_ROOT_CANDS = (Path(__file__).resolve().parent.parent / "scripts", Path(__file__).resolve().parent / "scripts")
for _sc in _ROOT_CANDS:
    if _sc.exists() and str(_sc) not in sys.path:
        sys.path.insert(0, str(_sc))

from evo_v4_worker import make_lr_schedule_v4
from evo_v9_worker import build_worker_optimizer_v9, compute_mixed_ce_loss_v9
from evo_v9_worlds import REG_KEY_DIM, REG_VAL_DIM, TOK_UNK, decode_value_oracle, encode_public_key
from evo_v10_hosts import (
    Evo10HostedModel,
    RegisterInterfaceGeneV10,
    build_evo10_host_catalog,
    build_evo10_model,
)
from evo_v10_worker import (
    EXPECTED_SWAP_PAIRS_V10,
    canonicalize_world_swap_probe_v10,
    eval_second_hop_counterfactual_v10,
    eval_world_swap_extended_v10,
)
from evo_v10_worlds import build_knowledge_suite_v10, build_or_load_stream_v10
from ever_evo.config import allocate_ever_evo_seed_offset, validate_derived_seeds_disjoint
from ever_evo.db import utc_now


@contextmanager
def patch_query_a_state_only(
    model: Evo10HostedModel,
    intervention: str,
    *,
    shuffle_shift: int = 1,
) -> Iterator[None]:
    """Surgically intervene ONLY on the `a_state` input slice (`[vocab_size:]`) entering `model.q_state_proj`!

    Preserves `softmax(host_logits)`, recurrent updates to `a_state`, and `read_out_head`.
    """
    if intervention not in ("intact", "sham", "zero_query_a_state", "shuffle_query_a_state"):
        raise ValueError(f"Unknown intervention '{intervention}'")
    if model.q_state_proj is None or model.interface.return_path != "recurrent_update":
        yield
        return

    vocab_size = int(model.vocab_size)
    first_lin = model.q_state_proj[0]
    orig_fwd = first_lin.forward

    def _wrapped_fwd(inp: torch.Tensor) -> torch.Tensor:
        if intervention == "intact":
            return orig_fwd(inp)
        if intervention == "sham":
            return orig_fwd(inp.clone())
        host_part = inp[..., :vocab_size]
        a_part = inp[..., vocab_size:]
        if intervention == "zero_query_a_state":
            a_mod = torch.zeros_like(a_part)
        elif intervention == "shuffle_query_a_state":
            a_mod = torch.roll(a_part, shifts=int(shuffle_shift), dims=0)
        else:
            a_mod = a_part
        return orig_fwd(torch.cat((host_part, a_mod), dim=-1))

    first_lin.forward = _wrapped_fwd  # type: ignore[method-assign]
    try:
        yield
    finally:
        first_lin.forward = orig_fwd  # type: ignore[method-assign]


@contextmanager
def instrument_actual_bsp_reads(
    model: Evo10HostedModel,
    *,
    capture_events: list[dict[str, Any]],
    max_record_examples: int = 8,
    intervention: str = "intact",
    shuffle_shift: int = 1,
) -> Iterator[None]:
    """Instrument `model.read1.forward_read_rich` DURING THE ACTUAL EVALUATION PASS!

    Mirrors the exact skip threshold (`r_prob >= 0.25`), 3-level BSP page gather (`k0_sel`, `k1_sel`,
    `page_id`), and leaf softmax (`w_leaf`) executed by `_OracleAwareSparseReadV10.forward_read_rich`.
    Never fabricates records when a read is skipped (`phys_mask == False` -> `pages_gathered=[]`, `top_records=[]`)!
    """
    r1 = model.read1
    orig_fwd = r1.forward_read_rich
    valid_toks = tuple(range(16)) + (TOK_UNK,)

    def _instrumented(
        x: torch.Tensor,
        world_store,
        world_ids: torch.Tensor | None,
        disable_reads: bool = False,
        stats_acc: dict | None = None,
        oracle_val: torch.Tensor | None = None,
        oracle_mask: torch.Tensor | None = None,
    ):
        out = orig_fwd(
            x, world_store, world_ids,
            disable_reads=disable_reads, stats_acc=stats_acc,
            oracle_val=oracle_val, oracle_mask=oracle_mask,
        )
        # Mirror exact eval-time BSP path on the exact tensors passed to `forward_read_rich`!
        with torch.no_grad():
            x_f = x.detach().float()
            x3 = x_f.unsqueeze(1) if x_f.ndim == 2 else x_f
            B, T, _ = x3.shape
            r_prob = torch.sigmoid(r1.skip_head(x3)).squeeze(-1)  # [B, T]
            eff_dis = bool(disable_reads or world_store is None or world_ids is None)
            if eff_dis:
                phys_mask = torch.zeros((B, T), dtype=torch.bool, device=x.device)
                w_all = torch.full((B,), -1, dtype=torch.long, device=x.device)
            else:
                w_all = world_ids.detach().long()
                has_world = (w_all >= 0).unsqueeze(1).expand(B, T)
                phys_mask = has_world if r1.training else (has_world & (r_prob >= 0.25))

            q_key = F.normalize(r1.q_proj(x3), dim=-1, eps=1e-6)
            tl = r1.log_tl.detach().clamp(-0.5, 3.8).exp()

            # Compute exact gathered pages, leaf slots, and softmax weights ONLY where phys_mask is True!
            n_l0 = int(world_store.n_l0) if world_store is not None else 0
            n_l1 = int(world_store.n_l1) if world_store is not None else 0
            n_leaf = int(world_store.n_leaf) if world_store is not None else 0
            W_store = int(world_store.keys.shape[0]) if world_store is not None else 0
            k0_sel = min(4, n_l0) if n_l0 > 0 else 0
            k1_sel = min(4, k0_sel * n_l1) if n_l1 > 0 else 0

            # Precompute exact per-(b, t) top-1 gathered slot across ALL B examples for intended-slot counting!
            top1_slots = np.full((B, T), -1, dtype=np.int64)
            gathered_slot_sets: list[list[set[int]]] = [[set() for _ in range(T)] for _ in range(B)]
            per_ex_rows: list[list[dict[str, Any]]] = [[] for _ in range(T)]

            if not eff_dis and world_store is not None and bool(phys_mask.any().item()):
                M = B * T
                active_idx = torch.nonzero(phys_mask.reshape(M), as_tuple=False).squeeze(-1)
                n_phys = int(active_idx.numel())
                q_act = q_key.reshape(M, REG_KEY_DIM)[active_idx]
                w_act = w_all.unsqueeze(1).expand(B, T).reshape(M)[active_idx].clamp(0, W_store - 1)

                l0_k = world_store.l0_keys[w_act].float()
                occ0 = (l0_k.abs().sum(dim=-1) > 1e-3)
                s0 = (torch.einsum("nd,ngd->ng", q_act, l0_k) * r1.t0_const).masked_fill(~occ0, -1e4)
                p0 = F.softmax(s0, dim=-1)
                top0_p, top0_i = torch.topk(p0, k=k0_sel, dim=-1)

                l1_sel = world_store.l1_keys[w_act.unsqueeze(1), top0_i].float()
                occ1 = (l1_sel.abs().sum(dim=-1) > 1e-3)
                s1 = (torch.einsum("nd,nkmd->nkm", q_act, l1_sel) * r1.t1_const).masked_fill(~occ1, -1e4)
                p1_in = F.softmax(s1, dim=-1) * occ1.float()
                p1_joint = (top0_p.unsqueeze(-1) * p1_in).reshape(n_phys, k0_sel * n_l1)
                _, top1_flat_i = torch.topk(p1_joint, k=k1_sel, dim=-1)

                k0_pos = top1_flat_i // n_l1
                g1_id = top1_flat_i % n_l1
                g0_id = torch.gather(top0_i, -1, k0_pos)
                page_id = g0_id * n_l1 + g1_id  # [n_phys, k1_sel]

                keys_paged = world_store.keys.view(W_store, n_l0 * n_l1, n_leaf, REG_KEY_DIM)
                vals_paged = world_store.vals.view(W_store, n_l0 * n_l1, n_leaf, REG_VAL_DIM)
                leaf_k = keys_paged[w_act.unsqueeze(1), page_id].float()  # [n_phys, k1_sel, n_leaf, 16]
                leaf_v = vals_paged[w_act.unsqueeze(1), page_id].float()  # [n_phys, k1_sel, n_leaf, 16]
                occ_l = (leaf_k.abs().sum(dim=-1) > 1e-3)

                sim_raw = torch.einsum("nd,nkld->nkl", q_act, leaf_k)
                joint_s = (sim_raw * tl).masked_fill(~occ_l, -1e4).reshape(n_phys, k1_sel * n_leaf)
                has_any_occ = occ_l.any(dim=(-1, -2)).unsqueeze(-1).float()
                w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ  # [n_phys, k1_sel * n_leaf]

                # Global slot index for every gathered leaf cell
                local_offs = torch.arange(n_leaf, device=x.device).view(1, 1, n_leaf)
                global_slots = (page_id.unsqueeze(-1) * n_leaf + local_offs).reshape(n_phys, k1_sel * n_leaf)
                sim_flat = sim_raw.reshape(n_phys, k1_sel * n_leaf)
                val_flat = leaf_v.reshape(n_phys, k1_sel * n_leaf, REG_VAL_DIM)
                occ_flat = occ_l.reshape(n_phys, k1_sel * n_leaf)

                active_map: dict[tuple[int, int], int] = {}
                for row_k, flat_i in enumerate(active_idx.tolist()):
                    b_i = flat_i // T
                    t_i = flat_i % T
                    active_map[(b_i, t_i)] = row_k
                    occ_slots = global_slots[row_k][occ_flat[row_k]].tolist()
                    gathered_slot_sets[b_i][t_i] = set(int(s) for s in occ_slots)
                    if occ_slots:
                        best_pos = int(torch.argmax(w_leaf[row_k]).item())
                        top1_slots[b_i, t_i] = int(global_slots[row_k, best_pos].item())
            else:
                active_map = {}

            n_rec = min(B, max(1, int(max_record_examples)))
            for t_i in range(T):
                ex_list: list[dict[str, Any]] = []
                for b_i in range(n_rec):
                    donor_i = ((b_i - int(shuffle_shift)) % B) if intervention == "shuffle_query_a_state" else b_i
                    executed = bool(phys_mask[b_i, t_i].item())
                    rec_entry: dict[str, Any] = {
                        "example_idx": int(b_i),
                        "donor_row_idx": int(donor_i),
                        "world_id": int(w_all[b_i].item()),
                        "read_prob": round(float(r_prob[b_i, t_i].item()), 4),
                        "executed_read": executed,
                        "pages_gathered": [],
                        "top_records": [],
                    }
                    if executed and (b_i, t_i) in active_map:
                        rk = active_map[(b_i, t_i)]
                        rec_entry["pages_gathered"] = [int(p) for p in page_id[rk].tolist()]
                        # Top-3 ACTUALLY gathered occupied leaf slots by actual leaf softmax weight!
                        w_row = w_leaf[rk].masked_fill(~occ_flat[rk], -1.0)
                        k_top = min(3, int(occ_flat[rk].sum().item()))
                        if k_top > 0:
                            tv, ti = torch.topk(w_row, k=k_top)
                            for wv, idx_l in zip(tv.tolist(), ti.tolist()):
                                if wv < 0.0:
                                    continue
                                gslot = int(global_slots[rk, idx_l].item())
                                pid_l = gslot // n_leaf
                                cos_v = float(sim_flat[rk, idx_l].item())
                                dec_tok, dec_sc = decode_value_oracle(val_flat[rk, idx_l].cpu().numpy(), valid_toks)
                                rec_entry["top_records"].append({
                                    "slot": gslot,
                                    "page_id": int(pid_l),
                                    "leaf_weight": round(float(wv), 4),
                                    "cosine": round(cos_v, 4),
                                    "decoded_val": int(dec_tok),
                                    "decode_score": round(float(dec_sc), 3),
                                })
                    ex_list.append(rec_entry)
                per_ex_rows[t_i] = ex_list

            capture_events.append({
                "B": int(B),
                "T": int(T),
                "mean_read_prob_per_t": [round(float(r_prob[:, t_i].mean().item()), 4) for t_i in range(T)],
                "executed_frac_per_t": [round(float(phys_mask[:, t_i].float().mean().item()), 4) for t_i in range(T)],
                "per_example": per_ex_rows,
                "top1_slots": top1_slots,
                "gathered_slot_sets": gathered_slot_sets,
            })
        return out

    r1.forward_read_rich = _instrumented  # type: ignore[method-assign]
    try:
        yield
    finally:
        r1.forward_read_rich = orig_fwd  # type: ignore[method-assign]


def _flatten_captured_events(
    events: list[dict[str, Any]],
    tokens: torch.Tensor,
    *,
    max_seq_len: int = 7,
) -> tuple[list[dict[str, Any]], np.ndarray, list[list[set[int]]]]:
    """Flatten step-by-step (`recurrent_update`) or batched (`output_residual`) captured BSP events."""
    B, T = tokens.shape
    T_tr = min(T, int(max_seq_len))
    if not events:
        return [], np.full((B, T_tr), -1, dtype=np.int64), [[set() for _ in range(T_tr)] for _ in range(B)]

    if len(events) == 1 and events[0]["T"] >= T_tr:
        ev = events[0]
        trace_rows = []
        for t in range(T_tr):
            ex_t = ev["per_example"][t]
            p0 = ex_t[0] if ex_t else {"top_records": [], "pages_gathered": [], "executed_read": False, "world_id": -1, "donor_row_idx": 0}
            trace_rows.append({
                "pos": int(t),
                "prompt0_tok": int(tokens[0, t].item()),
                "mean_read_prob": float(ev["mean_read_prob_per_t"][t]),
                "executed_read_frac": float(ev["executed_frac_per_t"][t]),
                "prompt0_executed_read": bool(p0["executed_read"]),
                "prompt0_world_id": int(p0["world_id"]),
                "prompt0_donor_row_idx": int(p0["donor_row_idx"]),
                "prompt0_pages_gathered": list(p0["pages_gathered"]),
                "top_records_prompt0": list(p0["top_records"]),
                "per_example_sample": ex_t[:4],
            })
        return trace_rows, ev["top1_slots"][:, :T_tr], [row[:T_tr] for row in ev["gathered_slot_sets"]]

    # Recurrent step-by-step mode: one event per token step t = 0..T_tr-1
    top1_mat = np.full((B, T_tr), -1, dtype=np.int64)
    gath_mat: list[list[set[int]]] = [[set() for _ in range(T_tr)] for _ in range(B)]
    trace_rows = []
    for t in range(min(T_tr, len(events))):
        ev = events[t]
        ex_t = ev["per_example"][0]
        p0 = ex_t[0] if ex_t else {"top_records": [], "pages_gathered": [], "executed_read": False, "world_id": -1, "donor_row_idx": 0}
        top1_mat[:, t] = ev["top1_slots"][:, 0]
        for b_i in range(B):
            gath_mat[b_i][t] = ev["gathered_slot_sets"][b_i][0]
        trace_rows.append({
            "pos": int(t),
            "prompt0_tok": int(tokens[0, t].item()),
            "mean_read_prob": float(ev["mean_read_prob_per_t"][0]),
            "executed_read_frac": float(ev["executed_frac_per_t"][0]),
            "prompt0_executed_read": bool(p0["executed_read"]),
            "prompt0_world_id": int(p0["world_id"]),
            "prompt0_donor_row_idx": int(p0["donor_row_idx"]),
            "prompt0_pages_gathered": list(p0["pages_gathered"]),
            "top_records_prompt0": list(p0["top_records"]),
            "per_example_sample": ex_t[:4],
        })
    return trace_rows, top1_mat, gath_mat


@torch.no_grad()
def trace_per_token_record_weights(
    model: Evo10HostedModel,
    tokens: torch.Tensor,
    world_store,
    world_ids: torch.Tensor,
    *,
    max_seq_len: int = 7,
    intervention: str = "intact",
    shuffle_shift: int = 1,
) -> list[dict[str, Any]]:
    """Trace ACTUAL BSP reads (skip gate, pages gathered, leaf slots & softmax weights) during evaluation!

    When lookups are skipped (`r_prob < 0.25` or disabled), `top_records_prompt0` is STRICTLY empty `[]`!
    """
    model.eval()
    T_tr = min(int(tokens.shape[1]), int(max_seq_len))
    events: list[dict[str, Any]] = []
    with instrument_actual_bsp_reads(
        model, capture_events=events, max_record_examples=8,
        intervention=intervention, shuffle_shift=shuffle_shift,
    ):
        _ = model.forward_logits(tokens[:, :T_tr], world_store=world_store, world_ids=world_ids, force_fp32=False)
    trace_rows, _, _ = _flatten_captured_events(events, tokens[:, :T_tr], max_seq_len=T_tr)
    return trace_rows


def _lookup_intended_slot(world_store, world_id: int, ent_tok: int, rel_tok: int) -> tuple[int, int]:
    """Find the exact ground-truth leaf slot & stored decoded value for `(ent_tok, rel_tok)` in `world_store`."""
    q_np = encode_public_key(int(ent_tok), int(rel_tok))
    keys = world_store.keys[int(world_id)].float().cpu().numpy()
    vals = world_store.vals[int(world_id)].float().cpu().numpy()
    sims = keys @ q_np
    best = int(np.argmax(sims))
    if float(sims[best]) < 0.80:
        return -1, TOK_UNK
    dec_tok, _ = decode_value_oracle(vals[best], tuple(range(16)) + (TOK_UNK,))
    return best, int(dec_tok)


def _count_intended_two_hop_retrievals(
    tokens: torch.Tensor,
    world_store,
    world_id: int,
    top1_slots: np.ndarray,
    gathered_slot_sets: list[list[set[int]]],
) -> dict[str, Any]:
    """Count across ALL N fresh 2-hop prompts `[SEP, HOP2, e, r1, r2, EQ, ans]` how often the model
    actually gathered and top-weighted BOTH the intended Hop-1 `(e, r1)` AND Hop-2 `(mid, r2)` records!"""
    B, T = top1_slots.shape
    h1_gath = h1_top1 = h2_gath = h2_top1 = both_gath = both_top1 = valid_n = 0
    for b_i in range(B):
        e_tok = int(tokens[b_i, 2].item())
        r1_tok = int(tokens[b_i, 3].item())
        r2_tok = int(tokens[b_i, 4].item())
        s1, mid_val = _lookup_intended_slot(world_store, world_id, e_tok, r1_tok)
        if s1 < 0 or not (0 <= mid_val < 16):
            continue
        s2, _ = _lookup_intended_slot(world_store, world_id, mid_val, r2_tok)
        if s2 < 0:
            continue
        valid_n += 1
        # Hop-1 can occur at pos 4 (seeing r1) or pos 5 (seeing r2); Hop-2 occurs at pos 6 (seeing EQ)
        g_h1 = any(s1 in gathered_slot_sets[b_i][p] for p in range(min(T, 6)))
        t_h1 = any(int(top1_slots[b_i, p]) == s1 for p in range(min(T, 6)))
        g_h2 = (T > 6) and (s2 in gathered_slot_sets[b_i][6])
        t_h2 = (T > 6) and (int(top1_slots[b_i, 6]) == s2)
        h1_gath += int(g_h1)
        h1_top1 += int(t_h1)
        h2_gath += int(g_h2)
        h2_top1 += int(t_h2)
        both_gath += int(g_h1 and g_h2)
        both_top1 += int(t_h1 and t_h2)
    denom = max(1, valid_n)
    return {
        "n_valid_prompts": valid_n,
        "hop1_intended_gathered_frac": round(h1_gath / denom, 4),
        "hop1_intended_top1_frac": round(h1_top1 / denom, 4),
        "hop2_intended_gathered_frac": round(h2_gath / denom, 4),
        "hop2_intended_top1_frac": round(h2_top1 / denom, 4),
        "both_intended_gathered_frac": round(both_gath / denom, 4),
        "both_intended_top1_frac": round(both_top1 / denom, 4),
        "both_intended_top1_count": int(both_top1),
    }


def _eval_model_under_intervention(
    model: Evo10HostedModel,
    eval_bundle: dict[str, Any],
    device: torch.device,
    intervention: str,
    *,
    shuffle_shift: int = 1,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Run aggregate evaluation AND instrument the EXACT SAME full-batch 2-hop pass (no mismatching donors!)."""
    model.eval()
    hop2_cfg = eval_bundle["hop2_cf"]
    toks_h2 = torch.as_tensor(hop2_cfg["hop1_only_cf"]["tokens_a"], device=device, dtype=torch.long)
    pack_a_dev = hop2_cfg["pack_a"].to_device(device)
    w0_full = torch.zeros((toks_h2.shape[0],), device=device, dtype=torch.long)

    with patch_query_a_state_only(model, intervention, shuffle_shift=shuffle_shift):
        swap_pairs = [eval_world_swap_extended_v10(model, sp, device) for sp in eval_bundle["swap_bench_pairs"]]
        swap_canon = canonicalize_world_swap_probe_v10(swap_pairs, expected_n=EXPECTED_SWAP_PAIRS_V10)
        hop2 = eval_second_hop_counterfactual_v10(model, hop2_cfg, device)

        # Instrument the FULL batch (`B = eval_n`, IDENTICAL donor roll as eval_second_hop_counterfactual_v10!)
        events: list[dict[str, Any]] = []
        with torch.no_grad(), instrument_actual_bsp_reads(
            model, capture_events=events, max_record_examples=8,
            intervention=intervention, shuffle_shift=shuffle_shift,
        ):
            full_logits = model.forward_logits(toks_h2, world_store=pack_a_dev, world_ids=w0_full, force_fp32=False)

    trace_h2, top1_mat, gath_mat = _flatten_captured_events(events, toks_h2, max_seq_len=7)
    intended_counts = _count_intended_two_hop_retrievals(toks_h2, pack_a_dev, 0, top1_mat, gath_mat)

    out = {
        "intervention": intervention,
        # Strictly separated aggregate causal intervention metrics:
        "direct_both_3pair": swap_canon["both_correct_frac"],
        "direct_unchanged_acc_3pair": swap_canon["unchanged_acc_mean"],
        "direct_unchanged_flip_rate_3pair": swap_canon["unchanged_incorrect_flip_rate"],
        "hop1_cf_both": hop2["hop1_only_cf"]["both_correct_frac"],
        "hop1_cf_follow_swap": hop2["hop1_only_cf"]["follow_swap_frac"],
        "hop2_cf_both": hop2["hop2_only_cf"]["both_correct_frac"],
        "hop2_cf_follow_swap": hop2["hop2_only_cf"]["follow_swap_frac"],
        # Strictly separated in-eval BSP slot-level trace & intended-record retrieval counts:
        "slot_level_trace_interpretation": {
            "trace_batch_size": int(toks_h2.shape[0]),
            "shuffle_shift": int(shuffle_shift) if intervention == "shuffle_query_a_state" else 0,
            "intended_two_hop_retrieval": intended_counts,
            "hop2_token_weight_trace": trace_h2,
        },
        # Backwards-compatible convenience alias
        "hop2_token_weight_trace": trace_h2,
    }
    return out, full_logits.detach().float().cpu()


def _train_evo10_host_quick(
    host_id: str,
    iface: RegisterInterfaceGeneV10,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    stream_cache_dir: Path,
    device: torch.device,
    lr_peak: float | None = None,
) -> Evo10HostedModel:
    hspec = build_evo10_host_catalog()[host_id]
    eff_lr = float(lr_peak if lr_peak is not None else hspec.get("lr_peak", 1.2e-3))
    force_fp32 = bool(hspec.get("force_fp32", False))
    batches_cpu, wids_cpu, masks_cpu, train_pack, _ = build_or_load_stream_v10(
        stream_cache_dir, seed=int(seed), steps=int(steps), batch_size=int(batch_size), arena_mix="v5_reasoning"
    )
    train_store = train_pack.to_device(device)
    model = build_evo10_model(host_id, iface, seed=int(seed), device=device, mode="learned_access")
    params, opt = build_worker_optimizer_v9(model, lr=eff_lr, use_graph=False, device=device)
    lr_sched = make_lr_schedule_v4(int(steps), eff_lr, torch.device("cpu"))
    model.train()
    use_amp = (device.type == "cuda") and (not force_fp32)
    for st in range(1, int(steps) + 1):
        lr_now = float(lr_sched[st - 1].item())
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        bt = torch.as_tensor(batches_cpu[st - 1], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids_cpu[st - 1], device=device, dtype=torch.long)
        bm = torch.as_tensor(masks_cpu[st - 1], device=device, dtype=torch.bool)
        opt.zero_grad(set_to_none=True)
        lg = model.forward_logits(bt, world_store=train_store, world_ids=bw, force_fp32=(not use_amp))
        loss = compute_mixed_ce_loss_v9(lg, bt, bw, bm)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if bool(torch.isfinite(gn).item()):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
    model.eval()
    return model


def run_d17194ce_feedback_probe(
    *,
    seeds: tuple[int, ...] = (6301,),
    steps: int = 120,
    batch_size: int = 32,
    eval_n: int = 32,
    split: str = "smoke",
    world_seed_offset: int | None = None,
    device_str: str = "cpu",
    stream_cache_dir: Path | None = None,
    include_transplant_host: str | None = "host_evo8_7c608ee3",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run disposable dev replay testing whether previous-read `a_state` steers the next BSP address."""
    t0 = time.monotonic()
    if str(device_str).startswith("cuda") and not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        raise RuntimeError(f"CUDA requested for probe-feedback ('{device_str}') but unavailable; refusing silent CPU fallback!")
    device = torch.device(device_str)
    owned_tmp = stream_cache_dir is None
    cache_d = Path(tempfile.mkdtemp(prefix="ever_evo_fb_")) if stream_cache_dir is None else Path(stream_cache_dir)
    cache_d.mkdir(parents=True, exist_ok=True)

    iface_fb = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update", n_reads=1, query_window=4, adapter_dim=128)
    iface_tok = RegisterInterfaceGeneV10(query_source="recent_tokens", return_path="recurrent_update", n_reads=1, query_window=4, adapter_dim=128)

    try:
        per_seed: list[dict[str, Any]] = []
        for idx_s, sd in enumerate(seeds):
            # Strictly disjoint feedback_probe seed namespace validated against protected Evo8/Evo10 ranges!
            eff_off = (
                allocate_ever_evo_seed_offset(split, purpose="feedback_probe", slot_index=idx_s)
                if world_seed_offset is None
                else int(world_seed_offset) + idx_s * 1000
            )
            validate_derived_seeds_disjoint(split, eff_off)
            eb_fresh = build_knowledge_suite_v10(split=split, n_per_task=max(16, int(eval_n)), seed_offset=eff_off)

            m_fb = _train_evo10_host_quick("host_evo8_d17194ce", iface_fb, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
            interventions: dict[str, dict[str, Any]] = {}
            logits_by_iv: dict[str, torch.Tensor] = {}
            for iv in ("intact", "sham", "zero_query_a_state", "shuffle_query_a_state"):
                res_iv, lg_iv = _eval_model_under_intervention(m_fb, eb_fresh, device, iv)
                interventions[iv] = res_iv
                logits_by_iv[iv] = lg_iv

            # Compare FULL intact vs sham output logits (exact 0.0) in addition to aggregate metrics!
            sham_max_logit_diff = float((logits_by_iv["intact"] - logits_by_iv["sham"]).abs().max().item())
            sham_diff_h1 = abs(interventions["intact"]["hop1_cf_both"] - interventions["sham"]["hop1_cf_both"])
            sham_diff_dir = abs(interventions["intact"]["direct_both_3pair"] - interventions["sham"]["direct_both_3pair"])

            m_tok = _train_evo10_host_quick("host_evo8_d17194ce", iface_tok, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
            tok_base, _ = _eval_model_under_intervention(m_tok, eb_fresh, device, "intact")

            transplant_res = None
            if include_transplant_host:
                m_tr = _train_evo10_host_quick(include_transplant_host, iface_fb, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
                tr_int, _ = _eval_model_under_intervention(m_tr, eb_fresh, device, "intact")
                tr_z, _ = _eval_model_under_intervention(m_tr, eb_fresh, device, "zero_query_a_state")
                transplant_res = {"host_id": include_transplant_host, "intact": tr_int, "zero_query_a_state": tr_z}

            per_seed.append({
                "seed": int(sd),
                "world_seed_offset": int(eff_off),
                "d17194ce_tokst_rec_upd_interventions": interventions,
                "sham_max_abs_logit_diff": sham_max_logit_diff,
                "sham_sanity_exact_zero": bool(sham_max_logit_diff == 0.0 and sham_diff_h1 == 0.0 and sham_diff_dir == 0.0),
                "d17194ce_tok_rec_upd_baseline": tok_base,
                "transplant_feedback_check": transplant_res,
            })

        report = {
            "experiment_kind": "evo10_adapter_state_query_feedback_probe_v2_ineval_bsp",
            "distinct_from_evo8_mining": True,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "split": split,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_n": int(eval_n),
            "seeds": [int(s) for s in seeds],
            "per_seed": per_seed,
            "seconds": round(time.monotonic() - t0, 3),
            "created_utc": utc_now(),
        }
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        if owned_tmp:
            shutil.rmtree(cache_d, ignore_errors=True)
