"""Single-GPU CUDA-Graph worker for HilbertDelta Evolution v4.

Implements Astra's Section 2, 3, and 5 evaluation & profiling upgrades:
  - Shared read-only mmap training streams (build_or_load_stream)
  - On-device static-mask reductions (no inner-loop host scalar syncs)
  - Full reporting: domain accuracy, full-64-vocab accuracy, scored-token BPT,
    paired both-twins accuracy (scope, path), Bayesian filter & calibration (regime),
    4-step free-running rollout (timeseries_v4), pre-reveal independent register branching
    (prog_exec_v4), fixed-prefix k=15 reconstruction (bool_*), visible vs unannounced
    rule switches, Task A + Task B resumed scores, and full state-stability telemetry
    (max|Psi|, pre-clamp exceedances, saturation fraction, per-bank update RMS).
  - Supports isolated finalist re-timing (--retime) in shuffled order.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evo_v4_arena import (
    ARENA_VERSION,
    BOOL_0,
    CLOSE_BASE,
    ENT_BASE,
    QRY,
    TASK_BOOL,
    VAL_BASE,
    build_eval_suite_v4,
    build_or_load_stream,
    score_axes_v4,
)
from evo_v4_genome import MAX_PARAMS_SAFETY, GenomeV4, build_model_v4


def save_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def capture_graph_v4(net, tokens: torch.Tensor):
    def backward():
        logits = net.forward_logits(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        loss.backward()
        return loss

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            net.zero_grad(set_to_none=False)
            ref_loss = backward()
    torch.cuda.current_stream().wait_stream(warm)
    params = [p for p in net.parameters() if p.grad is not None]
    ref_grads = [p.grad.detach().clone() for p in params]

    net.zero_grad(set_to_none=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        net.zero_grad(set_to_none=False)
        loss = backward()

    net.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    max_gerr = max(float((p.grad - g).abs().max().item()) for p, g in zip(params, ref_grads))
    net.zero_grad(set_to_none=False)
    return graph, loss, params, max_gerr, float(ref_loss.item())


def _repeat_aux_state(st, rep: int):
    if st is None:
        return None
    if isinstance(st, dict):
        return {k: v.repeat_interleave(rep, dim=0) for k, v in st.items()}
    if isinstance(st, (tuple, list)):
        return type(st)(_repeat_aux_state(v, rep) for v in st)
    return st.repeat_interleave(rep, dim=0)


@torch.no_grad()
def _eval_bool_fixed15(net, fixed15, device: torch.device, max_rows: int = 64) -> float:
    """Fixed-prefix k=15 independent-branch reconstruction accuracy (exact token alignment, zero skipped final obs)."""
    fx_x, fx_y, fx_q, fx_t = fixed15
    n = min(max_rows, fx_x.shape[0])
    # Prefix: [TASK_BOOL, x0, y0, ..., x14, y14] -> length 31.
    # Append 1 dummy token so forward_logits (which shifts [BOS, pref[:, :-1]]) consumes ALL 31 tokens including y14!
    pref = np.zeros((n, 32), dtype=np.int64)
    pref[:, 0] = TASK_BOOL
    pref[:, 1:31:2] = fx_x[:n]
    pref[:, 2:31:2] = BOOL_0 + fx_y[:n]
    pref_t = torch.as_tensor(pref, device=device, dtype=torch.long)
    _, state = net.forward_logits(pref_t, return_final_state=True)
    psi_p, st_p = state
    n_q = fx_q.shape[1]  # 17 unseen queries
    psi_rep = psi_p.repeat_interleave(n_q, dim=0)
    st_rep = _repeat_aux_state(st_p, n_q)
    # Feed each query input x_q independently starting from the exact frozen k=15 state!
    q_toks = torch.as_tensor(fx_q[:n].reshape(-1, 1), device=device, dtype=torch.long)
    q_logits = net.forward_logits(q_toks, init_state=(psi_rep, st_rep))[:, 0, BOOL_0 : BOOL_0 + 2]
    preds = q_logits.argmax(dim=-1)
    tgts = torch.as_tensor(fx_t[:n].reshape(-1), device=device, dtype=torch.long)
    return float((preds == tgts).float().mean().item())


@torch.no_grad()
def _eval_prog_branch(net, item: dict, device: torch.device, max_rows: int = 128) -> float:
    """Pre-reveal independent 3-register branch accuracy (exact token alignment, zero skipped final prefix token)."""
    prefs = item["branch_prefixes"][:max_rows]
    tgts = item["branch_targets"][:max_rows]
    n = prefs.shape[0]
    pref_pad = np.concatenate([prefs, np.zeros((n, 1), dtype=prefs.dtype)], axis=1)
    pref_t = torch.as_tensor(pref_pad, device=device, dtype=torch.long)
    _, (psi_p, st_p) = net.forward_logits(pref_t, return_final_state=True)
    # Branch 3 queries [QRY, E0], [QRY, E1], [QRY, E2] independently from the same pre-reveal state!
    psi_rep = psi_p.repeat_interleave(3, dim=0)
    st_rep = _repeat_aux_state(st_p, 3)
    q_seq = torch.tensor([[QRY, ENT_BASE + 0], [QRY, ENT_BASE + 1], [QRY, ENT_BASE + 2]], device=device, dtype=torch.long).repeat(n, 1)
    q_logits = net.forward_logits(q_seq, init_state=(psi_rep, st_rep))[:, -1, 0:32]
    preds = q_logits.argmax(dim=-1).view(n, 3)
    tgt_t = torch.as_tensor(tgts, device=device, dtype=torch.long)
    return float((preds == tgt_t).float().mean().item())


@torch.no_grad()
def _eval_timeseries_rollout(net, item: dict, device: torch.device, horizon: int = 4, max_rows: int = 128) -> float:
    """Free-running multi-step rollout accuracy (exact alignment: consumes [BOS, t0..t31] to predict t32..t35!)."""
    toks = item["tokens"][:max_rows]
    # Pass tokens[:, :33] -> internal shift [BOS, t0..t31] consumes t31 and logits[:, -1] predicts t32!
    pref_t = torch.as_tensor(toks[:, :33], device=device, dtype=torch.long)
    logits, (psi, st) = net.forward_logits(pref_t, return_final_state=True)
    cur_pred = logits[:, -1, 0:32].argmax(dim=-1)
    hits = torch.zeros((), device=device, dtype=torch.float32)
    tgt_t = torch.as_tensor(toks[:, 32 : 32 + horizon], device=device, dtype=torch.long)
    hits = hits + (cur_pred == tgt_t[:, 0]).float().mean()
    for step in range(1, horizon):
        step_logits, (psi, st) = net.forward_logits(cur_pred.unsqueeze(1), init_state=(psi, st), return_final_state=True)
        cur_pred = step_logits[:, -1, 0:32].argmax(dim=-1)
        hits = hits + (cur_pred == tgt_t[:, step]).float().mean()
    return float((hits / horizon).item())


@torch.no_grad()
def evaluate_arena_v4(
    net,
    eval_suite: dict[str, dict],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[dict, dict]:
    """Fast on-device static-mask evaluation across all Evo4 tasks + stability telemetry."""
    net.eval()
    metrics: dict[str, dict] = {}
    max_psi = 0.0
    nonfinite_state = False
    nonfinite_logits = False
    peak_task: str | None = None
    peak_batch_start: int = 0
    first_bad_task: str | None = None
    first_bad_batch_start: int = 0
    tot_pre_ex = 0.0
    sat_vals = []
    bank_rms_list = []

    for name, item in eval_suite.items():
        toks_np = item["tokens"]
        mask_np = item["mask"]
        lo, hi = item["valid_slice"]
        N = toks_np.shape[0]

        # On-device accumulators (zero per-batch host scalar syncs!)
        d_tot_n = torch.zeros((), device=device, dtype=torch.long)
        d_hit = torch.zeros((), device=device, dtype=torch.long)
        d_raw64 = torch.zeros((), device=device, dtype=torch.long)
        d_nats = torch.zeros((), device=device, dtype=torch.float32)
        d_dom_nats = torch.zeros((), device=device, dtype=torch.float32)

        row_preds_all = []
        row_tgts_all = []
        row_p1_all = []

        # Task-specific on-device accumulators
        is_er = (name == "entity_reassign")
        is_tsw = (name == "task_switch_v4")
        is_rc = (name == "rule_change_v4")
        is_prog = (name == "prog_exec_v4")
        is_paired = bool(item.get("paired", False))
        is_regime = name.startswith("regime")

        if is_er:
            d_re_h = torch.zeros((), device=device, dtype=torch.long)
            d_re_n = torch.zeros((), device=device, dtype=torch.long)
            d_un_h = torch.zeros((), device=device, dtype=torch.long)
            d_un_n = torch.zeros((), device=device, dtype=torch.long)
            d_st_h = torch.zeros((), device=device, dtype=torch.long)
        if is_tsw:
            d_a_h = torch.zeros((), device=device, dtype=torch.long)
            d_a_n = torch.zeros((), device=device, dtype=torch.long)
            d_b_h = torch.zeros((), device=device, dtype=torch.long)
            d_b_n = torch.zeros((), device=device, dtype=torch.long)
        if is_rc:
            d_ag_h = torch.zeros((), device=device, dtype=torch.long)
            d_ag_n = torch.zeros((), device=device, dtype=torch.long)
            d_vis_h = torch.zeros((), device=device, dtype=torch.long)
            d_vis_n = torch.zeros((), device=device, dtype=torch.long)
            d_unann_h = torch.zeros((), device=device, dtype=torch.long)
            d_unann_n = torch.zeros((), device=device, dtype=torch.long)
        if is_prog:
            d_unch_h = torch.zeros((), device=device, dtype=torch.long)
            d_unch_n = torch.zeros((), device=device, dtype=torch.long)

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            bt = torch.as_tensor(toks_np[s:e], device=device, dtype=torch.long)
            bm = torch.as_tensor(mask_np[s:e], device=device, dtype=torch.bool)
            logits, diag = net.forward_logits(bt, return_diag=True)

            cur_psi = float(diag["max_abs_psi"].item())
            logits_ok = bool(torch.isfinite(logits).all().item())
            if not logits_ok:
                nonfinite_logits = True
                if first_bad_task is None:
                    first_bad_task = name
                    first_bad_batch_start = int(s)
            if not math.isfinite(cur_psi):
                nonfinite_state = True
                max_psi = float("nan")
                if first_bad_task is None:
                    first_bad_task = name
                    first_bad_batch_start = int(s)
            elif math.isfinite(max_psi) and (cur_psi > max_psi or peak_task is None):
                max_psi = cur_psi
                peak_task = name
                peak_batch_start = int(s)
            tot_pre_ex += float(diag["pre_clamp_exceedances"].item())
            sat_vals.append(float(diag["saturation_frac"].item()))
            bank_rms_list.append(diag["bank_update_rms"].detach().cpu().numpy())

            # Full-vocab CE & accuracy on static mask
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_tgt = bt.reshape(-1)
            flat_m = bm.reshape(-1)
            m_f = flat_m.float()

            ce_all = F.cross_entropy(flat_logits, flat_tgt, reduction="none")
            d_nats = d_nats + (ce_all * m_f).sum()
            d_raw64 = d_raw64 + ((flat_logits.argmax(dim=-1) == flat_tgt) & flat_m).sum()
            d_tot_n = d_tot_n + flat_m.sum()

            # Domain-restricted CE & accuracy (zero dynamic indexing!)
            dom_logits = flat_logits[:, lo:hi]
            dom_tgt = (flat_tgt - lo).clamp(0, hi - lo - 1)
            dom_ce = F.cross_entropy(dom_logits, dom_tgt, reduction="none")
            d_dom_nats = d_dom_nats + (dom_ce * m_f).sum()
            dom_pred_full = logits[:, :, lo:hi].argmax(dim=-1) + lo
            d_hit = d_hit + ((dom_pred_full == bt) & bm).sum()

            if is_paired:
                # 1 target per row -> gather exact row predictions for paired both-twins check!
                pos_idx = bm.long().argmax(dim=-1)
                b_arange = torch.arange(e - s, device=device)
                row_preds_all.append(dom_pred_full[b_arange, pos_idx].cpu())
                row_tgts_all.append(bt[b_arange, pos_idx].cpu())

            if is_regime:
                pos_idx = bm.long().argmax(dim=-1)
                b_arange = torch.arange(e - s, device=device)
                bin_l = logits[b_arange, pos_idx, BOOL_0 : BOOL_0 + 2]
                p1 = torch.softmax(bin_l, dim=-1)[:, 1]
                row_p1_all.append(p1.cpu())
                row_tgts_all.append((bt[b_arange, pos_idx] == (BOOL_0 + 1)).float().cpu())

            if is_er:
                bm_re = torch.as_tensor(item["mask_reassigned"][s:e], device=device, dtype=torch.bool)
                bm_un = torch.as_tensor(item["mask_untouched"][s:e], device=device, dtype=torch.bool)
                bstale = torch.as_tensor(item["stale_targets"][s:e], device=device, dtype=torch.long)
                d_re_h = d_re_h + ((dom_pred_full == bt) & bm_re).sum()
                d_re_n = d_re_n + bm_re.sum()
                d_un_h = d_un_h + ((dom_pred_full == bt) & bm_un).sum()
                d_un_n = d_un_n + bm_un.sum()
                d_st_h = d_st_h + ((dom_pred_full == bstale) & bm_re).sum()

            if is_tsw:
                bm_a = torch.as_tensor(item["mask_a"][s:e], device=device, dtype=torch.bool)
                bm_b = torch.as_tensor(item["mask_b"][s:e], device=device, dtype=torch.bool)
                pred_a = logits[:, :, VAL_BASE : VAL_BASE + 8].argmax(dim=-1) + VAL_BASE
                pred_b = logits[:, :, CLOSE_BASE : CLOSE_BASE + 4].argmax(dim=-1) + CLOSE_BASE
                d_a_h = d_a_h + ((pred_a == bt) & bm_a).sum()
                d_a_n = d_a_n + bm_a.sum()
                d_b_h = d_b_h + ((pred_b == bt) & bm_b).sum()
                d_b_n = d_b_n + bm_b.sum()

            if is_rc:
                bm_ag = torch.as_tensor(item["mask_agree"][s:e], device=device, dtype=torch.bool)
                mtag = torch.as_tensor(item["mode_tag"][s:e], device=device, dtype=torch.long).unsqueeze(1)
                vis_m = bm & (mtag == 0)
                unann_m = bm & (mtag == 1)
                d_ag_h = d_ag_h + ((dom_pred_full == bt) & bm_ag).sum()
                d_ag_n = d_ag_n + bm_ag.sum()
                d_vis_h = d_vis_h + ((dom_pred_full == bt) & vis_m).sum()
                d_vis_n = d_vis_n + vis_m.sum()
                d_unann_h = d_unann_h + ((dom_pred_full == bt) & unann_m).sum()
                d_unann_n = d_unann_n + unann_m.sum()

            if is_prog:
                bm_u = torch.as_tensor(item["mask_unchanged"][s:e], device=device, dtype=torch.bool)
                d_unch_h = d_unch_h + ((dom_pred_full == bt) & bm_u).sum()
                d_unch_n = d_unch_n + bm_u.sum()

        # Single host sync per task!
        tot_n = max(1, int(d_tot_n.item()))
        acc = float(d_hit.item()) / tot_n
        raw64_acc = float(d_raw64.item()) / tot_n
        bpt = float(d_nats.item()) / (tot_n * math.log(2.0))
        dom_nll = float(d_dom_nats.item()) / tot_n

        entry: dict = {
            "axis": item["axis"],
            "diagnostic_only": bool(item.get("diagnostic_only", False)),
            "accuracy": acc,
            "raw64_accuracy": raw64_acc,
            "bpt": bpt,
            "cond_nll": dom_nll,
            "n_targets": tot_n,
            "chance": float(item["chance"]),
            "shortcut_name": item["shortcut_name"],
            "shortcut_acc": float(item["shortcut_acc"]),
        }

        if is_paired:
            rp = torch.cat(row_preds_all, dim=0)
            rt = torch.cat(row_tgts_all, dim=0)
            hit_row = (rp == rt).view(-1, 2)
            both_acc = float(hit_row.all(dim=-1).float().mean().item())
            entry["single_acc"] = acc
            entry["paired_acc"] = both_acc
            # Primary metric for paired twins (scope & path) = BOTH twins correct!
            entry["accuracy"] = both_acc

        if is_regime:
            p1 = torch.cat(row_p1_all, dim=0).numpy()
            yt = torch.cat(row_tgts_all, dim=0).numpy()
            brier = float(np.mean((p1 - yt) ** 2))
            oracle = item["oracle_p1"]
            bayes_acc = float(np.mean((oracle > 0.5) == (yt > 0.5)))
            # Rolling majority over last 7 observations
            toks_r = item["tokens"]
            pos_r = item["mask"].argmax(axis=1)
            rmaj_hits = []
            for ii in range(N):
                end_obs = pos_r[ii] - 1  # just before Q
                win = toks_r[ii, max(2, end_obs - 7) : end_obs]
                pred_m = int(np.mean(win) >= 0.5)
                rmaj_hits.append(pred_m == int(yt[ii]))
            entry["brier"] = brier
            entry["bayes_filter_acc"] = bayes_acc
            entry["rolling_maj7_acc"] = float(np.mean(rmaj_hits))

        if is_er:
            re_acc = float(d_re_h.item()) / max(1, int(d_re_n.item()))
            un_acc = float(d_un_h.item()) / max(1, int(d_un_n.item()))
            stale_rate = float(d_st_h.item()) / max(1, int(d_re_n.item()))
            harm = (2.0 * re_acc * un_acc) / max(1e-9, re_acc + un_acc)
            entry["reassigned_acc"] = re_acc
            entry["untouched_acc"] = un_acc
            entry["stale_rate"] = stale_rate
            entry["mean_acc"] = acc
            entry["accuracy"] = harm

        if is_tsw:
            acc_a = float(d_a_h.item()) / max(1, int(d_a_n.item()))
            acc_b = float(d_b_h.item()) / max(1, int(d_b_n.item()))
            entry["task_a_acc"] = acc_a
            entry["task_b_acc"] = acc_b
            entry["accuracy"] = 0.5 * (acc_a + acc_b)

        if is_rc:
            entry["agree_acc"] = float(d_ag_h.item()) / max(1, int(d_ag_n.item()))
            entry["visible_shift_acc"] = float(d_vis_h.item()) / max(1, int(d_vis_n.item()))
            entry["unannounced_shift_acc"] = float(d_unann_h.item()) / max(1, int(d_unann_n.item()))

        if is_prog:
            entry["unchanged_acc"] = float(d_unch_h.item()) / max(1, int(d_unch_n.item()))
            entry["branch_acc"] = _eval_prog_branch(net, item, device, max_rows=min(128, N))

        if name == "timeseries_v4":
            entry["rollout4_acc"] = _eval_timeseries_rollout(net, item, device, horizon=4, max_rows=min(128, N))

        if name.startswith("bool_") and "fixed15" in item:
            entry["fixed15_acc"] = _eval_bool_fixed15(net, item["fixed15"], device, max_rows=min(64, N))

        metrics[name] = entry

    telemetry = {
        "max_abs_psi": float("nan") if nonfinite_state else float(max_psi),
        "nonfinite": bool(nonfinite_state or nonfinite_logits),
        "nonfinite_state": bool(nonfinite_state),
        "nonfinite_logits": bool(nonfinite_logits),
        "peak_task": peak_task,
        "peak_batch_start": int(peak_batch_start),
        "first_bad_task": first_bad_task,
        "first_bad_batch_start": int(first_bad_batch_start),
        "pre_clamp_exceedances": float(tot_pre_ex),
        "saturation_frac": float(np.mean(sat_vals)) if sat_vals else 0.0,
        "bank_update_rms": [float(x) for x in np.mean(np.stack(bank_rms_list, axis=0), axis=0)] if bank_rms_list else [],
    }
    return metrics, telemetry


def run_candidate_v4(
    g: GenomeV4,
    seed: int,
    steps: int,
    batches: torch.Tensor,
    eval_suite: dict[str, dict],
    stream_hash: str,
    arena_mix: str,
    device: torch.device,
    retime_only: bool = False,
) -> dict:
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    net = build_model_v4(g, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    # 1. Strict causality check
    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.canonical_key}"

    # 2. CUDA Graph capture
    if is_cuda:
        graph, loss_buf, params, grad_err, init_loss = capture_graph_v4(net, tokens)
        assert grad_err < 1e-3, f"CUDA Graph grad mismatch {grad_err} on {g.canonical_key}"
    else:
        logits = net.forward_logits(tokens)
        loss_buf = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        loss_buf.backward()
        params = [p for p in net.parameters() if p.grad is not None]
        grad_err = 0.0
        init_loss = float(loss_buf.item())
        net.zero_grad(set_to_none=False)
        graph = None

    param_count = sum(p.numel() for p in params)
    assert param_count <= MAX_PARAMS_SAFETY, f"Safety param ceiling exceeded: {param_count} > {MAX_PARAMS_SAFETY}"

    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=is_cuda)

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    nan_abort = False

    run_steps = min(steps, 120) if retime_only else steps
    for step_idx in range(1, run_steps + 1):
        b = batches[(step_idx - 1) % batches.shape[0]]
        if is_cuda:
            tokens.copy_(b)
            graph.replay()
        else:
            opt.zero_grad(set_to_none=False)
            logits = net.forward_logits(b)
            loss_buf = F.cross_entropy(logits.flatten(0, 1), b.flatten())
            loss_buf.backward()
        try:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        except RuntimeError:
            nan_abort = True
            break
        warm_f = min(1.0, step_idx / max(1, min(40, steps // 5)))
        tail_f = 0.12 + max(0.0, (steps - step_idx) / max(1.0, 0.25 * steps))
        opt.param_groups[0]["lr"] = 1.2e-3 * min(warm_f, tail_f)
        opt.step()

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.monotonic() - t0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0
    tps = float((run_steps * B * T) / elapsed)

    if retime_only:
        return {
            "id": g.canonical_key,
            "genome": g.__dict__,
            "canonical_spec": g.canonical_spec(),
            "seed": seed,
            "steps": run_steps,
            "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
            "gpu_slot": os.environ.get("CUDA_VISIBLE_DEVICES", "cpu"),
            "parameters": param_count,
            "total_state_floats": net.total_state_floats,
            "seconds": elapsed,
            "tokens_per_second": tps,
            "peak_train_bytes": peak_bytes,
            "stable": not nan_abort,
        }

    final_loss = float(loss_buf.item()) if not nan_abort else float("inf")
    if nan_abort or not math.isfinite(final_loss):
        return {
            "id": g.canonical_key,
            "genome": g.__dict__,
            "canonical_spec": g.canonical_spec(),
            "arena_version": ARENA_VERSION,
            "arena_mix": arena_mix,
            "seed": seed,
            "steps": steps,
            "batch_size": B,
            "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
            "gpu_slot": os.environ.get("CUDA_VISIBLE_DEVICES", "cpu"),
            "parameters": param_count,
            "main_state_dim": net.state_dim,
            "total_state_floats": net.total_state_floats,
            "layer_widths": net.layer_widths,
            "stream_hash": stream_hash,
            "seconds": elapsed,
            "tokens_per_second": 0.0,
            "peak_train_bytes": peak_bytes,
            "prefix_leak": prefix_leak,
            "gradient_error": grad_err,
            "telemetry": {"max_abs_psi": 999.0, "pre_clamp_exceedances": 999.0, "saturation_frac": 1.0, "bank_update_rms": []},
            "max_abs_psi": 999.0,
            "init_loss": init_loss,
            "final_loss": 999.0,
            "stable": False,
            "metrics": {},
            "axes": {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0, "legacy_overall": 0.0},
            "raw_overall": 0.0,
        }

    metrics, telemetry = evaluate_arena_v4(net, eval_suite, device=device, batch_size=min(256, max(64, B)))
    assert telemetry["max_abs_psi"] <= 3.005, f"State bound violated: max|Psi|={telemetry['max_abs_psi']} on {g.canonical_key}"
    axes = score_axes_v4(metrics, arena_mix=arena_mix)

    return {
        "id": g.canonical_key,
        "genome": g.__dict__,
        "canonical_spec": g.canonical_spec(),
        "arena_version": ARENA_VERSION,
        "arena_mix": arena_mix,
        "seed": seed,
        "steps": steps,
        "batch_size": B,
        "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
        "gpu_slot": os.environ.get("CUDA_VISIBLE_DEVICES", "cpu"),
        "parameters": param_count,
        "main_state_dim": net.state_dim,
        "total_state_floats": net.total_state_floats,
        "layer_widths": net.layer_widths,
        "stream_hash": stream_hash,
        "seconds": elapsed,
        "tokens_per_second": tps,
        "peak_train_bytes": peak_bytes,
        "prefix_leak": prefix_leak,
        "gradient_error": grad_err,
        "telemetry": telemetry,
        "max_abs_psi": telemetry["max_abs_psi"],
        "init_loss": init_loss,
        "final_loss": final_loss,
        "stable": True,
        "metrics": metrics,
        "axes": axes,
        "raw_overall": axes["overall"],
    }


def make_lr_schedule_v4(steps: int, base_lr: float, device: torch.device) -> torch.Tensor:
    vals = []
    for step_idx in range(1, steps + 1):
        warm_f = min(1.0, step_idx / max(1, min(40, steps // 5)))
        tail_f = 0.12 + max(0.0, (steps - step_idx) / max(1.0, 0.25 * steps))
        vals.append(base_lr * min(warm_f, tail_f))
    return torch.tensor(vals, device=device, dtype=torch.float32)


@dataclass
class MultiStreamSlotV4:
    job: dict
    genome: GenomeV4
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
    nan_abort: bool = False
    steps_done: int = 0


def _reset_slot_state(net: torch.nn.Module, opt: torch.optim.Optimizer, init_weights: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, w0 in zip(net.parameters(), init_weights):
            p.copy_(w0)
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()


def build_multistream_slot_v4(
    job: dict,
    batches: torch.Tensor,
    eval_suite: dict,
    stream_hash: str,
    lr_sched: torch.Tensor,
    device: torch.device,
    solo_timing_steps: int = 40,
) -> MultiStreamSlotV4:
    """Capture an entire training step (zero_grad + fwd + bwd + clip + fused AdamW) on a private stream/pool,
    verify causality + grad parity, and measure an uncontaminated solo tok/s burst before concurrent execution."""
    g = GenomeV4(**job["genome"])
    seed = int(job["seed"])
    steps = int(job["steps"])
    final = bool(job["final"])
    arena_mix = str(job.get("arena_mix", "v4_extended"))

    net = build_model_v4(g, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    # 1. Strict causality check
    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.canonical_key}"

    init_weights = [p.detach().clone() for p in net.parameters()]
    stream = torch.cuda.Stream(device=device)
    lr_buf = torch.tensor(0.0, device=device, dtype=torch.float32)

    # 2. Warmup + eager reference gradients on dedicated stream
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        net.zero_grad(set_to_none=False)
        logits = net.forward_logits(tokens)
        ref_loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        ref_loss.backward()
        params = [p for p in net.parameters() if p.grad is not None]
        param_count = sum(p.numel() for p in params)
        assert param_count <= MAX_PARAMS_SAFETY, f"Safety param ceiling exceeded: {param_count} > {MAX_PARAMS_SAFETY}"
        init_loss = float(ref_loss.item())

        # Compute exact clipped reference gradients matching clip_grad_norm_(params, 1.0)
        ref_grads = [p.grad.detach().clone() for p in params]
        tot_sq = sum(float(gr.float().pow(2).sum().item()) for gr in ref_grads)
        step0_finite = math.isfinite(init_loss) and math.isfinite(tot_sq)
        clip_coef = min(1.0, 1.0 / (math.sqrt(tot_sq) + 1e-6)) if step0_finite else 1.0
        ref_clipped = [gr * clip_coef for gr in ref_grads]

        opt = torch.optim.AdamW(params, lr=lr_buf, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            logits = net.forward_logits(tokens)
            loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            opt.step()
    stream.synchronize()

    # 3. Reset cleanly and capture FULL STEP into private-pool CUDA Graph
    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            opt.zero_grad(set_to_none=False)
            logits = net.forward_logits(tokens)
            loss_buf = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
            loss_buf.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
            opt.step()
    stream.synchronize()

    # 4. Verify CUDA Graph gradient parity (with lr_buf=0.0 so weights stay exact)
    _reset_slot_state(net, opt, init_weights)
    lr_buf.fill_(0.0)
    tokens.copy_(batches[0])
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    if step0_finite:
        grad_err = max(float((p.grad - rg).abs().max().item()) for p, rg in zip(params, ref_clipped))
        assert grad_err < 1e-3, f"CUDA Graph grad mismatch {grad_err} on {g.canonical_key}"
    else:
        grad_err = 0.0

    # 5. Measure uncontaminated SOLO tok/s burst (~40 steps) before concurrent wave!
    _reset_slot_state(net, opt, init_weights)
    n_burst = min(steps, max(10, solo_timing_steps))
    if step0_finite:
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
    else:
        solo_tps = 0.0
        early_nan = True

    # 6. Restore exact initial weights + zero AdamW state for the real wave!
    _reset_slot_state(net, opt, init_weights)
    stream.synchronize()

    return MultiStreamSlotV4(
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
        nan_abort=early_nan,
        steps_done=n_burst if early_nan else 0,
    )


def run_wave_multistream_v4(
    wave_jobs: list[dict],
    batches_cache: dict,
    eval_cache: dict,
    device: torch.device,
    check_every: int = 50,
    solo_timing_steps: int = 40,
) -> None:
    """Execute up to K heterogeneous jobs concurrently on K private CUDA streams inside one GPU process."""
    if not wave_jobs:
        return
    steps = int(wave_jobs[0]["steps"])
    bs = int(wave_jobs[0].get("batch_size", 128))
    arena_mix = str(wave_jobs[0].get("arena_mix", "v4_extended"))
    lr_sched = make_lr_schedule_v4(steps, 1.2e-3, device)

    torch.cuda.reset_peak_memory_stats(device)
    slots: list[MultiStreamSlotV4] = []
    for job in wave_jobs:
        out_path = Path(job["path"])
        seed = int(job["seed"])
        final = bool(job["final"])
        eval_n = job.get("eval_n")
        cache_dir = Path(job.get("stream_cache_dir", out_path.parent.parent / "stream_cache"))

        bkey = (seed, steps, bs, arena_mix)
        if bkey not in batches_cache:
            mmap_arr, shash, _ = build_or_load_stream(
                cache_dir=cache_dir, seed=seed, steps=steps, batch_size=bs, arena_mix=arena_mix
            )
            batches_cache[bkey] = (
                torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long),
                shash,
            )
        batches_t, shash = batches_cache[bkey]

        ekey = (final, eval_n, arena_mix)
        if ekey not in eval_cache:
            eval_cache[ekey] = build_eval_suite_v4(final=final, n_per_task=eval_n, arena_mix=arena_mix)
        eval_suite = eval_cache[ekey]

        g_tmp = GenomeV4(**job["genome"])
        print(
            f"START {g_tmp.canonical_key} seed={seed} steps={steps} mix={arena_mix} final={final} (wave_size={len(wave_jobs)})",
            flush=True,
        )
        slots.append(
            build_multistream_slot_v4(
                job, batches_t, eval_suite, shash, lr_sched, device, solo_timing_steps=solo_timing_steps
            )
        )

    active = [s for s in slots if not s.nan_abort]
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

        if (step_idx % check_every == 0) or (step_idx == steps):
            for slot in active:
                cur_stream.wait_stream(slot.stream)
            finite_flags = torch.isfinite(torch.stack([s.loss_buf for s in active])).tolist()
            next_active: list[MultiStreamSlotV4] = []
            for slot, ok in zip(active, finite_flags):
                if not ok:
                    slot.nan_abort = True
                else:
                    next_active.append(slot)
            active = next_active

    torch.cuda.synchronize(device)
    wave_elapsed = max(1e-6, time.monotonic() - t_wave0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    B, T = int(slots[0].tokens.shape[0]), int(slots[0].tokens.shape[1])
    total_toks = sum(s.steps_done * B * T for s in slots)
    wave_agg_tps = float(total_toks / wave_elapsed)
    n_slots = len(slots)
    dev_name = torch.cuda.get_device_name(device)
    gpu_slot = os.environ.get("CUDA_VISIBLE_DEVICES", "cuda")

    for slot in slots:
        out_path = Path(slot.job["path"])
        final_loss = float(slot.loss_buf.item()) if not slot.nan_abort else float("inf")
        params_finite = (not slot.nan_abort) and math.isfinite(final_loss) and all(
            bool(torch.isfinite(p).all().item()) for p in slot.params
        )
        if not params_finite:
            row = {
                "id": slot.genome.canonical_key,
                "genome": slot.genome.__dict__,
                "canonical_spec": slot.genome.canonical_spec(),
                "arena_version": ARENA_VERSION,
                "arena_mix": slot.arena_mix,
                "seed": slot.seed,
                "steps": slot.steps,
                "batch_size": B,
                "device": dev_name,
                "gpu_slot": gpu_slot,
                "parameters": slot.param_count,
                "main_state_dim": slot.net.state_dim,
                "total_state_floats": slot.net.total_state_floats,
                "layer_widths": slot.net.layer_widths,
                "stream_hash": slot.stream_hash,
                "seconds": wave_elapsed / max(1, n_slots),
                "wave_seconds": wave_elapsed,
                "wave_streams": n_slots,
                "wave_agg_tps": wave_agg_tps,
                "tokens_per_second": 0.0,
                "peak_train_bytes": peak_bytes,
                "prefix_leak": slot.prefix_leak,
                "gradient_error": slot.grad_err,
                "telemetry": {"max_abs_psi": 999.0, "pre_clamp_exceedances": 999.0, "saturation_frac": 1.0, "bank_update_rms": []},
                "max_abs_psi": 999.0,
                "init_loss": slot.init_loss,
                "final_loss": 999.0,
                "stable": False,
                "metrics": {},
                "axes": {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0, "legacy_overall": 0.0},
                "raw_overall": 0.0,
                "final": slot.final,
            }
        else:
            metrics, telemetry = evaluate_arena_v4(slot.net, slot.eval_suite, device=device, batch_size=min(256, max(64, B)))
            assert telemetry["max_abs_psi"] <= 3.005, f"State bound violated: max|Psi|={telemetry['max_abs_psi']} on {slot.genome.canonical_key}"
            axes = score_axes_v4(metrics, arena_mix=slot.arena_mix)
            row = {
                "id": slot.genome.canonical_key,
                "genome": slot.genome.__dict__,
                "canonical_spec": slot.genome.canonical_spec(),
                "arena_version": ARENA_VERSION,
                "arena_mix": slot.arena_mix,
                "seed": slot.seed,
                "steps": slot.steps,
                "batch_size": B,
                "device": dev_name,
                "gpu_slot": gpu_slot,
                "parameters": slot.param_count,
                "main_state_dim": slot.net.state_dim,
                "total_state_floats": slot.net.total_state_floats,
                "layer_widths": slot.net.layer_widths,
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
                "final_loss": final_loss,
                "stable": True,
                "metrics": metrics,
                "axes": axes,
                "raw_overall": axes["overall"],
                "final": slot.final,
            }

        save_atomic(out_path, row)
        ax = row["axes"]
        print(
            f"DONE {slot.genome.canonical_key} | RAW={ax['overall']*100:.2f}% (LEG={ax['legacy_overall']*100:.2f}%) "
            f"(R={ax['reasoning']*100:.1f}% M={ax['memory']*100:.1f}% A={ax['adaptability']*100:.1f}%) "
            f"| P={row['parameters']:,} S={row['total_state_floats']} | solo={row['tokens_per_second']:.0f} tok/s "
            f"| wave={n_slots}x ({wave_agg_tps:.0f} agg tok/s)",
            flush=True,
        )

    del slots
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--streams", type=int, default=1, help="Concurrent CUDA-Graph streams per GPU process (1=sequential, 8-12=multi-stream wave)")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    n_streams = max(1, int(args.streams))

    # Multi-stream wave mode on CUDA for non-retime training jobs!
    if device.type == "cuda" and n_streams > 1 and jobs and not any(bool(j.get("retime_only", False)) for j in jobs):
        batches_cache: dict = {}
        eval_cache: dict = {}
        # Group by (steps, batch_size, arena_mix) preserving job order, then chunk into waves of n_streams
        grouped_jobs: dict[tuple, list[dict]] = {}
        for j in jobs:
            gkey = (int(j["steps"]), int(j.get("batch_size", 128)), str(j.get("arena_mix", "v4_extended")))
            grouped_jobs.setdefault(gkey, []).append(j)
        for g_jobs in grouped_jobs.values():
            for i in range(0, len(g_jobs), n_streams):
                run_wave_multistream_v4(g_jobs[i : i + n_streams], batches_cache, eval_cache, device=device)
        return

    cached_key = None
    batches = None
    stream_hash = ""
    eval_suite = None

    for job in jobs:
        out_path = Path(job["path"])
        g = GenomeV4(**job["genome"])
        bs = int(job.get("batch_size", 128))
        eval_n = job.get("eval_n")
        arena_mix = str(job.get("arena_mix", "v4_extended"))
        retime_only = bool(job.get("retime_only", False))
        cache_dir = Path(job.get("stream_cache_dir", out_path.parent.parent / "stream_cache"))
        key = (int(job["seed"]), int(job["steps"]), bool(job["final"]), bs, eval_n, arena_mix)
        if key != cached_key:
            mmap_arr, stream_hash, _ = build_or_load_stream(
                cache_dir=cache_dir, seed=key[0], steps=key[1], batch_size=bs, arena_mix=arena_mix
            )
            batches = torch.as_tensor(np.array(mmap_arr, copy=True), device=device, dtype=torch.long)
            eval_suite = build_eval_suite_v4(final=key[2], n_per_task=eval_n, arena_mix=arena_mix)
            cached_key = key

        tag = "RETIME" if retime_only else "START"
        print(f"{tag} {g.canonical_key} seed={key[0]} steps={key[1]} mix={arena_mix} final={key[2]}", flush=True)
        row = run_candidate_v4(g, key[0], key[1], batches, eval_suite, stream_hash, arena_mix, device, retime_only=retime_only)
        row["final"] = key[2]
        save_atomic(out_path, row)
        if retime_only:
            print(f"RETIMED {g.canonical_key} | {row['tokens_per_second']:.0f} tok/s | gpu={row['gpu_slot']}", flush=True)
        else:
            ax = row["axes"]
            print(
                f"DONE {g.canonical_key} | RAW={ax['overall']*100:.2f}% (LEG={ax['legacy_overall']*100:.2f}%) "
                f"(R={ax['reasoning']*100:.1f}% M={ax['memory']*100:.1f}% A={ax['adaptability']*100:.1f}%) "
                f"| P={row['parameters']:,} S={row['total_state_floats']} | {row['tokens_per_second']:.0f} tok/s",
                flush=True,
            )


if __name__ == "__main__":
    main()
