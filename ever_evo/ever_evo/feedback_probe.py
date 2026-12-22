"""Concrete First Scientific Experiment: `d17194ce` Adapter-State Query Feedback Causal Intervention Probe.

Tests the exact hypothesis from Evo10's preliminary dev report (`host_evo8_d17194ce`):
  - `tok/out_res/R1`:       H2CF ~ 2/0%
  - `tok+st/out_res/R1`:    H2CF ~ 2/2%
  - `tok/rec_upd/R1`:       H2CF ~ 3/1%, direct BOTH ~ 95.3%
  - `tok+st/rec_upd/R1`:    H2CF ~ 38/41%, direct BOTH ~ 59.6%

Does the previous read's `a_state` actually steer the NEXT register address query?
This module performs surgical query-ONLY interventions on the `a_state` slice entering `q_state_proj`
while preserving host features (`softmax(host_logits)`), recurrent updates to `a_state`, and the
`read_out_head` output pathway:
  1. `intact`: unaltered `a_state` into `q_state_proj`
  2. `sham`: identity copy of `a_state` into `q_state_proj` (verifies exact `0.0` sham diff!)
  3. `zero_query_a_state`: zeros ONLY the `a_state` slice entering `q_state_proj`
  4. `shuffle_query_a_state`: shuffles ONLY the `a_state` slice across batch rows entering `q_state_proj`

Also traces which BSP records receive the highest attention weight at each token position `[0..6]`
on 2-hop prompts `[WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ, ?]`, reports per-seed effects on fresh
disposable worlds (direct paired BOTH, unchanged acc, flip rate, and BOTH hop-1 & hop-2 contrasts),
and tests whether a transplanted feedback path preserves direct retrieval!
Kept strictly distinct from historical Evo8 subgraph mining.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np
import torch

_ROOT_CANDS = (Path(__file__).resolve().parent.parent / "scripts", Path(__file__).resolve().parent / "scripts")
for _sc in _ROOT_CANDS:
    if _sc.exists() and str(_sc) not in sys.path:
        sys.path.insert(0, str(_sc))

from evo_v4_worker import make_lr_schedule_v4
from evo_v9_worker import build_worker_optimizer_v9, compute_mixed_ce_loss_v9
from evo_v9_worlds import TOK_UNK, decode_value_oracle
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
from ever_evo.db import utc_now


@contextmanager
def patch_query_a_state_only(
    model: Evo10HostedModel,
    intervention: str,
    *,
    shuffle_shift: int = 1,
) -> Iterator[None]:
    """Surgically intervene ONLY on the `a_state` input slice (`[vocab_size:]`) entering `model.q_state_proj`!

    Preserves:
      - `host_logits` softmax features (`[:, :vocab_size]`) entering `q_state_proj`
      - Recurrent updates to `a_state` (the real `a_state` evolves unaltered!)
      - The `read_out_head` output residual path!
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
            # Exact identity clone: verifies hook overhead produces 0.0 difference!
            return orig_fwd(inp.clone())
        host_part = inp[..., :vocab_size]
        a_part = inp[..., vocab_size:]
        if intervention == "zero_query_a_state":
            a_mod = torch.zeros_like(a_part)
        elif intervention == "shuffle_query_a_state":
            # Deterministic cross-batch roll so every prompt receives an unrelated episode's a_state!
            a_mod = torch.roll(a_part, shifts=int(shuffle_shift), dims=0)
        else:
            a_mod = a_part
        return orig_fwd(torch.cat((host_part, a_mod), dim=-1))

    first_lin.forward = _wrapped_fwd  # type: ignore[method-assign]
    try:
        yield
    finally:
        first_lin.forward = orig_fwd  # type: ignore[method-assign]


@torch.no_grad()
def trace_per_token_record_weights(
    model: Evo10HostedModel,
    tokens: torch.Tensor,
    world_store,
    world_ids: torch.Tensor,
    *,
    max_seq_len: int = 7,
) -> list[dict[str, Any]]:
    """Trace which BSP leaf records receive the top read weight at each token position `t in [0..max_seq_len-1]`."""
    model.eval()
    device = tokens.device
    B, T = tokens.shape
    T_tr = min(T, int(max_seq_len))
    captured_q: list[torch.Tensor] = []

    orig_read = model.read1.forward_read_rich

    def _spy(x, *args, **kwargs):
        captured_q.append(x.detach().float().clone())
        return orig_read(x, *args, **kwargs)

    model.read1.forward_read_rich = _spy  # type: ignore[method-assign]
    try:
        _ = model.forward_logits(tokens[:, :T_tr], world_store=world_store, world_ids=world_ids, force_fp32=True)
    finally:
        model.read1.forward_read_rich = orig_read  # type: ignore[method-assign]

    if not captured_q:
        return []
    # In recurrent_update mode, read1 is called once per token step t=0..T_tr-1 with x [B, D_a];
    # in output_residual mode, read1 is called once with x [B, T_tr, D_a].
    if len(captured_q) == 1 and captured_q[0].ndim == 3:
        x_seq = captured_q[0]  # [B, T_tr, D_a]
    else:
        x_seq = torch.stack([q.squeeze(1) if q.ndim == 3 else q for q in captured_q[:T_tr]], dim=1)

    r1 = model.read1
    q_all = torch.nn.functional.normalize(r1.q_proj(x_seq), dim=-1, eps=1e-6)  # [B, T_tr, 16]
    skip_p = torch.sigmoid(r1.skip_head(x_seq)).squeeze(-1)                    # [B, T_tr]

    keys_all = world_store.keys[0].float()   # [N_slots, 16]
    vals_all = world_store.vals[0].float()   # [N_slots, 16]
    occ_mask = keys_all.abs().sum(dim=-1) > 1e-4

    valid_toks = tuple(range(16)) + (TOK_UNK,)
    trace_rows: list[dict[str, Any]] = []
    for t in range(T_tr):
        # Average attention sharpness + top-1 record for prompt 0
        sims = keys_all @ q_all[0, t]  # [N_slots]
        sims_occ = sims.masked_fill(~occ_mask, -1e9)
        top_vals, top_idxs = torch.topk(sims_occ, k=min(3, int(occ_mask.sum().item()) or 1))
        top_records = []
        for sv, si in zip(top_vals.tolist(), top_idxs.tolist()):
            dec_tok, dec_sc = decode_value_oracle(vals_all[si].cpu().numpy(), valid_toks)
            top_records.append({
                "slot": int(si),
                "cosine": round(float(sv), 4),
                "decoded_val": int(dec_tok),
                "decode_score": round(float(dec_sc), 3),
            })
        trace_rows.append({
            "pos": int(t),
            "prompt0_tok": int(tokens[0, t].item()),
            "mean_read_prob": round(float(skip_p[:, t].mean().item()), 4),
            "top_records_prompt0": top_records,
        })
    return trace_rows


def _eval_model_under_intervention(
    model: Evo10HostedModel,
    eval_bundle: dict[str, Any],
    device: torch.device,
    intervention: str,
) -> dict[str, Any]:
    with patch_query_a_state_only(model, intervention):
        swap_pairs = [eval_world_swap_extended_v10(model, sp, device) for sp in eval_bundle["swap_bench_pairs"]]
        swap_canon = canonicalize_world_swap_probe_v10(swap_pairs, expected_n=EXPECTED_SWAP_PAIRS_V10)
        hop2 = eval_second_hop_counterfactual_v10(model, eval_bundle["hop2_cf"], device)
        trace_h2 = trace_per_token_record_weights(
            model,
            torch.as_tensor(eval_bundle["hop2_cf"]["hop1_only_cf"]["tokens_a"][:8], device=device, dtype=torch.long),
            eval_bundle["hop2_cf"]["pack_a"].to_device(device),
            torch.zeros((8,), device=device, dtype=torch.long),
        )
    return {
        "intervention": intervention,
        "direct_both_3pair": swap_canon["both_correct_frac"],
        "direct_unchanged_acc_3pair": swap_canon["unchanged_acc_mean"],
        "direct_unchanged_flip_rate_3pair": swap_canon["unchanged_incorrect_flip_rate"],
        "hop1_cf_both": hop2["hop1_only_cf"]["both_correct_frac"],
        "hop1_cf_follow_swap": hop2["hop1_only_cf"]["follow_swap_frac"],
        "hop2_cf_both": hop2["hop2_only_cf"]["both_correct_frac"],
        "hop2_cf_follow_swap": hop2["hop2_only_cf"]["follow_swap_frac"],
        "hop2_token_weight_trace": trace_h2,
    }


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
    world_seed_offset: int = 77000,
    device_str: str = "cpu",
    stream_cache_dir: Path | None = None,
    include_transplant_host: str | None = "host_evo8_7c608ee3",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run the disposable dev replay testing whether previous-read `a_state` steers the next address!

    Compares:
      - `host_evo8_d17194ce` with `tok+st/rec_upd/R1` under (`intact`, `sham`, `zero_query_a_state`, `shuffle_query_a_state`)
      - `host_evo8_d17194ce` with `tok/rec_upd/R1` baseline (tests direct retrieval vs multi-hop trade-off)
      - Optional transplanted feedback path on an unrelated host (e.g. `host_evo8_7c608ee3`) to test
        whether the feedback path preserves direct retrieval!
    """
    t0 = time.monotonic()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    import tempfile, shutil
    owned_tmp = stream_cache_dir is None
    cache_d = Path(tempfile.mkdtemp(prefix="ever_evo_fb_")) if stream_cache_dir is None else Path(stream_cache_dir)
    cache_d.mkdir(parents=True, exist_ok=True)

    iface_fb = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update", n_reads=1, query_window=4, adapter_dim=128)
    iface_tok = RegisterInterfaceGeneV10(query_source="recent_tokens", return_path="recurrent_update", n_reads=1, query_window=4, adapter_dim=128)

    try:
        per_seed: list[dict[str, Any]] = []
        for idx_s, sd in enumerate(seeds):
            # Strictly fresh disposable worlds per seed (never overlapping training worlds!)
            eb_fresh = build_knowledge_suite_v10(split=split, n_per_task=max(16, int(eval_n)), seed_offset=int(world_seed_offset) + idx_s * 101)
            m_fb = _train_evo10_host_quick("host_evo8_d17194ce", iface_fb, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
            interventions = {
                iv: _eval_model_under_intervention(m_fb, eb_fresh, device, iv)
                for iv in ("intact", "sham", "zero_query_a_state", "shuffle_query_a_state")
            }
            # Verify sham intervention is bit-exact identical to intact!
            sham_diff_h1 = abs(interventions["intact"]["hop1_cf_both"] - interventions["sham"]["hop1_cf_both"])
            sham_diff_dir = abs(interventions["intact"]["direct_both_3pair"] - interventions["sham"]["direct_both_3pair"])

            m_tok = _train_evo10_host_quick("host_evo8_d17194ce", iface_tok, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
            tok_base = _eval_model_under_intervention(m_tok, eb_fresh, device, "intact")

            transplant_res = None
            if include_transplant_host:
                m_tr = _train_evo10_host_quick(include_transplant_host, iface_fb, seed=sd, steps=steps, batch_size=batch_size, stream_cache_dir=cache_d, device=device)
                transplant_res = {
                    "host_id": include_transplant_host,
                    "intact": _eval_model_under_intervention(m_tr, eb_fresh, device, "intact"),
                    "zero_query_a_state": _eval_model_under_intervention(m_tr, eb_fresh, device, "zero_query_a_state"),
                }

            per_seed.append({
                "seed": int(sd),
                "world_seed_offset": int(world_seed_offset) + idx_s * 101,
                "d17194ce_tokst_rec_upd_interventions": interventions,
                "sham_sanity_exact_zero": bool(sham_diff_h1 == 0.0 and sham_diff_dir == 0.0),
                "d17194ce_tok_rec_upd_baseline": tok_base,
                "transplant_feedback_check": transplant_res,
            })

        report = {
            "experiment_kind": "evo10_adapter_state_query_feedback_probe_v1",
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
