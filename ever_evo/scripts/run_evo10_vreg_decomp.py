"""Astra's Proposed Clean Direct-Fact Vector-Register Decomposition Diagnostic (Disposable `smoke` Worlds).

Isolates WHY direct coordinate addressing (`R[4096, 256]`) stalled at 0% BOTH in the mixed-task pilot by
decomposing addressing vs decoding on identical CLEAN single-fact direct prompts (`host_evo8_d17194ce`,
3 independent world pairs, identical distractors, unchanged facts, disabled & empty controls):

  1. `supplied_row_decoder` (disposable diagnostic outside selection):
     Supplies the verified resolved stored row (`oracle_direct_mode=True`) into `out_proj -> read_out_head`
     during training & eval. Tests whether the return decoder reliably extracts the answer when given the right row!
  2. `learned_addr_fixed_pub_decoder`:
     Fixes the value readout to the public value-bus (`cols 64:80` = cosines with tokens `0..15`, ZERO learned
     decoder weights!) so the address head gets direct un-saddled gradient! Compares:
       - `scalar_interp` (variance-matched `G in {256, 16, 1}`)
       - `hier64x64` (`G in {16, 1}`)
       - `pubkey_page_learned_off` (public content-key 64-page selector + learned 64-offset head, `G in {16, 1}`)
  3. `fully_learned_reader`:
     Trains BOTH address head AND return decoder end-to-end on the same clean direct facts (`scalar_interp`
     variance-matched `G=16/1`, `hier64x64` `G=1`, and `pubkey_page_learned_off` `G=16/1`)!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v4_worker import make_lr_schedule_v4
from evo_v9_worker import build_worker_optimizer_v9
from evo_v9_worlds import (
    ENT_LO,
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    REG_KEY_DIM,
    REL_LO,
    SEQ_LEN_V9,
    TOK_EQ,
    TOK_PAD,
    TOK_Q,
    TOK_WORLD_SEP,
    SyntheticWorld,
    _pack_seq,
    generate_synthetic_world,
)
from evo_v10_vector_register import (
    VREG_D,
    VREG_N_ROWS,
    DeviceVectorTableStore,
    Evo10VectorHostedModel,
    VectorRegisterGeneV10,
    build_empty_and_shuffled_vector_packs_v10,
    build_vector_table_from_worlds_v10,
    oracle_resolve_vreg_query_v10,
)


def _clean_single_authority_world(w: SyntheticWorld, wid: int) -> SyntheticWorld:
    """Strip conflicts into clean single-authority facts (0..15) so every queried key has exactly 1 record."""
    fmap = {k: v for k, v in w.conflicts.items() if 0 <= v < 16}
    raw = [(e, r, v, 2) for (e, r), v in sorted(fmap.items())]
    return SyntheticWorld(wid, dict(fmap), raw, dict(w.aliases), dict(fmap), dict(fmap), list(w.missing_keys))


def build_clean_direct_benchmark(base_seed: int, n_train_worlds: int = 32, steps: int = 800, batch_size: int = 128, codec: str = "vreg_v1_struct"):
    """Build balanced clean direct-fact training stream (all 32 worlds uniform) + 3 independent paired eval worlds."""
    tr_worlds = [_clean_single_authority_world(generate_synthetic_world(base_seed + wi, n_distractors=0), wi) for wi in range(n_train_worlds)]
    tr_pack = build_vector_table_from_worlds_v10(tr_worlds, codec=codec, n_distractor_rows=256, distractor_seed=base_seed + 900)

    rng = random.Random(base_seed + 77)
    batches = np.full((steps, batch_size, 8), TOK_PAD, dtype=np.int64)
    wids = np.zeros((steps, batch_size), dtype=np.int64)
    ans_pos = 5
    pool: list[int] = []
    for st in range(steps):
        for b in range(batch_size):
            if not pool:
                pool = list(range(n_train_worlds))
                rng.shuffle(pool)
            wi = pool.pop()
            w = tr_worlds[wi]
            e, r = rng.choice(list(w.facts.keys()))
            v = w.facts[(e, r)]
            batches[st, b, :6] = [TOK_WORLD_SEP, TOK_Q, e, r, TOK_EQ, v]
            wids[st, b] = wi

    # 3 independent clean paired eval worlds with identical distractors!
    eval_pairs = []
    for pi in range(3):
        prng = random.Random(base_seed + 5000 + pi * 97)
        wa_raw = _clean_single_authority_world(generate_synthetic_world(base_seed + 5001 + pi * 17, n_distractors=0), 0)
        keys_all = sorted(wa_raw.facts.keys())
        prng.shuffle(keys_all)
        half = len(keys_all) // 2
        ch_keys, un_keys = keys_all[:half], keys_all[half:]
        fa = dict(wa_raw.facts)
        fb = dict(fa)
        for k in ch_keys:
            fb[k] = (fa[k] + prng.randint(1, 15)) % 16
        wa = SyntheticWorld(0, dict(fa), [(e, r, v, 2) for (e, r), v in sorted(fa.items())], {}, dict(fa), dict(fa), [])
        wb = SyntheticWorld(1, dict(fb), [(e, r, v, 2) for (e, r), v in sorted(fb.items())], {}, dict(fb), dict(fb), [])
        pk_a = build_vector_table_from_worlds_v10([wa], codec=codec, n_distractor_rows=256, distractor_seed=base_seed + 6000 + pi)
        pk_b = build_vector_table_from_worlds_v10([wb], codec=codec, n_distractor_rows=256, distractor_seed=base_seed + 6000 + pi)
        pk_emp, _ = build_empty_and_shuffled_vector_packs_v10(pk_a, seed=base_seed + 6100 + pi)
        n_q = 64
        ch_a = np.full((n_q, 8), TOK_PAD, dtype=np.int64)
        ch_b = np.full((n_q, 8), TOK_PAD, dtype=np.int64)
        un_a = np.full((n_q, 8), TOK_PAD, dtype=np.int64)
        for i in range(n_q):
            ec, rc = ch_keys[i % len(ch_keys)]
            ch_a[i, :6] = [TOK_WORLD_SEP, TOK_Q, ec, rc, TOK_EQ, fa[(ec, rc)]]
            ch_b[i, :6] = [TOK_WORLD_SEP, TOK_Q, ec, rc, TOK_EQ, fb[(ec, rc)]]
            assert oracle_resolve_vreg_query_v10(pk_a.table[0], ec, rc, codec=codec) == fa[(ec, rc)]
            assert oracle_resolve_vreg_query_v10(pk_b.table[0], ec, rc, codec=codec) == fb[(ec, rc)]
            eu, ru = un_keys[i % len(un_keys)]
            un_a[i, :6] = [TOK_WORLD_SEP, TOK_Q, eu, ru, TOK_EQ, fa[(eu, ru)]]
        eval_pairs.append({"pack_a": pk_a, "pack_b": pk_b, "pack_empty": pk_emp, "ch_a": ch_a, "ch_b": ch_b, "un_a": un_a})

    return batches, wids, ans_pos, tr_pack, eval_pairs


class ContentKeyPageLearnedOffsetRead(nn.Module):
    """Public content-key 64-page selector + learned 64-offset head per group G (ZERO answer labels!).

    Uses ONLY the public 32-dim `(ent_key, rel_key)` key columns `R_page[w, p, 0:32]` to score the 64 pages
    via a learned 32-dim query projection `q_key(x)` (matching BSP's content geometry), and learns the
    64-way within-page offset per group `G`! Hard `nearest` gathers exact `1,024 B` (1 row per group)!
    """

    def __init__(self, in_dim: int, out_dim: int, n_groups: int = 16):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_groups = n_groups
        self.group_width = VREG_D // n_groups
        self.q_key_proj = nn.Linear(in_dim, 32, bias=True)
        self.off_head = nn.Linear(in_dim, 64 * n_groups, bias=True)
        self.log_tp = nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_to = nn.Parameter(torch.tensor(math.log(2.0)))
        self.out_proj = nn.Linear(VREG_D, out_dim, bias=True)
        self.norm = nn.RMSNorm(out_dim)
        self.register_buffer("_g_idx", torch.arange(n_groups, dtype=torch.long).unsqueeze(0), persistent=False)

    def forward_vec(self, x: torch.Tensor, vec_store: DeviceVectorTableStore, wids: torch.Tensor, lookup_mode: str = "interp", disable_reads: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if disable_reads:
            z_m = torch.zeros((B, T, VREG_D), device=x.device, dtype=torch.float32)
            return torch.zeros((B, T, self.out_dim), device=x.device, dtype=torch.float32), z_m
        xf = x.float()
        M = B * T
        W_s = int(vec_store.table.shape[0])
        G, W_cols = self.n_groups, self.group_width
        w_flat = wids.unsqueeze(1).expand(B, T).reshape(M).clamp(0, W_s - 1)

        # 1) Content-key 64-page scoring against public key cols [0:32] of page_table!
        qk = F.normalize(self.q_key_proj(xf).reshape(M, 32), dim=-1, eps=1e-6)
        pk_keys = F.normalize(vec_store.page_table[w_flat, :, :32], dim=-1, eps=1e-6)  # [M, 64, 32]
        page_sim = torch.einsum("md,mpd->mp", qk, pk_keys)  # [M, 64]
        q_off = self.off_head(xf).reshape(M, G, 64)

        if lookup_mode == "nearest":
            p_id = page_sim.argmax(dim=-1).unsqueeze(1).expand(M, G)  # [M, G]
            o_id = q_off.argmax(dim=-1)                               # [M, G]
            r_idx = (p_id * 64 + o_id).clamp(0, VREG_N_ROWS - 1)
            table_g = vec_store.table.view(W_s, VREG_N_ROWS, G, W_cols)
            m_act = table_g[w_flat.unsqueeze(1), r_idx, self._g_idx].reshape(B, T, VREG_D)
        else:
            p_prob = F.softmax(page_sim * self.log_tp.clamp(-0.5, 3.8).exp(), dim=-1)  # [M, 64]
            o_prob = F.softmax(q_off * self.log_to.clamp(-0.5, 3.8).exp(), dim=-1)     # [M, G, 64]
            top_p_prob, top_p_idx = torch.topk(p_prob, k=4, dim=-1)                    # [M, 4]
            pp_rest = p_prob.clone()
            pp_rest.scatter_(-1, top_p_idx, 0.0)
            m_rest = torch.einsum("mp,mpd->md", pp_rest, vec_store.page_table[w_flat])  # [M, 256]
            # Gather ONLY top-4 pages [M, 4, 64, 256] -> [M, 4, 64, G, W_cols]
            table_p = vec_store.table.view(W_s, 64, 64, G, W_cols)
            v_pages = table_p[w_flat.unsqueeze(1), top_p_idx]  # [M, 4, 64, G, W_cols]
            m_fine_k = torch.einsum("mkogw,mgo->mkgw", v_pages, o_prob)  # [M, 4, G, W_cols]
            m_fine = torch.einsum("mkgw,mk->mgw", m_fine_k, top_p_prob).reshape(M, VREG_D)
            m_act = (m_fine + m_rest).view(B, T, VREG_D)

        y = self.norm(self.out_proj(m_act))
        return y, m_act


def _eval_clean_pairs(forward_fn, eval_pairs: list[dict], device: torch.device, lookup_mode: str) -> dict:
    per_pair = []
    for ep in eval_pairs:
        st_a = ep["pack_a"].to_device(device)
        st_b = ep["pack_b"].to_device(device)
        st_e = ep["pack_empty"].to_device(device)
        ch_a = torch.as_tensor(ep["ch_a"], device=device, dtype=torch.long)
        ch_b = torch.as_tensor(ep["ch_b"], device=device, dtype=torch.long)
        un_a = torch.as_tensor(ep["un_a"], device=device, dtype=torch.long)
        w0 = torch.zeros((ch_a.shape[0],), device=device, dtype=torch.long)
        with torch.no_grad():
            pa = forward_fn(ch_a, st_a, w0, lookup_mode, False)[:, 5, :16].argmax(dim=-1)
            pb = forward_fn(ch_a, st_b, w0, lookup_mode, False)[:, 5, :16].argmax(dim=-1)
            pe = forward_fn(ch_a, st_e, w0, lookup_mode, False)[:, 5, :16].argmax(dim=-1)
            pd = forward_fn(ch_a, st_a, w0, lookup_mode, True)[:, 5, :16].argmax(dim=-1)
            pua = forward_fn(un_a, st_a, w0, lookup_mode, False)[:, 5, :16].argmax(dim=-1)
            pub = forward_fn(un_a, st_b, w0, lookup_mode, False)[:, 5, :16].argmax(dim=-1)
        ta, tb, tu = ch_a[:, 5], ch_b[:, 5], un_a[:, 5]
        per_pair.append({
            "world_a": float((pa == ta).float().mean().item()),
            "world_b": float((pb == tb).float().mean().item()),
            "both": float(((pa == ta) & (pb == tb)).float().mean().item()),
            "empty": float((pe == ta).float().mean().item()),
            "disabled": float((pd == ta).float().mean().item()),
            "unch_acc": 0.5 * float((pua == tu).float().mean().item() + (pub == tu).float().mean().item()),
            "unch_stab": float((pua == pub).float().mean().item()),
        })
    return {
        "both_mean": round(float(np.mean([p["both"] for p in per_pair])), 4),
        "both_std": round(float(np.std([p["both"] for p in per_pair])), 4),
        "world_a_mean": round(float(np.mean([p["world_a"] for p in per_pair])), 4),
        "unch_acc_mean": round(float(np.mean([p["unch_acc"] for p in per_pair])), 4),
        "unch_stab_mean": round(float(np.mean([p["unch_stab"] for p in per_pair])), 4),
        "empty_mean": round(float(np.mean([p["empty"] for p in per_pair])), 4),
        "disabled_mean": round(float(np.mean([p["disabled"] for p in per_pair])), 4),
        "per_pair": per_pair,
    }


def run_decomp_arm(
    arm_name: str,
    arm_kind: str,
    addr_mode: str,
    n_groups: int,
    codec: str,
    batches: np.ndarray,
    wids: np.ndarray,
    tr_dev: DeviceVectorTableStore,
    eval_pairs: list[dict],
    seed: int,
    steps: int,
    device: torch.device,
) -> dict:
    """Run one clean direct-fact decomposition arm on `host_evo8_d17194ce`."""
    torch.manual_seed(seed)
    t0 = time.monotonic()
    vg = VectorRegisterGeneV10(addr_mode=("hier64x64" if addr_mode == "hier64x64" else "scalar_interp"), n_groups=n_groups, codec=codec)
    model = Evo10VectorHostedModel("host_evo8_d17194ce", vg, seed=seed).to(device)
    ck_reader = ContentKeyPageLearnedOffsetRead(model.D_a, model.D_a, n_groups=n_groups).to(device) if addr_mode == "pubkey_page_learned_off" else None
    fixed_scale = nn.Parameter(torch.tensor(4.0, device=device)) if arm_kind == "fixed_pub_decoder" else None

    def _fwd(toks: torch.Tensor, st: DeviceVectorTableStore, wi: torch.Tensor, lmode: str, dis: bool) -> torch.Tensor:
        if addr_mode != "pubkey_page_learned_off" and arm_kind == "fully_learned":
            return model.forward_logits(toks, world_store=st, world_ids=wi, disable_reads=dis, lookup_mode=lmode)

        # Extract exact same causal window feature `h_tok` from `model`!
        B, T = toks.shape
        prev = torch.cat([torch.full((B, 1), model.bos_id, device=device, dtype=torch.long), toks[:, :-1]], dim=1)
        full_prev = torch.cat([torch.full((B, model.hist_len), model.bos_id, device=device, dtype=torch.long), prev], dim=1)
        taps = [torch.cat((F.embedding(full_prev[:, model.hist_len - k : model.hist_len - k + T], model.pub_tok_bus), model.if_tok_emb(full_prev[:, model.hist_len - k : model.hist_len - k + T]).float()), dim=-1) for k in range(model.W)]
        h_tok = model.q_tok_proj(torch.cat(taps, dim=-1).float())
        host_lg = model.host.forward_logits(toks, world_store=None, world_ids=None).float()

        if arm_kind == "supplied_row_decoder":
            # Disposable diagnostic: feed exact verified resolved row directly into `out_proj -> read_out_head`!
            m_vec = torch.zeros((B, T, VREG_D), device=device, dtype=torch.float32)
            if not dis:
                from evo_v10_vector_register import vreg_row_index_v10
                e_ids = toks[:, 2].tolist()
                r_ids = toks[:, 3].tolist()
                ridxs = torch.tensor([vreg_row_index_v10(e_ids[bi], r_ids[bi], slot=0, codec=st.codec) for bi in range(B)], device=device, dtype=torch.long)
                m_vec[:, 5, :] = st.table[wi.clamp(0, st.table.shape[0] - 1), ridxs]
            v_gate = torch.sigmoid(model.read1.val_gate(h_tok.float()))
            r_y = model.read1.norm(model.read1.out_proj(m_vec * v_gate))
            read_lg = model.res_gate * model.read_out_head(r_y)
            return host_lg + model.bus_gate * model.bus_aux_head(h_tok) + read_lg

        if addr_mode == "pubkey_page_learned_off":
            assert ck_reader is not None
            r_y, m_vec = ck_reader.forward_vec(h_tok, st, wi, lookup_mode=lmode, disable_reads=dis)
        else:
            r_y, m_vec, _ = model.read1.forward_read_rich(h_tok, st, wi, disable_reads=dis, lookup_mode=lmode)

        if arm_kind == "fixed_pub_decoder":
            # Fixed public value-bus decoder: cols 64:128 are exact PUBLIC_VAL_BASIS cosines!
            read_lg = fixed_scale * m_vec[:, :, 64:128]
        else:
            read_lg = model.res_gate * model.read_out_head(r_y)
        return host_lg + model.bus_gate * model.bus_aux_head(h_tok) + read_lg

    params = list(model.parameters())
    if ck_reader is not None:
        params += list(ck_reader.parameters())
    if fixed_scale is not None:
        params.append(fixed_scale)
    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01)
    lr_s = make_lr_schedule_v4(steps, 1.2e-3, torch.device("cpu"))

    model.train()
    if ck_reader is not None:
        ck_reader.train()
    # Note: for supplied_row_decoder, oracle injection requires eval flag only inside read1 -> pass training=False on read1 only
    if arm_kind == "supplied_row_decoder":
        model.read1.eval()

    final_loss = 999.0
    for st_i in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = float(lr_s[st_i - 1].item())
        bt = torch.as_tensor(batches[st_i - 1], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids[st_i - 1], device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        lg = _fwd(bt, tr_dev, bw, "interp", False)
        loss = F.cross_entropy(lg[:, 5, :16], bt[:, 5])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        final_loss = float(loss.item())

    model.eval()
    if ck_reader is not None:
        ck_reader.eval()
    ev_i = _eval_clean_pairs(_fwd, eval_pairs, device, "interp")
    ev_n = _eval_clean_pairs(_fwd, eval_pairs, device, "nearest")
    sec = round(time.monotonic() - t0, 2)
    print(
        f"  [{arm_name:34s}] loss={final_loss:.3f} BOTH(i/n)={100*ev_i['both_mean']:.1f}%±{100*ev_i['both_std']:.1f} / "
        f"{100*ev_n['both_mean']:.1f}%±{100*ev_n['both_std']:.1f} Unch(i)={100*ev_i['unch_acc_mean']:.1f}%/{100*ev_i['unch_stab_mean']:.1f}% "
        f"Emp={100*ev_i['empty_mean']:.1f}% Dis={100*ev_i['disabled_mean']:.1f}% ({sec}s)",
        flush=True,
    )
    return {
        "arm_name": arm_name, "arm_kind": arm_kind, "addr_mode": addr_mode, "n_groups": n_groups,
        "codec": codec, "seed": seed, "steps": steps, "final_loss": round(final_loss, 4),
        "interp": ev_i, "nearest": ev_n, "seconds": sec,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--codec", type=str, default="vreg_v1_struct", choices=("vreg_v1_struct", "vreg_v1_perm"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    print(f"[EVO10-VREG-DECOMP] device={device} codec={args.codec} steps={args.steps} seed={args.seed}", flush=True)
    batches, wids, _, tr_pack, eval_pairs = build_clean_direct_benchmark(1_310_000 + args.seed, steps=args.steps, batch_size=args.batch_size, codec=args.codec)
    tr_dev = tr_pack.to_device(device)

    arms = [
        ("1_supplied_row_decoder", "supplied_row_decoder", "scalar_interp", 16),
        ("2a_fixed_dec_scalar_G256", "fixed_pub_decoder", "scalar_interp", 256),
        ("2b_fixed_dec_scalar_G16", "fixed_pub_decoder", "scalar_interp", 16),
        ("2c_fixed_dec_scalar_G1", "fixed_pub_decoder", "scalar_interp", 1),
        ("2d_fixed_dec_hier64_G1", "fixed_pub_decoder", "hier64x64", 1),
        ("2e_fixed_dec_pubkey_page_G16", "fixed_pub_decoder", "pubkey_page_learned_off", 16),
        ("2f_fixed_dec_pubkey_page_G1", "fixed_pub_decoder", "pubkey_page_learned_off", 1),
        ("3a_full_learned_scalar_G16", "fully_learned", "scalar_interp", 16),
        ("3b_full_learned_pubkey_page_G16", "fully_learned", "pubkey_page_learned_off", 16),
        ("3c_full_learned_pubkey_page_G1", "fully_learned", "pubkey_page_learned_off", 1),
    ]
    results = []
    for name, kind, amode, g in arms:
        results.append(run_decomp_arm(name, kind, amode, g, args.codec, batches, wids, tr_dev, eval_pairs, args.seed, args.steps, device))

    payload = {"device": str(device), "codec": args.codec, "steps": args.steps, "seed": args.seed, "results": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[EVO10-VREG-DECOMP] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
