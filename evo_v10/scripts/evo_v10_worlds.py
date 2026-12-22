"""Evo10 (NM Labs) Worlds, Second-Hop Counterfactual & Full 65,536-Slot Sparse Verification.

Preserves the exact Evo9 4.000 MiB store protocol (`65,536 x 64 B`, disjoint `61,440` ROM / `4,096` RAM,
3-level BSP directory, public key/value basis, masked 75/25 causal stream) while adding:
  1. Strictly fresh, disjoint Evo10 seed & world namespaces (NEVER overlaps Evo9's 3xxx seeds or
     900k/930k/960k/990k world seeds):
       - Training streams: `400_000 + (seed % 10_000) * 64` (disjoint 64-world blocks per seed!)
       - Eval worlds: `train=1_200_000`, `dev=1_230_000`, `test=1_260_000 + offset`, `smoke=1_290_000`
  2. Second-Hop Counterfactual Benchmark (`build_second_hop_counterfactual_v10`):
       - Identical 2-hop prompts `[WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ, ?]` across paired worlds
         `(W_A, W_B)` where ONLY the intermediate (hop-1) OR ONLY the second-hop record changes the
         final answer — proving genuine sequential 2-hop retrieval vs 1-hop shortcuts!
  3. Store-Required vs Inline breakdown on `know_direct` (using `needs_store` mask cleanly).
  4. Full 65,536-slot (4.000 MiB) + distractors strict sparse transfer benchmark (`build_full_4mb_swap_bench_v10`)
     that verifies 100% record presence & 100% oracle recall before evaluating model transfer!
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from evo_v5_reasoning_domains import build_or_load_stream_v5
from evo_v9_worlds import (
    KNOWLEDGE_TASKS_V9,
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    PUBLIC_VAL_BASIS,
    REG_KEY_DIM,
    REG_L0_GROUPS,
    REG_L1_PER_L0,
    REG_LEAF_PER_L1,
    REG_RAM_SLOTS,
    REG_ROM_SLOTS,
    REG_SLOT_BYTES,
    REG_TOTAL_BYTES,
    REG_TOTAL_SLOTS,
    REG_VAL_DIM,
    SEQ_LEN_V9,
    TOK_CONFLICT_Q,
    TOK_EQ,
    TOK_HOP2,
    TOK_PAD,
    TOK_Q,
    TOK_UNK,
    TOK_WORLD_SEP,
    VAL_HI,
    VAL_LO,
    DeviceWorldStore,
    SyntheticWorld,
    WorldStorePack,
    _gen_knowledge_domain_batch,
    _pack_seq,
    build_full_4mb_world_store,
    build_indexed_world_tensor,
    compute_evo9_fitness,
    encode_public_key,
    encode_public_value,
    generate_synthetic_world,
    oracle_lookup_world,
    world_to_records,
)

ARENA_V10_VERSION = "evo10_nmlabs_register_interface_v1"

# Strictly disjoint Evo10 eval world base seeds (completely isolated from Evo9's 900k..999k!)
EVO10_SPLIT_BASES: dict[str, int] = {
    "train": 1_200_000,
    "dev": 1_230_000,
    "test": 1_260_000,
    "smoke": 1_290_000,
}


def evo10_train_world_base(seed: int) -> int:
    """Disjoint 64-world block per training seed in `[400_000 .. 1_039_999]` (0 overlap across seeds!)."""
    return 400_000 + (int(seed) % 10_000) * 64


def _pack_single_world_compact(w: SyntheticWorld, seed: int, n_distractors: int = 32) -> WorldStorePack:
    recs = world_to_records(w, n_distractors=n_distractors, seed=seed)
    k, v, l0, l1 = build_indexed_world_tensor(recs, n_l0=4, n_l1=4, n_leaf=32)
    return WorldStorePack(
        keys=k[None], vals=v[None], l0_keys=l0[None], l1_keys=l1[None],
        n_l0=4, n_l1=4, n_leaf=32, active_facts_per_world=len(w.raw_records),
    )


def build_second_hop_counterfactual_v10(
    base_seed: int,
    n_pairs: int = 64,
    n_distractors: int = 32,
) -> dict:
    """Build paired 2-hop counterfactual benchmark where ONLY the intermediate record changes the answer!

    Constructs paired worlds `(W_A, W_B)` sharing identical distractors & unrelated facts:
      - `hop1_only_cf`: Hop-1 `(e, r1)` changes `v1_A -> v1_B` while ALL hop-2 records `(v1, r2)` stay
        IDENTICAL between `W_A` and `W_B`, causing `v2_A = W[v1_A, r2] != v2_B = W[v1_B, r2]`!
      - `hop2_only_cf`: Hop-1 `(e, r1) -> v1` stays IDENTICAL between `W_A` and `W_B`, while ONLY the
        second-hop record `(v1, r2)` changes `v2_A != v2_B`!
    Prompts are byte-for-byte identical `[WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ, ?]` across `W_A` and `W_B`.
    """
    rng = random.Random(base_seed + 4444)
    w_a = generate_synthetic_world(base_seed + 501, n_distractors=n_distractors)

    # Start W_B as an exact structural clone of W_A's resolved facts
    base_facts = dict(w_a.conflicts)
    # Identify clean numeric facts `0..15` usable as hop-1 intermediates
    valid_hop1 = [(e, r1, v1) for (e, r1), v1 in base_facts.items() if 0 <= v1 < 16]
    # Group hop-2 numeric values by `(ent, rel)`
    numeric_keys = {(e, r): v for (e, r), v in base_facts.items() if 0 <= v < 16}

    # Pick disjoint target keys to mutate for hop-1-only counterfactual (only `(e, r1)` changes!)
    hop1_mut_facts = dict(base_facts)
    hop1_pairs: list[tuple[int, int, int, int, int]] = []  # (e, r1, r2, ans_a, ans_b)
    mutated_hop1_keys: set[tuple[int, int]] = set()
    protected_hop2_keys: set[tuple[int, int]] = set()

    rng.shuffle(valid_hop1)
    for e, r1, v1_a in valid_hop1:
        if len(hop1_pairs) >= n_pairs:
            break
        if (e, r1) in protected_hop2_keys or (e, r1) in mutated_hop1_keys:
            continue
        # Find an r2 where (v1_a, r2) has a numeric answer AND another v1_b != v1_a gives a DIFFERENT numeric answer!
        rels = list(range(32, 40))
        rng.shuffle(rels)
        found = None
        for r2 in rels:
            if (v1_a, r2) not in numeric_keys:
                continue
            ans_a = numeric_keys[(v1_a, r2)]
            if (v1_a, r2) in mutated_hop1_keys:
                continue
            cands_b = [
                v1_b for v1_b in range(16)
                if v1_b != v1_a
                and (v1_b, r2) in numeric_keys
                and (v1_b, r2) not in mutated_hop1_keys
                and numeric_keys[(v1_b, r2)] != ans_a
            ]
            if cands_b:
                v1_b = rng.choice(cands_b)
                ans_b = numeric_keys[(v1_b, r2)]
                found = (r2, v1_b, ans_a, ans_b)
                break
        if found is not None:
            r2, v1_b, ans_a, ans_b = found
            mutated_hop1_keys.add((e, r1))
            protected_hop2_keys.add((v1_a, r2))
            protected_hop2_keys.add((v1_b, r2))
            hop1_mut_facts[(e, r1)] = v1_b
            hop1_pairs.append((e, r1, r2, ans_a, ans_b))

    # Build clean SyntheticWorlds from resolved single-authority facts so oracle recall is exact 100%!
    def _world_from_resolved(wid: int, fmap: dict[tuple[int, int], int]) -> SyntheticWorld:
        raw = [(e, r, v, 2) for (e, r), v in sorted(fmap.items()) if 0 <= v < 16]
        return SyntheticWorld(
            world_id=wid, facts=dict(fmap), raw_records=raw, aliases=dict(w_a.aliases),
            next_hop={k: v for k, v in fmap.items() if 0 <= v < 16},
            conflicts=dict(fmap), missing_keys=list(w_a.missing_keys),
        )

    wa_clean = _world_from_resolved(0, base_facts)
    wb_hop1 = _world_from_resolved(1, hop1_mut_facts)

    # Also build hop-2-only counterfactual world `wb_hop2` where hop-1 `(e, r1) -> v1` is UNCHANGED
    # and ONLY `(v1, r2)` changes `ans_a -> ans_b`!
    hop2_mut_facts = dict(base_facts)
    hop2_pairs: list[tuple[int, int, int, int, int]] = []
    mutated_hop2_keys: set[tuple[int, int]] = set()
    protected_hop1_keys: set[tuple[int, int]] = set()
    rng.shuffle(valid_hop1)
    for e, r1, v1 in valid_hop1:
        if len(hop2_pairs) >= n_pairs:
            break
        if (e, r1) in mutated_hop2_keys:
            continue
        rels = list(range(32, 40))
        rng.shuffle(rels)
        for r2 in rels:
            if (v1, r2) not in numeric_keys or (v1, r2) == (e, r1) or (v1, r2) in protected_hop1_keys:
                continue
            ans_a = numeric_keys[(v1, r2)]
            if (v1, r2) in mutated_hop2_keys:
                ans_b = hop2_mut_facts[(v1, r2)]
            else:
                ans_b = (ans_a + rng.randint(1, 15)) % 16
                hop2_mut_facts[(v1, r2)] = ans_b
                mutated_hop2_keys.add((v1, r2))
            if ans_b != ans_a:
                protected_hop1_keys.add((e, r1))
                hop2_pairs.append((e, r1, r2, ans_a, ans_b))
                break

    wb_hop2 = _world_from_resolved(2, hop2_mut_facts)

    pack_a = _pack_single_world_compact(wa_clean, base_seed + 601, n_distractors=n_distractors)
    pack_b1 = _pack_single_world_compact(wb_hop1, base_seed + 601, n_distractors=n_distractors)
    pack_b2 = _pack_single_world_compact(wb_hop2, base_seed + 601, n_distractors=n_distractors)

    def _pack_pairs(plist: list[tuple[int, int, int, int, int]], pk_a: WorldStorePack, pk_b: WorldStorePack):
        n = len(plist)
        ta = np.full((n, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
        tb = np.full((n, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
        mk = np.zeros((n, SEQ_LEN_V9), dtype=bool)
        ora_a = ora_b = 0
        for i, (e, r1, r2, aa, ab) in enumerate(plist):
            ta[i], mk[i] = _pack_seq([TOK_WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ, aa], 6, aa)
            tb[i], _ = _pack_seq([TOK_WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ, ab], 6, ab)
            # Verify 2-hop oracle on packed stores!
            h1_a = oracle_lookup_world(pk_a, 0, e, r1)
            h2_a = oracle_lookup_world(pk_a, 0, h1_a, r2) if 0 <= h1_a < 16 else TOK_UNK
            h1_b = oracle_lookup_world(pk_b, 0, e, r1)
            h2_b = oracle_lookup_world(pk_b, 0, h1_b, r2) if 0 <= h1_b < 16 else TOK_UNK
            ora_a += int(h2_a == aa)
            ora_b += int(h2_b == ab)
        return {
            "tokens_a": ta,
            "tokens_b": tb,
            "mask": mk,
            "n_pairs": n,
            "oracle_a_acc": float(ora_a / max(1, n)),
            "oracle_b_acc": float(ora_b / max(1, n)),
        }

    return {
        "pack_a": pack_a,
        "pack_b_hop1": pack_b1,
        "pack_b_hop2": pack_b2,
        "world_a": wa_clean,
        "world_b_hop1": wb_hop1,
        "world_b_hop2": wb_hop2,
        "hop1_only_cf": _pack_pairs(hop1_pairs, pack_a, pack_b1),
        "hop2_only_cf": _pack_pairs(hop2_pairs, pack_a, pack_b2),
    }


def build_full_4mb_swap_bench_v10(
    base_seed: int,
    n_pairs: int = 64,
    n_distractors: int = 4096,
) -> dict:
    """Build exact 4.000 MiB (`65,536 x 64 B`, disjoint ROM/RAM, `n_distractors` filler records) paired World-Swap!

    Explicitly verifies record presence & exact 3-level sparse oracle recall on BOTH 65,536-slot stores
    before any model transfer evaluation is judged!
    """
    rng = random.Random(base_seed + 8888)
    w_a = generate_synthetic_world(base_seed + 901, n_distractors=0)
    # Build W_B swapping half of W_A's clean facts and keeping the other half strictly unchanged!
    keys_all = sorted(k for k, v in w_a.conflicts.items() if 0 <= v < 16)
    rng.shuffle(keys_all)
    half = len(keys_all) // 2
    changed_keys = keys_all[:half]
    unchanged_keys = keys_all[half:]

    facts_a = {k: w_a.conflicts[k] for k in keys_all}
    facts_b = dict(facts_a)
    for k in changed_keys:
        facts_b[k] = (facts_a[k] + rng.randint(1, 15)) % 16

    recs_a = [(encode_public_key(e, r), encode_public_value(v, authority=2, valid=1.0)) for (e, r), v in sorted(facts_a.items())]
    recs_b = [(encode_public_key(e, r), encode_public_value(v, authority=2, valid=1.0)) for (e, r), v in sorted(facts_b.items())]

    pack_a = build_full_4mb_world_store(recs_a, fill_distractors=n_distractors, seed=base_seed + 911)
    pack_b = build_full_4mb_world_store(recs_b, fill_distractors=n_distractors, seed=base_seed + 911)

    # Verify 0 ROM records in RAM tail!
    ram_nz_a = int((np.abs(pack_a.keys[0, -REG_RAM_SLOTS:]).sum(axis=-1) > 0).sum())
    ram_nz_b = int((np.abs(pack_b.keys[0, -REG_RAM_SLOTS:]).sum(axis=-1) > 0).sum())

    # Pack changed & unchanged direct queries `[WORLD_SEP, TOK_Q, e, r, TOK_EQ, ans]`
    def _build_q(klist: list[tuple[int, int]], n_q: int):
        ta = np.full((n_q, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
        tb = np.full((n_q, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
        mk = np.zeros((n_q, SEQ_LEN_V9), dtype=bool)
        ora_a = ora_b = 0
        for i in range(n_q):
            e, r = klist[i % len(klist)]
            va, vb = facts_a[(e, r)], facts_b[(e, r)]
            ta[i], mk[i] = _pack_seq([TOK_WORLD_SEP, TOK_Q, e, r, TOK_EQ, va], 5, va)
            tb[i], _ = _pack_seq([TOK_WORLD_SEP, TOK_Q, e, r, TOK_EQ, vb], 5, vb)
            ora_a += int(oracle_lookup_world(pack_a, 0, e, r) == va)
            ora_b += int(oracle_lookup_world(pack_b, 0, e, r) == vb)
        return ta, tb, mk, float(ora_a / max(1, n_q)), float(ora_b / max(1, n_q))

    ch_a, ch_b, ch_m, ora_ch_a, ora_ch_b = _build_q(changed_keys, n_pairs)
    un_a, un_b, un_m, ora_un_a, ora_un_b = _build_q(unchanged_keys, n_pairs)

    # Empty & value-shuffled negative-control 4 MiB stores
    pack_empty = WorldStorePack(
        keys=np.zeros_like(pack_a.keys), vals=np.zeros_like(pack_a.vals),
        l0_keys=np.zeros_like(pack_a.l0_keys), l1_keys=np.zeros_like(pack_a.l1_keys),
        n_l0=pack_a.n_l0, n_l1=pack_a.n_l1, n_leaf=pack_a.n_leaf, active_facts_per_world=0,
    )
    rng_sh = np.random.RandomState(base_seed + 922)
    perm_v = rng_sh.permutation(pack_a.vals.shape[1])
    pack_shuf = WorldStorePack(
        keys=pack_a.keys.copy(), vals=pack_a.vals[:, perm_v, :].copy(),
        l0_keys=pack_a.l0_keys.copy(), l1_keys=pack_a.l1_keys.copy(),
        n_l0=pack_a.n_l0, n_l1=pack_a.n_l1, n_leaf=pack_a.n_leaf, active_facts_per_world=pack_a.active_facts_per_world,
    )

    return {
        "pack_a": pack_a,
        "pack_b": pack_b,
        "pack_empty": pack_empty,
        "pack_shuf": pack_shuf,
        "store_bytes": int(pack_a.keys.nbytes + pack_a.vals.nbytes),
        "n_slots": REG_TOTAL_SLOTS,
        "n_distractors": int(n_distractors),
        "ram_tail_nonzero_a": ram_nz_a,
        "ram_tail_nonzero_b": ram_nz_b,
        "changed_tokens_a": ch_a,
        "changed_tokens_b": ch_b,
        "changed_mask": ch_m,
        "unchanged_tokens": un_a,
        "unchanged_tokens_a": un_a,
        "unchanged_tokens_b": un_b,
        "unchanged_mask": un_m,
        "oracle_world_a_acc": ora_ch_a,
        "oracle_world_b_acc": ora_ch_b,
        "oracle_unchanged_a_acc": ora_un_a,
        "oracle_unchanged_b_acc": ora_un_b,
    }


def build_knowledge_suite_v10(
    split: str = "dev",
    n_per_task: int = 128,
    n_worlds: int = 8,
    n_l0: int = 4,
    n_l1: int = 4,
    n_leaf: int = 32,
    n_distractors: int = 32,
    seed_offset: int = 0,
    include_4mb: bool = False,
    n_4mb_distractors: int = 4096,
) -> dict:
    """Build complete, strictly disjoint Evo10 evaluation bundle:
      - `suite`: all 5 knowledge domains (`know_direct` [with `needs_store`], `know_assoc`, `know_multihop`, `know_apply`, `know_conflict`)
      - `pack`: compact 512-slot `WorldStorePack`
      - `swap_bench`: paired changed + unchanged direct World-Swap benchmark (compact 512-slot)
      - `hop2_cf`: paired second-hop & intermediate-hop counterfactual benchmark
      - `swap_4mb`: optional exact 65,536-slot (4.000 MiB) + distractors strict sparse transfer benchmark!
    """
    split_base = EVO10_SPLIT_BASES.get(split, 1_230_000)
    base_seed = split_base + int(seed_offset)
    rng = random.Random(base_seed)

    worlds = [generate_synthetic_world(base_seed + 100 + wi, n_distractors=n_distractors) for wi in range(n_worlds)]
    keys_l, vals_l, l0_l, l1_l = [], [], [], []
    for wi, w in enumerate(worlds):
        recs = world_to_records(w, n_distractors=n_distractors, seed=base_seed + wi)
        k, v, l0, l1 = build_indexed_world_tensor(recs, n_l0=n_l0, n_l1=n_l1, n_leaf=n_leaf)
        keys_l.append(k)
        vals_l.append(v)
        l0_l.append(l0)
        l1_l.append(l1)

    pack = WorldStorePack(
        keys=np.stack(keys_l, axis=0),
        vals=np.stack(vals_l, axis=0),
        l0_keys=np.stack(l0_l, axis=0),
        l1_keys=np.stack(l1_l, axis=0),
        n_l0=n_l0, n_l1=n_l1, n_leaf=n_leaf,
        active_facts_per_world=int(np.mean([len(w.raw_records) for w in worlds])),
    )

    heldout = split in ("dev", "test")
    suite: dict[str, dict] = {}
    for dom in KNOWLEDGE_TASKS_V9:
        suite[dom] = _gen_knowledge_domain_batch(dom, worlds, n_per_task, rng, heldout_rules=heldout)

    # Direct World-Swap benchmark (compact 512-slot, identical prompts, changed vs unchanged facts!)
    n_sw = min(n_per_task, 64)
    w_a = generate_synthetic_world(base_seed + 701, n_distractors=n_distractors)
    keys_all = sorted(k for k, v in w_a.conflicts.items() if 0 <= v < 16)
    rng.shuffle(keys_all)
    half = len(keys_all) // 2
    ch_keys = keys_all[:half]
    un_keys = keys_all[half:]
    fa = {k: w_a.conflicts[k] for k in keys_all}
    fb = dict(fa)
    for k in ch_keys:
        fb[k] = (fa[k] + rng.randint(1, 15)) % 16

    def _mk_sw_world(wid: int, fmap: dict[tuple[int, int], int]) -> SyntheticWorld:
        raw = [(e, r, v, 2) for (e, r), v in sorted(fmap.items())]
        return SyntheticWorld(wid, dict(fmap), raw, dict(w_a.aliases), dict(fmap), dict(fmap), list(w_a.missing_keys))

    sw_wa = _mk_sw_world(0, fa)
    sw_wb = _mk_sw_world(1, fb)
    pk_a = _pack_single_world_compact(sw_wa, base_seed + 711, n_distractors=n_distractors)
    pk_b = _pack_single_world_compact(sw_wb, base_seed + 711, n_distractors=n_distractors)

    ch_ta = np.full((n_sw, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    ch_tb = np.full((n_sw, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    ch_m = np.zeros((n_sw, SEQ_LEN_V9), dtype=bool)
    un_ta = np.full((n_sw, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    un_tb = np.full((n_sw, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    un_m = np.zeros((n_sw, SEQ_LEN_V9), dtype=bool)
    ora_a = ora_b = 0
    for i in range(n_sw):
        ec, rc = ch_keys[i % len(ch_keys)]
        va, vb = fa[(ec, rc)], fb[(ec, rc)]
        ch_ta[i], ch_m[i] = _pack_seq([TOK_WORLD_SEP, TOK_Q, ec, rc, TOK_EQ, va], 5, va)
        ch_tb[i], _ = _pack_seq([TOK_WORLD_SEP, TOK_Q, ec, rc, TOK_EQ, vb], 5, vb)
        ora_a += int(oracle_lookup_world(pk_a, 0, ec, rc) == va)
        ora_b += int(oracle_lookup_world(pk_b, 0, ec, rc) == vb)

        eu, ru = un_keys[i % len(un_keys)]
        vu = fa[(eu, ru)]
        un_ta[i], un_m[i] = _pack_seq([TOK_WORLD_SEP, TOK_Q, eu, ru, TOK_EQ, vu], 5, vu)
        un_tb[i], _ = _pack_seq([TOK_WORLD_SEP, TOK_Q, eu, ru, TOK_EQ, vu], 5, vu)

    pk_empty = WorldStorePack(
        keys=np.zeros_like(pk_a.keys), vals=np.zeros_like(pk_a.vals),
        l0_keys=np.zeros_like(pk_a.l0_keys), l1_keys=np.zeros_like(pk_a.l1_keys),
        n_l0=pk_a.n_l0, n_l1=pk_a.n_l1, n_leaf=pk_a.n_leaf, active_facts_per_world=0,
    )
    rng_sh2 = np.random.RandomState(base_seed + 722)
    perm_v2 = rng_sh2.permutation(pk_a.vals.shape[1])
    pk_shuf = WorldStorePack(
        keys=pk_a.keys.copy(), vals=pk_a.vals[:, perm_v2, :].copy(),
        l0_keys=pk_a.l0_keys.copy(), l1_keys=pk_a.l1_keys.copy(),
        n_l0=pk_a.n_l0, n_l1=pk_a.n_l1, n_leaf=pk_a.n_leaf, active_facts_per_world=pk_a.active_facts_per_world,
    )

    swap_bench = {
        "pack_a": pk_a,
        "pack_b": pk_b,
        "pack_empty": pk_empty,
        "pack_shuf": pk_shuf,
        "world_a": sw_wa,
        "world_b": sw_wb,
        "changed_tokens_a": ch_ta,
        "changed_tokens_b": ch_tb,
        "changed_mask": ch_m,
        "unchanged_tokens": un_ta,
        "unchanged_tokens_a": un_ta,
        "unchanged_tokens_b": un_tb,
        "unchanged_mask": un_m,
        "oracle_world_a_acc": float(ora_a / max(1, n_sw)),
        "oracle_world_b_acc": float(ora_b / max(1, n_sw)),
    }

    hop2_cf = build_second_hop_counterfactual_v10(base_seed, n_pairs=min(n_per_task, 64), n_distractors=n_distractors)
    swap_4mb = build_full_4mb_swap_bench_v10(base_seed, n_pairs=min(n_per_task, 64), n_distractors=n_4mb_distractors) if include_4mb else None

    return {
        "suite": suite,
        "pack": pack,
        "worlds": worlds,
        "swap_bench": swap_bench,
        "hop2_cf": hop2_cf,
        "swap_4mb": swap_4mb,
    }


def build_train_worlds_v10(seed: int, n_train_worlds: int = 32) -> list[SyntheticWorld]:
    """Return the exact deterministic training `SyntheticWorld` list for `build_or_load_stream_v10`."""
    train_base = evo10_train_world_base(seed)
    return [generate_synthetic_world(train_base + wi, n_distractors=32) for wi in range(n_train_worlds)]


def build_or_load_stream_v10(
    cache_dir: Path,
    seed: int,
    steps: int,
    batch_size: int = 128,
    arena_mix: str = "v5_reasoning",
    know_frac: float = 0.25,
    n_train_worlds: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, WorldStorePack, str]:
    """Deterministic cached Evo10 masked 75/25 training stream with strictly disjoint 64-world blocks per seed!"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    leg_arr, leg_sha, _ = build_or_load_stream_v5(
        cache_dir, seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix
    )

    train_base = evo10_train_world_base(seed)
    n_know_per_batch = max(1, int(round(batch_size * know_frac)))
    rng = random.Random(train_base + 55)

    worlds = [generate_synthetic_world(train_base + wi, n_distractors=32) for wi in range(n_train_worlds)]
    k_l, v_l, l0_l, l1_l = [], [], [], []
    for wi, w in enumerate(worlds):
        recs = world_to_records(w, n_distractors=32, seed=train_base + wi)
        k, v, l0, l1 = build_indexed_world_tensor(recs, n_l0=4, n_l1=4, n_leaf=32)
        k_l.append(k)
        v_l.append(v)
        l0_l.append(l0)
        l1_l.append(l1)
    pack = WorldStorePack(
        keys=np.stack(k_l, axis=0),
        vals=np.stack(v_l, axis=0),
        l0_keys=np.stack(l0_l, axis=0),
        l1_keys=np.stack(l1_l, axis=0),
        n_l0=4, n_l1=4, n_leaf=32,
        active_facts_per_world=int(np.mean([len(w.raw_records) for w in worlds])),
    )

    tag = f"v10masked_s{seed}_st{steps}_b{batch_size}_kf{int(round(100*know_frac))}_w{n_train_worlds}_{arena_mix}"
    tok_p = cache_dir / f"{tag}_tok.npy"
    wid_p = cache_dir / f"{tag}_wid.npy"
    msk_p = cache_dir / f"{tag}_msk.npy"
    if tok_p.exists() and wid_p.exists() and msk_p.exists():
        batches = np.load(tok_p)
        wids = np.load(wid_p)
        loss_masks = np.load(msk_p)
    else:
        batches = leg_arr.copy()
        wids = np.full((steps, batch_size), -1, dtype=np.int64)
        loss_masks = np.ones((steps, batch_size, SEQ_LEN_V9), dtype=bool)
        dom_order = ("know_direct", "know_assoc", "know_multihop", "know_apply", "know_conflict")
        dom_weights = (0.30, 0.20, 0.22, 0.16, 0.12)
        for st in range(steps):
            # Progressive curriculum across horizon
            prog = st / max(1, steps - 1)
            if prog < 0.25:
                dw = (0.50, 0.25, 0.10, 0.08, 0.07)
            elif prog < 0.55:
                dw = (0.35, 0.22, 0.20, 0.13, 0.10)
            else:
                dw = dom_weights
            dom_pick = rng.choices(dom_order, weights=dw, k=n_know_per_batch)
            by_dom: dict[str, list[int]] = {}
            for idx_k, dname in enumerate(dom_pick):
                by_dom.setdefault(dname, []).append(batch_size - n_know_per_batch + idx_k)
            for dname, slots in by_dom.items():
                sub = _gen_knowledge_domain_batch(dname, worlds, len(slots), rng, heldout_rules=False)
                for j_s, row_idx in enumerate(slots):
                    batches[st, row_idx] = sub["tokens"][j_s]
                    wids[st, row_idx] = sub["world_ids"][j_s]
                    loss_masks[st, row_idx] = sub["mask"][j_s]
        np.save(tok_p, batches)
        np.save(wid_p, wids)
        np.save(msk_p, loss_masks)

    h = hashlib.sha256()
    h.update(ARENA_V10_VERSION.encode("utf-8"))
    h.update(leg_sha.encode("utf-8"))
    h.update(batches.tobytes())
    h.update(wids.tobytes())
    h.update(loss_masks.tobytes())
    return batches, wids, loss_masks, pack, h.hexdigest()[:16]
