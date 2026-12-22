"""Evo9 External 4 MiB Register Specification & 5 Interchangeable Synthetic Knowledge Worlds.

Implements NM Labs' Evo9 external-knowledge arena alongside Evo8's 19-task legacy suite:
  - Exact 4 MiB Toy Register (`4,194,304` bytes = `65,536` slots x `64` bytes/slot):
      * Each slot stores `(key_sig[16] fp16, val_payload[16] fp16) = 32 fp16 = 64 bytes`.
      * Explicitly split into:
          - Replaceable Read-Only World Knowledge (`ROM`): `61,440` slots (`3,932,160` bytes = `3.75 MiB`)
          - Resettable Writable Scratch Space (`RAM`):      `4,096` slots (`262,144` bytes = `0.25 MiB`)
      * Sparse 3-level B-Tree / IVF directory (`64` root x `32` L1 x `32` leaf = `65,536` slots;
        index metadata = `64*32 + 2048*32 = 67,584` bytes = `66 KiB`, `< 1.6%` of 4 MiB).
      * NEVER scans all 65,536 addresses and NEVER copies 4 MiB per batch item per step:
          - World ROM is shared read-only per world ID.
          - Per-episode writable scratch is a tiny `16`-slot causal sparse buffer (`~1 KiB`/seq)
            with strict read-after-write (`t' < t`) semantics overriding ROM on matching keys.
  - 5 Interchangeable Knowledge Domains (exact agreed 25% fitness allocation):
      1. `know_direct`   (4%): direct factual retrieval + ~25% prompt-only cases (conditional skip!)
      2. `know_assoc`    (4%): alias resolution + indirect associative retrieval
      3. `know_multihop` (7%): 2-hop / 3-hop chained retrieval (hop-1 value -> hop-2 key!)
      4. `know_apply`    (6%): retrieve facts + compute unseen consequence / held-out rule exception
      5. `know_conflict` (4%): missing facts (`TOK_UNK`) + unambiguous authority-precedence conflict rule
  - Decisive Interchangeable-World Swap Test:
      * Freezes weights, resets recurrent & scratch state identically, holds prompt fixed, swaps ONLY
        the external store between paired worlds (W_A, W_B), plus unchanged-fact stability controls,
        empty-store, shuffled-binding, disabled-read, and oracle-lookup generator validation!
  - Agreed Evo9 Fitness Formula:
      Q = 0.35*R + 0.20*M + 0.20*A + 0.04*direct + 0.04*assoc + 0.07*multihop + 0.06*apply + 0.04*conflict
      fitness = Q + clip(0.01 * log2(max(1, v) / 250000), -0.04, +0.015)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from evo_v5_reasoning_domains import (
    ARENA_V5_VERSION,
    AXES_V5,
    build_eval_suite_v5,
    build_or_load_stream_v5,
    score_axes_v5,
)

# ---------------------------------------------------------------------------
# Exact 4 MiB Register Constants & Public Conventions (Zero Leakage!)
# ---------------------------------------------------------------------------
ARENA_V9_VERSION = "evo9_nmlabs_worlds_v2_audited"

REG_TOTAL_SLOTS = 65_536
REG_ROM_SLOTS = 61_440      # 3,932,160 bytes (3.75 MiB) replaceable world knowledge
REG_RAM_SLOTS = 4_096       # 262,144 bytes (0.25 MiB) resettable writable scratch
REG_KEY_DIM = 16            # fp16 -> 32 bytes
REG_VAL_DIM = 16            # fp16 -> 32 bytes
REG_SLOT_FLOATS = REG_KEY_DIM + REG_VAL_DIM  # 32 fp16
REG_SLOT_BYTES = REG_SLOT_FLOATS * 2         # 64 bytes exact
REG_TOTAL_BYTES = REG_TOTAL_SLOTS * REG_SLOT_BYTES  # 4,194,304 bytes = 4.000 MiB exact

# 3-Level Sparse Directory Geometry: 64 * 32 * 32 = 65,536 leaf slots
REG_L0_GROUPS = 64
REG_L1_PER_L0 = 32
REG_LEAF_PER_L1 = 32
REG_INDEX_BYTES = (REG_L0_GROUPS + REG_L0_GROUPS * REG_L1_PER_L0) * REG_KEY_DIM * 2  # 67,584 bytes

# Active per-episode sparse scratch capacity (O(1) memory per sequence, ZERO 4 MiB copy!)
SCRATCH_ACTIVE_SLOTS = 16

# Public vocabulary tokens (0..63, compatible with Evo4-Evo8!)
# Entities/values live in 0..31; relations in 32..47; public structural markers in 48..63:
ENT_LO, ENT_HI = 0, 32        # 32 entity tokens
VAL_LO, VAL_HI = 0, 16        # 16 balanced value tokens (0..15)
REL_LO, REL_HI = 32, 48       # 16 relation tokens (32..47)

TOK_FACT = 48        # inline prompt fact marker (for prompt-solvable cases!)
TOK_ALIAS = 49       # alias definition marker: ALIAS a b
TOK_HOP2 = 50        # 2-hop query marker
TOK_HOP3 = 51        # 3-hop query marker
TOK_APPLY_ADD = 52   # (v1 + v2) mod 16
TOK_APPLY_SUB = 53   # (v1 - v2) mod 16
TOK_APPLY_MAX = 54   # max(v1, v2)
TOK_APPLY_XOR = 55   # (v1 ^ v2) & 15  (held-out unfamiliar rule in dev/test!)
TOK_CONFLICT_Q = 56  # conflict / unknown query marker
TOK_Q = 58           # direct query marker
TOK_EQ = 59          # answer separator -> NEXT token is exact target!
TOK_UNK = 60         # EXPLICIT UNKNOWN ANSWER TOKEN (used for missing or tied-authority conflicts)
TOK_PAD = 61
TOK_WORLD_SEP = 62   # episode boundary marker (NEVER leaks world ID or seed!)

KNOWLEDGE_TASKS_V9: tuple[str, ...] = (
    "know_direct",
    "know_assoc",
    "know_multihop",
    "know_apply",
    "know_conflict",
)

# Exact agreed Evo9 fitness weights (sum == 1.0000!)
FITNESS_WEIGHTS_V9: dict[str, float] = {
    "reasoning": 0.35,
    "memory": 0.20,
    "adaptability": 0.20,
    "know_direct": 0.04,
    "know_assoc": 0.04,
    "know_multihop": 0.07,
    "know_apply": 0.06,
    "know_conflict": 0.04,
}
assert abs(sum(FITNESS_WEIGHTS_V9.values()) - 1.0) < 1e-9

SPEED_TARGET_TPS_V9 = 250_000.0
SPEED_LOG_SLOPE_V9 = 0.01
SPEED_PENALTY_LO_V9 = -0.04
SPEED_BONUS_HI_V9 = 0.015


def compute_evo9_fitness(
    legacy_axes: dict[str, float],
    know_task_acc: dict[str, float],
    solo_tps: float,
) -> dict[str, float]:
    """Compute exact NM Labs Evo9 weighted quality Q, soft-speed-adjusted fitness, and legacy Evo8 score."""
    r = float(legacy_axes.get("reasoning", 0.0))
    m = float(legacy_axes.get("memory", 0.0))
    a = float(legacy_axes.get("adaptability", 0.0))
    kd = float(know_task_acc.get("know_direct", 0.0))
    ka = float(know_task_acc.get("know_assoc", 0.0))
    km = float(know_task_acc.get("know_multihop", 0.0))
    kp = float(know_task_acc.get("know_apply", 0.0))
    kc = float(know_task_acc.get("know_conflict", 0.0))

    q = (
        0.35 * r
        + 0.20 * m
        + 0.20 * a
        + 0.04 * kd
        + 0.04 * ka
        + 0.07 * km
        + 0.06 * kp
        + 0.04 * kc
    )
    know_mean = (0.04 * kd + 0.04 * ka + 0.07 * km + 0.06 * kp + 0.04 * kc) / 0.25
    legacy_ovr = (r + m + a) / 3.0

    v = max(1.0, float(solo_tps))
    speed_adj = max(SPEED_PENALTY_LO_V9, min(SPEED_BONUS_HI_V9, SPEED_LOG_SLOPE_V9 * math.log2(v / SPEED_TARGET_TPS_V9)))
    fitness = q + speed_adj

    return {
        "quality_q": float(q),
        "fitness": float(fitness),
        "speed_adj": float(speed_adj),
        "evo8_legacy_overall": float(legacy_ovr),
        "knowledge_weighted": float(know_mean),
        "knowledge_mean": float(know_mean),
        "reasoning": r,
        "memory": m,
        "adaptability": a,
        "know_direct": kd,
        "know_assoc": ka,
        "know_multihop": km,
        "know_apply": kp,
        "know_conflict": kc,
        "evo5_new_mean": float(legacy_axes.get("evo5_new_mean", 0.0)),
    }


# ---------------------------------------------------------------------------
# Public Deterministic Key/Value Basis (Fixed Across ALL Worlds — Zero Leakage!)
# ---------------------------------------------------------------------------
def _make_public_basis(n_rows: int, dim: int, seed: int) -> np.ndarray:
    """Fixed deterministic unit-norm quasi-orthogonal public encoding table (like ASCII/UTF-8)."""
    rng = np.random.RandomState(seed)
    mat = rng.randn(n_rows, dim).astype(np.float32)
    mat /= np.maximum(1e-6, np.linalg.norm(mat, axis=-1, keepdims=True))
    return mat


PUBLIC_ENT_KEY_BASIS = _make_public_basis(64, REG_KEY_DIM, seed=900101)
PUBLIC_REL_KEY_BASIS = _make_public_basis(64, REG_KEY_DIM, seed=900102)
PUBLIC_VAL_BASIS = _make_public_basis(64, REG_VAL_DIM, seed=900103)
PUBLIC_AUTH_BASIS = _make_public_basis(8, REG_VAL_DIM, seed=900104)


def encode_public_key(ent_tok: int, rel_tok: int) -> np.ndarray:
    """Public deterministic 16-dim unit key vector for (entity, relation). Identical in every world."""
    v = PUBLIC_ENT_KEY_BASIS[int(ent_tok) % 64] + 0.85 * PUBLIC_REL_KEY_BASIS[int(rel_tok) % 64]
    n = float(np.linalg.norm(v))
    return (v / max(1e-6, n)).astype(np.float32)


def encode_public_value(val_tok: int, authority: int = 1, valid: float = 1.0) -> np.ndarray:
    """Public deterministic 16-dim payload encoding value token + provenance authority."""
    v = float(valid) * (PUBLIC_VAL_BASIS[int(val_tok) % 64] + 0.30 * PUBLIC_AUTH_BASIS[int(authority) % 8])
    return v.astype(np.float32)


def decode_value_oracle(val_vec: np.ndarray, valid_tokens: tuple[int, ...]) -> tuple[int, float]:
    """Simple public oracle decoder (validates that the store encoding is cleanly decodable!)."""
    norm_v = float(np.linalg.norm(val_vec))
    if norm_v < 0.25:
        return TOK_UNK, 0.0
    sims = PUBLIC_VAL_BASIS[list(valid_tokens)] @ val_vec.astype(np.float32)
    idx = int(np.argmax(sims))
    return int(valid_tokens[idx]), float(sims[idx])


# ---------------------------------------------------------------------------
# Sparse 3-Level Indexed 4 MiB Register Bank (Zero Dense 65k Scan!)
# ---------------------------------------------------------------------------
@dataclass
class WorldStorePack:
    """Batched replaceable read-only external worlds with sparse 3-level B-Tree/IVF directory.

    Full 4 MiB hardware layout (`full_4mb=True`) allocates exact `65,536 x 32 fp16 = 4,194,304 B`
    per world (`64 x 32 x 32` tree). Active training/eval packs can also use a compact active
    tree geometry (`n_l0 x n_l1 x n_leaf`) while keeping identical sparse indexing semantics and
    explicitly logging both `logical_bytes` (4,194,304 B) and `active_bytes`.
    """
    keys: np.ndarray        # [W, N_slots, 16] float16
    vals: np.ndarray        # [W, N_slots, 16] float16
    l0_keys: np.ndarray     # [W, n_l0, 16] float16 (coarse super-page centroids)
    l1_keys: np.ndarray     # [W, n_l0, n_l1, 16] float16 (sub-page centroids)
    n_l0: int
    n_l1: int
    n_leaf: int
    active_facts_per_world: int
    logical_bytes: int = REG_TOTAL_BYTES
    rom_bytes: int = REG_ROM_SLOTS * REG_SLOT_BYTES
    ram_bytes: int = REG_RAM_SLOTS * REG_SLOT_BYTES

    @property
    def n_worlds(self) -> int:
        return int(self.keys.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.keys.shape[1])

    @property
    def active_bytes(self) -> int:
        return int(self.n_slots * REG_SLOT_BYTES)

    @property
    def index_bytes(self) -> int:
        return int((self.n_l0 + self.n_l0 * self.n_l1) * REG_KEY_DIM * 2)

    def to_device(self, device: torch.device) -> "DeviceWorldStore":
        # Preserve exact FP16 10-bit mantissa on CUDA (matches exact 4.000 MiB store spec without bf16 key quantization!)
        dt = torch.float16 if device.type == "cuda" else torch.float32
        return DeviceWorldStore(
            keys=torch.as_tensor(self.keys, device=device, dtype=dt),
            vals=torch.as_tensor(self.vals, device=device, dtype=dt),
            l0_keys=torch.as_tensor(self.l0_keys, device=device, dtype=dt),
            l1_keys=torch.as_tensor(self.l1_keys, device=device, dtype=dt),
            n_l0=self.n_l0,
            n_l1=self.n_l1,
            n_leaf=self.n_leaf,
            active_bytes=self.active_bytes,
            logical_bytes=self.logical_bytes,
            index_bytes=self.index_bytes,
        )


@dataclass
class DeviceWorldStore:
    keys: torch.Tensor      # [W, N_slots, 16]
    vals: torch.Tensor      # [W, N_slots, 16]
    l0_keys: torch.Tensor   # [W, n_l0, 16]
    l1_keys: torch.Tensor   # [W, n_l0, n_l1, 16]
    n_l0: int
    n_l1: int
    n_leaf: int
    active_bytes: int
    logical_bytes: int
    index_bytes: int


def build_indexed_world_tensor(
    records: list[tuple[np.ndarray, np.ndarray]],
    n_l0: int = 4,
    n_l1: int = 4,
    n_leaf: int = 32,
    rng: random.Random | None = None,
    rom_l0_limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Place `(key_16, val_16)` records into a 3-level Binary Space Partitioning (BSP) sparse B-Tree!

    Level 0 routes on the sign bits of `k[0 : b0]` (`n_l0 = 2^b0`), Level 1 routes on `k[b0 : b0+b1]`
    (`n_l1 = 2^b1`), and Leaf stores exact 16-D `(k, v)` slots. When `rom_l0_limit` is set (e.g.
    `60` for the 4 MiB store where `60*32*32 = 61,440` ROM slots and `4*32*32 = 4,096` RAM slots),
    ROM records are strictly confined to `g0 < rom_l0_limit`, leaving the RAM tail 100% disjoint!
    """
    n_slots = n_l0 * n_l1 * n_leaf
    keys = np.zeros((n_slots, REG_KEY_DIM), dtype=np.float32)
    vals = np.zeros((n_slots, REG_VAL_DIM), dtype=np.float32)

    b0 = int(round(math.log2(max(2, n_l0))))
    b1 = int(round(math.log2(max(2, n_l1))))
    assert (1 << b0) == n_l0 and (1 << b1) == n_l1 and (b0 + b1) <= REG_KEY_DIM
    max_g0 = n_l0 if rom_l0_limit is None else max(1, min(n_l0, int(rom_l0_limit)))

    c0_ref = np.zeros((n_l0, REG_KEY_DIM), dtype=np.float32)
    for g0 in range(n_l0):
        for j in range(b0):
            c0_ref[g0, j] = 1.0 if ((g0 >> j) & 1) else -1.0
        c0_ref[g0] /= math.sqrt(float(b0))

    c1_ref = np.zeros((n_l1, REG_KEY_DIM), dtype=np.float32)
    for g1 in range(n_l1):
        for j in range(b1):
            c1_ref[g1, b0 + j] = 1.0 if ((g1 >> j) & 1) else -1.0
        c1_ref[g1] /= math.sqrt(float(b1))

    bucket_fill = np.zeros((n_l0, n_l1), dtype=np.int32)
    for k_vec, v_vec in records:
        kf = k_vec.astype(np.float32)
        vf = v_vec.astype(np.float32)
        g0_exact = sum((1 << j) for j in range(b0) if kf[j] >= 0.0)
        if g0_exact >= max_g0:
            g0_exact = int(np.argmax(c0_ref[:max_g0] @ kf))
        g1_exact = sum((1 << j) for j in range(b1) if kf[b0 + j] >= 0.0)
        if int(bucket_fill[g0_exact, g1_exact]) < n_leaf:
            pos = int(bucket_fill[g0_exact, g1_exact])
            flat = (g0_exact * n_l1 + g1_exact) * n_leaf + pos
            keys[flat] = kf
            vals[flat] = vf
            bucket_fill[g0_exact, g1_exact] = pos + 1
        else:
            # Nearest-bucket linear fallback strictly within ROM super-pages `[0 .. max_g0-1]`
            order0 = np.argsort(-(c0_ref[:max_g0] @ kf))
            order1 = np.argsort(-(c1_ref @ kf))
            placed = False
            for g0 in order0:
                for g1 in order1:
                    pos = int(bucket_fill[g0, g1])
                    if pos < n_leaf:
                        flat = (int(g0) * n_l1 + int(g1)) * n_leaf + pos
                        keys[flat] = kf
                        vals[flat] = vf
                        bucket_fill[g0, g1] = pos + 1
                        placed = True
                        break
                if placed:
                    break

    k_3d = keys.reshape(n_l0, n_l1, n_leaf, REG_KEY_DIM)
    occ = (np.linalg.norm(k_3d, axis=-1, keepdims=True) > 1e-4).astype(np.float32)

    l1_cnt = occ.sum(axis=2)           # [n_l0, n_l1, 1]
    l0_cnt = (l1_cnt > 0).sum(axis=1)  # [n_l0, 1]
    c1_b = np.broadcast_to(c1_ref[None, :, :], (n_l0, n_l1, REG_KEY_DIM))
    l1_keys = np.where(l1_cnt > 0, c1_b, 0.0).astype(np.float32)
    l0_keys = np.where(l0_cnt > 0, c0_ref, 0.0).astype(np.float32)

    return (
        keys.astype(np.float16),
        vals.astype(np.float16),
        l0_keys.astype(np.float16),
        l1_keys.astype(np.float16),
    )


def build_full_4mb_world_store(
    records: list[tuple[np.ndarray, np.ndarray]],
    fill_distractors: int = 0,
    seed: int = 9001,
) -> WorldStorePack:
    """Instantiate an EXACT 4.000 MiB (`65,536 x 64 B = 4,194,304 B`) world store with disjoint ROM/RAM!
    ROM records occupy strictly super-pages `0..59` (`61,440` slots = `3.75 MiB`); the final `4,096` slots
    (`super-pages 60..63`, `0.25 MiB`) remain physically reserved for RAM with 0 ROM records."""
    recs = list(records)
    if fill_distractors > 0:
        rng = np.random.RandomState(seed)
        for _ in range(min(fill_distractors, REG_ROM_SLOTS - len(recs))):
            rk = rng.randn(REG_KEY_DIM).astype(np.float32)
            rk /= max(1e-6, float(np.linalg.norm(rk)))
            rv = rng.randn(REG_VAL_DIM).astype(np.float32) * 0.25
            recs.append((rk, rv))
    rom_l0_groups = REG_ROM_SLOTS // (REG_L1_PER_L0 * REG_LEAF_PER_L1)  # exact 60 super-pages!
    k, v, l0, l1 = build_indexed_world_tensor(
        recs, n_l0=REG_L0_GROUPS, n_l1=REG_L1_PER_L0, n_leaf=REG_LEAF_PER_L1,
        rom_l0_limit=rom_l0_groups,
    )
    return WorldStorePack(
        keys=k[None], vals=v[None], l0_keys=l0[None], l1_keys=l1[None],
        n_l0=REG_L0_GROUPS, n_l1=REG_L1_PER_L0, n_leaf=REG_LEAF_PER_L1,
        active_facts_per_world=len(records),
    )


# ---------------------------------------------------------------------------
# Deterministic Synthetic World Generator (Facts, Aliases, Rules, Conflicts)
# ---------------------------------------------------------------------------
@dataclass
class SyntheticWorld:
    world_id: int
    facts: dict[tuple[int, int], int]                  # (ent, rel) -> canonical answer value (0..15)
    raw_records: list[tuple[int, int, int, int]]       # (ent, rel, val, authority)
    aliases: dict[int, int]                            # alias_ent -> canonical_ent
    next_hop: dict[tuple[int, int], int]               # (ent, rel) -> next_ent (0..31) for multihop
    conflicts: dict[tuple[int, int], int]              # (ent, rel) -> resolved val or TOK_UNK
    missing_keys: list[tuple[int, int]]                # explicitly absent (ent, rel) -> TOK_UNK


def generate_synthetic_world(
    world_seed: int,
    n_entities: int = 24,
    n_rels: int = 8,
    n_distractors: int = 64,
) -> SyntheticWorld:
    """Deterministically generate one self-contained interchangeable world with balanced answers."""
    rng = random.Random(world_seed)
    ents = list(range(ENT_LO, ENT_LO + min(32, n_entities)))
    rels = list(range(REL_LO, REL_LO + min(16, n_rels)))

    facts: dict[tuple[int, int], int] = {}
    next_hop: dict[tuple[int, int], int] = {}
    raw_records: list[tuple[int, int, int, int]] = []

    # 1. Core entity-relation facts (balanced across 0..15 values)
    for e in ents:
        for r in rels:
            # Leave ~15% intentionally missing for `know_conflict` abstention queries!
            if rng.random() < 0.15:
                continue
            val = rng.randrange(VAL_LO, VAL_HI)
            facts[(e, r)] = val
            raw_records.append((e, r, val, 1))

    # 2. Aliases (half of entities have an alias entity pointing to them via relation REL_HI-1)
    aliases: dict[int, int] = {}
    alias_rel = REL_HI - 1  # relation 47 = ALIAS_OF
    perm_e = list(ents)
    rng.shuffle(perm_e)
    for i in range(0, len(perm_e) - 1, 2):
        a_e, tgt_e = perm_e[i], perm_e[i + 1]
        aliases[a_e] = tgt_e
        raw_records.append((a_e, alias_rel, tgt_e % 16, 1))

    # 3. Missing keys and explicit provenance conflicts (unambiguous authority rule!)
    missing_keys: list[tuple[int, int]] = []
    conflicts: dict[tuple[int, int], int] = {}
    for e in ents:
        for r in rels:
            if (e, r) not in facts:
                missing_keys.append((e, r))
                conflicts[(e, r)] = TOK_UNK

    # Inject controlled conflicts on ~20% of existing facts
    existing_keys = list(facts.keys())
    rng.shuffle(existing_keys)
    override_keys: set[tuple[int, int]] = set()
    for e, r in existing_keys[: max(4, len(existing_keys) // 5)]:
        v1 = facts[(e, r)]
        v2 = (v1 + rng.randint(1, 15)) % 16
        if rng.random() < 0.5:
            # Higher authority overrides cleanly (auth=2 beats auth=1 -> unambiguous answer v2!)
            raw_records.append((e, r, v2, 2))
            facts[(e, r)] = v2
            conflicts[(e, r)] = v2
            override_keys.add((e, r))
        else:
            # Equal authority contradiction (auth=1 vs auth=1 with v1 != v2 -> unambiguous TOK_UNK!)
            raw_records.append((e, r, v2, 1))
            conflicts[(e, r)] = TOK_UNK

    # Add non-conflicting clean facts to conflicts map
    for e, r in existing_keys[max(4, len(existing_keys) // 5) :]:
        conflicts[(e, r)] = facts[(e, r)]

    # 4. Derive `next_hop` STRICTLY AFTER authority overrides & tie conflicts!
    # Guarantees 100.0% consistency with independently decoding every hop from the packed public store!
    for e in ents:
        for r in rels[:4]:
            resolved = conflicts.get((e, r), TOK_UNK)
            if resolved != TOK_UNK and (VAL_LO <= resolved < VAL_HI):
                next_hop[(e, r)] = resolved

    return SyntheticWorld(
        world_id=world_seed,
        facts=facts,
        raw_records=raw_records,
        aliases=aliases,
        next_hop=next_hop,
        conflicts=conflicts,
        missing_keys=missing_keys,
    )


def world_to_records(world: SyntheticWorld, n_distractors: int = 64, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert a SyntheticWorld into public `(key_16, val_16)` records for the external register."""
    # Aggregate records per (e, r) using the public provenance-merging rule (higher auth wins; equal conflict -> TOK_UNK)
    by_kr: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for e, r, v, auth in world.raw_records:
        by_kr.setdefault((e, r), []).append((v, auth))

    recs: list[tuple[np.ndarray, np.ndarray]] = []
    for (e, r), entries in sorted(by_kr.items()):
        max_a = max(a for _, a in entries)
        top_vals = sorted({v for v, a in entries if a == max_a})
        if len(top_vals) == 1:
            recs.append((encode_public_key(e, r), encode_public_value(top_vals[0], authority=max_a, valid=1.0)))
        else:
            # Tied-authority conflict stored transparently with TOK_UNK marker!
            recs.append((encode_public_key(e, r), encode_public_value(TOK_UNK, authority=max_a, valid=1.0)))

    # Add distractor records on unused high relation keys so the store is realistically populated
    if n_distractors > 0:
        rng = np.random.RandomState(seed ^ (world.world_id & 0xFFFF))
        for _ in range(n_distractors):
            dk = rng.randn(REG_KEY_DIM).astype(np.float32)
            dk /= max(1e-6, float(np.linalg.norm(dk)))
            dv = encode_public_value(int(rng.randint(0, 16)), authority=0, valid=0.5)
            recs.append((dk, dv))
    return recs


def oracle_lookup_world(
    store_pack: WorldStorePack,
    world_idx: int,
    ent_tok: int,
    rel_tok: int,
    valid_tokens: tuple[int, ...] = tuple(range(16)) + (TOK_UNK,),
) -> int:
    """Reference sparse 3-level lookup oracle validating that our indexed store retrieves cleanly!"""
    q = encode_public_key(ent_tok, rel_tok)
    l0 = store_pack.l0_keys[world_idx].astype(np.float32)
    g0 = int(np.argmax(l0 @ q))
    l1 = store_pack.l1_keys[world_idx, g0].astype(np.float32)
    g1 = int(np.argmax(l1 @ q))
    base = (g0 * store_pack.n_l1 + g1) * store_pack.n_leaf
    lk = store_pack.keys[world_idx, base : base + store_pack.n_leaf].astype(np.float32)
    lv = store_pack.vals[world_idx, base : base + store_pack.n_leaf].astype(np.float32)
    sims = lk @ q
    best = int(np.argmax(sims))
    if float(sims[best]) < 0.80:
        return TOK_UNK
    tok, score = decode_value_oracle(lv[best], valid_tokens)
    return tok if score >= 0.40 else TOK_UNK


# ---------------------------------------------------------------------------
# Sequence Generators for the 5 Knowledge Domains (64-token causal sequences!)
# ---------------------------------------------------------------------------
SEQ_LEN_V9 = 64


def _pack_seq(seq: list[int], target_pos: int, target_tok: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack a variable-length causal prompt + answer into length-64 `(tokens, target_mask)`."""
    arr = np.full(SEQ_LEN_V9, TOK_PAD, dtype=np.int64)
    msk = np.zeros(SEQ_LEN_V9, dtype=bool)
    L = min(SEQ_LEN_V9, len(seq))
    arr[:L] = seq[:L]
    if 0 <= target_pos < SEQ_LEN_V9:
        arr[target_pos] = int(target_tok)
        msk[target_pos] = True
    return arr, msk


def _apply_prim_op(op_tok: int, a: int, b: int) -> int:
    if op_tok == TOK_APPLY_ADD:
        return (a + b) % 16
    if op_tok == TOK_APPLY_SUB:
        return (a - b) % 16
    return max(a, b)  # TOK_APPLY_MAX


def _gen_knowledge_domain_batch(
    domain: str,
    worlds: list[SyntheticWorld],
    n_examples: int,
    rng: random.Random,
    heldout_rules: bool = False,
) -> dict:
    """Generate `(tokens [N,64], mask [N,64], world_ids [N])` for one Evo9 knowledge domain.

    All modes, operators, alias orderings, and conflict cases are drawn independently of row/world index,
    all distractors are collision-free, all two-hop chains are derived strictly from resolved store facts
    (no stale pointers, no single-hop fallback), and empirical shortcut baselines are computed directly!
    """
    toks = np.full((n_examples, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    masks = np.zeros((n_examples, SEQ_LEN_V9), dtype=bool)
    w_ids = np.zeros(n_examples, dtype=np.int64)
    needs_store = np.ones(n_examples, dtype=bool)
    case_tags: list[str] = []
    ans_list: list[int] = []

    n_w = len(worlds)
    base_ops = (TOK_APPLY_ADD, TOK_APPLY_SUB, TOK_APPLY_MAX)
    # Train demonstrates all 3 primitives (single-op + same-op composition `(op, op)`);
    # Held-out dev/test evaluates unseen cross-op compositions `(op1, op2)` with `op1 != op2` (zero ungrounded opcodes!).
    train_op_pairs = [(op, op) for op in base_ops]
    heldout_op_pairs = [(o1, o2) for o1 in base_ops for o2 in base_ops if o1 != o2]

    # Precompute valid resolved 2-hop chains per world (strictly from resolved `conflicts` map!)
    hop_cands_by_w: list[list[tuple[int, int, int, int, int]]] = []
    if domain == "know_multihop":
        for w in worlds:
            hc = []
            for (e, r1), mid in w.next_hop.items():
                if w.conflicts.get((e, r1), TOK_UNK) != mid or not (VAL_LO <= mid < VAL_HI):
                    continue
                for r2 in range(REL_LO, REL_LO + 8):
                    ans_h = w.conflicts.get((mid, r2), TOK_UNK)
                    if ans_h != TOK_UNK and (VAL_LO <= ans_h < VAL_HI):
                        hc.append((e, r1, r2, mid, ans_h))
            if not hc:
                raise RuntimeError(f"World {w.world_id} has zero valid resolved 2-hop chains")
            hop_cands_by_w.append(hc)

    # Precompute clean/override/tied/missing partitions per world for balanced resolved-lookup + abstention
    conflict_parts_by_w: list[tuple[list, list, list, list]] = []
    if domain == "know_conflict":
        for w in worlds:
            by_kr: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for e, r, v, a in w.raw_records:
                by_kr.setdefault((e, r), []).append((v, a))
            clean_only, override_only, tied_only = [], [], []
            for k, v in w.conflicts.items():
                if v == TOK_UNK:
                    if k in by_kr:
                        tied_only.append(k)
                else:
                    if any(a >= 2 for _, a in by_kr.get(k, [])):
                        override_only.append(k)
                    else:
                        clean_only.append(k)
            conflict_parts_by_w.append((clean_only, override_only, list(w.missing_keys), tied_only))

    for i in range(n_examples):
        wi = i % n_w
        w = worlds[wi]
        w_ids[i] = wi
        clean_keys = [(e, r) for (e, r), v in w.conflicts.items() if v != TOK_UNK and (VAL_LO <= v < VAL_HI)]
        if not clean_keys:
            clean_keys = list(w.facts.keys())

        if domain == "know_direct":
            # Independent 25% prompt-solvable (teaches conditional skipping!) vs 75% store-required, ZERO distractor collision!
            e, r = rng.choice(clean_keys)
            ans = w.conflicts[(e, r)]
            is_inline = (rng.random() < 0.25)
            if is_inline:
                v_inline = rng.randrange(VAL_LO, VAL_HI)
                seq = [TOK_WORLD_SEP, TOK_FACT, e, r, TOK_EQ, v_inline, TOK_Q, e, r, TOK_EQ]
                t_pos = len(seq)
                seq.append(v_inline)
                needs_store[i] = False
                ans = v_inline
                case_tags.append("inline")
            else:
                # Guarantee distractor `(d_ent, d_rel)` NEVER collides with queried `(e, r)`!
                for _ in range(32):
                    d1, r1 = rng.choice(clean_keys)
                    d_ent = (d1 + rng.randint(1, 31)) % 32
                    if (d_ent, r1) != (e, r):
                        break
                else:
                    d_ent = (e + 1) % 32
                    r1 = r
                seq = [TOK_WORLD_SEP, TOK_FACT, d_ent, r1, TOK_EQ, rng.randrange(16), TOK_Q, e, r, TOK_EQ]
                t_pos = len(seq)
                seq.append(ans)
                case_tags.append("store")
            toks[i], masks[i] = _pack_seq(seq, t_pos, ans)
            ans_list.append(int(ans))

        elif domain == "know_assoc":
            # Prompt defines two distinct aliases (collision-free!) in RANDOMIZED order, then queries `(alias_e, r)`!
            e, r = rng.choice(clean_keys)
            ans = w.conflicts[(e, r)]
            alias_e = (e + rng.randint(1, 31)) % 32
            d_e = (alias_e + rng.randint(1, 31)) % 32  # guaranteed d_e != alias_e!
            d_tgt = (e + rng.randint(1, 31)) % 32
            p_true = [TOK_ALIAS, alias_e, e]
            p_dist = [TOK_ALIAS, d_e, d_tgt]
            if rng.random() < 0.5:
                seq = [TOK_WORLD_SEP] + p_true + p_dist + [TOK_Q, alias_e, r, TOK_EQ]
                case_tags.append("alias_first")
            else:
                seq = [TOK_WORLD_SEP] + p_dist + p_true + [TOK_Q, alias_e, r, TOK_EQ]
                case_tags.append("alias_second")
            t_pos = len(seq)
            seq.append(ans)
            toks[i], masks[i] = _pack_seq(seq, t_pos, ans)
            ans_list.append(int(ans))

        elif domain == "know_multihop":
            # Strictly resolved 2-hop chain (NO stale next_hop, NO single-hop fallback!)
            e, r1, r2, _mid, ans = rng.choice(hop_cands_by_w[wi])
            seq = [TOK_WORLD_SEP, TOK_HOP2, e, r1, r2, TOK_EQ]
            t_pos = len(seq)
            seq.append(ans)
            toks[i], masks[i] = _pack_seq(seq, t_pos, ans)
            case_tags.append("hop2")
            ans_list.append(int(ans))

        elif domain == "know_apply":
            # Grounded composition of demonstrated ops: `ans = op2(op1(v1, v2), v1)`!
            # Train demonstrates `(op, op)` for all 3 ops + single-op (via `op1==op2`); dev/test holds out `op1 != op2`!
            (e1, r1) = rng.choice(clean_keys)
            (e2, r2) = rng.choice(clean_keys)
            v1 = w.conflicts[(e1, r1)]
            v2 = w.conflicts[(e2, r2)]
            if heldout_rules:
                op1, op2 = rng.choice(heldout_op_pairs)
                case_tags.append("heldout_comp")
            else:
                # 50% single-op-like `(op, op)` / 50% varied demonstrated pairs from `(ADD, SUB, MAX)`
                op1, op2 = rng.choice(train_op_pairs)
                case_tags.append("train_op")
            mid_v = _apply_prim_op(op1, v1, v2)
            ans = _apply_prim_op(op2, mid_v, v1)
            seq = [TOK_WORLD_SEP, op1, op2, e1, r1, e2, r2, TOK_EQ]
            t_pos = len(seq)
            seq.append(ans)
            toks[i], masks[i] = _pack_seq(seq, t_pos, ans)
            ans_list.append(int(ans))

        else:  # know_conflict (resolved lookup & abstention: exact 50% numeric [25% clean + 25% override] / 50% TOK_UNK [25% missing + 25% tied])
            clean_only, override_only, miss_only, tied_only = conflict_parts_by_w[wi]
            u = rng.random()
            if u < 0.25 and clean_only:
                e, r = rng.choice(clean_only)
                ans = w.conflicts[(e, r)]
                case_tags.append("clean")
            elif u < 0.50 and override_only:
                e, r = rng.choice(override_only)
                ans = w.conflicts[(e, r)]
                case_tags.append("override")
            elif u < 0.75 and miss_only:
                e, r = rng.choice(miss_only)
                ans = TOK_UNK
                case_tags.append("missing")
            elif tied_only:
                e, r = rng.choice(tied_only)
                ans = TOK_UNK
                case_tags.append("tie_conflict")
            elif miss_only:
                e, r = rng.choice(miss_only)
                ans = TOK_UNK
                case_tags.append("missing")
            else:
                e, r = rng.choice(clean_keys)
                ans = w.conflicts[(e, r)]
                case_tags.append("clean")
            seq = [TOK_WORLD_SEP, TOK_CONFLICT_Q, e, r, TOK_EQ]
            t_pos = len(seq)
            seq.append(ans)
            toks[i], masks[i] = _pack_seq(seq, t_pos, ans)
            ans_list.append(int(ans))

    # Empirical majority-class shortcut baseline (exact, never hardcoded!)
    ans_cnt = Counter(ans_list)
    emp_shortcut = float(max(ans_cnt.values()) / max(1, len(ans_list))) if ans_list else 0.0
    if domain == "know_conflict":
        valid_tokens = tuple(range(VAL_LO, VAL_HI)) + (TOK_UNK,)
        chance = 1.0 / len(valid_tokens)
        sname = "resolved_abstention_majority"
    else:
        valid_tokens = tuple(range(VAL_LO, VAL_HI))
        chance = 1.0 / 16.0
        sname = "empirical_majority_16"

    return {
        "tokens": toks,
        "mask": masks,
        "world_ids": w_ids,
        "needs_store": needs_store,
        "case_tags": case_tags,
        "valid_tokens": valid_tokens,
        "valid_slice": (VAL_LO, TOK_UNK + 1) if domain == "know_conflict" else (VAL_LO, VAL_HI),
        "axis": domain,
        "chance": float(chance),
        "shortcut_name": sname,
        "shortcut_acc": float(emp_shortcut),
        "diagnostic_only": False,
    }


def build_knowledge_suite_v9(
    split: str = "dev",
    n_per_task: int = 128,
    n_worlds: int = 8,
    n_l0: int = 4,
    n_l1: int = 4,
    n_leaf: int = 32,
    n_distractors: int = 32,
    seed_offset: int = 0,
) -> tuple[dict[str, dict], WorldStorePack, dict]:
    """Build deterministic, disjoint train/dev/test/smoke knowledge evaluation suite + paired swap worlds!"""
    split_base = {"train": 900_000, "dev": 930_000, "test": 960_000, "smoke": 990_000}.get(split, 930_000)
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
        n_l0=n_l0,
        n_l1=n_l1,
        n_leaf=n_leaf,
        active_facts_per_world=int(np.mean([len(w.raw_records) for w in worlds])),
    )

    heldout = split in ("dev", "test")
    suite: dict[str, dict] = {}
    for dom in KNOWLEDGE_TASKS_V9:
        suite[dom] = _gen_knowledge_domain_batch(dom, worlds, n_per_task, rng, heldout_rules=heldout)

    # Build the DECISIVE PAIRED WORLD-SWAP TEST (same prompt, two swapped stores W_A vs W_B + unchanged controls!)
    swap_n = min(64, n_per_task)
    swap_pair = _build_world_swap_benchmark(base_seed + 7777, n_pairs=swap_n, n_l0=n_l0, n_l1=n_l1, n_leaf=n_leaf)
    return suite, pack, swap_pair


def _build_world_swap_benchmark(
    seed: int,
    n_pairs: int = 64,
    n_l0: int = 16,
    n_l1: int = 8,
    n_leaf: int = 16,
) -> dict:
    """Construct paired worlds (W_A, W_B) with IDENTICAL prompts where:
      - Changed-fact pairs: store_A[(e,r)] = v_A != store_B[(e,r)] = v_B
      - Unchanged-control pairs: unrelated facts differ, but store_A[(e,r)] == store_B[(e,r)] == v_A!
      - Empty-store & shuffled-binding controls also attached!
    """
    rng = random.Random(seed)
    w_a = generate_synthetic_world(seed + 1, n_distractors=32)
    # Clone w_a into w_b, flipping half the facts and keeping half identical!
    facts_b = dict(w_a.facts)
    raw_b = []
    all_keys = sorted(w_a.facts.keys())
    rng.shuffle(all_keys)
    changed_keys = set(all_keys[: len(all_keys) // 2])
    unchanged_keys = [k for k in all_keys[len(all_keys) // 2 :] if w_a.conflicts.get(k, TOK_UNK) != TOK_UNK]
    changed_list = [k for k in changed_keys if w_a.conflicts.get(k, TOK_UNK) != TOK_UNK]

    for e, r, v, auth in w_a.raw_records:
        if (e, r) in changed_keys:
            v_new = (v + rng.randint(1, 15)) % 16
            raw_b.append((e, r, v_new, auth))
            facts_b[(e, r)] = v_new
        else:
            raw_b.append((e, r, v, auth))

    w_b = SyntheticWorld(
        world_id=seed + 2,
        facts=facts_b,
        raw_records=raw_b,
        aliases=dict(w_a.aliases),
        next_hop=dict(w_a.next_hop),
        conflicts={k: (facts_b[k] if k in facts_b else TOK_UNK) for k in w_a.conflicts},
        missing_keys=list(w_a.missing_keys),
    )

    recs_a = world_to_records(w_a, n_distractors=32, seed=seed + 10)
    recs_b = world_to_records(w_b, n_distractors=32, seed=seed + 20)
    # Shuffled key-value bindings control (same keys, randomly permuted values!)
    shuf_vals = [v for _, v in recs_a]
    rng.shuffle(shuf_vals)
    recs_shuf = [(k, v) for (k, _), v in zip(recs_a, shuf_vals)]
    recs_empty: list[tuple[np.ndarray, np.ndarray]] = []

    def _pack_single(recs):
        k, v, l0, l1 = build_indexed_world_tensor(recs, n_l0=n_l0, n_l1=n_l1, n_leaf=n_leaf)
        return WorldStorePack(k[None], v[None], l0[None], l1[None], n_l0, n_l1, n_leaf, len(recs))

    pack_a = _pack_single(recs_a)
    pack_b = _pack_single(recs_b)
    pack_shuf = _pack_single(recs_shuf)
    pack_empty = _pack_single(recs_empty)

    # Changed-fact prompts (IDENTICAL prompt prefix, different target token in W_A vs W_B!)
    n_ch = min(n_pairs, max(8, len(changed_list)))
    toks_ch_a = np.full((n_ch, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    toks_ch_b = np.full((n_ch, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    mask_ch = np.zeros((n_ch, SEQ_LEN_V9), dtype=bool)
    oracle_a_hits, oracle_b_hits = 0, 0
    for i in range(n_ch):
        e, r = changed_list[i % len(changed_list)]
        va, vb = w_a.facts[(e, r)], w_b.facts[(e, r)]
        # Verify oracle lookup on BOTH worlds!
        if oracle_lookup_world(pack_a, 0, e, r) == va:
            oracle_a_hits += 1
        if oracle_lookup_world(pack_b, 0, e, r) == vb:
            oracle_b_hits += 1
        base_seq = [TOK_WORLD_SEP, TOK_Q, e, r, TOK_EQ]
        tp = len(base_seq)
        toks_ch_a[i], mask_ch[i] = _pack_seq(base_seq + [va], tp, va)
        toks_ch_b[i], _ = _pack_seq(base_seq + [vb], tp, vb)

    # Unchanged-fact control prompts (IDENTICAL prompt & target in W_A and W_B, unrelated facts changed!)
    n_un = min(n_pairs, max(8, len(unchanged_keys)))
    toks_un = np.full((n_un, SEQ_LEN_V9), TOK_PAD, dtype=np.int64)
    mask_un = np.zeros((n_un, SEQ_LEN_V9), dtype=bool)
    for i in range(n_un):
        e, r = unchanged_keys[i % len(unchanged_keys)]
        va = w_a.facts[(e, r)]
        base_seq = [TOK_WORLD_SEP, TOK_Q, e, r, TOK_EQ]
        tp = len(base_seq)
        toks_un[i], mask_un[i] = _pack_seq(base_seq + [va], tp, va)

    return {
        "pack_a": pack_a,
        "pack_b": pack_b,
        "pack_shuf": pack_shuf,
        "pack_empty": pack_empty,
        "changed_tokens_a": toks_ch_a,
        "changed_tokens_b": toks_ch_b,
        "changed_mask": mask_ch,
        "unchanged_tokens": toks_un,
        "unchanged_mask": mask_un,
        "oracle_world_a_acc": float(oracle_a_hits / max(1, n_ch)),
        "oracle_world_b_acc": float(oracle_b_hits / max(1, n_ch)),
    }


def build_or_load_stream_v9(
    cache_dir: Path,
    seed: int,
    steps: int,
    batch_size: int = 128,
    arena_mix: str = "v5_reasoning",
    know_frac: float = 0.25,
    n_train_worlds: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, WorldStorePack, str]:
    """Build deterministic training stream mixing 75% Evo8 legacy tasks + 25% Evo9 interchangeable worlds!

    Carries explicit per-position `loss_masks` (`True` on all legacy positions; exact answer-position mask
    on knowledge rows, ignoring all 52–58 PAD positions!) so legacy CE and knowledge answer CE are
    normalized separately (`0.75 * leg_ce + 0.25 * know_ce`) without PAD dilution!

    Returns:
      - `batches`:    `[steps, batch_size, 64]` int64 tokens
      - `world_ids`:  `[steps, batch_size]` int64 world index (`-1` for legacy episodes with NO external answers!)
      - `loss_masks`: `[steps, batch_size, 64]` bool (all True for legacy; exact answer position for knowledge!)
      - `world_pack`: `WorldStorePack` for the `n_train_worlds` disjoint training worlds
      - `stream_hash`: full-stream SHA-256 hex digest over ALL tokens, world_ids, and loss_masks
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 1. Load exact legacy stream (keeps 100% comparability on legacy tasks!)
    leg_arr, leg_sha, _ = build_or_load_stream_v5(
        cache_dir, seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix
    )

    # 2. Build strictly disjoint 64-world blocks per training seed (`200k..840k`, 0 overlap between
    # adjacent seeds like 3201/3202 and strictly isolated from train-eval 900k, dev 930k, test 960k+, smoke 990k!)
    train_base = 200_000 + (seed % 10_000) * 64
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
        n_l0=4,
        n_l1=4,
        n_leaf=32,
        active_facts_per_world=int(np.mean([len(w.raw_records) for w in worlds])),
    )

    # Versioned cache key carrying tokens, world_ids, AND explicit knowledge loss masks!
    tag = f"v93masked_s{seed}_st{steps}_b{batch_size}_kf{int(round(100*know_frac))}_w{n_train_worlds}_{arena_mix}"
    tok_p = cache_dir / f"{tag}_tok.npy"
    wid_p = cache_dir / f"{tag}_wid.npy"
    msk_p = cache_dir / f"{tag}_msk.npy"
    if tok_p.exists() and wid_p.exists() and msk_p.exists():
        batches = np.load(tok_p)
        wids = np.load(wid_p)
        loss_masks = np.load(msk_p)
    else:
        batches = np.array(leg_arr, copy=True)
        wids = np.full((steps, batch_size), -1, dtype=np.int64)
        loss_masks = np.ones((steps, batch_size, SEQ_LEN_V9), dtype=bool)
        tot_know = steps * n_know_per_batch
        per_dom = max(64, tot_know // 5 + 64)
        pools = {
            dom: _gen_knowledge_domain_batch(dom, worlds, per_dom, rng, heldout_rules=False)
            for dom in KNOWLEDGE_TASKS_V9
        }
        cursors = {dom: 0 for dom in KNOWLEDGE_TASKS_V9}
        for st_i in range(steps):
            prog = float(st_i) / max(1.0, float(steps - 1))
            if prog < 0.25:
                dom_weights = (0.40, 0.30, 0.15, 0.10, 0.05)
            elif prog < 0.60:
                dom_weights = (0.20, 0.20, 0.25, 0.20, 0.15)
            else:
                dom_weights = (0.16, 0.16, 0.28, 0.24, 0.16)
            for bi in range(batch_size - n_know_per_batch, batch_size):
                dom = rng.choices(KNOWLEDGE_TASKS_V9, weights=dom_weights, k=1)[0]
                idx = cursors[dom] % pools[dom]["tokens"].shape[0]
                cursors[dom] += 1
                batches[st_i, bi] = pools[dom]["tokens"][idx]
                wids[st_i, bi] = pools[dom]["world_ids"][idx]
                loss_masks[st_i, bi] = pools[dom]["mask"][idx]
        np.save(tok_p, batches)
        np.save(wid_p, wids)
        np.save(msk_p, loss_masks)

    h = hashlib.sha256()
    h.update(ARENA_V9_VERSION.encode("utf-8"))
    h.update(leg_sha.encode("utf-8"))
    h.update(batches.tobytes())
    h.update(wids.tobytes())
    h.update(loss_masks.tobytes())
    return batches, wids, loss_masks, pack, h.hexdigest()[:16]
