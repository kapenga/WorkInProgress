"""Evo10 Vector-to-Register Extension (NM Labs — Wybren's Direct Coordinate Addressing).

Isolated, versioned extension alongside the Evo10 BSP associative baseline:
  - Fixed read-only FP32 table `R` of shape `[W_worlds, 4096, 256]` = exact `4,194,304` bytes (`2^20` FP32 scalars).
  - Unifying group-addressed lookup across `G in {256, 16, 1}` (any power of 2 in `1..256`, `W = 256 // G`):
      * `G = 256, W = 1`:   256 independent coordinate addresses (Wybren's exact per-coordinate proposal!)
      * `G = 16,  W = 16`:  16 independent group addresses (16 adjacent floats each)
      * `G = 1,   W = 256`: 1 whole-row address (256 floats)
  - Constant parameter count across `G in {256, 16, 1}` via shared 256-wide `addr_head` with
    within-group pre-activation mean pooling (`[B, T, G, W].mean(dim=-1)`).
  - Strict FP32 address arithmetic even under BF16 host training:
      u = 4095 * sigmoid(q[g]), j = floor(u), k = min(j + 1, 4095), f = u - j
      M[g*W : (g+1)*W] = (1 - f) * R[j, cols] + f * R[k, cols]
    plus exact hard nearest-row evaluation (`round(u)`) on the SAME trained weights!
  - True sparse slice gathering via zero-copy `R.view(W_worlds, 4096, G, W)` (NO full-row replication):
    exact `1,024 B` (nearest) or `2,048 B` (interp) per physically active read!
  - Deterministic public record codecs (`vreg_v1_struct` and bijectively permuted `vreg_v1_perm`),
    preserving raw facts, distractors, missing keys, and raw conflicting records + authority metadata
    (ZERO precomputed answers, resolved conflicts, or multihop conclusions in `R`!).
  - Strict feedback-cycle recurrence verifier: requires a delayed edge (`delay >= 1`) INSIDE a
    directed feedback cycle (rejects feedforward delay lines!).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evo_v6_topology import GenomeV6, build_model_v6
from evo_v9_genesis import GenesisGraphV9, _is_cuda_capturing, build_model_v9
from evo_v9_worlds import (
    ENT_LO,
    PUBLIC_AUTH_BASIS,
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    PUBLIC_VAL_BASIS,
    REG_KEY_DIM,
    REG_VAL_DIM,
    REL_LO,
    TOK_CONFLICT_Q,
    TOK_EQ,
    TOK_Q,
    TOK_UNK,
    VAL_HI,
    VAL_LO,
    SyntheticWorld,
    encode_public_value,
)
from evo_v10_hosts import (
    VOCAB_SIZE_V10,
    RegisterInterfaceGeneV10,
    build_evo10_host_catalog,
    verify_genome_has_feedback_cycle_v10,
    verify_host_has_feedback_cycle_v10,
)

VREG_EXTENSION_VERSION = "evo10_vreg_v1"
VREG_D = 256
VREG_N_ROWS = 4096
VREG_STORE_BYTES = VREG_N_ROWS * VREG_D * 4  # Exact 4,194,304 bytes (2^20 FP32 scalars)
VREG_VALID_GROUPS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
VREG_PILOT_GROUPS: tuple[int, ...] = (256, 16, 1)
VREG_CODECS: tuple[str, ...] = ("vreg_v1_struct", "vreg_v1_perm")
VREG_LOOKUP_MODES: tuple[str, ...] = ("interp", "nearest")
VREG_ADDR_MODES: tuple[str, ...] = ("scalar_interp", "hier64x64")
VREG_PERM_SEED = 104096

# Precompute deterministic bijective row permutation for `vreg_v1_perm`
_PERM_RNG = np.random.RandomState(VREG_PERM_SEED)
VREG_ROW_PERM: np.ndarray = _PERM_RNG.permutation(VREG_N_ROWS).astype(np.int64)
VREG_ROW_INV_PERM: np.ndarray = np.argsort(VREG_ROW_PERM).astype(np.int64)


# Re-exported from evo_v10_hosts.py:
#   verify_genome_has_feedback_cycle_v10, verify_host_has_feedback_cycle_v10


# ---------------------------------------------------------------------------
# Deterministic Public Record Codec & Common FP32 Table R[4096, 256]
# ---------------------------------------------------------------------------
def vreg_row_index_v10(ent_tok: int, rel_tok: int, slot: int = 0, codec: str = "vreg_v1_struct") -> int:
    """Stable documented public key-to-row convention surviving world swaps.

    Maps 32 entities (0..31) x 16 relations (32..47) x 8 slots (0..7) = 4,096 exact rows!
    `vreg_v1_perm` applies the fixed bijective permutation `VREG_ROW_PERM`.
    """
    e_i = (int(ent_tok) - ENT_LO) % 32
    r_i = (int(rel_tok) - REL_LO) % 16
    s_i = int(slot) % 8
    base = (e_i * 16 + r_i) * 8 + s_i
    if codec == "vreg_v1_perm":
        return int(VREG_ROW_PERM[base])
    if codec == "vreg_v1_struct":
        return int(base)
    raise ValueError(f"Unknown vector-register codec: {codec}")


def encode_vreg_row_v10(
    ent_tok: int,
    rel_tok: int,
    val_tok: int,
    authority: int = 1,
    slot_idx: int = 0,
    valid: float = 1.0,
) -> np.ndarray:
    """Encode ONE raw single-step fact into a 256-float public vector (ZERO precomputed answers/resolutions!).

    Layout (16 x 16 = 256 FP32 scalars = 1,024 bytes):
      [  0: 16] Public entity key vector (`PUBLIC_ENT_KEY_BASIS[ent_tok]`)
      [ 16: 32] Public relation key vector (`PUBLIC_REL_KEY_BASIS[rel_tok]`)
      [ 32: 48] Public value+authority vector (`encode_public_value(val_tok, authority, valid)`)
      [ 48: 64] Raw record metadata (`[valid, auth/3.0, slot/7.0, is_auth2, ...]`)
      [ 64:128] 64-dim public value-bus cosines (`PUBLIC_VAL_BASIS @ val_vec`, matches SparseRegisterReadV9!)
      [128:192] 64-dim public entity identity cosines (`PUBLIC_ENT_KEY_BASIS @ ent_vec`)
      [192:256] 64-dim public relation identity cosines (`PUBLIC_REL_KEY_BASIS @ rel_vec`)
    """
    row = np.zeros((VREG_D,), dtype=np.float32)
    if valid <= 0.0:
        return row
    ent_v = PUBLIC_ENT_KEY_BASIS[int(ent_tok) % 64].astype(np.float32)
    rel_v = PUBLIC_REL_KEY_BASIS[int(rel_tok) % 64].astype(np.float32)
    val_v = encode_public_value(int(val_tok), authority=int(authority), valid=float(valid))
    meta = np.zeros((16,), dtype=np.float32)
    meta[0] = float(valid)
    meta[1] = float(authority) / 3.0
    meta[2] = float(slot_idx) / 7.0
    meta[3] = 1.0 if int(authority) >= 2 else 0.0
    meta[4] = 1.0 if int(slot_idx) == 0 else 0.0
    meta[5] = 1.0 if int(slot_idx) >= 1 else 0.0

    row[0:16] = ent_v
    row[16:32] = rel_v
    row[32:48] = val_v
    row[48:64] = meta
    row[64:128] = PUBLIC_VAL_BASIS @ val_v
    row[128:192] = PUBLIC_ENT_KEY_BASIS @ ent_v
    row[192:256] = PUBLIC_REL_KEY_BASIS @ rel_v
    return row


def decode_vreg_row_oracle_v10(row: np.ndarray, valid_tokens: tuple[int, ...] = tuple(range(VAL_LO, VAL_HI))) -> tuple[bool, int, int]:
    """Decode one raw 256-float row back into `(is_valid, val_tok, authority)` via public basis."""
    valid_flag = float(row[48])
    if valid_flag < 0.5:
        return False, TOK_UNK, 0
    val_vec = row[32:48].astype(np.float32)
    sims = PUBLIC_VAL_BASIS[list(valid_tokens)] @ val_vec
    val_tok = int(valid_tokens[int(np.argmax(sims))])
    auth = int(round(float(row[49]) * 3.0))
    return True, val_tok, auth


def oracle_resolve_vreg_query_v10(
    world_table: np.ndarray,
    ent_tok: int,
    rel_tok: int,
    codec: str = "vreg_v1_struct",
) -> int:
    """Public oracle: reads raw slot 0..7 records for `(ent_tok, rel_tok)` and applies public authority rule."""
    recs: list[tuple[int, int]] = []
    for s in range(8):
        ridx = vreg_row_index_v10(ent_tok, rel_tok, slot=s, codec=codec)
        ok, vt, au = decode_vreg_row_oracle_v10(world_table[ridx])
        if ok:
            recs.append((vt, au))
    if not recs:
        return TOK_UNK
    max_au = max(au for _, au in recs)
    top_vals = sorted({vt for vt, au in recs if au == max_au})
    if len(top_vals) == 1:
        return int(top_vals[0])
    return TOK_UNK


@dataclass
class VectorTableStorePack:
    """Batched read-only FP32 vector tables `R[W, 4096, 256]` (exact 4,194,304 B per world)."""
    table: np.ndarray            # [W, 4096, 256] float32
    codec: str                   # "vreg_v1_struct" | "vreg_v1_perm"
    logical_facts_per_world: list[int]
    payload_bytes: int = VREG_STORE_BYTES
    index_overhead_bytes: int = 0

    def to_device(self, device: torch.device) -> "DeviceVectorTableStore":
        t = torch.as_tensor(self.table, device=device, dtype=torch.float32)
        t.requires_grad_(False)
        # Deterministic read-only 64-page coarse summaries for hierarchical 64x64 addressing (65,536 B/world)
        W_s = int(t.shape[0])
        tp = t.view(W_s, 64, 64, VREG_D)
        occ = (tp.abs().sum(dim=-1, keepdim=True) > 1e-3).float()
        page_tbl = (tp.sum(dim=2) / occ.sum(dim=2).clamp_min(1.0)).contiguous()
        page_tbl.requires_grad_(False)
        page_summary_b = int(page_tbl[0].numel() * page_tbl.element_size())
        return DeviceVectorTableStore(
            table=t,
            codec=self.codec,
            logical_facts_per_world=list(self.logical_facts_per_world),
            payload_bytes=int(self.payload_bytes),
            index_overhead_bytes=page_summary_b,
            page_table=page_tbl,
        )


@dataclass
class DeviceVectorTableStore:
    table: torch.Tensor          # [W, 4096, 256] float32, read-only (no grad!)
    codec: str
    logical_facts_per_world: list[int]
    payload_bytes: int = VREG_STORE_BYTES
    index_overhead_bytes: int = 0
    page_table: torch.Tensor | None = None  # [W, 64, 256] float32 coarse page summaries (65,536 B/world)
    _pg_cache: dict[int, torch.Tensor] | None = None

    def get_table_pg(self, n_groups: int) -> torch.Tensor:
        """Cached read-only [W, G, 64, 64, W_cols] view/layout for coalesced 64-offset page slice gathers."""
        if self._pg_cache is None:
            self._pg_cache = {}
        if n_groups not in self._pg_cache:
            W_s = int(self.table.shape[0])
            W_cols = VREG_D // n_groups
            self._pg_cache[n_groups] = self.table.view(W_s, 64, 64, n_groups, W_cols).permute(0, 3, 1, 2, 4).contiguous()
        return self._pg_cache[n_groups]

    def reordered_layout_bytes_per_world(self, n_groups: int) -> int:
        if self._pg_cache and n_groups in self._pg_cache:
            t_pg = self._pg_cache[n_groups]
            if t_pg.data_ptr() != self.table.data_ptr():
                return int(t_pg[0].numel() * t_pg.element_size())
        return 0

    @property
    def logical_bytes(self) -> int:
        return int(self.payload_bytes)

    @property
    def active_bytes(self) -> int:
        return int(self.payload_bytes)

    @property
    def index_bytes(self) -> int:
        return int(self.index_overhead_bytes)


def build_vector_table_from_worlds_v10(
    worlds: list[SyntheticWorld],
    codec: str = "vreg_v1_struct",
    n_distractor_rows: int = 0,
    distractor_seed: int = 990001,
) -> VectorTableStorePack:
    """Pack exact `SyntheticWorld.raw_records` into common FP32 table `R[W, 4096, 256]` (4,194,304 B/world).

    Preserves EVERY raw fact and EVERY raw conflicting record + authority metadata cleanly in distinct slots.
    Leaves missing keys empty (`valid=0.0`). Optional distractors ONLY occupy unused `(e, r)` slots
    outside the world's entities/relations or higher unused slots (>= 4) so they NEVER collide with facts or
    missing-key abstention checks!
    """
    W = len(worlds)
    tables = np.zeros((W, VREG_N_ROWS, VREG_D), dtype=np.float32)
    fact_counts: list[int] = []
    for wi, w in enumerate(worlds):
        slot_counts: dict[tuple[int, int], int] = defaultdict(int)
        used_rows: set[int] = set()
        for ent_t, rel_t, val_t, auth in w.raw_records:
            sl = slot_counts[(ent_t, rel_t)]
            if sl >= 8:
                continue
            ridx = vreg_row_index_v10(ent_t, rel_t, slot=sl, codec=codec)
            tables[wi, ridx] = encode_vreg_row_v10(ent_t, rel_t, val_t, authority=auth, slot_idx=sl, valid=1.0)
            slot_counts[(ent_t, rel_t)] = sl + 1
            used_rows.add(ridx)
        fact_counts.append(len(w.raw_records))

        # Optional deterministic distractors strictly placed in unused entity/relation cells (never touching missing keys!)
        if n_distractor_rows > 0:
            missing_set = set(w.missing_keys)
            rng = np.random.RandomState(distractor_seed + wi * 7919)
            cand_rows = []
            for e in range(ENT_LO, ENT_LO + 32):
                for r in range(REL_LO, REL_LO + 16):
                    if (e, r) in slot_counts or (e, r) in missing_set:
                        continue
                    for sl in range(4, 8):
                        ri = vreg_row_index_v10(e, r, slot=sl, codec=codec)
                        if ri not in used_rows:
                            cand_rows.append((ri, e, r, sl))
            rng.shuffle(cand_rows)
            for ri, e, r, sl in cand_rows[:n_distractor_rows]:
                dv = int(rng.randint(VAL_LO, VAL_HI))
                tables[wi, ri] = encode_vreg_row_v10(e, r, dv, authority=1, slot_idx=sl, valid=1.0)

    return VectorTableStorePack(
        table=tables,
        codec=codec,
        logical_facts_per_world=fact_counts,
        payload_bytes=VREG_STORE_BYTES,
        index_overhead_bytes=0,
    )


def build_empty_and_shuffled_vector_packs_v10(pack: VectorTableStorePack, seed: int = 12345) -> tuple[VectorTableStorePack, VectorTableStorePack]:
    """Empty-store and row-shuffled controls matching the BSP world-swap control suite."""
    empty_t = np.zeros_like(pack.table)
    rng = np.random.RandomState(seed)
    shuf_t = np.zeros_like(pack.table)
    for wi in range(pack.table.shape[0]):
        p = rng.permutation(VREG_N_ROWS)
        shuf_t[wi] = pack.table[wi, p]
    return (
        VectorTableStorePack(empty_t, pack.codec, [0] * pack.table.shape[0]),
        VectorTableStorePack(shuf_t, pack.codec, list(pack.logical_facts_per_world)),
    )


# ---------------------------------------------------------------------------
# Differentiable Group-Addressed Vector Table Reader (`G in {256, 16, 1}`)
# ---------------------------------------------------------------------------
class VectorTableReadV10(nn.Module):
    """Direct coordinate / group-addressed lookup into FP32 table `R[W, 4096, 256]`.

    Holds parameter count STRICTLY CONSTANT across `G in {256, 16, 1}` by projecting to 256 pre-activations
    and pooling within each group (`[B, T, G, W].mean(dim=-1)`).
    Performs ALL address math in FP32 and gathers ONLY the selected `[G, W]` slices (NO full-row replication!).
    """

    def __init__(self, in_dim: int, out_dim: int, n_groups: int = 256, bound: str = "rmsnorm", addr_mode: str = "scalar_interp"):
        super().__init__()
        if n_groups not in VREG_VALID_GROUPS:
            raise ValueError(f"n_groups must be a power of 2 in {VREG_VALID_GROUPS}, got {n_groups}")
        if addr_mode not in VREG_ADDR_MODES:
            raise ValueError(f"addr_mode must be in {VREG_ADDR_MODES}, got {addr_mode}")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_groups = int(n_groups)
        self.group_width = VREG_D // self.n_groups
        self.bound = bound
        self.addr_mode = addr_mode

        if self.addr_mode == "scalar_interp":
            # Constant-parameter 256-wide address head pooled within G groups -> exact same param count for G=256/16/1!
            self.addr_head = nn.Linear(self.in_dim, VREG_D, bias=True)
            nn.init.normal_(self.addr_head.weight, std=0.05)
            nn.init.zeros_(self.addr_head.bias)
            self.page_basis = None
            self.off_basis = None
            self.coord_gate = None
            self.coord_mix = None
            self.log_tp = None
            self.log_to = None
        else:
            # Astra follow-up: hierarchical 64-page x 64-offset sparse address head (NO dense 4,096 softmax!)
            # Low-rank factorized across 8 basis channels -> CONSTANT parameter count across G in {256, 16, 1}!
            self.addr_head = None
            self.hier_rank = 8
            self.page_basis = nn.Linear(self.in_dim, self.hier_rank * 64, bias=True)
            self.off_basis = nn.Linear(self.in_dim, self.hier_rank * 64, bias=True)
            self.coord_gate = nn.Linear(self.in_dim, VREG_D, bias=True)
            self.coord_mix = nn.Parameter(torch.full((VREG_D, self.hier_rank), 1.0 / self.hier_rank) + torch.randn(VREG_D, self.hier_rank) * 0.05)
            self.log_tp = nn.Parameter(torch.tensor(math.log(2.0)))
            self.log_to = nn.Parameter(torch.tensor(math.log(2.0)))

        # Learned physical skip decision & 256-wide value gate
        self.skip_head = nn.Linear(self.in_dim, 1, bias=True)
        nn.init.zeros_(self.skip_head.weight)
        nn.init.constant_(self.skip_head.bias, 2.0)

        self.val_gate = nn.Linear(self.in_dim, VREG_D, bias=True)
        nn.init.constant_(self.val_gate.bias, 1.0)

        # Fixed 256-wide return projection into adapter hidden dimension
        self.out_proj = nn.Linear(VREG_D, self.out_dim, bias=True)
        self.norm = nn.RMSNorm(self.out_dim) if bound == "rmsnorm" else None
        self.register_buffer("_g_idx", torch.arange(self.n_groups, dtype=torch.long).unsqueeze(0), persistent=False)

    def address_param_count(self) -> int:
        if self.addr_mode == "scalar_interp":
            return sum(p.numel() for p in self.addr_head.parameters())
        tot = sum(p.numel() for p in self.page_basis.parameters())
        tot += sum(p.numel() for p in self.off_basis.parameters())
        tot += sum(p.numel() for p in self.coord_gate.parameters())
        tot += self.coord_mix.numel() + self.log_tp.numel() + self.log_to.numel()
        return tot

    def compute_u_fp32(self, x: torch.Tensor) -> torch.Tensor:
        """Compute continuous FP32 row coordinates `u in [0, 4095]` of shape `[..., G]` (scalar_interp mode).

        Scales pooled group pre-activations by `sqrt(group_width)` so initial address variance is matched
        across all grouping granularities `G in {1, 2, ..., 256}`!
        """
        assert self.addr_head is not None, "compute_u_fp32 is only for scalar_interp mode"
        with torch.amp.autocast("cuda", enabled=False):
            q_raw = self.addr_head(x.float())  # [..., 256]
            q_g = q_raw.view(*q_raw.shape[:-1], self.n_groups, self.group_width).mean(dim=-1) * math.sqrt(float(self.group_width))
            return 4095.0 * torch.sigmoid(q_g)

    def compute_hier_logits_fp32(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute hierarchical `(q_page [N, G, 64], q_off [N, G, 64])` in FP32 with unit-scale group weights."""
        N = x_flat.shape[0]
        G, W = self.n_groups, self.group_width
        R = self.hier_rank
        pb = self.page_basis(x_flat).view(N, R, 64)
        ob = self.off_basis(x_flat).view(N, R, 64)
        cg = 1.0 + torch.tanh(self.coord_gate(x_flat)).unsqueeze(-1)  # [N, 256, 1]
        cw = (self.coord_mix.unsqueeze(0) * cg).view(N, G, W, R).mean(dim=2)  # [N, G, R]
        cw = cw * (float(R) ** 0.5) / cw.pow(2).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        q_page = torch.einsum("ngr,nrp->ngp", cw, pb)
        q_off = torch.einsum("ngr,nro->ngo", cw, ob)
        return q_page, q_off

    def forward_read_rich(
        self,
        x: torch.Tensor,
        vec_store: DeviceVectorTableStore | None,
        world_ids: torch.Tensor | None,
        disable_reads: bool = False,
        lookup_mode: str = "interp",
        stats_acc: dict | None = None,
        oracle_vec: torch.Tensor | None = None,
        oracle_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(y [..., out_dim], raw_m [..., 256], active_prob [..., 1])`."""
        orig_ndim = x.ndim
        x3 = x.unsqueeze(1) if orig_ndim == 2 else x
        B, T, _ = x3.shape
        M = B * T
        device = x3.device
        dt = x3.dtype
        capturing = _is_cuda_capturing(device)

        with torch.amp.autocast("cuda", enabled=False):
            xf = x3.float()
            r_prob = torch.sigmoid(self.skip_head(xf)).squeeze(-1)  # [B, T]
            v_gate = torch.sigmoid(self.val_gate(xf))               # [B, T, 256]

            # Evaluation-only Gate 0 oracle pathway (NEVER active during training!)
            if oracle_vec is not None and oracle_mask is not None and (not self.training):
                ov = oracle_vec.unsqueeze(1) if oracle_vec.ndim == 2 else oracle_vec
                om = oracle_mask.unsqueeze(1) if oracle_mask.ndim == 1 else oracle_mask
                om_f = om.unsqueeze(-1).float()
                m_vec = ov.float() * om_f
                y = F.linear(m_vec * v_gate, self.out_proj.weight, None)
                if self.out_proj.bias is not None:
                    y = y + self.out_proj.bias * om_f
                if self.bound == "rmsnorm" and self.norm is not None:
                    y = torch.where(om_f > 0.5, self.norm(y), y)
                if stats_acc is not None and not capturing:
                    n_ora = int(om.sum().item())
                    stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                    stats_acc["physical_reads"] = stats_acc.get("physical_reads", 0) + n_ora
                    stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + (M - n_ora)
                    stats_acc["bytes_read"] = stats_acc.get("bytes_read", 0) + n_ora * (VREG_D * 4)
                    stats_acc["materialized_gather_bytes"] = stats_acc.get("materialized_gather_bytes", 0) + n_ora * (VREG_D * 4)
                y = y.to(dt)
                return (y.squeeze(1), m_vec.squeeze(1), om_f.squeeze(1)) if orig_ndim == 2 else (y, m_vec, om_f)

            if disable_reads or vec_store is None or world_ids is None:
                if stats_acc is not None and not capturing:
                    stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + M
                    stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                    stats_acc["physical_reads"] = stats_acc.get("physical_reads", 0)
                    stats_acc["bytes_read"] = stats_acc.get("bytes_read", 0)
                    stats_acc["materialized_gather_bytes"] = stats_acc.get("materialized_gather_bytes", 0)
                z_y = torch.zeros((B, T, self.out_dim), device=device, dtype=dt)
                z_m = torch.zeros((B, T, VREG_D), device=device, dtype=torch.float32)
                z_a = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
                return (z_y.squeeze(1), z_m.squeeze(1), z_a.squeeze(1)) if orig_ndim == 2 else (z_y, z_m, z_a)

            has_world = (world_ids >= 0).unsqueeze(1).expand(B, T)
            phys_mask = has_world if self.training else (has_world & (r_prob >= 0.25))
            phys_flat = phys_mask.reshape(M)
            active_idx = torch.nonzero(phys_flat, as_tuple=False).squeeze(-1)
            n_phys = int(active_idx.numel())

            m_full = torch.zeros((B, T, VREG_D), device=device, dtype=torch.float32)
            if self.addr_mode == "scalar_interp":
                bytes_per_lookup = (VREG_D * 4) if lookup_mode == "nearest" else (2 * VREG_D * 4)
            else:
                # Hard nearest gathers exact 1 row (1,024 B); soft hier64x64 touches 64 page summaries + 4*64 offsets!
                bytes_per_lookup = (VREG_D * 4) if lookup_mode == "nearest" else ((64 + 4 * 64) * VREG_D * 4)
            mat_gather_bytes = 0

            if n_phys > 0:
                W_store = int(vec_store.table.shape[0])
                G = self.n_groups
                W_cols = self.group_width
                # Zero-copy view [W_store, 4096, G, W_cols] -> gathers ONLY selected slices!
                table_g = vec_store.table.view(W_store, VREG_N_ROWS, G, W_cols)
                w_act = world_ids.unsqueeze(1).expand(B, T).reshape(M)[active_idx].clamp(0, W_store - 1)
                w_col = w_act.unsqueeze(1)  # [n_phys, 1]
                g_idx = self._g_idx         # [1, G]

                if self.addr_mode == "scalar_interp":
                    u_all = self.compute_u_fp32(xf).reshape(M, G)
                    u_act = u_all[active_idx]  # [n_phys, G] FP32
                    if lookup_mode == "nearest":
                        r_idx = torch.round(u_act).to(torch.long).clamp(0, VREG_N_ROWS - 1)
                        v_sel = table_g[w_col, r_idx, g_idx]  # [n_phys, G, W_cols]
                        mat_gather_bytes += int(v_sel.numel() * v_sel.element_size())
                        m_act = v_sel.reshape(n_phys, VREG_D)
                    else:
                        j = torch.floor(u_act).to(torch.long).clamp(0, VREG_N_ROWS - 1)
                        k = (j + 1).clamp(max=VREG_N_ROWS - 1)
                        f = (u_act - j.float()).unsqueeze(-1)  # [n_phys, G, 1]
                        v_j = table_g[w_col, j, g_idx]         # [n_phys, G, W_cols]
                        v_k = table_g[w_col, k, g_idx]         # [n_phys, G, W_cols]
                        mat_gather_bytes += int(v_j.numel() * v_j.element_size() + v_k.numel() * v_k.element_size())
                        m_act = ((1.0 - f) * v_j + f * v_k).reshape(n_phys, VREG_D)
                else:
                    # Hierarchical 64-page x 64-offset sparse addressing (NO dense 4,096 softmax!)
                    x_act = xf.reshape(M, self.in_dim)[active_idx]
                    q_page, q_off = self.compute_hier_logits_fp32(x_act)  # [n_phys, G, 64]
                    if lookup_mode == "nearest":
                        p_id = q_page.argmax(dim=-1)
                        o_id = q_off.argmax(dim=-1)
                        r_idx = (p_id * 64 + o_id).clamp(0, VREG_N_ROWS - 1)
                        v_sel = table_g[w_col, r_idx, g_idx]  # [n_phys, G, W_cols] -> exact 1,024 B!
                        mat_gather_bytes += int(v_sel.numel() * v_sel.element_size())
                        m_act = v_sel.reshape(n_phys, VREG_D)
                    else:
                        tp = self.log_tp.clamp(-0.5, 3.5).exp()
                        to = self.log_to.clamp(-0.5, 3.5).exp()
                        p_prob_all = F.softmax(q_page * tp, dim=-1)
                        o_prob_all = F.softmax(q_off * to, dim=-1)
                        page_tbl = vec_store.page_table
                        if page_tbl is None:
                            tp_r = vec_store.table.view(W_store, 64, 64, VREG_D)
                            occ = (tp_r.abs().sum(dim=-1, keepdim=True) > 1e-3).float()
                            page_tbl = tp_r.sum(dim=2) / occ.sum(dim=2).clamp_min(1.0)
                        page_g = page_tbl.view(W_store, 64, G, W_cols)
                        table_pg = vec_store.get_table_pg(G)  # [W_store, G, 64, 64, W_cols]
                        chunk_sz = 256
                        k_pages = 4
                        out_chunks: list[torch.Tensor] = []
                        for s0 in range(0, n_phys, chunk_sz):
                            s1 = min(n_phys, s0 + chunk_sz)
                            wc = w_act[s0:s1]
                            pp = p_prob_all[s0:s1]  # [c, G, 64]
                            op = o_prob_all[s0:s1]  # [c, G, 64]
                            # Exact 2-level probability partition (weights sum to 1.0000 with zero distortion!):
                            #   M = sum_{p in topK} P(p) * sum_o P(o)*R[p,o] + sum_{p not in topK} P(p) * R_page[p]
                            top_p_prob, top_p_idx = torch.topk(pp, k=k_pages, dim=-1)  # [c, G, K]
                            pp_rest = pp.clone()
                            pp_rest.scatter_(-1, top_p_idx, 0.0)
                            pg_sel = page_g[wc]  # [c, 64, G, W_cols]
                            mat_gather_bytes += int(pg_sel.numel() * pg_sel.element_size())
                            m_rest = torch.einsum("cgp,cpgw->cgw", pp_rest, pg_sel)
                            v_pages = table_pg[wc[:, None, None], g_idx[:, :, None], top_p_idx]  # [c, G, K, 64, W_cols]
                            mat_gather_bytes += int(v_pages.numel() * v_pages.element_size())
                            m_fine_k = (v_pages * op.unsqueeze(2).unsqueeze(-1)).sum(dim=3)  # [c, G, K, W_cols]
                            m_fine = (m_fine_k * top_p_prob.unsqueeze(-1)).sum(dim=2)        # [c, G, W_cols]
                            out_chunks.append((m_fine + m_rest).reshape(s1 - s0, VREG_D))
                        m_act = torch.cat(out_chunks, dim=0)

                r_act = r_prob.reshape(M)[active_idx].unsqueeze(-1)
                m_act = m_act * r_act
                m_flat = m_full.reshape(M, VREG_D).clone()
                m_flat[active_idx] = m_act
                m_full = m_flat.view(B, T, VREG_D)

            if stats_acc is not None and not capturing:
                stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                stats_acc["physical_reads"] = stats_acc.get("physical_reads", 0) + n_phys
                stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + (M - n_phys)
                stats_acc["bytes_read"] = stats_acc.get("bytes_read", 0) + n_phys * bytes_per_lookup
                stats_acc["materialized_gather_bytes"] = stats_acc.get("materialized_gather_bytes", 0) + mat_gather_bytes
                if n_phys > 0:
                    vg_mean = v_gate.mean(dim=-1)
                    n_vg = int((phys_mask & (vg_mean < 0.25)).sum().item())
                    stats_acc["value_gated_reads"] = stats_acc.get("value_gated_reads", 0) + n_vg

            active_f = phys_mask.unsqueeze(-1).float()
            y = F.linear(m_full * v_gate, self.out_proj.weight, None)
            if self.out_proj.bias is not None:
                y = y + self.out_proj.bias * active_f
            if self.bound == "rmsnorm" and self.norm is not None:
                y = torch.where(active_f > 0.5, self.norm(y), y)
            y = y.to(dt)
        return (y.squeeze(1), m_full.squeeze(1), active_f.squeeze(1)) if orig_ndim == 2 else (y, m_full, active_f)


def _compute_direct_vreg_oracle_targets(
    prev_hist: torch.Tensor,
    vec_store: DeviceVectorTableStore,
    world_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EVAL-ONLY helper: on direct store-required prompts (`prev[t]==EQ` and `prev[t-3] in (Q, CONFLICT_Q)`),
    resolves ALL 8 slots `(ent, rel, slot=0..7)` by the exact public authority rule (`oracle_resolve_vreg_query_v10`),
    returning the winning slot's literal stored row (or an encoded TOK_UNK row on ties/missing keys).
    NEVER used during training or evolutionary selection!"""
    B, T_tot = prev_hist.shape
    T = T_tot - 3
    device = prev_hist.device
    ora_vec = torch.zeros((B, T, VREG_D), device=device, dtype=torch.float32)
    ora_mask = torch.zeros((B, T), device=device, dtype=torch.bool)
    p0 = prev_hist[:, 3:]
    p1 = prev_hist[:, 2:-1]
    p2 = prev_hist[:, 1:-2]
    p3 = prev_hist[:, 0:-3]
    is_dir = (p0 == TOK_EQ) & ((p3 == TOK_Q) | (p3 == TOK_CONFLICT_Q)) & (world_ids.unsqueeze(1) >= 0)
    nz = torch.nonzero(is_dir, as_tuple=False)
    if nz.numel() == 0:
        return ora_vec, ora_mask
    W_store = int(vec_store.table.shape[0])
    codec = vec_store.codec
    tbl_cpu = vec_store.table.detach().cpu().numpy()
    for idx_i in range(nz.shape[0]):
        b = int(nz[idx_i, 0].item())
        t = int(nz[idx_i, 1].item())
        wi = int(world_ids[b].item())
        if wi < 0 or wi >= W_store:
            continue
        ent_t = int(p2[b, t].item())
        rel_t = int(p1[b, t].item())
        recs: list[tuple[int, int, int]] = []  # (val_tok, authority, ridx)
        for sl in range(8):
            ridx = vreg_row_index_v10(ent_t, rel_t, slot=sl, codec=codec)
            ok, vt, au = decode_vreg_row_oracle_v10(tbl_cpu[wi, ridx])
            if ok:
                recs.append((vt, au, ridx))
        if recs:
            max_au = max(au for _, au, _ in recs)
            top = [(vt, ridx) for vt, au, ridx in recs if au == max_au]
            top_vals = sorted({vt for vt, _ in top})
            if len(top_vals) == 1:
                ora_vec[b, t] = vec_store.table[wi, top[0][1]]
            else:
                ora_vec[b, t] = torch.as_tensor(
                    encode_vreg_row_v10(ent_t, rel_t, TOK_UNK, authority=max_au, slot_idx=0, valid=1.0),
                    device=device, dtype=torch.float32,
                )
        else:
            ora_vec[b, t] = torch.as_tensor(
                encode_vreg_row_v10(ent_t, rel_t, TOK_UNK, authority=1, slot_idx=0, valid=1.0),
                device=device, dtype=torch.float32,
            )
        ora_mask[b, t] = True
    return ora_vec, ora_mask


# ---------------------------------------------------------------------------
# Versioned Vector-Register Interface Spec & Hosted Model Wrapper
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VectorRegisterGeneV10:
    """Versioned specification for the Evo10 vector-to-register interface."""
    backend: str = "vector_table"         # "vector_table"
    addr_mode: str = "scalar_interp"      # "scalar_interp" | "hier64x64"
    n_groups: int = 256                   # 256 | 16 | 1 (any power of 2 in 1..256)
    codec: str = "vreg_v1_struct"         # "vreg_v1_struct" | "vreg_v1_perm"
    lookup_mode: str = "interp"           # "interp" | "nearest"
    query_source: str = "recent_tokens"   # "recent_tokens" | "recent_tokens_plus_state"
    return_path: str = "output_residual"  # "output_residual" | "recurrent_update"
    n_reads: int = 1                      # 1 | 2 sequential reads
    query_window: int = 4                 # causal token tap window
    adapter_dim: int = 128                # return adapter hidden dim (external vector width ALWAYS stays 256!)
    skip_bias_init: float = 2.0
    val_gate_bias_init: float = 1.0
    state_ema_bias: float = 0.0
    query_delay_tap: int = 0

    def __post_init__(self) -> None:
        ng = int(self.n_groups)
        if ng not in VREG_VALID_GROUPS:
            raise ValueError(f"Invalid n_groups={ng}; expected power of 2 in {VREG_VALID_GROUPS}")
        am = self.addr_mode if self.addr_mode in VREG_ADDR_MODES else "scalar_interp"
        cd = self.codec if self.codec in VREG_CODECS else "vreg_v1_struct"
        lm = self.lookup_mode if self.lookup_mode in VREG_LOOKUP_MODES else "interp"
        object.__setattr__(self, "addr_mode", am)
        object.__setattr__(self, "n_groups", ng)
        object.__setattr__(self, "codec", cd)
        object.__setattr__(self, "lookup_mode", lm)
        object.__setattr__(self, "n_reads", 2 if int(self.n_reads) >= 2 else 1)

    @property
    def adapter_state_floats(self) -> int:
        return int(self.adapter_dim) if self.return_path == "recurrent_update" else 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VectorRegisterGeneV10":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @property
    def canonical_key(self) -> str:
        c_tag = "str" if self.codec == "vreg_v1_struct" else "prm"
        a_tag = "sc" if self.addr_mode == "scalar_interp" else "h64"
        h = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:8]
        return f"VR10_{a_tag}_G{self.n_groups}_{c_tag}_{self.lookup_mode[:4]}_R{self.n_reads}_{h}"

    def short_label(self) -> str:
        c_tag = "struct" if self.codec == "vreg_v1_struct" else "perm"
        a_tag = "sc" if self.addr_mode == "scalar_interp" else "h64"
        return f"vec({a_tag})G{self.n_groups}/{c_tag}/{self.lookup_mode}/R{self.n_reads}/{self.return_path[:3]}"


class Evo10VectorHostedModel(nn.Module):
    """Wraps any verified recurrent Evo10 host with Wybren's 256-wide vector-to-register interface.

    Preserves native host width & state untouched (`1,024` / `4,096` / `1,152`), uses a full `256`-wide
    external memory interface (NEVER clipped to `adapter_dim`), accounts for address-projection and
    adapter parameters separately, and yields bit-exact `0.0` native parity when `zero_adapter_gates_()` is called!
    """

    def __init__(
        self,
        host_id: str,
        vgene: VectorRegisterGeneV10,
        seed: int = 42,
        access_disabled: bool = False,
        vocab_size: int = VOCAB_SIZE_V10,
    ):
        super().__init__()
        cyc = verify_host_has_feedback_cycle_v10(host_id)
        if not cyc["has_feedback_cycle"]:
            raise ValueError(f"Host '{host_id}' lacks a delayed feedback cycle (required by Evo10): {cyc}")
        cat = build_evo10_host_catalog()
        hspec = cat[host_id]
        self.host_id = host_id
        self.host_kind = hspec["host_kind"]
        self.vgene = vgene
        self.access_disabled_default = bool(access_disabled)
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.uses_register = not self.access_disabled_default
        self.backend = "vector_table"

        torch.manual_seed(seed)
        if self.host_kind == "genome_v6":
            self.host = build_model_v6(hspec["genome_obj"], seed=seed, device=torch.device("cpu"))
        else:
            self.host = build_model_v9(hspec["genome_obj"], seed=seed, device=torch.device("cpu"))

        self.native_state_floats = int(hspec["native_state_floats"])
        self.total_state_floats = self.native_state_floats
        self.adapter_state_floats = int(vgene.adapter_state_floats)
        self.default_force_fp32 = bool(hspec.get("force_fp32", False))
        self.scratch_state_floats = 0
        self.scratch_state_bytes = 0

        D_a = int(vgene.adapter_dim)
        W_win = int(vgene.query_window)
        self.D_a = D_a
        self.W = W_win
        self.hist_len = max(4, W_win + int(vgene.query_delay_tap))
        self.tok_hist_state_bytes = int(self.hist_len * 8)
        self.combined_live_state_bytes = (self.native_state_floats + self.adapter_state_floats) * 4 + self.tok_hist_state_bytes

        # Identical world-independent public token bus exposed to BOTH enabled & access_disabled controls!
        bus_tab = torch.zeros((vocab_size + 1, REG_KEY_DIM * 2), dtype=torch.float32)
        bus_tab[:64, :REG_KEY_DIM] = torch.tensor(PUBLIC_ENT_KEY_BASIS, dtype=torch.float32)
        bus_tab[:64, REG_KEY_DIM:] = torch.tensor(PUBLIC_REL_KEY_BASIS, dtype=torch.float32)
        self.register_buffer("pub_tok_bus", bus_tab, persistent=False)

        self.if_tok_emb = nn.Embedding(vocab_size + 1, 16)
        nn.init.normal_(self.if_tok_emb.weight, std=0.05)
        tap_feat_dim = W_win * (REG_KEY_DIM * 2 + 16)
        self.q_tok_proj = nn.Sequential(
            nn.Linear(tap_feat_dim, D_a, bias=True),
            nn.RMSNorm(D_a),
        )

        # Matched public-bus auxiliary residual (identical for enabled & access_disabled!)
        self.bus_aux_head = nn.Linear(D_a, vocab_size, bias=False)
        nn.init.normal_(self.bus_aux_head.weight, std=0.025)
        self.bus_gate = nn.Parameter(torch.tensor(0.25))

        self.q_state_proj: nn.Module | None = None
        if vgene.query_source == "recent_tokens_plus_state":
            self.q_state_proj = nn.Sequential(
                nn.Linear(vocab_size + (D_a if vgene.return_path == "recurrent_update" else 0), D_a, bias=True),
                nn.RMSNorm(D_a),
            )

        self.read1 = VectorTableReadV10(D_a, D_a, n_groups=vgene.n_groups, bound="rmsnorm", addr_mode=vgene.addr_mode)
        with torch.no_grad():
            self.read1.skip_head.bias.fill_(float(vgene.skip_bias_init))
            self.read1.val_gate.bias.fill_(float(vgene.val_gate_bias_init))

        self.read2: VectorTableReadV10 | None = None
        self.q2_proj: nn.Module | None = None
        if vgene.n_reads >= 2:
            self.q2_proj = nn.Sequential(
                nn.Linear(D_a + D_a + VREG_D + 1, D_a, bias=True),
                nn.RMSNorm(D_a),
            )
            self.read2 = VectorTableReadV10(D_a, D_a, n_groups=vgene.n_groups, bound="rmsnorm", addr_mode=vgene.addr_mode)
            with torch.no_grad():
                self.read2.skip_head.bias.fill_(float(vgene.skip_bias_init))
                self.read2.val_gate.bias.fill_(float(vgene.val_gate_bias_init))

        self.rec_gate_proj: nn.Linear | None = None
        self.rec_norm: nn.RMSNorm | None = None
        if vgene.return_path == "recurrent_update":
            self.rec_gate_proj = nn.Linear(D_a * 2, D_a, bias=True)
            with torch.no_grad():
                self.rec_gate_proj.bias.fill_(float(vgene.state_ema_bias))
            self.rec_norm = nn.RMSNorm(D_a, eps=1.0)

        self.read_out_head = nn.Linear(D_a, vocab_size, bias=False)
        nn.init.normal_(self.read_out_head.weight, std=0.04)
        self.res_gate = nn.Parameter(torch.tensor(1.0))

    def zero_adapter_gates_(self) -> "Evo10VectorHostedModel":
        with torch.no_grad():
            self.res_gate.zero_()
            self.bus_gate.zero_()
        return self

    def param_breakdown(self) -> dict[str, int]:
        hp = sum(p.numel() for p in self.host.parameters())
        addr_p = self.read1.address_param_count() + (self.read2.address_param_count() if self.read2 is not None else 0)
        tot = sum(p.numel() for p in self.parameters())
        return {
            "total_parameters": tot,
            "host_parameters": hp,
            "address_proj_parameters": addr_p,
            "other_adapter_parameters": tot - hp - addr_p,
            "adapter_parameters": tot - hp,
        }

    def host_vs_adapter_params(self) -> tuple[int, int]:
        pb = self.param_breakdown()
        return pb["host_parameters"], pb["adapter_parameters"]

    def forward_logits(
        self,
        tokens: torch.Tensor,
        init_state: tuple[torch.Tensor, dict | None] | None = None,
        return_final_state: bool = False,
        return_diag: bool = False,
        force_fp32: bool = False,
        world_store: DeviceVectorTableStore | None = None,
        world_ids: torch.Tensor | None = None,
        disable_reads: bool | None = None,
        lookup_mode: str | None = None,
        oracle_direct_mode: bool = False,
        **kwargs,
    ):
        B, T = tokens.shape
        device = tokens.device
        # UNCONDITIONAL disabled enforcement + host-boundary precision policy!
        eff_disable = True if self.access_disabled_default else bool(disable_reads or False)
        eff_oracle = False if eff_disable else bool(oracle_direct_mode)
        eff_fp32 = bool(force_fp32 or self.default_force_fp32)
        eff_lookup = self.vgene.lookup_mode if lookup_mode is None else str(lookup_mode)

        host_init = None
        prev_tok_hist = None
        prev_a_state = None
        if init_state is not None:
            host_init = (init_state[0], None)
            aux = init_state[1] if len(init_state) > 1 else None
            if isinstance(aux, dict):
                prev_tok_hist = aux.get("tok_hist")
                prev_a_state = aux.get("a_state")

        host_kw: dict = {"init_state": host_init, "return_final_state": return_final_state, "return_diag": return_diag, "force_fp32": eff_fp32}
        if self.host_kind == "genome_v6":
            host_out = self.host.forward_logits(tokens, **host_kw)
        else:
            host_out = self.host.forward_logits(tokens, world_store=None, world_ids=None, **host_kw)

        if return_final_state and return_diag:
            host_logits, host_st, host_diag = host_out
        elif return_final_state:
            host_logits, host_st = host_out
            host_diag = None
        elif return_diag:
            host_logits, host_diag = host_out
            host_st = None
        else:
            host_logits = host_out
            host_st = None
            host_diag = None

        if init_state is None:
            prev = torch.cat([torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]], dim=1)
        else:
            prev = tokens

        if prev_tok_hist is None:
            left_pad = torch.full((B, self.hist_len), self.bos_id, device=device, dtype=torch.long)
        else:
            left_pad = prev_tok_hist.to(device=device, dtype=torch.long).clone()
        full_prev = torch.cat((left_pad, prev), dim=1)
        next_tok_hist = full_prev[:, -self.hist_len :].detach().clone()

        d0 = int(self.vgene.query_delay_tap)
        tap_feats = []
        for k in range(self.W):
            off = self.hist_len - d0 - k
            tk = full_prev[:, off : off + T]
            bus_k = F.embedding(tk, self.pub_tok_bus)
            emb_k = self.if_tok_emb(tk).float()
            tap_feats.append(torch.cat((bus_k, emb_k), dim=-1))
        u_tok = torch.cat(tap_feats, dim=-1)

        stats_acc: dict | None = {} if (return_diag and not _is_cuda_capturing(device)) else None

        with torch.amp.autocast("cuda", enabled=False):
            h_tok = self.q_tok_proj(u_tok.float())
            bus_delta = self.bus_gate * self.bus_aux_head(h_tok)

            ora_vec = ora_mask = None
            if eff_oracle and (not self.training) and (world_store is not None) and (world_ids is not None):
                ora_vec, ora_mask = _compute_direct_vreg_oracle_targets(full_prev[:, self.hist_len - 3 :], world_store, world_ids)

            host_sig = F.softmax(host_logits.float(), dim=-1)

            if self.vgene.return_path == "output_residual":
                q1_in = h_tok + self.q_state_proj(host_sig) if self.q_state_proj is not None else h_tok
                r1_y, r1_m, r1_a = self.read1.forward_read_rich(
                    q1_in, world_store, world_ids, disable_reads=eff_disable,
                    lookup_mode=eff_lookup, stats_acc=stats_acc, oracle_vec=ora_vec, oracle_mask=ora_mask,
                )
                r_tot = r1_y
                if self.read2 is not None and self.q2_proj is not None:
                    q2_in = self.q2_proj(torch.cat((q1_in, r1_y, r1_m, r1_a), dim=-1))
                    r2_y, _, _ = self.read2.forward_read_rich(
                        q2_in, world_store, world_ids, disable_reads=eff_disable,
                        lookup_mode=eff_lookup, stats_acc=stats_acc,
                    )
                    r_tot = r1_y + r2_y
                read_delta = self.res_gate * self.read_out_head(r_tot)
                next_a_state = None
            else:
                a_st = torch.zeros((B, self.D_a), device=device, dtype=torch.float32) if prev_a_state is None else prev_a_state.to(device=device, dtype=torch.float32).clone()
                out_steps = []
                for t in range(T):
                    ht_t = h_tok[:, t]
                    q1_t = ht_t + self.q_state_proj(torch.cat((host_sig[:, t], a_st), dim=-1)) if self.q_state_proj is not None else ht_t
                    ov_t = ora_vec[:, t] if ora_vec is not None else None
                    om_t = ora_mask[:, t] if ora_mask is not None else None
                    r1_y, r1_m, r1_a = self.read1.forward_read_rich(
                        q1_t, world_store, world_ids, disable_reads=eff_disable,
                        lookup_mode=eff_lookup, stats_acc=stats_acc, oracle_vec=ov_t, oracle_mask=om_t,
                    )
                    r_t = r1_y
                    if self.read2 is not None and self.q2_proj is not None:
                        q2_t = self.q2_proj(torch.cat((q1_t, r1_y, r1_m, r1_a), dim=-1))
                        r2_y, _, _ = self.read2.forward_read_rich(
                            q2_t, world_store, world_ids, disable_reads=eff_disable,
                            lookup_mode=eff_lookup, stats_acc=stats_acc,
                        )
                        r_t = r1_y + r2_y
                    g_u = torch.sigmoid(self.rec_gate_proj(torch.cat((a_st, r_t), dim=-1)))
                    a_st = self.rec_norm((1.0 - g_u) * a_st + g_u * torch.tanh(r_t))
                    out_steps.append(a_st)
                read_delta = self.res_gate * self.read_out_head(torch.stack(out_steps, dim=1))
                next_a_state = a_st.detach().clone()

            logits_f = host_logits.float() + bus_delta + read_delta

        out_state = None
        if return_final_state:
            aux_out = {"tok_hist": next_tok_hist}
            if next_a_state is not None:
                aux_out["a_state"] = next_a_state
            out_state = (host_st[0], aux_out)

        diag = None
        if return_diag:
            diag = dict(host_diag or {})
            diag["reg_stats"] = stats_acc or {}
            if next_a_state is not None and "max_abs_psi" in diag:
                diag["max_abs_psi"] = torch.maximum(diag["max_abs_psi"].float(), next_a_state.abs().max().float())

        if return_final_state and return_diag:
            return logits_f, out_state, diag
        if return_final_state:
            return logits_f, out_state
        if return_diag:
            return logits_f, diag
        return logits_f
