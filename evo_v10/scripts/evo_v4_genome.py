"""HilbertDelta Evolution v4 — Canonical, Identity-Preserving, Open-Freedom EvoArch.

Directly resolves every architectural & experimental finding from Astra's Evo3 audit
(docs/hilbert_evo3_gemini.md) while keeping Evo3 untouched in a separate v4 namespace:

  1. Canonical Active Representation (canonical_spec / canonical_key):
       - Retains full raw GenomeV4 for heredity, while computing an exact canonical
         active specification stripping all dormant genes (actual rounded layer_widths,
         ordered query_slots, enabled ops/couplings/gains only).
       - Model construction uses ONLY canonical_spec(), so dormant genes never shift RNG
         and zero bit-identical duplicates can ever consume separate search slots!
  2. Repaired Ordered Multi-Hop Queries (0 <= q1_slot <= q2_slot <= layers):
       - Allows both queries before the same block in strict Q1 -> Q2 order, or post-final
         block (slot == layers). Resets per-tick query accumulator and feeds final tick's
         exact mean to p_elem_bind. Preserves v3_compat=True for regression checks.
  3. Identity-Preserving Write Geometry & Binders:
       - Uses directional box projection _box_project(p, d) (largest common lambda in [0,1]
         keeping all coords inside [-2.999, +2.999]): exact zero-update identity (0.000000
         idle drift after 64+ steps!), exact direction preservation, exact orthogonal
         invariance for delta_proj! Retains *_legacy squashing variants as controls.
       - Tracks pre-clamp exceedances, saturation fraction, and per-bank update RMS.
  4. Active-Only Gain Tiles & Explicit Slow/Fast Pairing:
       - Allocates strictly K * ceil(d_bind / 64) gain outputs (zero dead zero-grad outputs!).
       - Explicit pair_mode in {'half_roll', 'matched_sf'} (true Slow<->Fast pairing for 25/75).
  5. Astra Section 4 Architectural Freedoms:
       - write_slot in 0..layers + write_commit in {'immediate', 'delayed'} (interior provisional
         write + re-read vs delayed-commit control, keeping far-side write_slot==layers unchanged!)
       - stash_mode in {'none', 'prev_pos', 'prev_delta', 'lagged_ref', 'gated_clipboard',
         'gated_frac', 'shadow_undo'} + lifted main state cap up to 1024 floats (enabling
         256+256 vs 512+0 and 512+512 vs 1024+0 comparisons!)
       - mix_mode in {'dense', 'grouped', 'shared_banks'} (bank-local vs dense mixing + distinct
         per-bank learnable gate biases!)
       - surprise_input in {'none', 'mag', 'signed', 'shuffled'} (expected-input discrepancy gate
         + causal shuffled-residual control!)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from evo_v4_arena import BITS, BOS_ID, VOCAB_SIZE

# Safety caps (lifted to 1024 main / 1536 total so 512+0 and 1024+0 equivalence controls fit cleanly!)
MAX_TOTAL_MAIN_FLOATS = 1024
MAX_TOTAL_STATE_FLOATS = 1536
MAX_PARAMS_SAFETY = 4_000_000

# Gene domains
N_VECTORS_CHOICES = (1, 2, 4)
VEC_DIM_CHOICES = (64, 128, 256, 512)
COUPLING_CHOICES = ("independent", "ring_cascade", "all_to_all_gate")
SLOW_FRAC_CHOICES = (0.25, 0.50, 0.75)
PAIR_MODE_CHOICES = ("half_roll", "matched_sf")
STASH_CHOICES = ("none", "prev_pos", "prev_delta", "lagged_ref", "gated_clipboard", "gated_frac", "shadow_undo")
MIX_MODE_CHOICES = ("dense", "grouped", "shared_banks")

D_READ_CHOICES = (64, 96, 128, 160)
LAYERS_CHOICES = (1, 2, 3, 4)
UNITS_CHOICES = (192, 288, 384, 512, 640)
WIDTH_PROFILE_CHOICES = ("uniform", "front_heavy", "back_heavy", "diamond", "bottleneck")
INTERACTION_CHOICES = ("swiglu", "psimul", "signed_bilin")
WRITER_IN_CHOICES = ("plain", "hidden", "concept")

READ_OP_CHOICES = ("hadamard", "diff", "complex_rot", "circ_shift", "abs_gate")
N_QUERIES_CHOICES = (1, 2)
QUERY_OP_CHOICES = ("hadamard_self", "group_proj", "complex_conj", "l2_contrast", "cubic_bind")
THINK_TICKS_CHOICES = (1, 2)
SURPRISE_INPUT_CHOICES = ("none", "mag", "signed", "shuffled")

WRITE_COMMIT_CHOICES = ("immediate", "delayed")
WRITER_MODE_CHOICES = ("single", "dual_reflex", "dual_parallel")
WRITE_RULE_CHOICES = ("ema", "delta_proj", "ortho_rot", "surprise_gate", "dual_gate", "delta_proj_legacy")
BIND_OP_CHOICES = ("einstein_f2s", "tanh_f2s", "bidir_asym", "corrective_f2s", "none", "tanh_f2s_legacy")
WRITE_GAIN_CHOICES = ("fixed", "scalar", "tile")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    u, g = x.chunk(2, dim=-1)
    return F.silu(u) * g


def _box_project(p: torch.Tensor, d: torch.Tensor, limit: float = 2.999, group_dim: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Identity-preserving directional box projection!

    Multiplies intended displacement `d` by the largest common scalar lambda in [0, 1]
    (per sample or per group_dim tile) keeping every coordinate of `p + lambda * d` inside
    [-limit, +limit]. Guarantees:
      - At d == 0: exact identity (p_new == p, 0.000000 drift!).
      - Exact direction preservation (proportional scaling of d).
      - Exact orthogonal invariance when d lies in a subspace!
    Returns (p_new, pre_exceed_count).
    """
    raw = p + d
    pre_exceed = (raw.abs() > 3.0).float().sum()
    p_safe = p.clamp(-limit, limit)
    abs_d = d.abs()
    room = torch.where(d >= 0.0, (limit - p_safe).clamp_min(0.0), (limit + p_safe).clamp_min(0.0))
    # Safe denominator: when abs_d <= 1e-7, ratio is >= 1.0 so it never restricts lambda!
    ratio = torch.where(abs_d > 1e-7, room / (abs_d + 1e-7), torch.ones_like(abs_d))
    if group_dim is not None and p.shape[-1] % group_dim == 0:
        B, D = p.shape
        lam = ratio.view(B, D // group_dim, group_dim).amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        p_new = (p_safe.view(B, D // group_dim, group_dim) + lam * d.view(B, D // group_dim, group_dim)).reshape(B, D)
    else:
        lam = ratio.amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        p_new = p_safe + lam * d
    return p_new, pre_exceed


def compute_layer_widths(layers: int, units: int, profile: str) -> tuple[int, ...]:
    if layers == 1:
        return (max(32, (units // 16) * 16),)
    if profile == "uniform":
        weights = [1.0] * layers
    elif profile == "front_heavy":
        weights = [float(layers - i + 0.5) for i in range(layers)]
    elif profile == "back_heavy":
        weights = [float(i + 1.5) for i in range(layers)]
    elif profile == "diamond":
        mid = (layers - 1) / 2.0
        weights = [float(layers - abs(i - mid) + 0.5) for i in range(layers)]
    elif profile == "bottleneck":
        mid = (layers - 1) / 2.0
        weights = [float(abs(i - mid) + 1.0) for i in range(layers)]
    else:
        raise ValueError(profile)
    wsum = sum(weights)
    return tuple(max(32, int(round((units * w / wsum) / 16.0)) * 16) for w in weights)


@dataclass(frozen=True, order=True)
class GenomeV4:
    # 1. State Topology & Mixing
    n_vectors: int = 1
    vec_dim: int = 256
    vector_coupling: str = "independent"
    mix_mode: str = "dense"
    slow_frac: float = 0.50
    pair_mode: str = "half_roll"
    stash_mode: str = "none"
    # 2. Brain Geometry
    d_read: int = 96
    layers: int = 2
    units: int = 384
    width_profile: str = "uniform"
    interaction: str = "swiglu"
    writer_in: str = "plain"
    # 3. Ordered Multi-Hop Queries, Micro-Pondering & Unexpected Evidence
    read_op: str = "hadamard"
    n_queries: int = 1
    q1_slot: int = 1       # 0 .. layers (inclusive; layers = after last block!)
    q2_slot: int = 2       # q1_slot <= q2_slot <= layers
    query_op_1: str = "hadamard_self"
    query_op_2: str = "group_proj"
    think_ticks: int = 1
    surprise_input: str = "none"
    # 4. Write Timing, Multi-Writer & Identity-Preserving Physics
    write_slot: int = 2    # 0 .. layers (layers = classic far-side write!)
    write_commit: str = "immediate"
    writer_mode: str = "single"
    write_rule_1: str = "ema"
    write_rule_2: str = "surprise_gate"
    bind_op: str = "einstein_f2s"
    write_gain: str = "fixed"

    @property
    def main_state_dim(self) -> int:
        return self.n_vectors * self.vec_dim

    @property
    def stash_floats(self) -> int:
        if self.stash_mode == "none":
            return 0
        if self.stash_mode == "gated_frac":
            return self.main_state_dim // 2
        return self.main_state_dim

    @property
    def total_state_floats(self) -> int:
        return self.main_state_dim + self.stash_floats

    def validate(self) -> None:
        if self.n_vectors not in N_VECTORS_CHOICES:
            raise ValueError(f"Invalid n_vectors={self.n_vectors}")
        if self.vec_dim not in VEC_DIM_CHOICES:
            raise ValueError(f"Invalid vec_dim={self.vec_dim}")
        if not (128 <= self.main_state_dim <= MAX_TOTAL_MAIN_FLOATS):
            raise ValueError(f"main_state_dim={self.main_state_dim} out of [128, {MAX_TOTAL_MAIN_FLOATS}]")
        if self.total_state_floats > MAX_TOTAL_STATE_FLOATS:
            raise ValueError(f"total_state_floats={self.total_state_floats} > {MAX_TOTAL_STATE_FLOATS}")
        if self.vector_coupling not in COUPLING_CHOICES:
            raise ValueError(self.vector_coupling)
        if self.mix_mode not in MIX_MODE_CHOICES:
            raise ValueError(self.mix_mode)
        if self.slow_frac not in SLOW_FRAC_CHOICES:
            raise ValueError(self.slow_frac)
        if self.pair_mode not in PAIR_MODE_CHOICES:
            raise ValueError(self.pair_mode)
        if self.stash_mode not in STASH_CHOICES:
            raise ValueError(self.stash_mode)
        if self.d_read not in D_READ_CHOICES:
            raise ValueError(self.d_read)
        if self.layers not in LAYERS_CHOICES:
            raise ValueError(self.layers)
        if self.units not in UNITS_CHOICES:
            raise ValueError(self.units)
        if self.width_profile not in WIDTH_PROFILE_CHOICES:
            raise ValueError(self.width_profile)
        if self.interaction not in INTERACTION_CHOICES:
            raise ValueError(self.interaction)
        if self.writer_in not in WRITER_IN_CHOICES:
            raise ValueError(self.writer_in)
        if self.read_op not in READ_OP_CHOICES:
            raise ValueError(self.read_op)
        if self.n_queries not in N_QUERIES_CHOICES:
            raise ValueError(self.n_queries)
        if not (0 <= self.q1_slot <= self.layers):
            raise ValueError(f"q1_slot={self.q1_slot} out of [0, {self.layers}]")
        if not (self.q1_slot <= self.q2_slot <= self.layers):
            raise ValueError(f"q2_slot={self.q2_slot} must satisfy q1_slot <= q2_slot <= layers")
        if self.query_op_1 not in QUERY_OP_CHOICES or self.query_op_2 not in QUERY_OP_CHOICES:
            raise ValueError("Invalid query_op")
        if self.think_ticks not in THINK_TICKS_CHOICES:
            raise ValueError(self.think_ticks)
        if self.surprise_input not in SURPRISE_INPUT_CHOICES:
            raise ValueError(self.surprise_input)
        if not (0 <= self.write_slot <= self.layers):
            raise ValueError(f"write_slot={self.write_slot} out of [0, {self.layers}]")
        if self.write_commit not in WRITE_COMMIT_CHOICES:
            raise ValueError(self.write_commit)
        if self.writer_mode not in WRITER_MODE_CHOICES:
            raise ValueError(self.writer_mode)
        if self.write_rule_1 not in WRITE_RULE_CHOICES or self.write_rule_2 not in WRITE_RULE_CHOICES:
            raise ValueError("Invalid write_rule")
        if self.bind_op not in BIND_OP_CHOICES:
            raise ValueError(self.bind_op)
        if self.write_gain not in WRITE_GAIN_CHOICES:
            raise ValueError(self.write_gain)

    def canonical_spec(self) -> dict:
        """Exact canonical active computation descriptor (strips ALL dormant/inactive genes!).

        Two genomes with identical canonical_spec() build bit-identical models with identical
        parameter counts, RNG initialization, forward logits, and backward gradients.
        """
        self.validate()
        widths = list(compute_layer_widths(self.layers, self.units, self.width_profile))
        q_slots = [self.q1_slot] if self.n_queries == 1 else [self.q1_slot, self.q2_slot]
        q_ops = [self.query_op_1] if self.n_queries == 1 else [self.query_op_1, self.query_op_2]
        w_rules = [self.write_rule_1] if self.writer_mode == "single" else [self.write_rule_1, self.write_rule_2]
        # Coupling & bank-local mixing only matter when n_vectors > 1
        coupling = self.vector_coupling if self.n_vectors > 1 else "independent"
        mix_mode = self.mix_mode if self.n_vectors > 1 else "dense"
        # Gain only acts when bind_op != 'none'
        gain = self.write_gain if self.bind_op != "none" else "fixed"
        # Write commit control only acts at interior write_slot < layers
        w_commit = self.write_commit if self.write_slot < self.layers else "far_side"
        # Pair mode only differs from half_roll when slow_frac != 0.50
        p_mode = self.pair_mode if self.slow_frac != 0.50 else "half_roll"

        return {
            "n_vectors": self.n_vectors,
            "vec_dim": self.vec_dim,
            "vector_coupling": coupling,
            "mix_mode": mix_mode,
            "slow_frac": self.slow_frac,
            "pair_mode": p_mode,
            "stash_mode": self.stash_mode,
            "d_read": self.d_read,
            "layer_widths": widths,
            "interaction": self.interaction,
            "writer_in": self.writer_in,
            "read_op": self.read_op,
            "query_slots": q_slots,
            "query_ops": q_ops,
            "think_ticks": self.think_ticks,
            "surprise_input": self.surprise_input,
            "write_slot": self.write_slot,
            "write_commit": w_commit,
            "writer_mode": self.writer_mode,
            "write_rules": w_rules,
            "bind_op": self.bind_op,
            "write_gain": gain,
        }

    @property
    def canonical_key(self) -> str:
        spec = self.canonical_spec()
        canon_json = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        h = hashlib.sha1(canon_json.encode("utf-8")).hexdigest()[:8]
        w_str = "-".join(str(w) for w in spec["layer_widths"])
        return (
            f"V{spec['n_vectors']}x{spec['vec_dim']}_{spec['mix_mode'][:3]}_{spec['stash_mode'][:4]}_"
            f"d{spec['d_read']}_L{len(spec['layer_widths'])}[{w_str}]_"
            f"Q{len(spec['query_slots'])}W{spec['write_slot']}_{spec['write_rules'][0][:4]}_{spec['bind_op'][:4]}_{h}"
        )

    @property
    def key(self) -> str:
        return self.canonical_key


def canonical_distance(a: GenomeV4, b: GenomeV4) -> int:
    """Active-only architectural distance (never inflated by dormant genes!)."""
    sa, sb = a.canonical_spec(), b.canonical_spec()
    return sum(1 for k in sa if sa[k] != sb[k])


def _canonicalize_dict_v4(d: dict) -> dict:
    # Ensure main_state_dim in [128, MAX_TOTAL_MAIN_FLOATS]
    while d["n_vectors"] * d["vec_dim"] < 128:
        d["vec_dim"] = 128 if d["vec_dim"] == 64 else 256
    while d["n_vectors"] * d["vec_dim"] > MAX_TOTAL_MAIN_FLOATS:
        if d["vec_dim"] > 64:
            d["vec_dim"] = {512: 256, 256: 128, 128: 64}[d["vec_dim"]]
        else:
            d["n_vectors"] = max(1, d["n_vectors"] // 2)
    # Enforce total_state_floats <= MAX_TOTAL_STATE_FLOATS
    extra = 0 if d["stash_mode"] == "none" else (d["n_vectors"] * d["vec_dim"] // 2 if d["stash_mode"] == "gated_frac" else d["n_vectors"] * d["vec_dim"])
    if d["n_vectors"] * d["vec_dim"] + extra > MAX_TOTAL_STATE_FLOATS:
        d["stash_mode"] = "none"
    # Order query slots 0 <= q1_slot <= q2_slot <= layers
    L = d["layers"]
    q1 = max(0, min(L, d["q1_slot"]))
    q2 = max(0, min(L, d["q2_slot"]))
    if q1 > q2:
        q1, q2 = q2, q1
    d["q1_slot"], d["q2_slot"] = q1, q2
    d["write_slot"] = max(0, min(L, d["write_slot"]))
    if d["n_vectors"] == 1:
        d["vector_coupling"] = "independent"
        d["mix_mode"] = "dense"
    return d


# 12 Scientifically Principled Founders covering Evo3 winners + every new Evo4 freedom & equivalence control!
FOUNDERS_V4: tuple[GenomeV4, ...] = (
    # 0. Exact v30-RTW baseline (1x256, far-side write, ema + einstein) — Anchor reference!
    GenomeV4(),
    # 1. Evo3 Gen-4 H200 Champion: 4x128 + prev_delta + front_heavy + scalar gain
    GenomeV4(n_vectors=4, vec_dim=128, stash_mode="prev_delta", d_read=96, layers=2, units=384, width_profile="front_heavy", write_gain="scalar"),
    # 2. Equivalence Control A: 4x128 + prev_pos (tests linear equivalence vs prev_delta!)
    GenomeV4(n_vectors=4, vec_dim=128, stash_mode="prev_pos", d_read=96, layers=2, units=384, width_profile="front_heavy", write_gain="scalar"),
    # 3. Equivalence Control B: 1x512 + none (512+0 vs 256+256 capacity control!)
    GenomeV4(n_vectors=1, vec_dim=512, stash_mode="none", d_read=96, layers=2, units=384, width_profile="front_heavy", write_gain="scalar"),
    # 4. Evo3 H200 #2 Champion: 1x256 + gated_clipboard + 1L d128 + scalar gain
    GenomeV4(n_vectors=1, vec_dim=256, stash_mode="gated_clipboard", d_read=128, layers=1, q1_slot=0, q2_slot=1, write_slot=1, units=384, write_gain="scalar"),
    # 5. Astra Section 4.1 — Interior Write Slot + Re-Read (write_slot=1, immediate)
    GenomeV4(n_vectors=1, vec_dim=256, stash_mode="gated_frac", layers=2, q1_slot=0, q2_slot=2, write_slot=1, write_commit="immediate", write_gain="scalar"),
    # 6. Astra Section 4.1 — Delayed-Commit Control (write_slot=1, delayed)
    GenomeV4(n_vectors=1, vec_dim=256, stash_mode="gated_frac", layers=2, q1_slot=0, q2_slot=2, write_slot=1, write_commit="delayed", write_gain="scalar"),
    # 7. Astra Section 4.2 — Learned Lagged Reference (s_new = s + alpha(h)*(p_new - s), read p - s)
    GenomeV4(n_vectors=2, vec_dim=256, vector_coupling="ring_cascade", stash_mode="lagged_ref", d_read=128, layers=2, write_gain="tile"),
    # 8. Astra Section 4.3 — Grouped Bank-Local Mixing (4x128 grouped + per-bank biases + matched_sf 75% Slow)
    GenomeV4(n_vectors=4, vec_dim=128, mix_mode="grouped", vector_coupling="ring_cascade", slow_frac=0.75, pair_mode="matched_sf", stash_mode="prev_delta", write_gain="tile"),
    # 9. Astra Section 4.4 — Unexpected Evidence Discrepancy Gate (surprise_input='signed' + shadow_undo + surprise_gate)
    GenomeV4(n_vectors=1, vec_dim=256, stash_mode="shadow_undo", surprise_input="signed", write_rule_1="surprise_gate", write_gain="tile"),
    # 10. Repaired Ordered 2-Hop Query (Q1=hadamard @0 -> Q2=cubic @2) + Identity-Preserving Delta-Proj Dual Parallel!
    GenomeV4(n_vectors=1, vec_dim=256, n_queries=2, q1_slot=0, q2_slot=2, query_op_1="hadamard_self", query_op_2="cubic_bind", writer_mode="dual_parallel", write_rule_1="ema", write_rule_2="delta_proj", read_op="circ_shift"),
    # 11. Shared Modular Banks (4x128 shared_banks) + Gated Fraction Stash (lean speed/efficiency!)
    GenomeV4(n_vectors=4, vec_dim=128, mix_mode="shared_banks", stash_mode="gated_frac", layers=2, write_gain="scalar"),
)


_GENE_CHOICES_V4 = {
    "n_vectors": N_VECTORS_CHOICES,
    "vec_dim": VEC_DIM_CHOICES,
    "vector_coupling": COUPLING_CHOICES,
    "mix_mode": MIX_MODE_CHOICES,
    "slow_frac": SLOW_FRAC_CHOICES,
    "pair_mode": PAIR_MODE_CHOICES,
    "stash_mode": STASH_CHOICES,
    "d_read": D_READ_CHOICES,
    "layers": LAYERS_CHOICES,
    "units": UNITS_CHOICES,
    "width_profile": WIDTH_PROFILE_CHOICES,
    "interaction": INTERACTION_CHOICES,
    "writer_in": WRITER_IN_CHOICES,
    "read_op": READ_OP_CHOICES,
    "n_queries": N_QUERIES_CHOICES,
    "query_op_1": QUERY_OP_CHOICES,
    "query_op_2": QUERY_OP_CHOICES,
    "think_ticks": THINK_TICKS_CHOICES,
    "surprise_input": SURPRISE_INPUT_CHOICES,
    "write_commit": WRITE_COMMIT_CHOICES,
    "writer_mode": WRITER_MODE_CHOICES,
    "write_rule_1": WRITE_RULE_CHOICES,
    "write_rule_2": WRITE_RULE_CHOICES,
    "bind_op": BIND_OP_CHOICES,
    "write_gain": WRITE_GAIN_CHOICES,
}


def random_genome_v4(rng: random.Random) -> GenomeV4:
    n_vec = rng.choice(N_VECTORS_CHOICES)
    valid_dims = [vd for vd in VEC_DIM_CHOICES if 128 <= n_vec * vd <= MAX_TOTAL_MAIN_FLOATS]
    vec_dim = rng.choice(valid_dims)
    layers = rng.choice(LAYERS_CHOICES)
    q1 = rng.randrange(layers + 1)
    q2 = rng.randint(q1, layers)
    d = {
        "n_vectors": n_vec,
        "vec_dim": vec_dim,
        "vector_coupling": "independent" if n_vec == 1 else rng.choice(COUPLING_CHOICES),
        "mix_mode": "dense" if n_vec == 1 else rng.choice(MIX_MODE_CHOICES),
        "slow_frac": rng.choice(SLOW_FRAC_CHOICES),
        "pair_mode": rng.choice(PAIR_MODE_CHOICES),
        "stash_mode": rng.choice(STASH_CHOICES),
        "d_read": rng.choice(D_READ_CHOICES),
        "layers": layers,
        "units": rng.choice(UNITS_CHOICES),
        "width_profile": rng.choice(WIDTH_PROFILE_CHOICES),
        "interaction": rng.choice(INTERACTION_CHOICES),
        "writer_in": rng.choice(WRITER_IN_CHOICES),
        "read_op": rng.choice(READ_OP_CHOICES),
        "n_queries": rng.choice(N_QUERIES_CHOICES),
        "q1_slot": q1,
        "q2_slot": q2,
        "query_op_1": rng.choice(QUERY_OP_CHOICES),
        "query_op_2": rng.choice(QUERY_OP_CHOICES),
        "think_ticks": rng.choice(THINK_TICKS_CHOICES),
        "surprise_input": rng.choice(SURPRISE_INPUT_CHOICES),
        "write_slot": rng.randrange(layers + 1),
        "write_commit": rng.choice(WRITE_COMMIT_CHOICES),
        "writer_mode": rng.choice(WRITER_MODE_CHOICES),
        "write_rule_1": rng.choice(WRITE_RULE_CHOICES),
        "write_rule_2": rng.choice(WRITE_RULE_CHOICES),
        "bind_op": rng.choice(BIND_OP_CHOICES),
        "write_gain": rng.choice(WRITE_GAIN_CHOICES),
    }
    g = GenomeV4(**_canonicalize_dict_v4(d))
    g.validate()
    return g


def mutate_genome_v4(rng: random.Random, g: GenomeV4, n_muts: int = 1) -> GenomeV4:
    """Mutate active genes so canonical_key actually changes (avoiding dormant-only no-op mutations!)."""
    orig_key = g.canonical_key
    for _retry in range(24):
        d = asdict(g)
        fields = list(_GENE_CHOICES_V4.keys()) + ["q1_slot", "q2_slot", "write_slot"]
        chosen = rng.sample(fields, k=min(n_muts, len(fields)))
        for f in chosen:
            if f in ("q1_slot", "q2_slot", "write_slot"):
                opts = [x for x in range(d["layers"] + 1) if x != d[f]]
                if opts:
                    d[f] = rng.choice(opts)
            elif f in ("vector_coupling", "mix_mode") and d["n_vectors"] == 1:
                d["n_vectors"] = rng.choice((2, 4))
                d[f] = rng.choice([x for x in _GENE_CHOICES_V4[f] if x != d[f]])
            else:
                opts = [x for x in _GENE_CHOICES_V4[f] if x != d[f]]
                d[f] = rng.choice(opts)
        cand = GenomeV4(**_canonicalize_dict_v4(d))
        cand.validate()
        if cand.canonical_key != orig_key:
            return cand
    return random_genome_v4(rng)


def crossover_genomes_v4(rng: random.Random, a: GenomeV4, b: GenomeV4, mutate_prob: float = 0.85) -> GenomeV4:
    da, db = asdict(a), asdict(b)
    child = {k: rng.choice((da[k], db[k])) for k in da}
    g = GenomeV4(**_canonicalize_dict_v4(child))
    g.validate()
    if rng.random() < mutate_prob or g.canonical_key in (a.canonical_key, b.canonical_key):
        g = mutate_genome_v4(rng, g, n_muts=1)
    return g


# ---------------------------------------------------------------------------
# Pure-O(1) Canonical Open-Freedom EvoArch v4 Model
# ---------------------------------------------------------------------------
class HilbertDeltaV40_EvoArch(nn.Module):
    """Constructed strictly from genome.canonical_spec() for zero dormant-gene RNG shift."""

    def __init__(self, genome: GenomeV4, d_concept_emb: int = 64, v3_compat: bool = False):
        super().__init__()
        genome.validate()
        self.genome = genome
        self.spec = genome.canonical_spec()
        self.v3_compat = bool(v3_compat)

        sp = self.spec
        self.vocab_size = VOCAB_SIZE
        self.bos_id = BOS_ID
        self.d_c = int(d_concept_emb)
        self.n_vectors = int(sp["n_vectors"])
        self.vec_dim = int(sp["vec_dim"])
        self.state_dim = self.n_vectors * self.vec_dim
        self.stash_mode = str(sp["stash_mode"])
        self.stash_dim = 0 if self.stash_mode == "none" else (self.state_dim // 2 if self.stash_mode == "gated_frac" else self.state_dim)
        self.total_state_floats = self.state_dim + self.stash_dim
        self.d_read = int(sp["d_read"])
        self.layer_widths = list(sp["layer_widths"])
        self.n_layers = len(self.layer_widths)
        self.query_slots = list(sp["query_slots"])
        self.query_ops = list(sp["query_ops"])
        self.write_slot = int(sp["write_slot"])
        self.write_commit = str(sp["write_commit"])
        self.writer_mode = str(sp["writer_mode"])
        self.write_rules = list(sp["write_rules"])
        self.mix_mode = str(sp["mix_mode"])
        self.surprise_input = str(sp["surprise_input"])
        self.bind_op = str(sp["bind_op"])
        self.write_gain = str(sp["write_gain"])
        self.pair_mode = str(sp["pair_mode"])
        self.think_ticks = int(sp["think_ticks"])

        D = self.state_dim
        K = self.n_vectors
        Vd = self.vec_dim
        d_read = self.d_read

        self.d_slow = max(16, int(round(Vd * float(sp["slow_frac"]) / 16.0)) * 16)
        self.d_slow = min(Vd - 16, self.d_slow)
        self.d_fast = Vd - self.d_slow
        self.d_bind = min(self.d_slow, self.d_fast)

        # Active-only gain tiles: EXACTLY K * ceil(d_bind / 64) outputs!
        self.tiles_per_bank = max(1, math.ceil(self.d_bind / 64.0))
        self.n_gain_tiles = K * self.tiles_per_bank

        # Mirror-Embed + 1-step 5-bit signed projection for tokens 0..31
        self.emb_c = nn.Embedding(VOCAB_SIZE + 1, self.d_c)
        nn.init.normal_(self.emb_c.weight, std=0.5)
        self.register_buffer("signed_bits", torch.tensor(2.0 * BITS - 1.0, dtype=torch.float32))
        self.bit_proj = nn.Linear(5, self.d_c, bias=True)
        nn.init.normal_(self.bit_proj.weight, std=0.5)
        nn.init.zeros_(self.bit_proj.bias)

        self.proj_c = nn.Linear(self.d_c, D, bias=False)
        nn.init.normal_(self.proj_c.weight, std=1.0 / math.sqrt(float(self.d_c)))
        self.in_scale = math.sqrt(float(D)) / math.sqrt(float(self.d_c))
        self.init_psi = nn.Parameter(torch.randn(1, D) * 0.15)

        # 1. Entrance Readers (dense vs grouped bank-local vs shared_banks!)
        if self.mix_mode == "dense" or K == 1:
            self.in_tok = nn.Linear(D, d_read, bias=False)
            self.in_psi = nn.Linear(D, d_read, bias=False)
            self.in_res = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_tok.weight, std=0.50 / math.sqrt(float(D)))
            nn.init.normal_(self.in_psi.weight, std=0.40 / math.sqrt(float(D)))
            nn.init.normal_(self.in_res.weight, std=0.35 / math.sqrt(float(D)))
            self.bank_in_w = None
        else:
            # Bank-local entrance: each bank maps Vd -> d_read // K (grouped) or shared across K banks!
            self.bank_h = d_read // K
            assert d_read % K == 0, f"d_read={d_read} must be divisible by K={K} for mix_mode={self.mix_mode}"
            if self.mix_mode == "grouped":
                self.in_tok_b = nn.Parameter(torch.randn(K, Vd, self.bank_h) * (0.50 / math.sqrt(float(Vd))))
                self.in_psi_b = nn.Parameter(torch.randn(K, Vd, self.bank_h) * (0.40 / math.sqrt(float(Vd))))
                self.in_res_b = nn.Parameter(torch.randn(K, Vd, self.bank_h) * (0.35 / math.sqrt(float(Vd))))
            else:  # shared_banks: identical bank weights shared across all K banks!
                self.in_tok_b = nn.Parameter(torch.randn(1, Vd, self.bank_h) * (0.50 / math.sqrt(float(Vd))))
                self.in_psi_b = nn.Parameter(torch.randn(1, Vd, self.bank_h) * (0.40 / math.sqrt(float(Vd))))
                self.in_res_b = nn.Parameter(torch.randn(1, Vd, self.bank_h) * (0.35 / math.sqrt(float(Vd))))
            # Optional low-rank cross-bank mixer at entrance (rank 16, zero-init!)
            self.in_lr_down = nn.Linear(d_read, 16, bias=False)
            self.in_lr_up = nn.Linear(16, d_read, bias=False)
            nn.init.normal_(self.in_lr_down.weight, std=1.0 / math.sqrt(float(d_read)))
            nn.init.zeros_(self.in_lr_up.weight)
            self.in_tok = self.in_psi = self.in_res = None

        # Stash / Temporary Working Copy modules (only allocated if stash_mode != 'none'!)
        if self.stash_mode != "none":
            self.in_stash = nn.Linear(self.stash_dim, d_read, bias=False)
            nn.init.normal_(self.in_stash.weight, std=0.30 / math.sqrt(float(self.stash_dim)))
            if self.stash_mode == "lagged_ref":
                # Per-bank/tile alpha(h) for s_new = s + alpha(h) * (p_new - s)
                self.lag_alpha = nn.Linear(d_read, max(K, D // 64), bias=True)
                nn.init.normal_(self.lag_alpha.weight, std=0.15 / math.sqrt(float(d_read)))
                nn.init.constant_(self.lag_alpha.bias, -1.5)
                self.stash_gate = None
            elif self.stash_mode in ("gated_clipboard", "gated_frac", "shadow_undo"):
                out_c = 2 * self.stash_dim if self.stash_mode == "shadow_undo" else self.stash_dim
                self.stash_gate = nn.Linear(d_read, out_c, bias=True)
                nn.init.normal_(self.stash_gate.weight, std=0.15 / math.sqrt(float(d_read)))
                nn.init.constant_(self.stash_gate.bias, -2.5)
                self.lag_alpha = None
            else:
                self.stash_gate = None
                self.lag_alpha = None
        else:
            self.in_stash = self.stash_gate = self.lag_alpha = None

        # Astra Section 4.4 — Unexpected Evidence Discrepancy Gate (low-rank factored D -> r -> D, O(D*r) not O(D^2)!)
        if self.surprise_input != "none":
            r_exp = min(64, d_read)
            self.exp_in_down = nn.Linear(D, r_exp, bias=False)
            self.exp_in_up = nn.Linear(r_exp, D, bias=False)
            nn.init.normal_(self.exp_in_down.weight, std=0.5 / math.sqrt(float(D)))
            nn.init.normal_(self.exp_in_up.weight, std=0.5 / math.sqrt(float(r_exp)))
            self.in_surprise = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_surprise.weight, std=0.20 / math.sqrt(float(D)))
            self.surp_write_gate = nn.Linear(d_read, 1, bias=True)
            nn.init.zeros_(self.surp_write_gate.weight)
            nn.init.zeros_(self.surp_write_gate.bias)
        else:
            self.exp_in_down = self.exp_in_up = self.in_surprise = self.surp_write_gate = None

        if sp["interaction"] in ("psimul", "signed_bilin"):
            self.psi_mul_a = nn.Linear(D, 32, bias=False)
            self.psi_mul_b = nn.Linear(D, 32, bias=False)
            self.psi_mul_out = nn.Linear(32, d_read, bias=False)
            nn.init.normal_(self.psi_mul_a.weight, std=1.0 / math.sqrt(float(D)))
            nn.init.normal_(self.psi_mul_b.weight, std=1.0 / math.sqrt(float(D)))
            nn.init.normal_(self.psi_mul_out.weight, std=0.25 / math.sqrt(32.0))
        else:
            self.psi_mul_a = None

        self.read_n0 = RMSNorm(d_read)

        # 2. Think Blocks
        self.read_blocks = nn.ModuleList()
        w2_std = 0.02 / math.sqrt(float(self.n_layers * self.think_ticks))
        for w_h in self.layer_widths:
            blk = nn.ModuleDict({
                "n": RMSNorm(d_read),
                "w13": nn.Linear(d_read, 2 * w_h, bias=False),
                "w2": nn.Linear(w_h, d_read, bias=False),
            })
            nn.init.normal_(blk["w13"].weight, std=1.0 / math.sqrt(float(d_read)))
            nn.init.normal_(blk["w2"].weight, std=w2_std)
            self.read_blocks.append(blk)

        # Ordered Queries (1 or 2; only allocate Q2 when len(query_slots)==2!)
        self.q_norms = nn.ModuleList()
        self.q_projs = nn.ModuleList()
        self.q_ins = nn.ModuleList()
        self.w_q_ins = nn.ParameterList()
        for qi in range(len(self.query_slots)):
            self.q_norms.append(RMSNorm(d_read))
            qp = nn.Linear(d_read, D, bias=False)
            qi_in = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(qp.weight, std=(0.5 if qi == 0 else 0.4) / math.sqrt(float(d_read)))
            nn.init.normal_(qi_in.weight, std=(0.35 if qi == 0 else 0.25) / math.sqrt(float(D)))
            self.q_projs.append(qp)
            self.q_ins.append(qi_in)
            self.w_q_ins.append(nn.Parameter(torch.full((1, D), 0.25 if qi == 0 else 0.15)))
        self.w_self_gate = nn.Parameter(torch.full((1, D), 0.15))

        # Interior Write Slot re-read projection (allocated strictly when immediate re-read is active!)
        if self.write_slot < self.n_layers and self.write_commit == "immediate":
            self.in_prov_delta = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_prov_delta.weight, std=0.25 / math.sqrt(float(D)))
        else:
            self.in_prov_delta = None

        self.read_n_out = RMSNorm(d_read)

        # 3. Cross-Bank Coupling (only when K > 1 and coupling != 'independent'!)
        if K > 1 and sp["vector_coupling"] == "all_to_all_gate":
            self.bank_mix = nn.Parameter(torch.zeros(K, K))
            self.cascade_gate = None
        elif K > 1 and sp["vector_coupling"] == "ring_cascade":
            self.cascade_gate = nn.Parameter(torch.full((K, 1), -1.5))
            self.bank_mix = None
        else:
            self.bank_mix = self.cascade_gate = None

        # 4. Writers (dense vs grouped/shared_banks, single vs dual_reflex vs dual_parallel)
        self.w_elem_in = nn.Parameter(torch.full((1, D), 0.85))
        self.feedback_raw = nn.Parameter(torch.zeros(D))
        n_w_scale = 1.0 / math.sqrt(2.0 if self.writer_mode != "single" else 1.0)

        if self.mix_mode == "dense" or K == 1:
            self.write1_out = nn.Linear(d_read, 2 * D, bias=True)
            self._init_write_head(self.write1_out, d_read, scale=n_w_scale, gentle=False)
            self.write1_b_w = self.write1_b_bias = None
        else:
            # Bank-local writer (grouped or shared_banks) + distinct per-bank learnable initial gate biases!
            if self.mix_mode == "grouped":
                self.write1_b_w = nn.Parameter(torch.randn(K, self.bank_h, 2 * Vd) * (0.35 * n_w_scale / math.sqrt(float(self.bank_h))))
            else:
                self.write1_b_w = nn.Parameter(torch.randn(1, self.bank_h, 2 * Vd) * (0.35 * n_w_scale / math.sqrt(float(self.bank_h))))
            b_init = torch.zeros(K, 2 * Vd)
            with torch.no_grad():
                for bi in range(K):
                    # Distinct bank-specific timescale bias offset so banks naturally specialize!
                    shift = (bi - 0.5 * (K - 1)) * 0.4
                    b_init[bi, : self.d_slow].uniform_(-5.5 + shift, -1.5 + shift)
                    b_init[bi, self.d_slow : Vd].uniform_(-1.5 + shift, 1.5 + shift)
            self.write1_b_bias = nn.Parameter(b_init)
            self.write1_out = None

        if sp["writer_in"] != "plain":
            in_ex = self.d_c if sp["writer_in"] == "concept" else min(64, d_read)
            self.write_extra = nn.Linear(in_ex, d_read, bias=False)
            nn.init.zeros_(self.write_extra.weight)
        else:
            self.write_extra = None

        if self.writer_mode == "dual_reflex":
            # Low-rank factored System-1 Reflex writer (D -> r -> 2*D, O(D*r) instead of O(D^2)!)
            r_ref = min(64, d_read)
            self.reflex_down = nn.Linear(D, r_ref, bias=False)
            nn.init.normal_(self.reflex_down.weight, std=1.0 / math.sqrt(float(D)))
            self.reflex_out = nn.Linear(r_ref, 2 * D, bias=True)
            self._init_write_head(self.reflex_out, r_ref, scale=0.75, gentle=False)
            self.in_delta1 = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_delta1.weight, std=0.35 / math.sqrt(float(D)))
            self.write2_out = self.parallel_mix = None
        elif self.writer_mode == "dual_parallel":
            self.write2_out = nn.Linear(d_read, 2 * D, bias=True)
            self._init_write_head(self.write2_out, d_read, scale=n_w_scale, gentle=True)
            self.parallel_mix = nn.Linear(d_read, D, bias=True)
            nn.init.zeros_(self.parallel_mix.weight)
            nn.init.constant_(self.parallel_mix.bias, -1.0)
            self.reflex_down = self.reflex_out = self.in_delta1 = None
        else:
            self.reflex_down = self.reflex_out = self.in_delta1 = self.write2_out = self.parallel_mix = None

        active_rules = set(self.write_rules)
        self.conflict_scale = nn.Parameter(torch.zeros(1, D)) if "surprise_gate" in active_rules else None
        self.erase_shift = nn.Parameter(torch.full((1, D), -0.5)) if "dual_gate" in active_rules else None

        # 5. Cross-Timescale Binder + Active-Only Gain Tiles
        if self.bind_op != "none":
            tot_bind = K * self.d_bind
            self.write_bind = nn.Linear(d_read, tot_bind, bias=True)
            nn.init.normal_(self.write_bind.weight, std=0.25 / math.sqrt(float(d_read)))
            nn.init.zeros_(self.write_bind.bias)
            self.w_bind_in = nn.Parameter(torch.full((1, K, self.d_bind), 0.35))
            self.bind_abias = nn.Parameter(torch.full((1, K, self.d_bind), -2.0))
            self.s2f_scale = nn.Parameter(torch.tensor(0.20)) if self.bind_op == "bidir_asym" else None
            if self.write_gain == "scalar":
                self.evo_gain = nn.Linear(d_read, 1, bias=True)
                nn.init.zeros_(self.evo_gain.weight)
                nn.init.zeros_(self.evo_gain.bias)
            elif self.write_gain == "tile":
                # Strictly K * ceil(d_bind / 64) active outputs — ZERO dead outputs!
                self.evo_gain = nn.Linear(d_read, self.n_gain_tiles, bias=True)
                nn.init.zeros_(self.evo_gain.weight)
                nn.init.zeros_(self.evo_gain.bias)
            else:
                self.evo_gain = None
        else:
            self.write_bind = self.s2f_scale = self.evo_gain = None

        # 6. Mirror-Embed Distance Readout Head
        self.out_pred = nn.Linear(d_read, self.d_c, bias=False)
        self.out_rad = nn.Linear(d_read, 1, bias=True)
        self.p_elem_psi = nn.Linear(D, self.d_c, bias=False)
        self.p_elem_bind = nn.Linear(D, self.d_c, bias=False)
        nn.init.normal_(self.out_pred.weight, std=0.5 / math.sqrt(float(d_read)))
        nn.init.zeros_(self.out_rad.weight)
        nn.init.constant_(self.out_rad.bias, 1.0)
        nn.init.normal_(self.p_elem_psi.weight, std=0.25 / math.sqrt(float(D)))
        nn.init.normal_(self.p_elem_bind.weight, std=0.25 / math.sqrt(float(D)))
        self.w_tie_concept = nn.Parameter(torch.tensor(0.05))

    def _init_write_head(self, layer: nn.Linear, in_dim: int, scale: float = 1.0, gentle: bool = False) -> None:
        D = self.state_dim
        with torch.no_grad():
            layer.weight[0:D].normal_(std=0.25 * scale / math.sqrt(float(in_dim)))
            layer.weight[D : 2 * D].normal_(std=0.50 * scale / math.sqrt(float(in_dim)))
            b_view = layer.bias[0:D].view(self.n_vectors, self.vec_dim)
            for bi in range(self.n_vectors):
                shift = (bi - 0.5 * (self.n_vectors - 1)) * 0.35 if self.n_vectors > 1 else 0.0
                if gentle:
                    b_view[bi, : self.d_slow].uniform_(-5.5 + shift, -2.5 + shift)
                    b_view[bi, self.d_slow :].uniform_(-3.0 + shift, -1.0 + shift)
                else:
                    b_view[bi, : self.d_slow].uniform_(-5.5 + shift, -1.5 + shift)
                    b_view[bi, self.d_slow :].uniform_(-1.5 + shift, 1.5 + shift)
            layer.bias[D : 2 * D].zero_()

    def _input_concept_table(self, E_hat: torch.Tensor) -> torch.Tensor:
        b_emb = F.normalize(self.bit_proj(self.signed_bits).float(), dim=-1, eps=1e-6)
        return torch.cat([b_emb, E_hat[32:]], dim=0)

    def _project_entrance(self, e_bf: torch.Tensor, p_bf: torch.Tensor, res_bf: torch.Tensor) -> torch.Tensor:
        if self.in_tok is not None:
            return self.in_tok(e_bf) + self.in_psi(p_bf) + self.in_res(res_bf)
        B = e_bf.shape[0]
        K, Vd = self.n_vectors, self.vec_dim
        eb = e_bf.view(B, K, Vd)
        pb = p_bf.view(B, K, Vd)
        rb = res_bf.view(B, K, Vd)
        dt = e_bf.dtype
        wt = self.in_tok_b.to(dt)
        wp = self.in_psi_b.to(dt)
        wr = self.in_res_b.to(dt)
        if wt.shape[0] == 1:
            wt = wt.expand(K, -1, -1)
            wp = wp.expand(K, -1, -1)
            wr = wr.expand(K, -1, -1)
        h_b = torch.einsum("bkd,kdh->bkh", eb, wt) + torch.einsum("bkd,kdh->bkh", pb, wp) + torch.einsum("bkd,kdh->bkh", rb, wr)
        h_cat = h_b.reshape(B, self.d_read)
        return h_cat + self.in_lr_up(self.in_lr_down(h_cat))

    def _project_write1(self, h_wr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.write1_out is not None:
            return self.write1_out(h_wr).chunk(2, dim=-1)
        B = h_wr.shape[0]
        K, Vd = self.n_vectors, self.vec_dim
        hb = h_wr.view(B, K, self.bank_h)
        w = self.write1_b_w.to(h_wr.dtype)
        if w.shape[0] == 1:
            w = w.expand(K, -1, -1)
        gv_b = torch.einsum("bkh,khd->bkd", hb, w) + self.write1_b_bias.to(h_wr.dtype).unsqueeze(0)
        g_b, v_b = gv_b.chunk(2, dim=-1)
        return g_b.reshape(B, self.state_dim), v_b.reshape(B, self.state_dim)

    def _apply_read_op(self, p_bf: torch.Tensor, e_bf: torch.Tensor) -> torch.Tensor:
        op = self.spec["read_op"]
        if op == "hadamard":
            return p_bf * e_bf
        if op == "diff":
            return (p_bf - e_bf) * 0.70710678
        if op == "complex_rot":
            B, D = p_bf.shape
            pv = p_bf.view(B, D // 2, 2)
            ev = e_bf.view(B, D // 2, 2)
            re = pv[..., 0] * ev[..., 0] + pv[..., 1] * ev[..., 1]
            im = pv[..., 1] * ev[..., 0] - pv[..., 0] * ev[..., 1]
            return torch.stack([re, im], dim=-1).reshape(B, D) * 0.70710678
        if op == "circ_shift":
            return (p_bf * torch.roll(e_bf, 1, dims=-1) - torch.roll(p_bf, 1, dims=-1) * e_bf) * 0.70710678
        if op == "abs_gate":
            return (p_bf * torch.tanh(e_bf) - p_bf.abs() * e_bf) * 0.70710678
        raise ValueError(op)

    def _self_pair(self, p_bf: torch.Tensor) -> torch.Tensor:
        """Explicit half_roll vs true matched_sf Slow<->Fast pairing (with leftover self-reflection)."""
        B, D = p_bf.shape
        pv = p_bf.view(B, self.n_vectors, self.vec_dim)
        if self.pair_mode == "half_roll":
            return torch.roll(pv, shifts=self.vec_dim // 2, dims=-1).reshape(B, D)
        # matched_sf: pair first d_bind of Slow with first d_bind of Fast; leftover reflects within its own half!
        db = self.d_bind
        slow_main = pv[:, :, :db]
        fast_main = pv[:, :, self.d_slow : self.d_slow + db]
        parts = [fast_main]
        if self.d_slow > db:
            rem_s = pv[:, :, db : self.d_slow]
            parts.append(torch.flip(rem_s, dims=(-1,)))
        parts.append(slow_main)
        if self.d_fast > db:
            rem_f = pv[:, :, self.d_slow + db :]
            parts.append(torch.flip(rem_f, dims=(-1,)))
        return torch.cat(parts, dim=-1).reshape(B, D)

    def _apply_query_op(self, op: str, q_r: torch.Tensor, p_bf: torch.Tensor) -> torch.Tensor:
        B, D = p_bf.shape
        u_self = p_bf * self._self_pair(p_bf)
        if op == "hadamard_self":
            u_read = q_r * p_bf
        elif op == "group_proj":
            qg = F.normalize(q_r.float().view(B, D // 16, 16), dim=-1, eps=1e-5)
            pg = p_bf.float().view(B, D // 16, 16)
            u_read = ((qg * pg).sum(dim=-1, keepdim=True) * qg).reshape(B, D).to(p_bf.dtype)
        elif op == "complex_conj":
            qv = q_r.view(B, D // 2, 2)
            pv = p_bf.view(B, D // 2, 2)
            re = qv[..., 0] * pv[..., 0] + qv[..., 1] * pv[..., 1]
            im = qv[..., 0] * pv[..., 1] - qv[..., 1] * pv[..., 0]
            u_read = (torch.stack([re, im], dim=-1).reshape(B, D) * 0.70710678).to(p_bf.dtype)
        elif op == "l2_contrast":
            u_read = (1.0 - ((q_r - p_bf).pow(2) / 3.0)).clamp(-3.0, 3.0).to(p_bf.dtype)
        elif op == "cubic_bind":
            u_read = ((q_r * p_bf) * torch.roll(p_bf, 1, dims=-1) * 0.5).clamp(-3.0, 3.0).to(p_bf.dtype)
        else:
            raise ValueError(op)
        return (u_read + self.w_self_gate.to(p_bf.dtype) * u_self).to(p_bf.dtype)

    def _apply_write_rule(
        self,
        rule: str,
        p: torch.Tensor,
        g_raw: torch.Tensor,
        v_raw: torch.Tensor,
        e_f: torch.Tensor,
        feedback: torch.Tensor,
        surp_boost: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = p.shape
        g_f = g_raw.float() + surp_boost
        v_f = v_raw.float()
        cand = 3.0 * torch.tanh(((v_f + self.w_elem_in.float() * e_f + feedback * p) / 3.0).clamp(-6.0, 6.0))
        zero_ex = p.new_zeros(())

        if rule == "ema":
            g = torch.sigmoid(g_f)
            return p + g * (cand - p), zero_ex

        if rule == "delta_proj":
            # Identity-preserving 16D Vector Delta Rule using directional box projection!
            ng = D // 16
            k_hat = F.normalize((v_f + self.w_elem_in.float() * e_f).view(B, ng, 16), dim=-1, eps=1e-5)
            p_g = p.view(B, ng, 16)
            c_g = cand.view(B, ng, 16)
            eta = torch.sigmoid(g_f.view(B, ng, 16).mean(dim=-1, keepdim=True))
            a_hat = (k_hat * p_g).sum(dim=-1, keepdim=True)
            a_tgt = (k_hat * c_g).sum(dim=-1, keepdim=True)
            delta = (eta * (a_tgt - a_hat) * k_hat).reshape(B, D)
            return _box_project(p, delta, limit=2.999, group_dim=16)

        if rule == "delta_proj_legacy":
            ng = D // 16
            k_hat = F.normalize((v_f + self.w_elem_in.float() * e_f).view(B, ng, 16), dim=-1, eps=1e-5)
            p_g = p.view(B, ng, 16)
            c_g = cand.view(B, ng, 16)
            eta = torch.sigmoid(g_f.view(B, ng, 16).mean(dim=-1, keepdim=True))
            a_hat = (k_hat * p_g).sum(dim=-1, keepdim=True)
            a_tgt = (k_hat * c_g).sum(dim=-1, keepdim=True)
            pe_raw = (p_g + eta * (a_tgt - a_hat) * k_hat).reshape(B, D)
            return 3.0 * torch.tanh((pe_raw / 3.0).clamp(-6.0, 6.0)), (pe_raw.abs() > 3.0).float().sum()

        if rule == "ortho_rot":
            # Identity-preserving 2D Givens rotation (exact identity at theta=0, g=0!) + directional box proj!
            pv = p.view(B, D // 2, 2)
            vv = v_f.view(B, D // 2, 2)
            theta = (0.5 * math.pi) * torch.tanh(0.5 * (vv[..., 0] - vv[..., 1]))
            ct, st = torch.cos(theta), torch.sin(theta)
            p_rot = torch.stack([ct * pv[..., 0] - st * pv[..., 1], st * pv[..., 0] + ct * pv[..., 1]], dim=-1).reshape(B, D)
            g = torch.sigmoid(g_f)
            delta = (p_rot - p) + g * (cand - p_rot)
            return _box_project(p, delta, limit=2.999, group_dim=2)

        if rule == "surprise_gate":
            conflict = (cand - p).abs() * (1.0 / 3.0)
            alpha = F.softplus(self.conflict_scale.float())
            g = torch.sigmoid((g_f + alpha * (conflict - 0.5)).clamp(-10.0, 10.0))
            return p + g * (cand - p), zero_ex

        if rule == "dual_gate":
            # Identity-preserving selective erase + write (when g_e=0, g_w=0 -> exact identity!)
            g_w = torch.sigmoid(g_f)
            g_e = torch.sigmoid((g_f + self.erase_shift.float() + 0.35 * v_f.abs()).clamp(-10.0, 10.0))
            delta = g_w * cand - g_e * p
            return _box_project(p, delta, limit=2.999, group_dim=None)

        raise ValueError(rule)

    def _apply_bind_and_coupling(
        self,
        pe: torch.Tensor,
        p_prev: torch.Tensor,
        e_f: torch.Tensor,
        h_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = pe.shape
        K, Vd = self.n_vectors, self.vec_dim
        pe_v = pe.view(B, K, Vd)
        pre_ex = pe.new_zeros(())

        if self.write_bind is not None:
            p_v = p_prev.view(B, K, Vd)
            e_v = e_f.view(B, K, Vd)
            db = self.d_bind
            b0 = 1.5 * torch.tanh(
                self.write_bind(h_out).float().view(B, K, db)
                + self.w_bind_in.float() * e_v[:, :, :db]
            )
            add0 = 0.5 * torch.sigmoid(self.bind_abias.float())

            if self.evo_gain is not None:
                g_raw = self.evo_gain(h_out).float()
                if self.write_gain == "scalar":
                    gain = (1.0 + 0.5 * torch.tanh(g_raw)).view(B, 1, 1)
                else:
                    # Strictly active K * ceil(d_bind / 64) tiles, repeated and trimmed per bank!
                    g_t = (1.0 + 0.5 * torch.tanh(g_raw)).view(B, K, self.tiles_per_bank)
                    gain = g_t.repeat_interleave(64, dim=-1)[:, :, :db]
            else:
                gain = 1.0

            pe_slow = pe_v[:, :, :db]
            pe_fast = pe_v[:, :, self.d_slow : self.d_slow + db]
            p_fast = p_v[:, :, self.d_slow : self.d_slow + db]
            p_slow = p_v[:, :, :db]
            bop = self.bind_op

            if bop == "einstein_f2s":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                s_safe = pe_slow.clamp(-2.95, 2.95)
                new_slow = (s_safe + d0) / (1.0 + (s_safe * d0) / 9.0)
                new_fast = pe_fast
            elif bop == "tanh_f2s":
                # Identity-preserving box-projected Fast->Slow (zero idle decay at d0==0!)
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                new_slow_f, ex0 = _box_project(pe_slow.reshape(B, K * db), d0.reshape(B, K * db), limit=2.999, group_dim=db)
                pre_ex = pre_ex + ex0
                new_slow = new_slow_f.view(B, K, db)
                new_fast = pe_fast
            elif bop == "tanh_f2s_legacy":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                raw_s = pe_slow + d0
                pre_ex = pre_ex + (raw_s.abs() > 3.0).float().sum()
                new_slow = 3.0 * torch.tanh((raw_s / 3.0).clamp(-6.0, 6.0))
                new_fast = pe_fast
            elif bop == "bidir_asym":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                ns_f, ex0 = _box_project(pe_slow.reshape(B, K * db), d0.reshape(B, K * db), limit=2.999, group_dim=db)
                s2f = torch.tanh(self.s2f_scale.float())
                d1 = 3.0 * torch.tanh(((s2f * add0 * b0 * p_slow) / 3.0).clamp(-6.0, 6.0))
                nf_f, ex1 = _box_project(pe_fast.reshape(B, K * db), d1.reshape(B, K * db), limit=2.999, group_dim=db)
                pre_ex = pre_ex + ex0 + ex1
                new_slow = ns_f.view(B, K, db)
                new_fast = nf_f.view(B, K, db)
            elif bop == "corrective_f2s":
                tgt0 = 1.5 * torch.tanh((b0 * p_fast) / 1.5)
                d0 = gain * add0 * (tgt0 - pe_slow)
                ns_f, ex0 = _box_project(pe_slow.reshape(B, K * db), d0.reshape(B, K * db), limit=2.999, group_dim=db)
                pre_ex = pre_ex + ex0
                new_slow = ns_f.view(B, K, db)
                new_fast = pe_fast
            else:
                raise ValueError(bop)

            parts = [new_slow]
            if self.d_slow > db:
                parts.append(pe_v[:, :, db : self.d_slow])
            parts.append(new_fast)
            if self.d_fast > db:
                parts.append(pe_v[:, :, self.d_slow + db :])
            pe_v = torch.cat(parts, dim=-1)

        if K > 1:
            vc = self.spec["vector_coupling"]
            if vc == "ring_cascade":
                cg = 0.35 * torch.sigmoid(self.cascade_gate.float()).view(1, K, 1)
                pe_v = pe_v + cg * (torch.roll(pe_v, shifts=1, dims=1) - pe_v)
            elif vc == "all_to_all_gate":
                eye = torch.eye(K, device=pe_v.device, dtype=torch.float32) * 2.5
                w_mix = torch.softmax(self.bank_mix.float() + eye, dim=-1)
                pe_v = torch.einsum("ij,bjd->bid", w_mix, pe_v)

        flat = pe_v.reshape(B, D)
        pre_ex = pre_ex + (flat.abs() > 3.0).float().sum()
        return flat.clamp(-2.999, 2.999), pre_ex

    def _compute_write(
        self,
        p_read: torch.Tensor,
        h_src: torch.Tensor,
        e_f: torch.Tensor,
        feedback: torch.Tensor,
        surp_boost: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = h_src.dtype
        if self.write_extra is not None:
            feat = self.out_pred(h_src) if self.spec["writer_in"] == "concept" else h_src[..., : self.write_extra.in_features]
            h_wr = (h_src + self.write_extra(feat.to(dt))).to(dt)
        else:
            h_wr = h_src

        g_r1, v_r1 = self._project_write1(h_wr)
        if self.writer_mode == "dual_reflex":
            pe, ex = self._apply_write_rule(self.write_rules[1], p_read, g_r1, v_r1, e_f, feedback, surp_boost)
        elif self.writer_mode == "dual_parallel":
            pe1, ex1 = self._apply_write_rule(self.write_rules[0], p_read, g_r1, v_r1, e_f, feedback, surp_boost)
            g_r2, v_r2 = self.write2_out(h_wr).chunk(2, dim=-1)
            pe2, ex2 = self._apply_write_rule(self.write_rules[1], p_read, g_r2, v_r2, e_f, feedback, surp_boost)
            mix = torch.sigmoid(self.parallel_mix(h_wr).float())
            pe = pe1 + mix * (pe2 - pe1)
            ex = ex1 + ex2
        else:
            pe, ex = self._apply_write_rule(self.write_rules[0], p_read, g_r1, v_r1, e_f, feedback, surp_boost)

        p_new, ex_b = self._apply_bind_and_coupling(pe, p_read, e_f, h_src)
        return p_new, ex + ex_b

    def _step(
        self,
        p_prev: torch.Tensor,
        stash_prev: torch.Tensor | None,
        e_t: torch.Tensor,
        feedback: torch.Tensor,
        dt: torch.dtype | None = None,
    ):
        if dt is None:
            dt = torch.bfloat16 if p_prev.device.type == "cuda" else torch.float32
        e_f = e_t.float()
        e_bf = e_t.to(dt)

        # Optional System-1 Reflex Write #1 BEFORE Think
        if self.reflex_out is not None:
            g1_r, v1_r = self.reflex_out(self.reflex_down(e_bf)).chunk(2, dim=-1)
            p_mid, ex_ref = self._apply_write_rule(self.write_rules[0], p_prev, g1_r, v1_r, e_f, feedback)
            delta1 = p_mid - p_prev
            p_read = p_mid
        else:
            delta1 = None
            p_read = p_prev
            ex_ref = p_prev.new_zeros(())

        p_bf = p_read.to(dt)

        # 1. Entrance Read (+ optional stash + optional unexpected-evidence discrepancy!)
        res_feat = self._apply_read_op(p_bf, e_bf).to(dt)
        h_in = self._project_entrance(e_bf, p_bf, res_feat)

        if self.in_stash is not None and stash_prev is not None:
            if self.stash_mode in ("shadow_undo", "lagged_ref"):
                st_in = (p_read - stash_prev).to(dt)
            else:
                st_in = stash_prev.to(dt)
            h_in = h_in + self.in_stash(st_in)

        if self.in_delta1 is not None and delta1 is not None:
            h_in = h_in + self.in_delta1(delta1.to(dt))

        # Astra Section 4.4 — Unexpected evidence discrepancy (strictly causal from Psi_{t-1} vs e_t!)
        if self.exp_in_down is not None:
            e_exp = self.exp_in_up(self.exp_in_down(p_bf))
            if self.surprise_input == "shuffled" and e_exp.shape[0] > 1:
                e_exp = torch.roll(e_exp, shifts=1, dims=0)
            diff_e = e_bf - e_exp
            s_feat = diff_e.abs() if self.surprise_input == "mag" else diff_e
            h_in = h_in + self.in_surprise(s_feat.to(dt))

        if self.psi_mul_a is not None:
            h_in = h_in + self.psi_mul_out(self.psi_mul_a(p_bf) * self.psi_mul_b(p_bf))

        h = self.read_n0(h_in).to(dt)

        # 2. Think Blocks + Ordered Multi-Hop Queries (0..L) + Interior/Far-Side Write Slot!
        p_committed = None
        ex_write = p_prev.new_zeros(())
        p_active_bf = p_bf
        surp_boost = 0.0
        u_bind = None

        for tick_i in range(self.think_ticks):
            tick_u: list[torch.Tensor] = []  # Reset collected query features every tick!
            for bi in range(self.n_layers + 1):
                # Ordered query slots (strict Q1 then Q2 when both share the same slot!)
                for qi, qslot in enumerate(self.query_slots):
                    if bi == qslot:
                        q_r = torch.tanh(self.q_projs[qi](self.q_norms[qi](h).to(dt)) + self.w_q_ins[qi].to(dt) * e_bf)
                        u_q = self._apply_query_op(self.query_ops[qi], q_r, p_active_bf)
                        h = h + self.q_ins[qi](u_q)
                        tick_u.append(u_q)

                # Interior write slot (executed once on the final tick at write_slot < n_layers!)
                if tick_i == self.think_ticks - 1 and bi == self.write_slot and self.write_slot < self.n_layers:
                    if self.surp_write_gate is not None:
                        surp_boost = 0.5 * torch.tanh(self.surp_write_gate(h).float())
                    p_committed, ex_write = self._compute_write(p_read, h, e_f, feedback, surp_boost)
                    if self.write_commit == "immediate":
                        # Later blocks see the provisional updated state AND its delta!
                        h = h + self.in_prov_delta((p_committed - p_read).to(dt))
                        p_active_bf = p_committed.to(dt)
                    # Delayed control: later blocks continue seeing ONLY old p_read before committing!

                if bi < self.n_layers:
                    blk = self.read_blocks[bi]
                    u_g = blk["w13"](blk["n"](h).to(dt))
                    if self.spec["interaction"] == "signed_bilin":
                        u_a, u_b = u_g.chunk(2, dim=-1)
                        act = (u_a * u_b).to(dt)
                    else:
                        act = _swiglu(u_g)
                    h = h + blk["w2"](act)

            # Feed final tick's exact mean of collected query features to p_elem_bind!
            if tick_i == self.think_ticks - 1:
                u_bind = tick_u[0] if len(tick_u) == 1 else torch.stack(tick_u, dim=0).mean(dim=0).to(dt)

        h_out = self.read_n_out(h).to(dt)

        # Far-side write (when write_slot == n_layers)
        if p_committed is None:
            if self.surp_write_gate is not None:
                surp_boost = 0.5 * torch.tanh(self.surp_write_gate(h_out).float())
            p_new, ex_write = self._compute_write(p_read, h_out, e_f, feedback, surp_boost)
        else:
            p_new = p_committed

        # 3. Temporary Working Copy / Stash Update (O(1) bounded!)
        stash_new = None
        if self.stash_mode == "prev_pos":
            stash_new = p_prev.clamp(-2.999, 2.999)
        elif self.stash_mode == "prev_delta":
            stash_new = (p_new - p_prev).clamp(-3.0, 3.0)
        elif self.stash_mode == "lagged_ref" and stash_prev is not None:
            # s_new = s + alpha(h) * (p_new - s) per bank/tile!
            a_raw = torch.sigmoid(self.lag_alpha(h_out).float())
            rep = self.state_dim // a_raw.shape[-1]
            alpha = a_raw.repeat_interleave(rep, dim=-1)
            stash_new = (stash_prev + alpha * (p_new - stash_prev)).clamp(-2.999, 2.999)
        elif self.stash_mode == "gated_clipboard" and stash_prev is not None:
            c_gate = torch.sigmoid(self.stash_gate(h_out).float())
            stash_new = (stash_prev + c_gate * (p_prev - stash_prev)).clamp(-2.999, 2.999)
        elif self.stash_mode == "gated_frac" and stash_prev is not None:
            c_gate = torch.sigmoid(self.stash_gate(h_out).float())
            p_frac = p_prev[:, : self.stash_dim]
            stash_new = (stash_prev + c_gate * (p_frac - stash_prev)).clamp(-2.999, 2.999)
        elif self.stash_mode == "shadow_undo" and stash_prev is not None:
            c_raw, undo_raw = self.stash_gate(h_out).float().chunk(2, dim=-1)
            c_gate = torch.sigmoid(c_raw)
            undo_gate = 0.5 * torch.sigmoid(undo_raw - 2.0)
            p_new = (p_new + undo_gate * (stash_prev - p_new)).clamp(-2.999, 2.999)
            stash_new = (stash_prev + c_gate * (p_new - stash_prev)).clamp(-2.999, 2.999)

        return p_new, stash_new, h_out, u_bind, ex_ref + ex_write

    def forward_logits(
        self,
        tokens: torch.Tensor,
        return_diag: bool = False,
        init_state: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        return_final_state: bool = False,
        force_fp32: bool = False,
    ):
        B, T = tokens.shape
        is_cuda = (tokens.device.type == "cuda") and (not force_fp32)
        dt = torch.bfloat16 if is_cuda else torch.float32

        if init_state is None:
            prev = torch.cat(
                [torch.full((B, 1), self.bos_id, device=tokens.device, dtype=torch.long), tokens[:, :-1]],
                dim=1,
            )
        else:
            prev = tokens

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            E_raw = self.emb_c.weight.float()
            E_hat = F.normalize(E_raw, dim=-1, eps=1e-6)
            E_in = self._input_concept_table(E_hat)
            e_in = (F.embedding(prev, E_in) @ self.proj_c.weight.float().T) * self.in_scale

            if init_state is None:
                psi = 3.0 * torch.tanh(self.init_psi.float().expand(B, -1) / 3.0)
                stash = torch.zeros(B, self.stash_dim, device=tokens.device, dtype=torch.float32) if self.stash_dim > 0 else None
            else:
                psi, stash = init_state

            fb = 0.5 * torch.tanh(self.feedback_raw.float()).unsqueeze(0)
            p_list, h_list, u_list = [], [], []
            tot_pre_ex = psi.new_zeros(())
            bank_rms_acc = psi.new_zeros((self.n_vectors,))

            for t in range(T):
                psi_prev = psi
                psi, stash, h_out, u_bind, ex_t = self._step(psi, stash, e_in[:, t], fb, dt=dt)
                p_list.append(psi)
                h_list.append(h_out)
                u_list.append(u_bind)
                if return_diag:
                    tot_pre_ex = tot_pre_ex + ex_t
                    dp = (psi - psi_prev).view(B, self.n_vectors, self.vec_dim)
                    bank_rms_acc = bank_rms_acc + dp.pow(2).mean(dim=(0, 2)).sqrt()

            ps = torch.stack(p_list, dim=1)
            hs = torch.stack(h_list, dim=1)
            us = torch.stack(u_list, dim=1)

            pred = (
                self.out_pred(hs).float()
                + self.p_elem_psi(ps.to(dt)).float()
                + self.p_elem_bind(us).float()
            )
            pred_n = F.normalize(pred, dim=-1, eps=1e-6)
            rad = F.softplus(self.out_rad(hs).float()) + 1.0
            logits = (rad * (pred_n @ E_hat[: self.vocab_size].T)) + self.w_tie_concept.float() * (
                pred @ E_raw[: self.vocab_size].T
            )

        if return_final_state:
            return logits, (psi, stash)
        if return_diag:
            mpsi = ps.abs().max()
            if stash is not None:
                mpsi = torch.maximum(mpsi, stash.abs().max())
            sat = (ps.abs() > 2.9).float().mean()
            diag = {
                "max_abs_psi": mpsi,
                "pre_clamp_exceedances": tot_pre_ex,
                "saturation_frac": sat,
                "bank_update_rms": bank_rms_acc / max(1, T),
            }
            return logits, diag
        return logits


def build_model_v4(genome: GenomeV4, seed: int, device: torch.device | str) -> HilbertDeltaV40_EvoArch:
    genome.validate()
    torch.manual_seed(seed)
    net = HilbertDeltaV40_EvoArch(genome=genome, d_concept_emb=64)
    return net.to(device).eval()
