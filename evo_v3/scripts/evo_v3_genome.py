"""HilbertDelta Evolution v3 — Open-Topology EvoArch Genome (>10^11 Pure-O(1) Architectures).

Unlocks genuine architectural invention beyond the fixed v30-RTW skeleton while
strictly preserving O(1) recurrent memory with respect to sequence length (ZERO attention,
ZERO KV cache, ZERO sequence-growing buffers) and charging an explicit metabolic cost
for parameter count, total recurrent state floats, and wall-clock speed:

  1. Multi-Vector Cooperative Hilbert Banks:
       - n_vectors in {1, 2, 3, 4}, vec_dim in {64, 128, 256} (total_state <= 512 floats)
       - vector_coupling in {independent, ring_cascade, all_to_all_gate}
       - slow_frac in {0.25, 0.50, 0.75} (evolvable Slow/Fast coordinate ratio!)
  2. Temporary Working Copy / Scratchpad (charged its exact state-float metabolic cost!):
       - stash_mode in {none, prev_delta, gated_clipboard, shadow_undo}
  3. Asymmetric Per-Layer Geometry & Stream Width:
       - d_read in {64, 96, 128, 160}
       - layers in {1, 2, 3, 4}, units in {192, 288, 384, 512, 640}
       - width_profile in {uniform, front_heavy, back_heavy, diamond, bottleneck}
  4. Multi-Reader / Multi-Hop Query + Micro-Pondering:
       - n_queries in {1, 2} with INDEPENDENT query_op_1 and query_op_2
       - read_op in {hadamard, diff, complex_rot, circ_shift, abs_gate}
       - think_ticks in {1, 2} (internal recurrent thinking ticks per token before writing)
  5. Multi-Writer (Heterogeneous!) & Cross-Timescale Binder:
       - writer_mode in {single, dual_reflex, dual_parallel}
       - INDEPENDENT write_rule_1 and write_rule_2 in {ema, delta_proj, ortho_rot, surprise_gate, dual_gate}
       - bind_op in {einstein_f2s, tanh_f2s, bidir_asym, corrective_f2s, none}
       - write_gain in {fixed, scalar, tile}
       - interaction in {swiglu, psimul, signed_bilin}, writer_in in {plain, hidden, concept}

Default GenomeV3() reproduces Astra's exact v30-RTW single-vector baseline!
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from evo_v2_arena import BITS, BOS_ID, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

# Safety caps (prevent single rogue mutant from OOMing GPU; metabolic penalty handles optimization!)
MAX_TOTAL_MAIN_FLOATS = 512      # n_vectors * vec_dim <= 512
MAX_TOTAL_STATE_FLOATS = 1024    # main + temporary stash/copy <= 1024 floats (2 KiB BF16!)
MAX_PARAMS_SAFETY = 2_500_000

# Gene domains
N_VECTORS_CHOICES = (1, 2, 3, 4)
VEC_DIM_CHOICES = (64, 128, 256)
COUPLING_CHOICES = ("independent", "ring_cascade", "all_to_all_gate")
SLOW_FRAC_CHOICES = (0.25, 0.50, 0.75)
STASH_CHOICES = ("none", "prev_delta", "gated_clipboard", "shadow_undo")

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

WRITER_MODE_CHOICES = ("single", "dual_reflex", "dual_parallel")
WRITE_RULE_CHOICES = ("ema", "delta_proj", "ortho_rot", "surprise_gate", "dual_gate")
BIND_OP_CHOICES = ("einstein_f2s", "tanh_f2s", "bidir_asym", "corrective_f2s", "none")
WRITE_GAIN_CHOICES = ("fixed", "scalar", "tile")


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    u, g = x.chunk(2, dim=-1)
    return F.silu(u) * g


def compute_layer_widths(layers: int, units: int, profile: str) -> list[int]:
    """Allocate total hidden `units` across `layers` according to `width_profile` (multiples of 16)."""
    if layers == 1:
        return [max(32, (units // 16) * 16)]
    if profile == "uniform":
        weights = [1.0] * layers
    elif profile == "front_heavy":
        # Strong Question: wider early layers before querying!
        weights = [float(layers - i + 0.5) for i in range(layers)]
    elif profile == "back_heavy":
        # Strong Interpretation: wider late layers!
        weights = [float(i + 1.5) for i in range(layers)]
    elif profile == "diamond":
        mid = (layers - 1) / 2.0
        weights = [float(layers - abs(i - mid) + 0.5) for i in range(layers)]
    elif profile == "bottleneck":
        mid = (layers - 1) / 2.0
        weights = [float(abs(i - mid) + 1.0) for i in range(layers)]
    else:
        raise ValueError(f"Unknown width_profile={profile}")

    wsum = sum(weights)
    widths = [max(32, int(round((units * w / wsum) / 16.0)) * 16) for w in weights]
    return widths


@dataclass(frozen=True, order=True)
class GenomeV3:
    # 1. Multi-Vector Hilbert State Topology
    n_vectors: int = 1
    vec_dim: int = 256
    vector_coupling: str = "independent"
    slow_frac: float = 0.50
    stash_mode: str = "none"
    # 2. Asymmetric Brain Geometry
    d_read: int = 96
    layers: int = 2
    query_pos: int = 1
    units: int = 384
    width_profile: str = "uniform"
    interaction: str = "swiglu"
    writer_in: str = "plain"
    # 3. Multi-Reader / Multi-Hop Query + Micro-Pondering
    read_op: str = "hadamard"
    n_queries: int = 1
    query_op_1: str = "hadamard_self"
    query_op_2: str = "group_proj"
    think_ticks: int = 1
    # 4. Multi-Writer & Mathematical Physics
    writer_mode: str = "single"
    write_rule_1: str = "ema"
    write_rule_2: str = "surprise_gate"
    bind_op: str = "einstein_f2s"
    write_gain: str = "fixed"

    @property
    def main_state_dim(self) -> int:
        return self.n_vectors * self.vec_dim

    @property
    def total_state_floats(self) -> int:
        extra = self.main_state_dim if self.stash_mode != "none" else 0
        return self.main_state_dim + extra

    def validate(self) -> None:
        if self.n_vectors not in N_VECTORS_CHOICES:
            raise ValueError(f"Invalid n_vectors={self.n_vectors}")
        if self.vec_dim not in VEC_DIM_CHOICES:
            raise ValueError(f"Invalid vec_dim={self.vec_dim}")
        if self.main_state_dim < 128 or self.main_state_dim > MAX_TOTAL_MAIN_FLOATS:
            raise ValueError(f"main_state_dim={self.main_state_dim} out of [128, {MAX_TOTAL_MAIN_FLOATS}]")
        if self.total_state_floats > MAX_TOTAL_STATE_FLOATS:
            raise ValueError(f"total_state_floats={self.total_state_floats} > {MAX_TOTAL_STATE_FLOATS}")
        if self.vector_coupling not in COUPLING_CHOICES:
            raise ValueError(f"Invalid vector_coupling={self.vector_coupling}")
        if self.slow_frac not in SLOW_FRAC_CHOICES:
            raise ValueError(f"Invalid slow_frac={self.slow_frac}")
        if self.stash_mode not in STASH_CHOICES:
            raise ValueError(f"Invalid stash_mode={self.stash_mode}")
        if self.d_read not in D_READ_CHOICES:
            raise ValueError(f"Invalid d_read={self.d_read}")
        if self.layers not in LAYERS_CHOICES:
            raise ValueError(f"Invalid layers={self.layers}")
        if not (0 <= self.query_pos < self.layers):
            raise ValueError(f"Invalid query_pos={self.query_pos} for layers={self.layers}")
        if self.units not in UNITS_CHOICES:
            raise ValueError(f"Invalid units={self.units}")
        if self.width_profile not in WIDTH_PROFILE_CHOICES:
            raise ValueError(f"Invalid width_profile={self.width_profile}")
        if self.interaction not in INTERACTION_CHOICES:
            raise ValueError(f"Invalid interaction={self.interaction}")
        if self.writer_in not in WRITER_IN_CHOICES:
            raise ValueError(f"Invalid writer_in={self.writer_in}")
        if self.read_op not in READ_OP_CHOICES:
            raise ValueError(f"Invalid read_op={self.read_op}")
        if self.n_queries not in N_QUERIES_CHOICES:
            raise ValueError(f"Invalid n_queries={self.n_queries}")
        if self.query_op_1 not in QUERY_OP_CHOICES or self.query_op_2 not in QUERY_OP_CHOICES:
            raise ValueError("Invalid query_op")
        if self.think_ticks not in THINK_TICKS_CHOICES:
            raise ValueError(f"Invalid think_ticks={self.think_ticks}")
        if self.writer_mode not in WRITER_MODE_CHOICES:
            raise ValueError(f"Invalid writer_mode={self.writer_mode}")
        if self.write_rule_1 not in WRITE_RULE_CHOICES or self.write_rule_2 not in WRITE_RULE_CHOICES:
            raise ValueError("Invalid write_rule")
        if self.bind_op not in BIND_OP_CHOICES:
            raise ValueError(f"Invalid bind_op={self.bind_op}")
        if self.write_gain not in WRITE_GAIN_CHOICES:
            raise ValueError(f"Invalid write_gain={self.write_gain}")

    @property
    def key(self) -> str:
        tag = (
            f"V{self.n_vectors}x{self.vec_dim}_{self.stash_mode[:4]}_"
            f"D{self.d_read}L{self.layers}U{self.units}{self.width_profile[:3]}_"
            f"Q{self.n_queries}T{self.think_ticks}_{self.writer_mode[:5]}_"
            f"W{self.write_rule_1[:4]}_{self.bind_op[:4]}"
        )
        h = hashlib.sha1(repr(asdict(self)).encode("utf-8")).hexdigest()[:6]
        return f"{tag}_{h}"


def genome_distance(a: GenomeV3, b: GenomeV3) -> int:
    """Hamming distance across all 22 architectural & mathematical genes (for Novelty niche!)."""
    da, db = asdict(a), asdict(b)
    return sum(1 for k in da if da[k] != db[k])


def _canonicalize_dict(d: dict) -> dict:
    """Repair coupled constraints (e.g. main_state_dim in [128, 512], query_pos < layers)."""
    while d["n_vectors"] * d["vec_dim"] < 128:
        d["vec_dim"] = 128 if d["vec_dim"] == 64 else 256
    while d["n_vectors"] * d["vec_dim"] > MAX_TOTAL_MAIN_FLOATS:
        if d["vec_dim"] > 64:
            d["vec_dim"] = 128 if d["vec_dim"] == 256 else 64
        else:
            d["n_vectors"] = max(1, d["n_vectors"] - 1)
    d["query_pos"] = min(d["query_pos"], d["layers"] - 1)
    if d["n_vectors"] == 1:
        d["vector_coupling"] = "independent"
    return d


# 10 Radically Diverse Founders spanning Multi-Vector, Clipboard, Shadow-Undo, Multi-Hop, Dual-Write, Micro-Ponder & Lean Speed!
FOUNDERS_V3: tuple[GenomeV3, ...] = (
    # 0. Exact v30-RTW baseline (1x256, single writer, Einstein F2S) — Anchor reference!
    GenomeV3(),
    # 1. Lean Ultra-Fast Speed Demon (1x128, 1L, d_read=64, bind=none)
    GenomeV3(n_vectors=1, vec_dim=128, d_read=64, layers=1, query_pos=0, units=288, bind_op="none"),
    # 2. Dual Cooperative Vectors (2x128 ring cascade) + 75% Slow memory bias
    GenomeV3(n_vectors=2, vec_dim=128, vector_coupling="ring_cascade", slow_frac=0.75, write_gain="tile"),
    # 3. Quad Specialist Bank (4x64 all-to-all gated) + Asymmetric Front-Heavy Strong-Question brain
    GenomeV3(n_vectors=4, vec_dim=64, vector_coupling="all_to_all_gate", layers=3, query_pos=2, width_profile="front_heavy", n_queries=2, query_op_1="hadamard_self", query_op_2="group_proj"),
    # 4. Gated Temporary Clipboard (1x256 + 256 gated snapshot stash!) — built for Task Switching & Brackets!
    GenomeV3(stash_mode="gated_clipboard", layers=2, width_profile="front_heavy", bind_op="einstein_f2s", write_gain="scalar"),
    # 5. Shadow-Undo Differentiable Rollback + Conflict-Amplified Revision Gate — built for Contradictions & Rule Changes!
    GenomeV3(stash_mode="shadow_undo", write_rule_1="surprise_gate", bind_op="einstein_f2s", write_gain="tile"),
    # 6. Wybren Dual-Write (System-1 Reflex EMA -> Delta1 -> Think -> System-2 Reflective Surprise Gate!)
    GenomeV3(writer_mode="dual_reflex", write_rule_1="ema", write_rule_2="surprise_gate", bind_op="einstein_f2s", write_gain="scalar"),
    # 7. Dual Heterogeneous Parallel Writers (EMA + 16D Vector Delta Rule) + Multi-Hop 2-Query!
    GenomeV3(n_queries=2, query_op_1="hadamard_self", query_op_2="cubic_bind", writer_mode="dual_parallel", write_rule_1="ema", write_rule_2="delta_proj", read_op="circ_shift"),
    # 8. Internal Micro-Pondering (think_ticks=2) + Previous Velocity (prev_delta) + Expanded 2x256 Heavy Brain!
    GenomeV3(n_vectors=2, vec_dim=256, vector_coupling="ring_cascade", stash_mode="prev_delta", d_read=128, layers=2, units=512, think_ticks=2, write_gain="tile"),
    # 9. Complex Phase Geometry + Dual-Gate Selective Erasure + Back-Heavy Interpreter
    GenomeV3(read_op="complex_rot", query_op_1="complex_conj", layers=3, query_pos=0, width_profile="back_heavy", write_rule_1="dual_gate", bind_op="bidir_asym", writer_in="hidden"),
)


def random_genome_v3(rng: random.Random) -> GenomeV3:
    n_vec = rng.choice(N_VECTORS_CHOICES)
    valid_dims = [vd for vd in VEC_DIM_CHOICES if 128 <= n_vec * vd <= MAX_TOTAL_MAIN_FLOATS]
    vec_dim = rng.choice(valid_dims)
    layers = rng.choice(LAYERS_CHOICES)
    d = {
        "n_vectors": n_vec,
        "vec_dim": vec_dim,
        "vector_coupling": "independent" if n_vec == 1 else rng.choice(COUPLING_CHOICES),
        "slow_frac": rng.choice(SLOW_FRAC_CHOICES),
        "stash_mode": rng.choice(STASH_CHOICES),
        "d_read": rng.choice(D_READ_CHOICES),
        "layers": layers,
        "query_pos": rng.randrange(layers),
        "units": rng.choice(UNITS_CHOICES),
        "width_profile": rng.choice(WIDTH_PROFILE_CHOICES),
        "interaction": rng.choice(INTERACTION_CHOICES),
        "writer_in": rng.choice(WRITER_IN_CHOICES),
        "read_op": rng.choice(READ_OP_CHOICES),
        "n_queries": rng.choice(N_QUERIES_CHOICES),
        "query_op_1": rng.choice(QUERY_OP_CHOICES),
        "query_op_2": rng.choice(QUERY_OP_CHOICES),
        "think_ticks": rng.choice(THINK_TICKS_CHOICES),
        "writer_mode": rng.choice(WRITER_MODE_CHOICES),
        "write_rule_1": rng.choice(WRITE_RULE_CHOICES),
        "write_rule_2": rng.choice(WRITE_RULE_CHOICES),
        "bind_op": rng.choice(BIND_OP_CHOICES),
        "write_gain": rng.choice(WRITE_GAIN_CHOICES),
    }
    g = GenomeV3(**_canonicalize_dict(d))
    g.validate()
    return g


_GENE_CHOICES = {
    "n_vectors": N_VECTORS_CHOICES,
    "vec_dim": VEC_DIM_CHOICES,
    "vector_coupling": COUPLING_CHOICES,
    "slow_frac": SLOW_FRAC_CHOICES,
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
    "writer_mode": WRITER_MODE_CHOICES,
    "write_rule_1": WRITE_RULE_CHOICES,
    "write_rule_2": WRITE_RULE_CHOICES,
    "bind_op": BIND_OP_CHOICES,
    "write_gain": WRITE_GAIN_CHOICES,
}


def mutate_genome_v3(rng: random.Random, g: GenomeV3, n_muts: int = 1) -> GenomeV3:
    d = asdict(g)
    fields = list(_GENE_CHOICES.keys()) + ["query_pos"]
    chosen = rng.sample(fields, k=min(n_muts, len(fields)))
    for f in chosen:
        if f == "query_pos":
            if d["layers"] > 1:
                d["query_pos"] = rng.choice([x for x in range(d["layers"]) if x != d["query_pos"]])
            else:
                d["query_op_1"] = rng.choice([x for x in QUERY_OP_CHOICES if x != d["query_op_1"]])
        elif f == "vector_coupling" and d["n_vectors"] == 1:
            # Flip n_vectors up to 2 so coupling actually activates!
            d["n_vectors"] = 2
            d["vector_coupling"] = rng.choice(("ring_cascade", "all_to_all_gate"))
        else:
            opts = [x for x in _GENE_CHOICES[f] if x != d[f]]
            d[f] = rng.choice(opts)
    out = GenomeV3(**_canonicalize_dict(d))
    out.validate()
    return out


def crossover_genomes_v3(rng: random.Random, a: GenomeV3, b: GenomeV3, mutate_prob: float = 0.85) -> GenomeV3:
    da, db = asdict(a), asdict(b)
    child = {k: rng.choice((da[k], db[k])) for k in da}
    g = GenomeV3(**_canonicalize_dict(child))
    g.validate()
    if rng.random() < mutate_prob or g == a or g == b:
        g = mutate_genome_v3(rng, g, n_muts=1)
    return g


# ---------------------------------------------------------------------------
# Pure-O(1) Open-Topology EvoArch v3 Model
# ---------------------------------------------------------------------------
class HilbertDeltaV34_EvoArch(nn.Module):
    """Fully self-contained, CUDA-Graphable, Open-Topology O(1) HilbertDelta architecture."""

    def __init__(self, genome: GenomeV3, d_concept_emb: int = 64):
        super().__init__()
        genome.validate()
        self.genome = genome
        self.vocab_size = VOCAB_SIZE
        self.bos_id = BOS_ID
        self.d_c = int(d_concept_emb)
        self.n_vectors = genome.n_vectors
        self.vec_dim = genome.vec_dim
        self.state_dim = genome.main_state_dim        # Total main Hilbert coordinates D
        self.total_state_floats = genome.total_state_floats
        self.d_read = genome.d_read
        D = self.state_dim
        d_read = self.d_read

        # Per-vector Slow/Fast partition (always exact multiples of 16!)
        self.d_slow = max(16, int(round(self.vec_dim * genome.slow_frac / 16.0)) * 16)
        self.d_slow = min(self.vec_dim - 16, self.d_slow)
        self.d_fast = self.vec_dim - self.d_slow
        self.d_bind = min(self.d_slow, self.d_fast)  # Matched overlap width for Fast<->Slow binding

        # Shared Mirror-Embed + 1-step 5-bit signed projection for tokens 0..31
        self.emb_c = nn.Embedding(VOCAB_SIZE + 1, self.d_c)
        nn.init.normal_(self.emb_c.weight, std=0.5)
        self.register_buffer("signed_bits", torch.tensor(2.0 * BITS - 1.0, dtype=torch.float32))
        self.bit_proj = nn.Linear(5, self.d_c, bias=True)
        nn.init.normal_(self.bit_proj.weight, std=0.5)
        nn.init.zeros_(self.bit_proj.bias)

        # Project concept embedding into full multi-vector Hilbert space D
        self.proj_c = nn.Linear(self.d_c, D, bias=False)
        nn.init.normal_(self.proj_c.weight, std=1.0 / math.sqrt(float(self.d_c)))
        self.in_scale = math.sqrt(float(D)) / math.sqrt(float(self.d_c))
        self.init_psi = nn.Parameter(torch.randn(1, D) * 0.15)

        # 1. Entrance Readers (token, state, algebraic resonance, optional stash/copy reader!)
        self.in_tok = nn.Linear(D, d_read, bias=False)
        self.in_psi = nn.Linear(D, d_read, bias=False)
        self.in_res = nn.Linear(D, d_read, bias=False)
        nn.init.normal_(self.in_tok.weight, std=0.50 / math.sqrt(float(D)))
        nn.init.normal_(self.in_psi.weight, std=0.40 / math.sqrt(float(D)))
        nn.init.normal_(self.in_res.weight, std=0.35 / math.sqrt(float(D)))

        if genome.stash_mode != "none":
            self.in_stash = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_stash.weight, std=0.30 / math.sqrt(float(D)))
            if genome.stash_mode in ("gated_clipboard", "shadow_undo"):
                # Learned gate deciding WHEN to copy/freeze Psi into clipboard/shadow (and rollback for shadow_undo)
                out_c = 2 * D if genome.stash_mode == "shadow_undo" else D
                self.stash_gate = nn.Linear(d_read, out_c, bias=True)
                nn.init.normal_(self.stash_gate.weight, std=0.15 / math.sqrt(float(d_read)))
                nn.init.constant_(self.stash_gate.bias, -2.5)  # Starts conservative (holds clipboard steady!)
            else:
                self.stash_gate = None
        else:
            self.in_stash = None
            self.stash_gate = None

        if genome.interaction in ("psimul", "signed_bilin"):
            psi_mul_dim = 32
            self.psi_mul_a = nn.Linear(D, psi_mul_dim, bias=False)
            self.psi_mul_b = nn.Linear(D, psi_mul_dim, bias=False)
            self.psi_mul_out = nn.Linear(psi_mul_dim, d_read, bias=False)
            nn.init.normal_(self.psi_mul_a.weight, std=1.0 / math.sqrt(float(D)))
            nn.init.normal_(self.psi_mul_b.weight, std=1.0 / math.sqrt(float(D)))
            nn.init.normal_(self.psi_mul_out.weight, std=0.25 / math.sqrt(float(psi_mul_dim)))
        else:
            self.psi_mul_a = None

        self.read_n0 = RMSNorm(d_read)

        # 2. Asymmetric Think Blocks + 1 or 2 Independent Multi-Hop Queries!
        self.layer_widths = compute_layer_widths(genome.layers, genome.units, genome.width_profile)
        self.read_blocks = nn.ModuleList()
        w2_std = 0.02 / math.sqrt(float(genome.layers * genome.think_ticks))
        for w_h in self.layer_widths:
            blk = nn.ModuleDict({
                "n": RMSNorm(d_read),
                "w13": nn.Linear(d_read, 2 * w_h, bias=False),
                "w2": nn.Linear(w_h, d_read, bias=False),
            })
            nn.init.normal_(blk["w13"].weight, std=1.0 / math.sqrt(float(d_read)))
            nn.init.normal_(blk["w2"].weight, std=w2_std)
            self.read_blocks.append(blk)

        # Query 1 (always active at query_pos)
        self.q1_norm = RMSNorm(d_read)
        self.q1_proj = nn.Linear(d_read, D, bias=False)
        self.q1_in = nn.Linear(D, d_read, bias=False)
        nn.init.normal_(self.q1_proj.weight, std=0.5 / math.sqrt(float(d_read)))
        nn.init.normal_(self.q1_in.weight, std=0.35 / math.sqrt(float(D)))
        self.w_q1_in = nn.Parameter(torch.full((1, D), 0.25))
        self.w_self_gate = nn.Parameter(torch.full((1, D), 0.15))

        # Optional Query 2 (multi-hop second interrogation at a different depth!)
        if genome.n_queries == 2:
            self.q2_pos = (genome.query_pos + max(1, genome.layers // 2)) % genome.layers
            self.q2_norm = RMSNorm(d_read)
            self.q2_proj = nn.Linear(d_read, D, bias=False)
            self.q2_in = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.q2_proj.weight, std=0.4 / math.sqrt(float(d_read)))
            nn.init.normal_(self.q2_in.weight, std=0.25 / math.sqrt(float(D)))
            self.w_q2_in = nn.Parameter(torch.full((1, D), 0.15))
        else:
            self.q2_pos = -1
            self.q2_norm = None

        self.read_n_out = RMSNorm(d_read)

        # 3. Multi-Vector Cross-Bank Coupling (when n_vectors > 1)
        if self.n_vectors > 1 and genome.vector_coupling == "all_to_all_gate":
            # Tiny K x K learned cross-vector mixing matrix (zero-init off-diagonal so starts cleanly decoupled!)
            self.bank_mix = nn.Parameter(torch.zeros(self.n_vectors, self.n_vectors))
        elif self.n_vectors > 1 and genome.vector_coupling == "ring_cascade":
            # Directed cascade strength from Vector k -> Vector (k+1) mod K
            self.cascade_gate = nn.Parameter(torch.full((self.n_vectors, 1), -1.5))
        else:
            self.bank_mix = None
            self.cascade_gate = None

        # 4. Writers (Single / Dual Reflex+Reflect / Dual Parallel Heterogeneous!)
        self.w_elem_in = nn.Parameter(torch.full((1, D), 0.85))
        self.feedback_raw = nn.Parameter(torch.zeros(D))
        n_w_scale = 1.0 / math.sqrt(2.0 if genome.writer_mode != "single" else 1.0)

        self.write1_out = nn.Linear(d_read, 2 * D, bias=True)
        self._init_write_head(self.write1_out, d_read, scale=n_w_scale, gentle=False)

        if genome.writer_in != "plain":
            self.write_extra = nn.Linear(self.d_c if genome.writer_in == "concept" else min(64, d_read), d_read, bias=False)
            nn.init.zeros_(self.write_extra.weight)
        else:
            self.write_extra = None

        if genome.writer_mode == "dual_reflex":
            # System-1 Reflex Writer (fast pre-Think write -> Delta_1 fed into Think!)
            self.reflex_out = nn.Linear(D, 2 * D, bias=True)
            self._init_write_head(self.reflex_out, D, scale=0.75, gentle=False)
            self.in_delta1 = nn.Linear(D, d_read, bias=False)
            nn.init.normal_(self.in_delta1.weight, std=0.35 / math.sqrt(float(D)))
            self.write2_out = None
            self.parallel_mix = None
        elif genome.writer_mode == "dual_parallel":
            # Second heterogeneous far-side writer + learned coordinate blend gate!
            self.write2_out = nn.Linear(d_read, 2 * D, bias=True)
            self._init_write_head(self.write2_out, d_read, scale=n_w_scale, gentle=True)
            self.parallel_mix = nn.Linear(d_read, D, bias=True)
            nn.init.zeros_(self.parallel_mix.weight)
            nn.init.constant_(self.parallel_mix.bias, -1.0)
            self.reflex_out = None
            self.in_delta1 = None
        else:
            self.reflex_out = None
            self.in_delta1 = None
            self.write2_out = None
            self.parallel_mix = None

        # Rule-specific tiny learnable parameters
        active_rules = {genome.write_rule_1}
        if genome.writer_mode != "single":
            active_rules.add(genome.write_rule_2)
        self.conflict_scale = nn.Parameter(torch.zeros(1, D)) if "surprise_gate" in active_rules else None
        self.erase_shift = nn.Parameter(torch.full((1, D), -0.5)) if "dual_gate" in active_rules else None

        # 5. Cross-Timescale Binder + Importance Gain
        if genome.bind_op != "none":
            tot_bind = self.n_vectors * self.d_bind
            self.write_bind = nn.Linear(d_read, tot_bind, bias=True)
            nn.init.normal_(self.write_bind.weight, std=0.25 / math.sqrt(float(d_read)))
            nn.init.zeros_(self.write_bind.bias)
            self.w_bind_in = nn.Parameter(torch.full((1, self.n_vectors, self.d_bind), 0.35))
            self.bind_abias = nn.Parameter(torch.full((1, self.n_vectors, self.d_bind), -2.0))
            self.s2f_scale = nn.Parameter(torch.tensor(0.20)) if genome.bind_op == "bidir_asym" else None
        else:
            self.write_bind = None
            self.s2f_scale = None

        if genome.write_gain == "scalar":
            self.evo_gain = nn.Linear(d_read, 1, bias=True)
            nn.init.zeros_(self.evo_gain.weight)
            nn.init.zeros_(self.evo_gain.bias)
        elif genome.write_gain == "tile":
            n_tiles = max(1, D // 64)
            self.evo_gain = nn.Linear(d_read, n_tiles, bias=True)
            nn.init.zeros_(self.evo_gain.weight)
            nn.init.zeros_(self.evo_gain.bias)
        else:
            self.evo_gain = None

        # 6. Mirror-Embed Distance Readout Head (exact v30 geometry!)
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
            # Assign per-vector Slow/Fast timescale bias matching genome.slow_frac!
            b_view = layer.bias[0:D].view(self.n_vectors, self.vec_dim)
            if gentle:
                b_view[:, : self.d_slow].uniform_(-5.5, -2.5)
                b_view[:, self.d_slow :].uniform_(-3.0, -1.0)
            else:
                b_view[:, : self.d_slow].uniform_(-5.5, -1.5)
                b_view[:, self.d_slow :].uniform_(-1.5, 1.5)
            layer.bias[D : 2 * D].zero_()

    def _unit_concept_table(self) -> torch.Tensor:
        return F.normalize(self.emb_c.weight.float(), dim=-1, eps=1e-6)

    def _input_concept_table(self, E_hat: torch.Tensor) -> torch.Tensor:
        b_emb = F.normalize(self.bit_proj(self.signed_bits).float(), dim=-1, eps=1e-6)
        return torch.cat([b_emb, E_hat[32:]], dim=0)

    def _apply_read_op(self, p_bf: torch.Tensor, e_bf: torch.Tensor) -> torch.Tensor:
        op = self.genome.read_op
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

    def _apply_query_op(self, op: str, q_r: torch.Tensor, p_bf: torch.Tensor) -> torch.Tensor:
        B, D = p_bf.shape
        # Self-swap pairs Slow/Fast within each vector cleanly for any slow_frac!
        p_swap = torch.roll(p_bf.view(B, self.n_vectors, self.vec_dim), shifts=self.vec_dim // 2, dims=-1).reshape(B, D)
        u_self = p_bf * p_swap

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
    ) -> torch.Tensor:
        B, D = p.shape
        g_f = g_raw.float()
        v_f = v_raw.float()
        cand = 3.0 * torch.tanh(((v_f + self.w_elem_in.float() * e_f + feedback * p) / 3.0).clamp(-6.0, 6.0))

        if rule == "ema":
            g = torch.sigmoid(g_f)
            return p + g * (cand - p)

        if rule == "delta_proj":
            ng = D // 16
            k_hat = F.normalize((v_f + self.w_elem_in.float() * e_f).view(B, ng, 16), dim=-1, eps=1e-5)
            p_g = p.view(B, ng, 16)
            c_g = cand.view(B, ng, 16)
            eta = torch.sigmoid(g_f.view(B, ng, 16).mean(dim=-1, keepdim=True))
            a_hat = (k_hat * p_g).sum(dim=-1, keepdim=True)
            a_tgt = (k_hat * c_g).sum(dim=-1, keepdim=True)
            pe_raw = (p_g + eta * (a_tgt - a_hat) * k_hat).reshape(B, D)
            return 3.0 * torch.tanh((pe_raw / 3.0).clamp(-6.0, 6.0))

        if rule == "ortho_rot":
            pv = p.view(B, D // 2, 2)
            vv = v_f.view(B, D // 2, 2)
            theta = (0.5 * math.pi) * torch.tanh(0.5 * (vv[..., 0] - vv[..., 1]))
            ct, st = torch.cos(theta), torch.sin(theta)
            p_rot = torch.stack([ct * pv[..., 0] - st * pv[..., 1], st * pv[..., 0] + ct * pv[..., 1]], dim=-1).reshape(B, D)
            g = torch.sigmoid(g_f)
            return 3.0 * torch.tanh(((p_rot + g * (cand - p_rot)) / 3.0).clamp(-6.0, 6.0))

        if rule == "surprise_gate":
            conflict = (cand - p).abs() * (1.0 / 3.0)
            alpha = F.softplus(self.conflict_scale.float())
            g = torch.sigmoid((g_f + alpha * (conflict - 0.5)).clamp(-10.0, 10.0))
            return p + g * (cand - p)

        if rule == "dual_gate":
            g_w = torch.sigmoid(g_f)
            g_e = torch.sigmoid((g_f + self.erase_shift.float() + 0.35 * v_f.abs()).clamp(-10.0, 10.0))
            return 3.0 * torch.tanh((((1.0 - g_e) * p + g_w * cand) / 3.0).clamp(-6.0, 6.0))

        raise ValueError(rule)

    def _apply_bind_and_coupling(
        self,
        pe: torch.Tensor,
        p_prev: torch.Tensor,
        e_f: torch.Tensor,
        h_out: torch.Tensor,
    ) -> torch.Tensor:
        B, D = pe.shape
        K, Vd = self.n_vectors, self.vec_dim
        pe_v = pe.view(B, K, Vd)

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
                if self.genome.write_gain == "scalar":
                    gain = (1.0 + 0.5 * torch.tanh(g_raw)).view(B, 1, 1)
                else:
                    # Expand per-64 tile gain cleanly across [K, db]
                    g_full = (1.0 + 0.5 * torch.tanh(g_raw)).repeat_interleave(64, dim=-1).view(B, K, Vd)
                    gain = g_full[:, :, :db]
            else:
                gain = 1.0

            pe_slow = pe_v[:, :, :db]
            pe_fast = pe_v[:, :, self.d_slow : self.d_slow + db]
            p_fast = p_v[:, :, self.d_slow : self.d_slow + db]
            p_slow = p_v[:, :, :db]
            bop = self.genome.bind_op

            if bop == "einstein_f2s":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                s_safe = pe_slow.clamp(-2.95, 2.95)
                new_slow = (s_safe + d0) / (1.0 + (s_safe * d0) / 9.0)
                new_fast = pe_fast
            elif bop == "tanh_f2s":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                new_slow = 3.0 * torch.tanh(((pe_slow + d0) / 3.0).clamp(-6.0, 6.0))
                new_fast = pe_fast
            elif bop == "bidir_asym":
                d0 = 3.0 * torch.tanh(((gain * add0 * b0 * p_fast) / 3.0).clamp(-6.0, 6.0))
                new_slow = 3.0 * torch.tanh(((pe_slow + d0) / 3.0).clamp(-6.0, 6.0))
                s2f = torch.tanh(self.s2f_scale.float())
                d1 = 3.0 * torch.tanh(((s2f * add0 * b0 * p_slow) / 3.0).clamp(-6.0, 6.0))
                new_fast = 3.0 * torch.tanh(((pe_fast + d1) / 3.0).clamp(-6.0, 6.0))
            elif bop == "corrective_f2s":
                tgt0 = 1.5 * torch.tanh((b0 * p_fast) / 1.5)
                d0 = gain * add0 * (tgt0 - pe_slow)
                new_slow = 3.0 * torch.tanh(((pe_slow + d0) / 3.0).clamp(-6.0, 6.0))
                new_fast = pe_fast
            else:
                raise ValueError(bop)

            # Reassemble full [B, K, Vd] cleanly for arbitrary slow_frac (0.25, 0.50, 0.75)
            parts = [new_slow]
            if self.d_slow > db:
                parts.append(pe_v[:, :, db : self.d_slow])
            parts.append(new_fast)
            if self.d_fast > db:
                parts.append(pe_v[:, :, self.d_slow + db :])
            pe_v = torch.cat(parts, dim=-1)

        # Multi-Vector Cooperative Coupling (exact Einstein-safe identity when off-diag=0!)
        if K > 1:
            if self.genome.vector_coupling == "ring_cascade":
                cg = 0.35 * torch.sigmoid(self.cascade_gate.float()).view(1, K, 1)
                prev_bank = torch.roll(pe_v, shifts=1, dims=1)
                pe_v = pe_v + cg * (prev_bank - pe_v)
            elif self.genome.vector_coupling == "all_to_all_gate":
                # Row-normalized softmax mixing around identity -> guaranteed convex combination in (-3, +3)!
                eye = torch.eye(K, device=pe_v.device, dtype=torch.float32) * 2.5
                w_mix = torch.softmax(self.bank_mix.float() + eye, dim=-1)  # [K, K]
                pe_v = torch.einsum("ij,bjd->bid", w_mix, pe_v)

        return pe_v.reshape(B, D).clamp(-2.999, 2.999)

    def _step(
        self,
        p_prev: torch.Tensor,
        stash_prev: torch.Tensor | None,
        e_t: torch.Tensor,
        tok_in_t: torch.Tensor,
        feedback: torch.Tensor,
    ):
        dt = tok_in_t.dtype
        g = self.genome
        p = p_prev
        e_f = e_t.float()
        e_bf = e_t.to(dt)

        # Optional System-1 Reflex Write #1 BEFORE Think (Wybren Dual-Write!)
        if self.reflex_out is not None:
            g1_r, v1_r = self.reflex_out(e_bf).chunk(2, dim=-1)
            p_mid = self._apply_write_rule(g.write_rule_1, p, g1_r, v1_r, e_f, feedback)
            delta1 = p_mid - p
            p_read = p_mid
        else:
            delta1 = None
            p_read = p

        p_bf = p_read.to(dt)

        # 1. Entrance Read (+ optional temporary clipboard / shadow / prev_delta + optional delta1!)
        res_feat = self._apply_read_op(p_bf, e_bf).to(dt)
        h_in = tok_in_t + self.in_psi(p_bf) + self.in_res(res_feat)
        if self.in_stash is not None and stash_prev is not None:
            st_in = (p_read - stash_prev).to(dt) if g.stash_mode == "shadow_undo" else stash_prev.to(dt)
            h_in = h_in + self.in_stash(st_in)
        if self.in_delta1 is not None and delta1 is not None:
            h_in = h_in + self.in_delta1(delta1.to(dt))
        if self.psi_mul_a is not None:
            h_in = h_in + self.psi_mul_out(self.psi_mul_a(p_bf) * self.psi_mul_b(p_bf))

        h = self.read_n0(h_in).to(dt)

        # 2. Think Blocks + 1 or 2 Multi-Hop Queries + 1 or 2 Internal Micro-Pondering Ticks!
        u_bind = None
        for _tick in range(g.think_ticks):
            for bi, blk in enumerate(self.read_blocks):
                if bi == g.query_pos:
                    q1 = torch.tanh(self.q1_proj(self.q1_norm(h).to(dt)) + self.w_q1_in.to(dt) * e_bf)
                    u1 = self._apply_query_op(g.query_op_1, q1, p_bf)
                    h = h + self.q1_in(u1)
                    u_bind = u1
                if bi == self.q2_pos and self.q2_norm is not None:
                    q2 = torch.tanh(self.q2_proj(self.q2_norm(h).to(dt)) + self.w_q2_in.to(dt) * e_bf)
                    u2 = self._apply_query_op(g.query_op_2, q2, p_bf)
                    h = h + self.q2_in(u2)
                    u_bind = (0.5 * (u_bind + u2)).to(dt) if u_bind is not None else u2
                u_g = blk["w13"](blk["n"](h).to(dt))
                if g.interaction == "signed_bilin":
                    u_a, u_b = u_g.chunk(2, dim=-1)
                    act = (u_a * u_b).to(dt)
                else:
                    act = _swiglu(u_g)
                h = h + blk["w2"](act)

        h_out = self.read_n_out(h).to(dt)

        # Optional writer input residual (hidden or preliminary concept)
        if self.write_extra is not None:
            feat = self.out_pred(h_out) if g.writer_in == "concept" else h_out[..., : self.write_extra.in_features]
            h_wr = (h_out + self.write_extra(feat.to(dt))).to(dt)
        else:
            h_wr = h_out

        # 3. Far-Side Write (Single / Dual Reflex+Reflect / Dual Parallel Heterogeneous!)
        g_r1, v_r1 = self.write1_out(h_wr).chunk(2, dim=-1)
        if g.writer_mode == "dual_reflex":
            pe = self._apply_write_rule(g.write_rule_2, p_read, g_r1, v_r1, e_f, feedback)
        elif g.writer_mode == "dual_parallel":
            pe1 = self._apply_write_rule(g.write_rule_1, p_read, g_r1, v_r1, e_f, feedback)
            g_r2, v_r2 = self.write2_out(h_wr).chunk(2, dim=-1)
            pe2 = self._apply_write_rule(g.write_rule_2, p_read, g_r2, v_r2, e_f, feedback)
            mix = torch.sigmoid(self.parallel_mix(h_wr).float())
            pe = pe1 + mix * (pe2 - pe1)
        else:
            pe = self._apply_write_rule(g.write_rule_1, p_read, g_r1, v_r1, e_f, feedback)

        p_new = self._apply_bind_and_coupling(pe, p_read, e_f, h_out)

        # 4. Temporary Working Copy / Scratchpad Update (O(1) bounded!)
        stash_new = None
        if g.stash_mode == "prev_delta":
            stash_new = (p_new - p_prev).clamp(-3.0, 3.0)
        elif g.stash_mode == "gated_clipboard" and stash_prev is not None:
            c_gate = torch.sigmoid(self.stash_gate(h_out).float())
            stash_new = (stash_prev + c_gate * (p_prev - stash_prev)).clamp(-2.999, 2.999)
        elif g.stash_mode == "shadow_undo" and stash_prev is not None:
            c_raw, undo_raw = self.stash_gate(h_out).float().chunk(2, dim=-1)
            c_gate = torch.sigmoid(c_raw)
            # Differentiable rollback gate: lets the model snap back toward shadow reference on contradiction!
            undo_gate = 0.5 * torch.sigmoid(undo_raw - 2.0)
            p_new = (p_new + undo_gate * (stash_prev - p_new)).clamp(-2.999, 2.999)
            stash_new = (stash_prev + c_gate * (p_new - stash_prev)).clamp(-2.999, 2.999)

        return p_new, stash_new, h_out, u_bind

    def forward_logits(self, tokens: torch.Tensor, return_max_psi: bool = False):
        B, T = tokens.shape
        is_cuda = tokens.device.type == "cuda"
        dt = torch.bfloat16 if is_cuda else torch.float32

        prev = torch.cat(
            [torch.full((B, 1), self.bos_id, device=tokens.device, dtype=torch.long), tokens[:, :-1]],
            dim=1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            E_raw = self.emb_c.weight.float()
            E_hat = F.normalize(E_raw, dim=-1, eps=1e-6)
            E_in = self._input_concept_table(E_hat)
            e_in = (F.embedding(prev, E_in) @ self.proj_c.weight.float().T) * self.in_scale
            tok_in = self.in_tok(e_in.to(dt))

            psi = 3.0 * torch.tanh(self.init_psi.float().expand(B, -1) / 3.0)
            stash = torch.zeros_like(psi) if self.genome.stash_mode != "none" else None
            fb = 0.5 * torch.tanh(self.feedback_raw.float()).unsqueeze(0)

            p_list, h_list, u_list = [], [], []
            for t in range(T):
                psi, stash, h_out, u_bind = self._step(psi, stash, e_in[:, t], tok_in[:, t], fb)
                p_list.append(psi)
                h_list.append(h_out)
                u_list.append(u_bind)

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

        if return_max_psi:
            mpsi = ps.abs().max()
            if stash is not None:
                mpsi = torch.maximum(mpsi, stash.abs().max())
            return logits, mpsi
        return logits


def build_model_v3(genome: GenomeV3, seed: int, device: torch.device | str) -> HilbertDeltaV34_EvoArch:
    genome.validate()
    torch.manual_seed(seed)
    net = HilbertDeltaV34_EvoArch(genome=genome, d_concept_emb=64)
    return net.to(device).eval()
