"""HilbertDelta Evolution v6 — Open Memory-Wiring & Topology Engine.

Removes the final architectural restriction of Evo2–Evo5:
  - NO mandatory memory injection at Layer 0 (e_t + state_in_proj(psi))
  - NO mandatory direct memory skip to output logits (state_skip(psi))
  - M = 1..6 memory banks, each independently evolving:
      * dimension (64..2048; sum <= 4096)
      * arbitrary read_slots subset of 0..L and write_slots subset of 0..L
      * optional direct_output to logits
      * optional cross-memory feedback: none | same_step (DAG) | prev_step (top-down delayed feedback!)
      * shared OR independent per-bank AutoML-Zero read_prog / write_prog equations
      * commit_mode, slow_frac, timescale bias distribution, write_gain
  - Optional dual parallel pathways (shared trunk -> Left || Right branches -> merge)
  - Automatic parallel fast path: layers BEFORE earliest memory access and AFTER latest
    memory access run 100% in parallel across all T tokens outside the recurrent loop!
  - Strict O=1 fixed recurrent state, strict causality (prefix_leak=0), and |Psi|<=3.0.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from evo_v5_expr import (
    DifferentiableExprGraph,
    READ_PROG_HADAMARD,
    WRITE_PROG_EINSTEIN_EMA,
    WRITE_PROG_EMA,
    WRITE_PROG_SURPRISE_CORR,
    canonical_expr_repr,
    crossover_expr_prog,
    expr_to_str,
    mutate_expr_prog,
    random_expr_prog,
)
from evo_v5_genome import (
    COMMIT_MODES,
    LAYER_KINDS,
    READ_INPUT_NAMES,
    SLOW_FRACS,
    STATE_BOUND,
    VOCAB_SIZE,
    WRITE_GAINS,
    WRITE_INPUT_NAMES,
    RMSNorm,
    _commit_state_v5,
    _round32,
    build_layer_v5,
)

MAX_STATE_V6 = 4096
MAX_PARAMS_V6 = 25_000_000
BANK_DIMS_V6: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
FEEDBACK_MODES: tuple[str, ...] = ("none", "same_step", "prev_step")
BRANCH_MODES: tuple[str, ...] = ("trunk", "dual_parallel")

TOPOLOGY_FAMILIES: tuple[str, ...] = (
    "entrance",
    "middle",
    "late",
    "multi_access",
    "2_sequential",
    "dual_parallel",
    "per_layer",
    "topdown_feedback",
    "multi_bank_mixed",
)


@dataclass(frozen=True)
class MemoryBankGene:
    dim: int = 256
    read_slots: tuple[int, ...] = (0,)
    write_slots: tuple[int, ...] = (2,)
    direct_output: bool = True
    feedback_from: int = -1            # -1 = none, else source bank index 0..M-1
    feedback_mode: str = "none"        # none | same_step | prev_step
    slow_frac: float = 0.50
    ts_bias_lo: float = -1.5
    ts_bias_hi: float = -3.0
    write_gain: str = "scalar"
    commit_mode: str = "box_proj"
    read_prog: tuple[tuple[str, int, int], ...] = field(
        default_factory=lambda: tuple((op, int(a), int(b)) for op, a, b in READ_PROG_HADAMARD)
    )
    write_prog: tuple[tuple[str, int, int], ...] = field(
        default_factory=lambda: tuple((op, int(a), int(b)) for op, a, b in WRITE_PROG_EINSTEIN_EMA)
    )

    def to_dict(self) -> dict:
        return {
            "dim": int(self.dim),
            "read_slots": [int(x) for x in self.read_slots],
            "write_slots": [int(x) for x in self.write_slots],
            "direct_output": bool(self.direct_output),
            "feedback_from": int(self.feedback_from),
            "feedback_mode": str(self.feedback_mode),
            "slow_frac": float(self.slow_frac),
            "ts_bias_lo": float(self.ts_bias_lo),
            "ts_bias_hi": float(self.ts_bias_hi),
            "write_gain": str(self.write_gain),
            "commit_mode": str(self.commit_mode),
            "read_prog": [[o, int(a), int(b)] for o, a, b in self.read_prog],
            "write_prog": [[o, int(a), int(b)] for o, a, b in self.write_prog],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryBankGene":
        return cls(
            dim=int(d.get("dim", 256)),
            read_slots=tuple(int(x) for x in d.get("read_slots", [0])),
            write_slots=tuple(int(x) for x in d.get("write_slots", [1])),
            direct_output=bool(d.get("direct_output", False)),
            feedback_from=int(d.get("feedback_from", -1)),
            feedback_mode=str(d.get("feedback_mode", "none")),
            slow_frac=float(d.get("slow_frac", 0.50)),
            ts_bias_lo=float(d.get("ts_bias_lo", -1.5)),
            ts_bias_hi=float(d.get("ts_bias_hi", -3.0)),
            write_gain=str(d.get("write_gain", "scalar")),
            commit_mode=str(d.get("commit_mode", "box_proj")),
            read_prog=tuple((str(o), int(a), int(b)) for o, a, b in d.get("read_prog", READ_PROG_HADAMARD)),
            write_prog=tuple((str(o), int(a), int(b)) for o, a, b in d.get("write_prog", WRITE_PROG_EINSTEIN_EMA)),
        )


def _normalize_bank(b: MemoryBankGene, idx: int, n_banks: int, n_layers: int) -> MemoryBankGene:
    dim = min(BANK_DIMS_V6, key=lambda v: abs(v - int(b.dim)))
    rslots = sorted({max(0, min(n_layers, int(s))) for s in b.read_slots})[:3]
    if not rslots:
        rslots = [0]
    wslots = sorted({max(0, min(n_layers, int(s))) for s in b.write_slots})[:2]
    if not wslots:
        wslots = [n_layers]
    fb_mode = b.feedback_mode if b.feedback_mode in FEEDBACK_MODES else "none"
    fb_from = int(b.feedback_from)
    if n_banks <= 1 or fb_mode == "none" or fb_from < 0 or fb_from >= n_banks or fb_from == idx:
        fb_mode = "none"
        fb_from = -1
    elif fb_mode == "same_step" and fb_from >= idx:
        # Enforce strict DAG for same-step coupling; if higher->lower, convert cleanly to prev_step top-down feedback!
        fb_mode = "prev_step"
    sf = min(SLOW_FRACS, key=lambda v: abs(v - float(b.slow_frac)))
    tlo = round(max(-5.0, min(2.0, float(b.ts_bias_lo))), 2)
    thi = round(max(-5.0, min(2.0, float(b.ts_bias_hi))), 2)
    wg = b.write_gain if b.write_gain in WRITE_GAINS else "scalar"
    cm = b.commit_mode if b.commit_mode in COMMIT_MODES else "box_proj"
    rp = canonical_expr_repr(len(READ_INPUT_NAMES), [list(x) for x in b.read_prog])
    wp = canonical_expr_repr(len(WRITE_INPUT_NAMES), [list(x) for x in b.write_prog])
    return MemoryBankGene(
        dim=dim,
        read_slots=tuple(rslots),
        write_slots=tuple(wslots),
        direct_output=bool(b.direct_output),
        feedback_from=fb_from,
        feedback_mode=fb_mode,
        slow_frac=sf,
        ts_bias_lo=tlo,
        ts_bias_hi=thi,
        write_gain=wg,
        commit_mode=cm,
        read_prog=tuple((str(o), int(a), int(b_)) for o, a, b_ in rp),
        write_prog=tuple((str(o), int(a), int(b_)) for o, a, b_ in wp),
    )


@dataclass(frozen=True)
class GenomeV6:
    d_read: int = 128
    layers: tuple[tuple[str, int], ...] = (("swiglu", 192), ("swiglu", 192))
    branch_mode: str = "trunk"  # trunk | dual_parallel (splits intermediate layers into Left/Right pathways!)
    recur_iters: int = 1        # 1..4 shared latent iterations over the recurrent core
    input_recall: bool = True
    adaptive_halt: bool = False
    banks: tuple[MemoryBankGene, ...] = field(default_factory=lambda: (MemoryBankGene(),))

    def __post_init__(self) -> None:
        dr = _round32(int(self.d_read), 64, 384)
        object.__setattr__(self, "d_read", dr)

        clean_l = []
        for item in list(self.layers)[:10]:
            k = str(item[0]) if str(item[0]) in LAYER_KINDS else "swiglu"
            w = _round32(int(item[1]), 64, 768)
            clean_l.append((k, w))
        if not clean_l:
            clean_l = [("swiglu", 192)]
        object.__setattr__(self, "layers", tuple(clean_l))
        L = len(clean_l)

        ri = max(1, min(6, int(self.recur_iters)))
        object.__setattr__(self, "recur_iters", ri)
        object.__setattr__(self, "input_recall", bool(self.input_recall))
        object.__setattr__(self, "adaptive_halt", bool(self.adaptive_halt))

        raw_banks = list(self.banks)[:6] or [MemoryBankGene()]
        n_b = len(raw_banks)
        norm_b = [_normalize_bank(b, i, n_b, L) for i, b in enumerate(raw_banks)]
        # Enforce total_state_floats <= MAX_STATE_V6 via gentle halving
        while sum(b.dim for b in norm_b) > MAX_STATE_V6:
            idx_max = max(range(len(norm_b)), key=lambda i: norm_b[i].dim)
            if norm_b[idx_max].dim <= 64:
                break
            d_dict = norm_b[idx_max].to_dict()
            d_dict["dim"] = norm_b[idx_max].dim // 2
            norm_b[idx_max] = _normalize_bank(MemoryBankGene.from_dict(d_dict), idx_max, n_b, L)
        object.__setattr__(self, "banks", tuple(norm_b))

        bm = self.branch_mode if self.branch_mode in BRANCH_MODES else "trunk"
        if bm == "dual_parallel" and (L < 3 or len(norm_b) < 2):
            bm = "trunk"
        object.__setattr__(self, "branch_mode", bm)

    @property
    def total_state_floats(self) -> int:
        return int(sum(b.dim for b in self.banks))

    @property
    def first_mem_slot(self) -> int:
        return min(min(min(b.read_slots), min(b.write_slots)) for b in self.banks)

    @property
    def last_mem_slot(self) -> int:
        return max(max(max(b.read_slots), max(b.write_slots)) for b in self.banks)

    def to_dict(self) -> dict:
        return {
            "d_read": self.d_read,
            "layers": [[k, w] for k, w in self.layers],
            "branch_mode": self.branch_mode,
            "recur_iters": self.recur_iters,
            "input_recall": self.input_recall,
            "adaptive_halt": self.adaptive_halt,
            "banks": [b.to_dict() for b in self.banks],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GenomeV6":
        return cls(
            d_read=int(d.get("d_read", 128)),
            layers=tuple((str(k), int(w)) for k, w in d.get("layers", [["swiglu", 192], ["swiglu", 192]])),
            branch_mode=str(d.get("branch_mode", "trunk")),
            recur_iters=int(d.get("recur_iters", 1)),
            input_recall=bool(d.get("input_recall", True)),
            adaptive_halt=bool(d.get("adaptive_halt", False)),
            banks=tuple(MemoryBankGene.from_dict(b) for b in d.get("banks", [{}])),
        )

    def canonical_spec(self) -> dict:
        return {
            "d_read": self.d_read,
            "layers": [[k, w] for k, w in self.layers],
            "branch_mode": self.branch_mode,
            "recur_iters": self.recur_iters,
            "input_recall": self.input_recall if self.recur_iters > 1 else False,
            "adaptive_halt": self.adaptive_halt if self.recur_iters > 1 else False,
            "banks": [b.to_dict() for b in self.banks],
        }

    @property
    def canonical_key(self) -> str:
        payload = json.dumps(self.canonical_spec(), sort_keys=True, separators=(",", ":"))
        h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
        topo = classify_topology_v6(self)[:8]
        dims = "+".join(str(b.dim) for b in self.banks[:3])
        if len(self.banks) > 3:
            dims += f"+({len(self.banks)}B)"
        return f"T6_{topo}_M{len(self.banks)}[{dims}]_d{self.d_read}_L{len(self.layers)}_R{self.recur_iters}_{h}"

    def short_summary(self) -> str:
        l_abbr = {
            "swiglu": "Swi", "bilinear_rel": "Rel", "nau_add": "NAU", "nmu_mul": "NMU",
            "poly2": "Pol", "fourier": "Fou", "complex_mul": "Cpx", "comp_inhibit": "Inh", "err_corr": "Err",
        }
        dims = "+".join(str(b.dim) for b in self.banks)
        ltxt = "+".join(f"{l_abbr.get(k, k[:3])}{w}" for k, w in self.layers)
        b0 = self.banks[0]
        weq = expr_to_str(WRITE_INPUT_NAMES, [list(x) for x in b0.write_prog], max_len=44)
        extra = []
        if self.branch_mode != "trunk":
            extra.append("PAR")
        if self.recur_iters > 1:
            extra.append(f"iter{self.recur_iters}" + ("+halt" if self.adaptive_halt else ""))
        fb = [f"B{b.feedback_from}->{bi}({b.feedback_mode[:4]})" for bi, b in enumerate(self.banks) if b.feedback_mode != "none"]
        if fb:
            extra.append("FB:" + ",".join(fb))
        return f"M{len(self.banks)}[{dims}] d{self.d_read}/[{ltxt}] {' '.join(extra)} cm:{b0.commit_mode[:4]} W={weq}".replace("  ", " ")


def classify_topology_v6(g: GenomeV6) -> str:
    """Classify an arbitrary open-wired genome into Astra's clean topology atlas categories."""
    L = len(g.layers)
    M = len(g.banks)
    if g.branch_mode == "dual_parallel":
        return "dual_parallel"
    if any(b.feedback_mode == "prev_step" for b in g.banks):
        return "topdown_feedback"
    if M == 1:
        b = g.banks[0]
        r0 = min(b.read_slots)
        wmax = max(b.write_slots)
        if len(b.read_slots) >= 2 or len(b.write_slots) >= 2:
            return "multi_access"
        if r0 == 0:
            return "entrance"
        if r0 >= max(1, L - 1) and wmax >= L:
            return "late"
        return "middle"
    # Multi-bank classification
    first_slots = [min(min(b.read_slots), min(b.write_slots)) for b in g.banks]
    if M == 2 and first_slots[0] < first_slots[1]:
        return "2_sequential"
    if M >= 3 and len(set(first_slots)) >= min(M, max(2, L)):
        return "per_layer"
    return "multi_bank_mixed"


def ascii_wiring_v6(g: GenomeV6) -> str:
    """Compact human-readable ASCII wiring diagram for LIVE_ATLAS.md!"""
    l_abbr = {
        "swiglu": "Swi", "bilinear_rel": "Rel", "nau_add": "NAU", "nmu_mul": "NMU",
        "poly2": "Pol", "fourier": "Fou", "complex_mul": "Cpx", "comp_inhibit": "Inh", "err_corr": "Err",
    }
    L = len(g.layers)
    parts = ["Tok"]

    def slot_tag(s: int) -> str:
        ev = []
        for bi, b in enumerate(g.banks):
            has_r = s in b.read_slots
            has_w = s in b.write_slots
            if has_r or has_w:
                rw = "RW" if (has_r and has_w) else ("R" if has_r else "W")
                fb = ""
                if b.feedback_mode == "prev_step" and b.feedback_from >= 0:
                    fb = f"↺Ψ{b.feedback_from}"
                elif b.feedback_mode == "same_step" and b.feedback_from >= 0:
                    fb = f"←Ψ{b.feedback_from}"
                ev.append(f"{rw}:Ψ{bi}({b.dim}){fb}")
        return ",".join(ev)

    st0 = slot_tag(0)
    if st0:
        parts.append(f"{{{st0}}}")
    if g.branch_mode == "dual_parallel":
        parts.append(f"[{l_abbr[g.layers[0][0]]}{g.layers[0][1]}]")
        mid_l = "+".join(f"{l_abbr[g.layers[i][0]]}" for i in range(1, L - 1) if i % 2 == 1) or "id"
        mid_r = "+".join(f"{l_abbr[g.layers[i][0]]}" for i in range(1, L - 1) if i % 2 == 0) or "id"
        parts.append(f"([{mid_l}]||[{mid_r}])")
        parts.append(f"[{l_abbr[g.layers[-1][0]]}{g.layers[-1][1]}]")
        st_end = slot_tag(L)
        if st_end:
            parts.append(f"{{{st_end}}}")
    else:
        for li, (kind, w) in enumerate(g.layers):
            parts.append(f"[{l_abbr[kind]}{w}]")
            st = slot_tag(li + 1)
            if st:
                parts.append(f"{{{st}}}")
    out_skips = [f"Ψ{i}" for i, b in enumerate(g.banks) if b.direct_output]
    out_s = f"Out(+{','.join(out_skips)})" if out_skips else "Out"
    if g.recur_iters > 1:
        out_s += f" [×{g.recur_iters}{'h' if g.adaptive_halt else ''}]"
    parts.append(out_s)
    return "→".join(parts)


# ---------------------------------------------------------------------------
# Read-Only Reference Yardsticks (NEVER bred in Primordial Soup!)
# ---------------------------------------------------------------------------
def build_yardsticks_v6() -> dict[str, GenomeV6]:
    """Read-only benchmark yardsticks for apples-to-apples reference lines in LIVE_ATLAS.md."""
    evo5_g27_write = (
        ("mul", 2, 4),          # r5 = gate*err
        ("mul", 2, 3),          # r6 = gate*part
        ("einstein", 2, 6),     # r7 = gate ⊕e (gate*part)
        ("einstein", 5, 7),     # r8 = (gate*err) ⊕e (gate ⊕e (gate*part))
        ("abs", 4, 0),          # r9 = |err|
        ("sigmoid", 9, 0),      # r10 = sigmoid(|err|)
        ("mul", 4, 10),         # r11 = err*sigmoid(|err|)
        ("mul", 2, 11),         # r12 = gate*(err*sigmoid(|err|))
        ("lerp", 8, 12),        # r13 = lerp(...)
    )
    evo5_g27_read = tuple(tuple(x) for x in READ_PROG_HADAMARD)
    return {
        "yardstick_v30_rtw": GenomeV6(
            d_read=96,
            layers=(("swiglu", 192), ("swiglu", 192)),
            banks=(
                MemoryBankGene(
                    dim=256, read_slots=(0,), write_slots=(2,), direct_output=True,
                    write_gain="fixed", commit_mode="box_proj",
                    read_prog=tuple(tuple(x) for x in READ_PROG_HADAMARD),
                    write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
                ),
            ),
        ),
        "yardstick_evo5_gen27": GenomeV6(
            d_read=256,
            layers=(("swiglu", 96), ("comp_inhibit", 96), ("complex_mul", 192), ("swiglu", 192)),
            banks=(
                MemoryBankGene(
                    dim=512, read_slots=(0, 3), write_slots=(1,), direct_output=True,
                    write_gain="scalar", commit_mode="box_proj",
                    read_prog=evo5_g27_read, write_prog=evo5_g27_write,
                ),
                MemoryBankGene(
                    dim=512, read_slots=(0, 3), write_slots=(1,), direct_output=True,
                    write_gain="scalar", commit_mode="box_proj",
                    read_prog=evo5_g27_read, write_prog=evo5_g27_write,
                ),
            ),
        ),
    }


# ---------------------------------------------------------------------------
# Pure Blank-Slate Primordial Soup Sampler (with optional learned_priors.json!)
# ---------------------------------------------------------------------------
def _wchoice(rng: random.Random, options: list | tuple, weights: dict | None = None):
    if not weights:
        return rng.choice(options)
    ws = [max(0.0, float(weights.get(str(o), 0.0))) for o in options]
    tot = sum(ws)
    if tot <= 0.0:
        return rng.choice(options)
    r = rng.random() * tot
    acc = 0.0
    for o, w in zip(options, ws):
        acc += w
        if r <= acc:
            return o
    return options[-1]


def sample_primordial_genome_v6(
    rng: random.Random,
    priors: dict | None = None,
    max_soup_state: int = 2048,
) -> GenomeV6:
    """100% blank-slate random open-wired organism covering ALL topology families equally!
    When priors=None (Stage 1 Primordial Soup), every topology family is sampled uniformly."""
    p_topo = priors.get("topology_family") if priors else None
    p_layer = priors.get("layer_kind") if priors else None
    p_commit = priors.get("commit_mode") if priors else None
    p_gain = priors.get("write_gain") if priors else None

    topo = _wchoice(rng, TOPOLOGY_FAMILIES, p_topo)
    L = rng.randint(2, 6)
    if topo in ("dual_parallel", "middle"):
        L = max(3, L)
    elif topo == "per_layer":
        L = max(3, min(5, L))

    d_read = rng.choice((64, 96, 128, 160, 192, 256))
    layers = tuple(
        (_wchoice(rng, LAYER_KINDS, p_layer), rng.choice((64, 96, 128, 160, 192, 256)))
        for _ in range(L)
    )
    recur_iters = rng.choice((1, 1, 1, 2, 2, 3, 4))
    input_recall = rng.random() < 0.75
    adaptive_halt = rng.random() < 0.45

    # Choose bank count & slot wiring matching the sampled topology family (zero bias!)
    if topo in ("entrance", "middle", "late", "multi_access"):
        M = 1
    elif topo in ("2_sequential", "dual_parallel", "topdown_feedback"):
        M = 2
    elif topo == "per_layer":
        M = min(4, L)
    else:
        M = rng.choice((2, 3, 4))

    # Sample bank dimensions (allowing asymmetric partitions like 256+768 or 128+512!)
    dim_pool = (128, 256, 512, 1024) if M == 1 else (128, 256, 512)
    dims = [rng.choice(dim_pool) for _ in range(M)]
    while sum(dims) > max_soup_state:
        idx = max(range(M), key=lambda i: dims[i])
        if dims[idx] <= 64:
            break
        dims[idx] //= 2

    # 50/50 chance of shared vs independent per-bank AutoML-Zero primitive math graphs!
    shared_math = rng.random() < 0.50
    base_rp = tuple(tuple(x) for x in random_expr_prog(rng, len(READ_INPUT_NAMES), 1, 5))
    base_wp = tuple(tuple(x) for x in random_expr_prog(rng, len(WRITE_INPUT_NAMES), 2, 6))

    banks: list[MemoryBankGene] = []
    for bi in range(M):
        rp = base_rp if shared_math else tuple(tuple(x) for x in random_expr_prog(rng, len(READ_INPUT_NAMES), 1, 5))
        wp = base_wp if shared_math else tuple(tuple(x) for x in random_expr_prog(rng, len(WRITE_INPUT_NAMES), 2, 6))
        fb_from, fb_mode = -1, "none"

        if topo == "entrance":
            rslots = (0,)
            wslots = (rng.randint(1, L),)
        elif topo == "middle":
            mid = rng.randint(1, max(1, L - 1))
            rslots = (mid,)
            wslots = (rng.randint(mid, max(mid, L - 1)),)
        elif topo == "late":
            rslots = (max(1, L - 1),)
            wslots = (L,)
        elif topo == "multi_access":
            rslots = tuple(sorted(rng.sample(range(L + 1), k=min(L + 1, rng.choice((2, 3))))))
            wslots = tuple(sorted(rng.sample(range(1, L + 1), k=min(L, rng.choice((1, 2))))))
        elif topo == "2_sequential":
            split = rng.randint(1, max(1, L - 1))
            if bi == 0:
                rslots = (rng.randint(0, split - 1),)
                wslots = (split,)
            else:
                rslots = (split,) if rng.random() < 0.6 else (split, L)
                wslots = (rng.randint(split, L),)
        elif topo == "dual_parallel":
            rslots = (rng.randint(0, 1),)
            wslots = (rng.randint(1, L),)
        elif topo == "per_layer":
            s_i = min(L - 1, bi)
            rslots = (s_i,)
            wslots = (min(L, s_i + 1),)
        elif topo == "topdown_feedback":
            split = rng.randint(1, max(1, L - 1))
            if bi == 0:
                rslots = (rng.randint(0, split - 1),)
                wslots = (split,)
                fb_from, fb_mode = 1, "prev_step"  # Top-down delayed feedback Ψ1(t-1) -> Ψ0(t)!
            else:
                rslots = (split,)
                wslots = (rng.randint(split, L),)
        else:
            rslots = tuple(sorted(set(rng.randint(0, L) for _ in range(rng.choice((1, 2))))))
            wslots = tuple(sorted(set(rng.randint(0, L) for _ in range(rng.choice((1, 2))))))
            if bi > 0 and rng.random() < 0.35:
                fb_from = rng.randrange(bi)
                fb_mode = rng.choice(("same_step", "prev_step"))

        banks.append(
            MemoryBankGene(
                dim=dims[bi],
                read_slots=rslots,
                write_slots=wslots,
                direct_output=(rng.random() < 0.45),
                feedback_from=fb_from,
                feedback_mode=fb_mode,
                slow_frac=rng.choice(SLOW_FRACS),
                ts_bias_lo=round(rng.uniform(-3.0, 0.5), 2),
                ts_bias_hi=round(rng.uniform(-4.5, -1.0), 2),
                write_gain=_wchoice(rng, WRITE_GAINS, p_gain),
                commit_mode=_wchoice(rng, COMMIT_MODES, p_commit),
                read_prog=rp,
                write_prog=wp,
            )
        )

    return GenomeV6(
        d_read=d_read,
        layers=layers,
        branch_mode="dual_parallel" if topo == "dual_parallel" else "trunk",
        recur_iters=recur_iters,
        input_recall=input_recall,
        adaptive_halt=adaptive_halt,
        banks=tuple(banks),
    )


# ---------------------------------------------------------------------------
# HilbertDeltaV60_OpenTopology Neural Network (with Automatic Parallel Pre/Post Fast Path!)
# ---------------------------------------------------------------------------
class BankModuleV6(nn.Module):
    """Self-contained memory bank with its own evolved read/write equations, projections & optional feedback."""

    def __init__(self, b: MemoryBankGene, d_read: int, vocab_size: int, fb_src_dim: int = 0):
        super().__init__()
        self.gene = b
        self.D = b.dim
        self.d_read = d_read
        self.init_psi = nn.Parameter(torch.zeros(1, self.D))

        # Per-read-slot query + readback bridges
        self.read_slots = list(b.read_slots)
        self.write_slots = list(b.write_slots)
        self.read_graph = DifferentiableExprGraph(len(READ_INPUT_NAMES), [list(x) for x in b.read_prog])
        self.q_projs = nn.ModuleList([nn.Linear(d_read, self.D, bias=False) for _ in self.read_slots])
        self.q_back = nn.ModuleList([nn.Linear(self.D, d_read, bias=False) for _ in self.read_slots])
        for qb in self.q_back:
            nn.init.normal_(qb.weight, std=0.02)
        self.tok_to_bank = nn.Linear(d_read, self.D, bias=False)

        # Write graph & per-write-slot cand/gate projections
        self.write_graph = DifferentiableExprGraph(len(WRITE_INPUT_NAMES), [list(x) for x in b.write_prog])
        self.w_cands = nn.ModuleList([nn.Linear(d_read, self.D, bias=False) for _ in self.write_slots])
        self.w_gates = nn.ModuleList([nn.Linear(d_read, self.D, bias=True) for _ in self.write_slots])
        with torch.no_grad():
            bias_vec = torch.linspace(b.ts_bias_lo, b.ts_bias_hi, self.D)
            for wg in self.w_gates:
                wg.bias.copy_(bias_vec)

        self.gain_head = None
        if b.write_gain == "scalar":
            self.gain_head = nn.Linear(d_read, 1, bias=True)
            nn.init.zeros_(self.gain_head.weight)
            nn.init.zeros_(self.gain_head.bias)
        elif b.write_gain == "tiled":
            self.n_tiles = max(1, (self.D + 63) // 64)
            self.gain_head = nn.Linear(d_read, self.n_tiles, bias=True)
            nn.init.zeros_(self.gain_head.weight)
            nn.init.zeros_(self.gain_head.bias)

        # Optional cross-memory feedback projection (low-rank factored if large!)
        self.fb_proj = None
        self.fb_gate = None
        if fb_src_dim > 0 and b.feedback_mode != "none":
            r = min(64, fb_src_dim, self.D)
            self.fb_proj = nn.Sequential(
                nn.Linear(fb_src_dim, r, bias=False),
                nn.Linear(r, self.D, bias=False),
            )
            nn.init.normal_(self.fb_proj[1].weight, std=0.02)
            self.fb_gate = nn.Parameter(torch.tensor(-1.5))

        # Optional direct state skip to output logits
        self.state_skip = None
        if b.direct_output:
            self.state_skip = nn.Linear(self.D, vocab_size, bias=False)
            nn.init.normal_(self.state_skip.weight, std=0.01)

    def _partner(self, psi: torch.Tensor) -> torch.Tensor:
        n_slow = max(1, min(self.D - 1, int(round(self.D * self.gene.slow_frac))))
        return torch.roll(psi, shifts=n_slow, dims=-1)

    def read_at(self, slot_pos_idx: int, h: torch.Tensor, psi: torch.Tensor, tok_b: torch.Tensor, fb_vec: torch.Tensor | None) -> torch.Tensor:
        psi_eff = psi
        if fb_vec is not None and self.fb_proj is not None and self.fb_gate is not None:
            g_fb = torch.sigmoid(self.fb_gate).to(psi.dtype)
            psi_eff = (psi + g_fb * self.fb_proj(fb_vec)).clamp(-STATE_BOUND, STATE_BOUND)
        q = torch.tanh(self.q_projs[slot_pos_idx](h))
        r_vec = self.read_graph([psi_eff, q, tok_b, self._partner(psi_eff)])
        return self.q_back[slot_pos_idx](r_vec)

    def write_at(self, w_idx: int, h: torch.Tensor, psi: torch.Tensor, fb_vec: torch.Tensor | None) -> torch.Tensor:
        cand = STATE_BOUND * torch.tanh(self.w_cands[w_idx](h) / STATE_BOUND)
        if fb_vec is not None and self.fb_proj is not None and self.fb_gate is not None:
            g_fb = torch.sigmoid(self.fb_gate).to(cand.dtype)
            cand = STATE_BOUND * torch.tanh((cand + g_fb * self.fb_proj(fb_vec)) / STATE_BOUND)
        gate = torch.sigmoid(self.w_gates[w_idx](h))
        part = self._partner(psi)
        err = cand - psi
        delta = self.write_graph([psi, cand, gate, part, err])
        if self.gain_head is not None:
            gain = 1.0 + 0.5 * torch.tanh(self.gain_head(h))
            if self.gene.write_gain == "tiled":
                gain = gain.repeat_interleave(64, dim=-1)[..., : self.D]
            delta = delta * gain
        return _commit_state_v5(psi, delta, self.gene.commit_mode)


class HilbertDeltaV60_OpenTopology(nn.Module):
    """Open-wired HilbertDelta network supporting arbitrary memory placement, staged hierarchies,
    parallel branches, delayed top-down feedback, and automatic parallel pre/post-memory batching."""

    def __init__(self, g: GenomeV6, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.genome = g
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.d_read = g.d_read
        self.L = len(g.layers)
        self.M = len(g.banks)
        self.total_state_floats = g.total_state_floats
        self.recur_iters = g.recur_iters
        self.branch_mode = g.branch_mode

        # Parallel pre-memory & post-memory layer boundaries (only valid in trunk mode!)
        if self.branch_mode == "trunk":
            self.pre_layers_end = g.first_mem_slot       # layers 0 .. pre_layers_end-1 run parallel [B, T, d]!
            self.post_layers_start = g.last_mem_slot     # layers post_layers_start .. L-1 run parallel [B, T, d]!
        else:
            self.pre_layers_end = 0
            self.post_layers_start = self.L

        # Evo4/Evo5-matched explicit 5-bit signed embedding for tokens 0..31 + learned 32..64 (BOS)
        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_read)
        bits = torch.tensor(
            [[1.0 if (i & (1 << b)) else -1.0 for b in range(5)] for i in range(32)],
            dtype=torch.float32,
        )
        self.register_buffer("signed_bits", bits, persistent=False)
        self.bit_proj = nn.Linear(5, self.d_read, bias=False)
        self.init_norm = RMSNorm(self.d_read)

        # Heterogeneous layer stack
        self.blocks = nn.ModuleList([build_layer_v5(kind, self.d_read, width) for kind, width in g.layers])
        init_scale = 1.0 / math.sqrt(max(1.0, float(self.L * self.recur_iters)))
        self.res_scales = nn.Parameter(torch.full((self.L,), init_scale))

        # Recurrent latent reasoning support (when recur_iters > 1)
        self.recall_proj = None
        if self.recur_iters > 1 and g.input_recall:
            self.recall_proj = nn.Linear(self.d_read, self.d_read, bias=False)
            nn.init.normal_(self.recall_proj.weight, std=0.05)

        self.halt_head = None
        if self.recur_iters > 1 and g.adaptive_halt:
            self.halt_head = nn.Linear(self.d_read, 1, bias=True)
            nn.init.constant_(self.halt_head.bias, -1.0)

        # Independent / shared Memory Banks
        self.bank_mods = nn.ModuleList()
        for bi, b in enumerate(g.banks):
            fb_dim = g.banks[b.feedback_from].dim if (b.feedback_mode != "none" and b.feedback_from >= 0) else 0
            self.bank_mods.append(BankModuleV6(b, self.d_read, vocab_size, fb_src_dim=fb_dim))

        # Precompute fast lookup tables: slot -> list of (bank_idx, local_idx)
        self._reads_at: list[list[tuple[int, int]]] = [[] for _ in range(self.L + 1)]
        self._writes_at: list[list[tuple[int, int]]] = [[] for _ in range(self.L + 1)]
        for bi, b in enumerate(g.banks):
            for ri, s in enumerate(b.read_slots):
                self._reads_at[s].append((bi, ri))
            for wi, s in enumerate(b.write_slots):
                self._writes_at[s].append((bi, wi))

        self.out_norm = RMSNorm(self.d_read)
        self.head = nn.Linear(self.d_read, vocab_size, bias=False)

    def _get_fb(self, bi: int, psi_prev: list[torch.Tensor], psi_cur: list[torch.Tensor]) -> torch.Tensor | None:
        b = self.genome.banks[bi]
        if b.feedback_mode == "none" or b.feedback_from < 0:
            return None
        if b.feedback_mode == "prev_step":
            return psi_prev[b.feedback_from]
        return psi_cur[b.feedback_from]

    def _slot_interact(
        self,
        slot: int,
        h: torch.Tensor,
        psi_prev: list[torch.Tensor],
        psi_cur: list[torch.Tensor],
        tok_banks: list[torch.Tensor],
        do_write: bool,
        bank_filter: int = -1,  # -1 = all, 0 = even banks, 1 = odd banks (for dual_parallel)
    ) -> torch.Tensor:
        # Execute reads at this slot first, then writes at this slot!
        for bi, ri in self._reads_at[slot]:
            if bank_filter != -1 and (bi % 2) != bank_filter:
                continue
            fb = self._get_fb(bi, psi_prev, psi_cur)
            h = h + self.bank_mods[bi].read_at(ri, h, psi_cur[bi], tok_banks[bi], fb)
        if do_write:
            for bi, wi in self._writes_at[slot]:
                if bank_filter != -1 and (bi % 2) != bank_filter:
                    continue
                fb = self._get_fb(bi, psi_prev, psi_cur)
                psi_cur[bi] = self.bank_mods[bi].write_at(wi, h, psi_cur[bi], fb)
        return h

    def _core_step_trunk(
        self,
        h_in: torch.Tensor,
        tok_banks: list[torch.Tensor],
        psi_prev: list[torch.Tensor],
        eff_iters: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        psi_cur = list(psi_prev)
        h_init = h_in
        h = h_in
        s_lo = self.pre_layers_end
        s_hi = self.post_layers_start

        if eff_iters == 1:
            h = self._slot_interact(s_lo, h, psi_prev, psi_cur, tok_banks, do_write=True)
            for li in range(s_lo, s_hi):
                h = h + self.res_scales[li] * self.blocks[li](h, h_init)
                h = self._slot_interact(li + 1, h, psi_prev, psi_cur, tok_banks, do_write=True)
            return h, psi_cur

        h_acc = torch.zeros_like(h)
        rem = torch.ones(h.shape[:-1] + (1,), device=h.device, dtype=h.dtype)
        for it in range(eff_iters):
            if it > 0 and self.recall_proj is not None:
                h = h + self.recall_proj(h_init)
            # Commit writes on the final iteration (or first iteration if single-pass style); here it == 0 updates working state!
            do_w = (it == 0)
            h = self._slot_interact(s_lo, h, psi_prev, psi_cur, tok_banks, do_write=do_w)
            for li in range(s_lo, s_hi):
                h = h + self.res_scales[li] * self.blocks[li](h, h_init)
                h = self._slot_interact(li + 1, h, psi_prev, psi_cur, tok_banks, do_write=do_w)
            if self.halt_head is not None:
                if it + 1 < eff_iters:
                    p_halt = torch.sigmoid(self.halt_head(h)) * rem
                    h_acc = h_acc + p_halt * h
                    rem = (rem - p_halt).clamp_min(0.0)
                else:
                    h_acc = h_acc + rem * h
            else:
                h_acc = h
        return h_acc, psi_cur

    def _core_step_parallel(
        self,
        h_in: torch.Tensor,
        tok_banks: list[torch.Tensor],
        psi_prev: list[torch.Tensor],
        eff_iters: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Dual parallel pathways: Layer 0 trunk -> Left (even banks) || Right (odd banks) -> Final merge layer."""
        psi_cur = list(psi_prev)
        h_init = h_in
        h = h_in

        h_acc = torch.zeros_like(h)
        rem = torch.ones(h.shape[:-1] + (1,), device=h.device, dtype=h.dtype)
        for it in range(eff_iters):
            if it > 0 and self.recall_proj is not None:
                h = h + self.recall_proj(h_init)
            do_w = (it == 0)
            h = self._slot_interact(0, h, psi_prev, psi_cur, tok_banks, do_write=do_w)
            # Shared trunk layer 0
            h = h + self.res_scales[0] * self.blocks[0](h, h_init)
            h_l = self._slot_interact(1, h, psi_prev, psi_cur, tok_banks, do_write=do_w, bank_filter=0)
            h_r = self._slot_interact(1, h, psi_prev, psi_cur, tok_banks, do_write=do_w, bank_filter=1)
            for li in range(1, self.L - 1):
                if li % 2 == 1:
                    h_l = h_l + self.res_scales[li] * self.blocks[li](h_l, h_init)
                    h_l = self._slot_interact(li + 1, h_l, psi_prev, psi_cur, tok_banks, do_write=do_w, bank_filter=0)
                else:
                    h_r = h_r + self.res_scales[li] * self.blocks[li](h_r, h_init)
                    h_r = self._slot_interact(li + 1, h_r, psi_prev, psi_cur, tok_banks, do_write=do_w, bank_filter=1)
            # Merge both pathways before final layer!
            h = 0.5 * (h_l + h_r)
            h = h + self.res_scales[self.L - 1] * self.blocks[self.L - 1](h, h_init)
            h = self._slot_interact(self.L, h, psi_prev, psi_cur, tok_banks, do_write=do_w)
            if self.halt_head is not None and eff_iters > 1:
                if it + 1 < eff_iters:
                    p_halt = torch.sigmoid(self.halt_head(h)) * rem
                    h_acc = h_acc + p_halt * h
                    rem = (rem - p_halt).clamp_min(0.0)
                else:
                    h_acc = h_acc + rem * h
            else:
                h_acc = h
        return h_acc, psi_cur

    def forward_logits(
        self,
        tokens: torch.Tensor,
        init_state: tuple[torch.Tensor, None] | None = None,
        return_final_state: bool = False,
        return_diag: bool = False,
        force_fp32: bool = False,
        override_recur_iters: int | None = None,
    ):
        B, T = tokens.shape
        device = tokens.device
        use_bf16 = (device.type == "cuda") and (not force_fp32)
        dt = torch.bfloat16 if use_bf16 else torch.float32
        eff_iters = self.recur_iters if override_recur_iters is None else max(1, int(override_recur_iters))

        if init_state is None:
            prev = torch.cat(
                [torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]],
                dim=1,
            )
        else:
            prev = tokens

        b_emb = F.normalize(self.bit_proj(self.signed_bits).float(), dim=-1, eps=1e-6)
        e_tab = torch.cat((b_emb, self.tok_emb.weight.float()[32:]), dim=0)

        if init_state is None:
            psi_list = [
                (STATE_BOUND * torch.tanh(bm.init_psi.float().expand(B, -1) / STATE_BOUND)).to(dt)
                for bm in self.bank_mods
            ]
        else:
            flat_s = init_state[0].to(dt)
            psi_list = list(torch.split(flat_s, [b.dim for b in self.genome.banks], dim=-1))

        max_abs = torch.zeros((), device=device, dtype=torch.float32) if return_diag else None
        sat_acc = torch.zeros((), device=device, dtype=torch.float32) if return_diag else None
        rms_acc = torch.zeros((self.M,), device=device, dtype=torch.float32) if return_diag else None

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            emb_all = self.init_norm(F.embedding(prev, e_tab).to(dt))
            tok_banks_all = [bm.tok_to_bank(emb_all) for bm in self.bank_mods]

            # 1. PARALLEL PRE-MEMORY LAYERS (100% batched across all T tokens outside recurrent loop!)
            h_seq = emb_all
            h_ref_all = emb_all
            for li in range(0, self.pre_layers_end):
                h_seq = h_seq + self.res_scales[li] * self.blocks[li](h_seq, h_ref_all)

            # 2. RECURRENT MEMORY CORE (only spans pre_layers_end .. post_layers_start!)
            core_h_list: list[torch.Tensor] = []
            skip_logits_list: list[torch.Tensor] | None = [] if any(bm.state_skip is not None for bm in self.bank_mods) else None
            for t in range(T):
                psi_prev = psi_list
                tb_t = [tb[:, t] for tb in tok_banks_all]
                if self.branch_mode == "dual_parallel":
                    h_t, psi_list = self._core_step_parallel(h_seq[:, t], tb_t, psi_prev, eff_iters)
                else:
                    h_t, psi_list = self._core_step_trunk(h_seq[:, t], tb_t, psi_prev, eff_iters)
                core_h_list.append(h_t)
                if skip_logits_list is not None:
                    sk = None
                    for bi, bm in enumerate(self.bank_mods):
                        if bm.state_skip is not None:
                            term = bm.state_skip(psi_list[bi])
                            sk = term if sk is None else (sk + term)
                    skip_logits_list.append(sk)
                if return_diag:
                    step_max = torch.zeros((), device=device, dtype=torch.float32)
                    step_sat = torch.zeros((), device=device, dtype=torch.float32)
                    for bi in range(self.M):
                        af = psi_list[bi].float().abs()
                        step_max = torch.maximum(step_max, af.max())
                        step_sat = step_sat + (af > (STATE_BOUND - 0.1)).float().mean()
                        diff = psi_list[bi].float() - psi_prev[bi].float()
                        rms_acc[bi] = rms_acc[bi] + torch.sqrt(diff.pow(2).mean() + 1e-12)
                    max_abs = torch.maximum(max_abs, step_max)
                    sat_acc = sat_acc + step_sat / float(self.M)

            h_out_all = torch.stack(core_h_list, dim=1)

            # 3. PARALLEL POST-MEMORY LAYERS (100% batched across all T tokens outside recurrent loop!)
            for li in range(self.post_layers_start, self.L):
                h_out_all = h_out_all + self.res_scales[li] * self.blocks[li](h_out_all, h_seq)

            logits = self.head(self.out_norm(h_out_all))
            if skip_logits_list is not None:
                logits = logits + torch.stack(skip_logits_list, dim=1)

        logits_f = logits.float()
        final_psi_flat = torch.cat(psi_list, dim=-1) if return_final_state else None
        if return_final_state and return_diag:
            diag = {
                "max_abs_psi": max_abs,
                "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
                "saturation_frac": sat_acc / max(1, T),
                "bank_update_rms": rms_acc / max(1, T),
            }
            return logits_f, (final_psi_flat, None), diag
        if return_final_state:
            return logits_f, (final_psi_flat, None)
        if return_diag:
            diag = {
                "max_abs_psi": max_abs,
                "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
                "saturation_frac": sat_acc / max(1, T),
                "bank_update_rms": rms_acc / max(1, T),
            }
            return logits_f, diag
        return logits_f


def extract_learned_coefficients_v6(net: HilbertDeltaV60_OpenTopology) -> list[dict]:
    """Export trained equation scalars (alphas, sigmoid(lerp_ws), out_scale, gate biases) for mechanistic analysis."""
    out = []
    for bi, bm in enumerate(net.bank_mods):
        g = bm.gene
        info = {
            "bank": bi,
            "dim": g.dim,
            "commit_mode": g.commit_mode,
            "read_eq": expr_to_str(READ_INPUT_NAMES, [list(x) for x in g.read_prog], max_len=80),
            "write_eq": expr_to_str(WRITE_INPUT_NAMES, [list(x) for x in g.write_prog], max_len=80),
            "read_out_scale": round(float(bm.read_graph.out_scale.detach().float().item()), 4),
            "write_out_scale": round(float(bm.write_graph.out_scale.detach().float().item()), 4),
            "write_alphas": [round(float(x), 4) for x in bm.write_graph.alphas.detach().float().tolist()],
            "write_lerp_sig": [round(float(torch.sigmoid(x).item()), 4) for x in bm.write_graph.lerp_ws.detach().float()],
            "gate_bias_mean": round(float(bm.w_gates[0].bias.detach().float().mean().item()), 4),
            "gate_bias_std": round(float(bm.w_gates[0].bias.detach().float().std().item()), 4),
        }
        if bm.fb_gate is not None:
            info["fb_gate_sig"] = round(float(torch.sigmoid(bm.fb_gate.detach().float()).item()), 4)
        out.append(info)
    return out


def build_model_v6(g: GenomeV6, seed: int, device: torch.device) -> HilbertDeltaV60_OpenTopology:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return HilbertDeltaV60_OpenTopology(g).to(device)
