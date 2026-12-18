"""Evo5 Open Architectural & Mathematical Genome for HilbertDelta.

Unlocks Astra's Evo5 open-evolution blueprint + Wybren's gradual unbounded scaling:
  - Evolved differentiable primitive math graphs for BOTH memory reading (read_prog)
    and memory writing/binding (write_prog) via evo_v5_expr.py
  - 9 independently evolvable per-layer types (1..12 layers):
      swiglu, bilinear_rel, nau_add, nmu_mul, poly2, fourier, complex_mul, comp_inhibit, err_corr
  - Recurrent latent reasoning depth (1..8 shared iterations) with Bansal-style input recall
    and static CUDA-Graph-safe soft adaptive halting
  - 3 write-timing architectures: far_side, mid_immediate (Evo4 Memory king), provisional_revise
  - Gradual <=2x scaling on vector banks (n_vectors 1..8, bank_dim 64..4096, up to S=4096),
    readout width (64..512), layer count (1..12), and per-layer hidden widths (64..1024)
  - Evolvable memory timescale bias distributions across coordinates
  - Strict O=1 fixed-size recurrent state, strict causality (prefix_leak=0), and |Psi|<=3.0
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
    READ_PROG_COMPLEX,
    READ_PROG_DIFF_GATE,
    READ_PROG_DIR_PROJ,
    READ_PROG_FOURIER_MIX,
    READ_PROG_HADAMARD,
    WRITE_PROG_COMP_INHIBIT,
    WRITE_PROG_COMPLEX_PHASE,
    WRITE_PROG_EINSTEIN_EMA,
    WRITE_PROG_EMA,
    WRITE_PROG_OCD_DIR,
    WRITE_PROG_SURPRISE_CORR,
    canonical_expr_repr,
    crossover_expr_prog,
    expr_hash,
    expr_to_str,
    mutate_expr_prog,
    random_expr_prog,
)

VOCAB_SIZE = 64
STATE_BOUND = 3.0
MAX_STATE_SAFETY = 4096
MAX_PARAMS_SAFETY = 25_000_000

READ_INPUT_NAMES = ("psi", "q", "tok", "part")
WRITE_INPUT_NAMES = ("psi", "cand", "gate", "part", "err")

LAYER_KINDS: tuple[str, ...] = (
    "swiglu",
    "bilinear_rel",
    "nau_add",
    "nmu_mul",
    "poly2",
    "fourier",
    "complex_mul",
    "comp_inhibit",
    "err_corr",
)

BANK_DIM_LADDER: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)
N_VECTORS_LADDER: tuple[int, ...] = (1, 2, 4, 8)
WRITE_MODES: tuple[str, ...] = ("far_side", "mid_immediate", "provisional_revise")
COMMIT_MODES: tuple[str, ...] = ("box_proj", "einstein_bound", "tanh_bound")
WRITE_GAINS: tuple[str, ...] = ("fixed", "scalar", "tiled")
BANK_MIXES: tuple[str, ...] = ("independent", "ring", "all_to_all")
SLOW_FRACS: tuple[float, ...] = (0.25, 0.50, 0.75)


def _round32(x: int, lo: int = 64, hi: int = 1024) -> int:
    return max(lo, min(hi, int(round(x / 32.0)) * 32))


def _clamp_layers(raw_layers: list) -> list[list]:
    out = []
    for item in raw_layers[:12]:
        kind = str(item[0]) if str(item[0]) in LAYER_KINDS else "swiglu"
        w = _round32(int(item[1]), 64, 1024)
        out.append([kind, w])
    return out or [["swiglu", 192]]


def _clamp_query_slots(slots: list[int], n_layers: int) -> list[int]:
    if not slots:
        return []
    cleaned = sorted(max(0, min(n_layers, int(s))) for s in slots[:4])
    return cleaned


def _box_project_v5(p: torch.Tensor, d: torch.Tensor, bound: float = STATE_BOUND) -> torch.Tensor:
    """Identity-preserving directional box projection in FP32 (100% BF16-backward-safe, zero 0*Inf NaNs!)."""
    dt = p.dtype
    pf = p.float()
    df = d.float()
    eps = 1e-4
    lo = -bound - pf
    hi = bound - pf
    d_pos = torch.where(df > eps, df, torch.ones_like(df))
    d_neg = torch.where(df < -eps, df, -torch.ones_like(df))
    pos_lim = torch.where(df > eps, (hi / d_pos).clamp(0.0, 1.0), torch.ones_like(df))
    neg_lim = torch.where(df < -eps, (lo / d_neg).clamp(0.0, 1.0), torch.ones_like(df))
    t_max = torch.minimum(pos_lim, neg_lim).amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
    return (pf + t_max * df).clamp(-bound, bound).to(dt)


def _commit_state_v5(p: torch.Tensor, delta: torch.Tensor, mode: str) -> torch.Tensor:
    dt = p.dtype
    if mode == "tanh_bound":
        return (STATE_BOUND * torch.tanh((p.float() + delta.float()) / STATE_BOUND)).to(dt)
    if mode == "einstein_bound":
        pf = p.float().clamp(-2.95, 2.95)
        dc = 2.95 * torch.tanh(delta.float() / 2.95)
        denom = 1.0 + (pf * dc).clamp(-8.0, 8.0) / 9.0
        return ((pf + dc) / denom).clamp(-STATE_BOUND, STATE_BOUND).to(dt)
    return _box_project_v5(p, delta, bound=STATE_BOUND)


# ---------------------------------------------------------------------------
# 9 Independently Evolvable Heterogeneous Layer Blocks
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.w


class SwiGLULayer(nn.Module):
    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * w, bias=False)
        self.w3 = nn.Linear(w, d, bias=False)
        nn.init.normal_(self.w3.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(self.norm(h)).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class BilinearRelLayer(nn.Module):
    """Astra ★★★★★ Relational Bilinear Layer: W_c((W_a h) * (W_b h))."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.wa = nn.Linear(d, w, bias=False)
        self.wb = nn.Linear(d, w, bias=False)
        self.wc = nn.Linear(w, d, bias=False)
        nn.init.normal_(self.wc.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        r = torch.tanh(self.wa(x)) * self.wb(x)
        return self.wc(r)


class NAUAddLayer(nn.Module):
    """Astra ★★★★★ Neural Addition Unit: weights smoothly bounded in [-1, 1] for exact linear combinations."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w_raw = nn.Parameter(torch.empty(w, d))
        nn.init.uniform_(self.w_raw, -0.5, 0.5)
        self.proj_out = nn.Linear(w, d, bias=False)
        nn.init.normal_(self.proj_out.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        w_tern = torch.tanh(self.w_raw)  # smooth [-1, 1] arithmetic weights
        y = F.linear(x, w_tern)
        return self.proj_out(y)


class NMUMulLayer(nn.Module):
    """Astra ★★★★★ Safe Neural Multiplication Unit: grouped soft products prod_k(1 - s + s * x_k)."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w = max(32, w)
        self.val_proj = nn.Linear(d, self.w * 4, bias=False)
        self.sel_logits = nn.Parameter(torch.zeros(self.w, 4))
        self.out_proj = nn.Linear(self.w, d, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        v = 1.5 * torch.tanh(self.val_proj(x) / 1.5).view(*x.shape[:-1], self.w, 4)
        s = torch.sigmoid(self.sel_logits).to(v.dtype)
        # Exact 4-way NMU product (explicit multiply avoids prod_backward CUDA-Graph sync and 0/0!)
        f = 1.0 - s + s * v
        prod = f[..., 0] * f[..., 1] * f[..., 2] * f[..., 3]
        return self.out_proj(prod)


class Poly2Layer(nn.Module):
    """Learned quadratic/polynomial layer: W_lin x + W_quad (tanh(U x))^2."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.u = nn.Linear(d, w, bias=False)
        self.w_lin = nn.Linear(w, d, bias=False)
        self.w_quad = nn.Linear(w, d, bias=False)
        nn.init.normal_(self.w_lin.weight, std=0.02)
        nn.init.normal_(self.w_quad.weight, std=0.015)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.u(self.norm(h)))
        return self.w_lin(z) + self.w_quad(z * z)


class FourierLayer(nn.Module):
    """Learned periodic Fourier basis layer: W_out([sin(W_f x), cos(W_f x)]) for modular arithmetic & cycles."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        half = max(16, w // 2)
        self.freq = nn.Linear(d, half, bias=True)
        nn.init.normal_(self.freq.weight, std=0.5 / math.sqrt(d))
        self.out = nn.Linear(2 * half, d, bias=False)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        ang = self.freq(self.norm(h)).clamp(-12.0, 12.0)
        feat = torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)
        return self.out(feat)


class ComplexMulLayer(nn.Module):
    """2D Complex phase-coupled bilinear interaction layer."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        hw = max(16, w // 2)
        self.a_re = nn.Linear(d, hw, bias=False)
        self.a_im = nn.Linear(d, hw, bias=False)
        self.b_re = nn.Linear(d, hw, bias=False)
        self.b_im = nn.Linear(d, hw, bias=False)
        self.out = nn.Linear(2 * hw, d, bias=False)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        ar, ai = torch.tanh(self.a_re(x)), torch.tanh(self.a_im(x))
        br, bi = torch.tanh(self.b_re(x)), torch.tanh(self.b_im(x))
        rr = ar * br - ai * bi
        ri = ar * bi + ai * br
        return self.out(torch.cat((rr, ri), dim=-1))


class CompInhibitLayer(nn.Module):
    """Competitive lateral inhibition layer: winner-take-all hypothesis selection across groups."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w = max(32, (w // 16) * 16)
        self.val = nn.Linear(d, self.w, bias=False)
        self.comp = nn.Linear(d, self.w, bias=False)
        self.out = nn.Linear(self.w, d, bias=False)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        v = F.silu(self.val(x))
        c = self.comp(x).view(*x.shape[:-1], self.w // 16, 16)
        mask = (torch.softmax(c.float() * 2.0, dim=-1).to(v.dtype) * 16.0).reshape_as(v)
        return self.out(v * mask)


class ErrCorrLayer(nn.Module):
    """Astra ★★★★★ Residual Error Correction block: explicitly compares current hidden state vs initial evidence."""

    def __init__(self, d: int, w: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.pred_ref = nn.Linear(d, d, bias=False)
        self.corr_in = nn.Linear(2 * d, w, bias=False)
        self.corr_out = nn.Linear(w, d, bias=False)
        self.gate = nn.Linear(d, d, bias=True)
        nn.init.normal_(self.corr_out.weight, std=0.02)
        nn.init.constant_(self.gate.bias, -0.5)

    def forward(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        err = ref - self.pred_ref(x)
        g = torch.sigmoid(self.gate(x))
        delta = self.corr_out(F.silu(self.corr_in(torch.cat((x, err), dim=-1))))
        return g * delta


def build_layer_v5(kind: str, d: int, w: int) -> nn.Module:
    if kind == "bilinear_rel":
        return BilinearRelLayer(d, w)
    if kind == "nau_add":
        return NAUAddLayer(d, w)
    if kind == "nmu_mul":
        return NMUMulLayer(d, w)
    if kind == "poly2":
        return Poly2Layer(d, w)
    if kind == "fourier":
        return FourierLayer(d, w)
    if kind == "complex_mul":
        return ComplexMulLayer(d, w)
    if kind == "comp_inhibit":
        return CompInhibitLayer(d, w)
    if kind == "err_corr":
        return ErrCorrLayer(d, w)
    return SwiGLULayer(d, w)


# ---------------------------------------------------------------------------
# Evo5 Genome
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GenomeV5:
    # Central Hilbert state geometry (gradual <=2x scaling!)
    n_vectors: int = 1
    bank_dim: int = 256
    bank_mix: str = "independent"
    slow_frac: float = 0.50
    ts_bias_lo: float = -1.5   # fast-end logit bias init
    ts_bias_hi: float = -3.0   # slow-end logit bias init

    # Thinking network (independently evolvable per-layer types & widths, 1..12 layers)
    d_read: int = 96
    layers: tuple[tuple[str, int], ...] = (("swiglu", 192), ("swiglu", 192))

    # Recurrent latent reasoning core (Astra #2A)
    recur_iters: int = 1       # 1..8 shared latent iterations
    input_recall: bool = True  # re-inject (e_t, psi_init) on each iteration (active when recur_iters > 1)
    adaptive_halt: bool = False  # learned soft halting weights over iterations (active when recur_iters > 1)

    # Queries & Writes
    query_slots: tuple[int, ...] = (0,)  # 0..4 query placements inside 0..len(layers)
    write_mode: str = "far_side"         # far_side | mid_immediate | provisional_revise
    write_slot: int = 1                  # active when write_mode != far_side (clamped 0..len(layers)-1)
    write_gain: str = "scalar"           # fixed | scalar | tiled
    commit_mode: str = "box_proj"        # box_proj | einstein_bound | tanh_bound

    # Evolved Differentiable Primitive Math Graphs (AutoML-Zero!)
    read_prog: tuple[tuple[str, int, int], ...] = field(
        default_factory=lambda: tuple((op, int(a), int(b)) for op, a, b in READ_PROG_HADAMARD)
    )
    write_prog: tuple[tuple[str, int, int], ...] = field(
        default_factory=lambda: tuple((op, int(a), int(b)) for op, a, b in WRITE_PROG_EINSTEIN_EMA)
    )

    def __post_init__(self) -> None:
        nv = min(N_VECTORS_LADDER, key=lambda v: abs(v - int(self.n_vectors)))
        bd = min(BANK_DIM_LADDER, key=lambda v: abs(v - int(self.bank_dim)))
        while nv * bd > MAX_STATE_SAFETY and bd > 64:
            bd //= 2
        while nv * bd > MAX_STATE_SAFETY and nv > 1:
            nv //= 2
        object.__setattr__(self, "n_vectors", nv)
        object.__setattr__(self, "bank_dim", bd)
        object.__setattr__(self, "bank_mix", self.bank_mix if self.bank_mix in BANK_MIXES else "independent")
        object.__setattr__(self, "slow_frac", min(SLOW_FRACS, key=lambda v: abs(v - float(self.slow_frac))))
        object.__setattr__(self, "ts_bias_lo", round(max(-5.0, min(2.0, float(self.ts_bias_lo))), 2))
        object.__setattr__(self, "ts_bias_hi", round(max(-5.0, min(2.0, float(self.ts_bias_hi))), 2))
        object.__setattr__(self, "d_read", _round32(int(self.d_read), 64, 512))

        clean_l = _clamp_layers(list(self.layers))
        object.__setattr__(self, "layers", tuple((k, int(w)) for k, w in clean_l))
        L = len(clean_l)

        ri = max(1, min(8, int(self.recur_iters)))
        object.__setattr__(self, "recur_iters", ri)
        object.__setattr__(self, "input_recall", bool(self.input_recall))
        object.__setattr__(self, "adaptive_halt", bool(self.adaptive_halt))

        qs = _clamp_query_slots(list(self.query_slots), L)
        object.__setattr__(self, "query_slots", tuple(qs))

        wm = self.write_mode if self.write_mode in WRITE_MODES else "far_side"
        object.__setattr__(self, "write_mode", wm)
        ws = max(0, min(max(0, L - 1), int(self.write_slot)))
        object.__setattr__(self, "write_slot", ws)
        object.__setattr__(self, "write_gain", self.write_gain if self.write_gain in WRITE_GAINS else "scalar")
        object.__setattr__(self, "commit_mode", self.commit_mode if self.commit_mode in COMMIT_MODES else "box_proj")

        rp = canonical_expr_repr(len(READ_INPUT_NAMES), [list(x) for x in self.read_prog])
        wp = canonical_expr_repr(len(WRITE_INPUT_NAMES), [list(x) for x in self.write_prog])
        object.__setattr__(self, "read_prog", tuple((str(o), int(a), int(b)) for o, a, b in rp))
        object.__setattr__(self, "write_prog", tuple((str(o), int(a), int(b)) for o, a, b in wp))

    @property
    def total_state_floats(self) -> int:
        return int(self.n_vectors * self.bank_dim)

    def to_dict(self) -> dict:
        return {
            "n_vectors": self.n_vectors,
            "bank_dim": self.bank_dim,
            "bank_mix": self.bank_mix,
            "slow_frac": self.slow_frac,
            "ts_bias_lo": self.ts_bias_lo,
            "ts_bias_hi": self.ts_bias_hi,
            "d_read": self.d_read,
            "layers": [[k, w] for k, w in self.layers],
            "recur_iters": self.recur_iters,
            "input_recall": self.input_recall,
            "adaptive_halt": self.adaptive_halt,
            "query_slots": list(self.query_slots),
            "write_mode": self.write_mode,
            "write_slot": self.write_slot,
            "write_gain": self.write_gain,
            "commit_mode": self.commit_mode,
            "read_prog": [[o, a, b] for o, a, b in self.read_prog],
            "write_prog": [[o, a, b] for o, a, b in self.write_prog],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GenomeV5":
        return cls(
            n_vectors=d.get("n_vectors", 1),
            bank_dim=d.get("bank_dim", 256),
            bank_mix=d.get("bank_mix", "independent"),
            slow_frac=d.get("slow_frac", 0.50),
            ts_bias_lo=d.get("ts_bias_lo", -1.5),
            ts_bias_hi=d.get("ts_bias_hi", -3.0),
            d_read=d.get("d_read", 96),
            layers=tuple((str(k), int(w)) for k, w in d.get("layers", [["swiglu", 192], ["swiglu", 192]])),
            recur_iters=d.get("recur_iters", 1),
            input_recall=d.get("input_recall", True),
            adaptive_halt=d.get("adaptive_halt", False),
            query_slots=tuple(int(s) for s in d.get("query_slots", [0])),
            write_mode=d.get("write_mode", "far_side"),
            write_slot=d.get("write_slot", 1),
            write_gain=d.get("write_gain", "scalar"),
            commit_mode=d.get("commit_mode", "box_proj"),
            read_prog=tuple((str(o), int(a), int(b)) for o, a, b in d.get("read_prog", READ_PROG_HADAMARD)),
            write_prog=tuple((str(o), int(a), int(b)) for o, a, b in d.get("write_prog", WRITE_PROG_EINSTEIN_EMA)),
        )

    def canonical_spec(self) -> dict:
        """Exact canonical active representation (strips dormant fields!)."""
        spec = {
            "n_vectors": self.n_vectors,
            "bank_dim": self.bank_dim,
            "bank_mix": self.bank_mix if self.n_vectors > 1 else "independent",
            "slow_frac": self.slow_frac,
            "ts_bias_lo": self.ts_bias_lo,
            "ts_bias_hi": self.ts_bias_hi,
            "d_read": self.d_read,
            "layers": [[k, w] for k, w in self.layers],
            "recur_iters": self.recur_iters,
            "input_recall": self.input_recall if self.recur_iters > 1 else False,
            "adaptive_halt": self.adaptive_halt if self.recur_iters > 1 else False,
            "query_slots": list(self.query_slots),
            "write_mode": self.write_mode,
            "write_slot": self.write_slot if self.write_mode != "far_side" else len(self.layers),
            "write_gain": self.write_gain,
            "commit_mode": self.commit_mode,
            "read_prog": [[o, a, b] for o, a, b in self.read_prog] if self.query_slots else [],
            "write_prog": [[o, a, b] for o, a, b in self.write_prog],
        }
        return spec

    @property
    def canonical_key(self) -> str:
        payload = json.dumps(self.canonical_spec(), sort_keys=True, separators=(",", ":"))
        h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
        l_tag = "+".join(f"{k[:3]}{w}" for k, w in self.layers[:3])
        if len(self.layers) > 3:
            l_tag += f"+({len(self.layers)}L)"
        r_tag = f"R{self.recur_iters}" + ("h" if (self.recur_iters > 1 and self.adaptive_halt) else "")
        wm_tag = {"far_side": "Wf", "mid_immediate": f"Wm{self.write_slot}", "provisional_revise": f"Wp{self.write_slot}"}[self.write_mode]
        return f"V{self.n_vectors}x{self.bank_dim}_d{self.d_read}_{l_tag}_{r_tag}_{wm_tag}_{h}"

    def short_summary(self) -> str:
        l_abbr = {
            "swiglu": "Swi", "bilinear_rel": "Rel", "nau_add": "NAU", "nmu_mul": "NMU",
            "poly2": "Pol", "fourier": "Fou", "complex_mul": "Cpx", "comp_inhibit": "Inh", "err_corr": "Err",
        }
        parts = [f"{self.n_vectors}x{self.bank_dim}"]
        if self.n_vectors > 1 and self.bank_mix != "independent":
            parts.append(self.bank_mix[:4])
        if self.slow_frac != 0.50:
            parts.append(f"S{int(self.slow_frac * 100)}")
        layers_s = "+".join(f"{l_abbr[k]}{w}" for k, w in self.layers)
        parts.append(f"d{self.d_read}/[{layers_s}]")
        if self.recur_iters > 1:
            rt = f"iter{self.recur_iters}"
            if self.input_recall:
                rt += "+rec"
            if self.adaptive_halt:
                rt += "+halt"
            parts.append(rt)
        if len(self.query_slots) != 1 or self.query_slots != (0,):
            parts.append(f"Q{list(self.query_slots)}")
        if self.write_mode == "mid_immediate":
            parts.append(f"WS{self.write_slot}(imm)")
        elif self.write_mode == "provisional_revise":
            parts.append(f"PROV{self.write_slot}+REV")
        if self.commit_mode != "box_proj":
            parts.append(self.commit_mode[:4])
        parts.append(f"W={expr_to_str(WRITE_INPUT_NAMES, [list(x) for x in self.write_prog], max_len=36)}")
        return " ".join(parts)

    def equations_str(self) -> tuple[str, str]:
        r_eq = expr_to_str(READ_INPUT_NAMES, [list(x) for x in self.read_prog], max_len=90) if self.query_slots else "none"
        w_eq = expr_to_str(WRITE_INPUT_NAMES, [list(x) for x in self.write_prog], max_len=90)
        return r_eq, w_eq


def genome_distance_v5(a: GenomeV5, b: GenomeV5) -> float:
    """Structural + mathematical-equation distance for math_novelty niche."""
    sa, sb = a.canonical_spec(), b.canonical_spec()
    dist = 0.0
    for k in ("n_vectors", "bank_dim", "bank_mix", "slow_frac", "recur_iters", "adaptive_halt", "write_mode", "commit_mode", "write_gain"):
        if sa[k] != sb[k]:
            dist += 1.0
    # Layer-kind set distance
    ka = {x[0] for x in a.layers}
    kb = {x[0] for x in b.layers}
    dist += 1.5 * (1.0 - len(ka & kb) / max(1, len(ka | kb)))
    dist += 0.3 * abs(len(a.layers) - len(b.layers))
    # Primitive equation graph distance (high weight for genuinely novel invented equations!)
    if sa["read_prog"] != sb["read_prog"]:
        dist += 1.5
    if sa["write_prog"] != sb["write_prog"]:
        dist += 2.5
    ops_a = {nd[0] for nd in sa["write_prog"]} | {nd[0] for nd in sa["read_prog"]}
    ops_b = {nd[0] for nd in sb["write_prog"]} | {nd[0] for nd in sb["read_prog"]}
    dist += 2.0 * (1.0 - len(ops_a & ops_b) / max(1, len(ops_a | ops_b)))
    return dist


# ---------------------------------------------------------------------------
# 16 Diverse Founders (Evo4 Champions + Equal-State 1x1024 + Astra's Constructs + Random Math)
# ---------------------------------------------------------------------------
def build_founders_v5(rng_seed: int = 5501) -> tuple[GenomeV5, ...]:
    rng = random.Random(rng_seed)
    return (
        # 0: Classic v30-RTW Anchor (1x256)
        GenomeV5(
            n_vectors=1, bank_dim=256, d_read=96,
            layers=(("swiglu", 192), ("swiglu", 192)),
            write_mode="far_side", write_gain="fixed",
            read_prog=tuple(tuple(x) for x in READ_PROG_HADAMARD),
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 1: Clean 1x1024 Equal-State Control (directly resolves Evo4 4x256 vs 1x1024 confound!)
        GenomeV5(
            n_vectors=1, bank_dim=1024, d_read=96,
            layers=(("swiglu", 192), ("swiglu", 192)),
            write_mode="far_side", write_gain="scalar",
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 2: Evo4 #1 Net Fitness Champion (4x256 B:none pure EMA, fast!)
        GenomeV5(
            n_vectors=4, bank_dim=256, d_read=96,
            layers=(("swiglu", 96), ("swiglu", 96)),
            write_mode="far_side", write_gain="fixed",
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EMA),
        ),
        # 3: Evo4 #2 Adaptability/Reasoning Champion (4x256 S75 Einstein)
        GenomeV5(
            n_vectors=4, bank_dim=256, slow_frac=0.75, d_read=96,
            layers=(("swiglu", 192), ("swiglu", 192)),
            write_mode="far_side", write_gain="scalar",
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 4: Evo4 #1 Raw IQ & Memory Champion (4x256 WS1 mid_immediate)
        GenomeV5(
            n_vectors=4, bank_dim=256, d_read=128,
            layers=(("swiglu", 192), ("swiglu", 192)),
            write_mode="mid_immediate", write_slot=1, write_gain="scalar",
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 5: Untested Evo4 Super-Combo (4x256 S75 + WS1 mid_immediate!)
        GenomeV5(
            n_vectors=4, bank_dim=256, slow_frac=0.75, d_read=128,
            layers=(("swiglu", 192), ("swiglu", 192)),
            write_mode="mid_immediate", write_slot=1, write_gain="scalar",
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 6: Astra ★★★★★ Recurrent Latent Reasoner (4 shared iters + input recall + adaptive halt)
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("bilinear_rel", 192), ("swiglu", 192)),
            recur_iters=4, input_recall=True, adaptive_halt=True,
            query_slots=(0, 1), write_mode="mid_immediate", write_slot=1,
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 7: Astra ★★★★★ Provisional Write & Revision + 3 Recurrent Iters
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("swiglu", 192), ("err_corr", 192), ("swiglu", 192)),
            recur_iters=3, input_recall=True, adaptive_halt=False,
            query_slots=(0, 2), write_mode="provisional_revise", write_slot=1,
            write_prog=tuple(tuple(x) for x in WRITE_PROG_SURPRISE_CORR),
        ),
        # 8: Astra ★★★★★ Neural Arithmetic Specialist (NAU + NMU + SwiGLU + 2 iters)
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("nau_add", 192), ("nmu_mul", 128), ("swiglu", 192)),
            recur_iters=2, input_recall=True, adaptive_halt=True,
            write_mode="mid_immediate", write_slot=1,
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EMA),
        ),
        # 9: Astra ★★★★ Fourier + Complex Phase Specialist
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("fourier", 192), ("complex_mul", 192), ("swiglu", 192)),
            read_prog=tuple(tuple(x) for x in READ_PROG_COMPLEX),
            write_prog=tuple(tuple(x) for x in WRITE_PROG_COMPLEX_PHASE),
        ),
        # 10: Relational + Competitive Inhibition + Error Correction Specialist
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("bilinear_rel", 192), ("comp_inhibit", 192), ("err_corr", 192)),
            read_prog=tuple(tuple(x) for x in READ_PROG_DIFF_GATE),
            write_prog=tuple(tuple(x) for x in WRITE_PROG_COMP_INHIBIT),
        ),
        # 11: Polynomial + Directional OCD Corrective Write Graph
        GenomeV5(
            n_vectors=1, bank_dim=512, d_read=128,
            layers=(("poly2", 192), ("bilinear_rel", 192)),
            read_prog=tuple(tuple(x) for x in READ_PROG_DIR_PROJ),
            write_prog=tuple(tuple(x) for x in WRITE_PROG_OCD_DIR),
        ),
        # 12: Astra's Surprise-Gated Invented Write Equation + Wide Timescale Distribution
        GenomeV5(
            n_vectors=2, bank_dim=256, ts_bias_lo=-0.5, ts_bias_hi=-4.5, d_read=128,
            layers=(("swiglu", 224), ("err_corr", 192)),
            write_mode="provisional_revise", write_slot=1,
            read_prog=tuple(tuple(x) for x in READ_PROG_FOURIER_MIX),
            write_prog=tuple(tuple(x) for x in WRITE_PROG_SURPRISE_CORR),
        ),
        # 13: Deep 4-Layer Heterogeneous Multi-Timescale Stack
        GenomeV5(
            n_vectors=1, bank_dim=512, ts_bias_lo=-0.5, ts_bias_hi=-4.0, d_read=128,
            layers=(("fourier", 160), ("bilinear_rel", 192), ("nau_add", 160), ("swiglu", 192)),
            query_slots=(0, 2), write_mode="mid_immediate", write_slot=2,
            write_prog=tuple(tuple(x) for x in WRITE_PROG_EINSTEIN_EMA),
        ),
        # 14: Random AutoML-Zero Primitive Math Mutant #1
        GenomeV5(
            n_vectors=2, bank_dim=256, d_read=128,
            layers=(("bilinear_rel", 160), ("swiglu", 192)),
            recur_iters=2, input_recall=True,
            read_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(READ_INPUT_NAMES), 2, 5)),
            write_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(WRITE_INPUT_NAMES), 3, 6)),
        ),
        # 15: Random AutoML-Zero Primitive Math Mutant #2
        GenomeV5(
            n_vectors=1, bank_dim=512, d_read=128,
            layers=(("fourier", 160), ("nmu_mul", 128), ("err_corr", 160)),
            write_mode="provisional_revise", write_slot=1,
            read_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(READ_INPUT_NAMES), 2, 5)),
            write_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(WRITE_INPUT_NAMES), 3, 6)),
        ),
    )


FOUNDERS_V5: tuple[GenomeV5, ...] = build_founders_v5()


# ---------------------------------------------------------------------------
# Gradual Unbounded Mutations & Crossover (<=2x scaling per mutation step!)
# ---------------------------------------------------------------------------
def _step_ladder(rng: random.Random, val: int, ladder: tuple[int, ...]) -> int:
    idx = ladder.index(val)
    cands = []
    if idx > 0:
        cands.append(ladder[idx - 1])
    if idx + 1 < len(ladder):
        cands.append(ladder[idx + 1])
    return rng.choice(cands) if cands else val


def random_genome_v5(rng: random.Random) -> GenomeV5:
    nv = rng.choice((1, 2, 4))
    bd = rng.choice((128, 256, 512))
    while nv * bd > 2048:
        bd //= 2
    L = rng.randint(1, 4)
    layers = tuple((rng.choice(LAYER_KINDS), rng.choice((96, 128, 160, 192, 256))) for _ in range(L))
    ri = rng.choice((1, 1, 2, 3, 4))
    n_q = rng.choice((1, 1, 2))
    q_slots = tuple(sorted(rng.randint(0, L) for _ in range(n_q)))
    wm = rng.choice(WRITE_MODES)
    return GenomeV5(
        n_vectors=nv,
        bank_dim=bd,
        bank_mix=rng.choice(BANK_MIXES),
        slow_frac=rng.choice(SLOW_FRACS),
        ts_bias_lo=round(rng.uniform(-3.0, 0.5), 2),
        ts_bias_hi=round(rng.uniform(-4.5, -1.0), 2),
        d_read=rng.choice((96, 128, 160, 192)),
        layers=layers,
        recur_iters=ri,
        input_recall=rng.random() < 0.75,
        adaptive_halt=rng.random() < 0.5,
        query_slots=q_slots,
        write_mode=wm,
        write_slot=rng.randint(0, max(0, L - 1)),
        write_gain=rng.choice(WRITE_GAINS),
        commit_mode=rng.choice(COMMIT_MODES),
        read_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(READ_INPUT_NAMES), 1, 5)),
        write_prog=tuple(tuple(x) for x in random_expr_prog(rng, len(WRITE_INPUT_NAMES), 2, 6)),
    )


def mutate_genome_v5(rng: random.Random, g: GenomeV5, n_edits: int | None = None) -> GenomeV5:
    """Apply 1..3 structural, scaling (<=2x), layer-type, or primitive-equation mutations."""
    d = g.to_dict()
    k_edits = n_edits if n_edits is not None else rng.choice((1, 1, 2, 2, 3))
    moves = (
        "scale_bank_dim",
        "scale_n_vectors",
        "bank_mix",
        "timescales",
        "scale_d_read",
        "mutate_layer_kind",
        "scale_layer_width",
        "add_layer",
        "remove_layer",
        "dup_layer",
        "mutate_recur_iters",
        "toggle_recur_flags",
        "mutate_queries",
        "mutate_write_mode",
        "mutate_write_gain_commit",
        "mutate_read_prog",
        "mutate_write_prog",
        "mutate_write_prog",  # extra weight on inventing new memory update equations!
    )
    for _ in range(k_edits):
        mv = rng.choice(moves)
        if mv == "scale_bank_dim":
            # Gradual <=2x jump up or down on BANK_DIM_LADDER
            d["bank_dim"] = _step_ladder(rng, d["bank_dim"], BANK_DIM_LADDER)
        elif mv == "scale_n_vectors":
            d["n_vectors"] = _step_ladder(rng, d["n_vectors"], N_VECTORS_LADDER)
        elif mv == "bank_mix":
            d["bank_mix"] = rng.choice(BANK_MIXES)
        elif mv == "timescales":
            if rng.random() < 0.45:
                d["slow_frac"] = rng.choice(SLOW_FRACS)
            else:
                d["ts_bias_lo"] = round(max(-5.0, min(2.0, d["ts_bias_lo"] + rng.uniform(-1.0, 1.0))), 2)
                d["ts_bias_hi"] = round(max(-5.0, min(2.0, d["ts_bias_hi"] + rng.uniform(-1.0, 1.0))), 2)
        elif mv == "scale_d_read":
            factor = rng.choice((0.67, 0.75, 1.25, 1.5, 2.0))
            d["d_read"] = _round32(int(round(d["d_read"] * factor)), 64, 512)
        elif mv == "mutate_layer_kind":
            ls = [list(x) for x in d["layers"]]
            idx = rng.randrange(len(ls))
            ls[idx][0] = rng.choice(LAYER_KINDS)
            d["layers"] = ls
        elif mv == "scale_layer_width":
            ls = [list(x) for x in d["layers"]]
            idx = rng.randrange(len(ls))
            factor = rng.choice((0.5, 0.75, 1.25, 1.5, 2.0))
            ls[idx][1] = _round32(int(round(ls[idx][1] * factor)), 64, 1024)
            d["layers"] = ls
        elif mv == "add_layer" and len(d["layers"]) < 12:
            ls = [list(x) for x in d["layers"]]
            pos = rng.randint(0, len(ls))
            avg_w = _round32(sum(x[1] for x in ls) // len(ls), 64, 512)
            ls.insert(pos, [rng.choice(LAYER_KINDS), avg_w])
            d["layers"] = ls
        elif mv == "remove_layer" and len(d["layers"]) > 1:
            ls = [list(x) for x in d["layers"]]
            ls.pop(rng.randrange(len(ls)))
            d["layers"] = ls
        elif mv == "dup_layer" and len(d["layers"]) < 12:
            ls = [list(x) for x in d["layers"]]
            idx = rng.randrange(len(ls))
            ls.insert(idx + 1, list(ls[idx]))
            d["layers"] = ls
        elif mv == "mutate_recur_iters":
            cur = d["recur_iters"]
            cands = sorted({max(1, min(8, x)) for x in (cur - 1, cur + 1, max(1, cur // 2), min(8, cur * 2)) if x != cur})
            d["recur_iters"] = rng.choice(cands) if cands else cur
        elif mv == "toggle_recur_flags":
            if rng.random() < 0.5:
                d["input_recall"] = not d["input_recall"]
            else:
                d["adaptive_halt"] = not d["adaptive_halt"]
        elif mv == "mutate_queries":
            L = len(d["layers"])
            qs = list(d["query_slots"])
            sub = rng.choice(("add", "drop", "move"))
            if sub == "add" and len(qs) < 4:
                qs.append(rng.randint(0, L))
            elif sub == "drop" and len(qs) > 0:
                qs.pop(rng.randrange(len(qs)))
            elif qs:
                qs[rng.randrange(len(qs))] = rng.randint(0, L)
            else:
                qs = [0]
            d["query_slots"] = qs
        elif mv == "mutate_write_mode":
            if rng.random() < 0.6:
                d["write_mode"] = rng.choice(WRITE_MODES)
            d["write_slot"] = rng.randint(0, max(0, len(d["layers"]) - 1))
        elif mv == "mutate_write_gain_commit":
            if rng.random() < 0.5:
                d["write_gain"] = rng.choice(WRITE_GAINS)
            else:
                d["commit_mode"] = rng.choice(COMMIT_MODES)
        elif mv == "mutate_read_prog":
            d["read_prog"] = mutate_expr_prog(rng, len(READ_INPUT_NAMES), d["read_prog"], max_nodes=8)
        elif mv == "mutate_write_prog":
            d["write_prog"] = mutate_expr_prog(rng, len(WRITE_INPUT_NAMES), d["write_prog"], max_nodes=10)

    return GenomeV5.from_dict(d)


def crossover_genomes_v5(rng: random.Random, a: GenomeV5, b: GenomeV5) -> GenomeV5:
    da, db = a.to_dict(), b.to_dict()
    child = {}
    for k in (
        "n_vectors", "bank_dim", "bank_mix", "slow_frac", "ts_bias_lo", "ts_bias_hi",
        "d_read", "recur_iters", "input_recall", "adaptive_halt",
        "query_slots", "write_mode", "write_slot", "write_gain", "commit_mode",
    ):
        child[k] = da[k] if rng.random() < 0.5 else db[k]
    # Layer stack crossover: either pick one parent's stack or splice prefix(A)+suffix(B)!
    la, lb = da["layers"], db["layers"]
    if rng.random() < 0.45:
        child["layers"] = la if rng.random() < 0.5 else lb
    else:
        ca = rng.randint(1, len(la))
        cb = rng.randint(0, len(lb) - 1)
        child["layers"] = (la[:ca] + lb[cb:])[:12]
    # Expression graph crossover (can fuse BOTH parents' discovered equations!)
    child["read_prog"] = crossover_expr_prog(rng, len(READ_INPUT_NAMES), da["read_prog"], db["read_prog"], max_nodes=8)
    child["write_prog"] = crossover_expr_prog(rng, len(WRITE_INPUT_NAMES), da["write_prog"], db["write_prog"], max_nodes=10)
    g = GenomeV5.from_dict(child)
    if rng.random() < 0.65:
        g = mutate_genome_v5(rng, g, n_edits=1)
    return g


# ---------------------------------------------------------------------------
# HilbertDeltaV50_OpenEvo Neural Network
# ---------------------------------------------------------------------------
class HilbertDeltaV50_OpenEvo(nn.Module):
    """Single fixed-size recurrent state HilbertDelta with evolved primitive math graphs,
    heterogeneous reasoning layers, recurrent latent depth, and provisional write/revision."""

    def __init__(self, g: GenomeV5, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.genome = g
        self.vocab_size = vocab_size
        self.K = g.n_vectors
        self.D_bank = g.bank_dim
        self.D = g.n_vectors * g.bank_dim  # total persistent state floats (strictly O=1!)
        self.total_state_floats = self.D
        self.d_read = g.d_read
        self.L = len(g.layers)
        self.recur_iters = g.recur_iters

        # Low-rank bottleneck dimension for state <-> hidden bridges (prevents O(D^2) explosion at D=4096!)
        self.d_tok_state = min(self.D, max(64, self.d_read))

        # Token embedding (65 = 64 vocab + BOS) with Evo4-matched explicit 5-bit signed embedding for tokens 0..31!
        self.bos_id = vocab_size
        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_read)
        bits = torch.tensor(
            [[1.0 if (i & (1 << b)) else -1.0 for b in range(5)] for i in range(32)],
            dtype=torch.float32,
        )
        self.register_buffer("signed_bits", bits, persistent=False)
        self.bit_proj = nn.Linear(5, self.d_read, bias=False)
        self.init_psi = nn.Parameter(torch.zeros(1, self.D))
        self.tok_to_state = nn.Linear(self.d_read, self.D, bias=False)
        self.state_in_proj = nn.Linear(self.D, self.d_read, bias=False)
        self.init_norm = RMSNorm(self.d_read)

        # Evolved primitive Read Expression Graph (shared across query slots, with per-slot projections!)
        self.query_slots = list(g.query_slots)
        self.n_queries = len(self.query_slots)
        if self.n_queries > 0:
            self.read_graph = DifferentiableExprGraph(len(READ_INPUT_NAMES), [list(x) for x in g.read_prog])
            self.q_projs = nn.ModuleList([nn.Linear(self.d_read, self.D, bias=False) for _ in range(self.n_queries)])
            self.q_back = nn.ModuleList([nn.Linear(self.D, self.d_read, bias=False) for _ in range(self.n_queries)])
            for qb in self.q_back:
                nn.init.normal_(qb.weight, std=0.02)
        else:
            self.read_graph = None
            self.q_projs = nn.ModuleList()
            self.q_back = nn.ModuleList()

        # Independently evolvable heterogeneous thinking layers (depth-scaled residual init for deep/recurrent stability!)
        self.blocks = nn.ModuleList([build_layer_v5(kind, self.d_read, width) for kind, width in g.layers])
        init_scale = 1.0 / math.sqrt(max(1.0, float(self.L * self.recur_iters)))
        self.res_scales = nn.Parameter(torch.full((self.L,), init_scale))

        # Recurrent latent reasoning support (Bansal input recall + soft adaptive halting)
        if self.recur_iters > 1 and g.input_recall:
            self.recall_proj = nn.Linear(self.d_read, self.d_read, bias=False)
            nn.init.normal_(self.recall_proj.weight, std=0.05)
        else:
            self.recall_proj = None

        if self.recur_iters > 1 and g.adaptive_halt:
            self.halt_head = nn.Linear(self.d_read, 1, bias=True)
            nn.init.constant_(self.halt_head.bias, -1.0)
        else:
            self.halt_head = None

        # Evolved primitive Write Expression Graph (outputs displacement delta in state space!)
        self.write_graph = DifferentiableExprGraph(len(WRITE_INPUT_NAMES), [list(x) for x in g.write_prog])
        self.write_cand = nn.Linear(self.d_read, self.D, bias=False)
        self.write_gate = nn.Linear(self.d_read, self.D, bias=True)
        # Initialize memory timescale distribution linearly from ts_bias_lo (fast) to ts_bias_hi (slow)!
        with torch.no_grad():
            bias_vec = torch.linspace(g.ts_bias_lo, g.ts_bias_hi, self.D)
            self.write_gate.bias.copy_(bias_vec)

        if g.write_gain == "scalar":
            self.gain_head = nn.Linear(self.d_read, 1, bias=True)
            nn.init.zeros_(self.gain_head.weight)
            nn.init.zeros_(self.gain_head.bias)
        elif g.write_gain == "tiled":
            self.n_tiles = max(1, (self.D + 63) // 64)
            self.gain_head = nn.Linear(self.d_read, self.n_tiles, bias=True)
            nn.init.zeros_(self.gain_head.weight)
            nn.init.zeros_(self.gain_head.bias)
        else:
            self.gain_head = None

        # Mid-immediate post-write readback OR Provisional-Revise second writer
        if g.write_mode in ("mid_immediate", "provisional_revise"):
            self.post_write_read = nn.Linear(self.D, self.d_read, bias=False)
            nn.init.normal_(self.post_write_read.weight, std=0.02)
        else:
            self.post_write_read = None

        if g.write_mode == "provisional_revise":
            # Revision writer compares h_final against provisional state and commits revision delta!
            self.rev_cand = nn.Linear(self.d_read, self.D, bias=False)
            self.rev_gate = nn.Linear(self.d_read, self.D, bias=True)
            nn.init.constant_(self.rev_gate.bias, -2.0)  # starts conservative, learns when to revise!
        else:
            self.rev_cand = None
            self.rev_gate = None

        # Multi-bank cross-coupling (when K > 1 and bank_mix != independent; factored low-rank!)
        if self.K > 1 and g.bank_mix == "ring":
            self.ring_gate = nn.Parameter(torch.full((self.K, 1), -2.5))
        elif self.K > 1 and g.bank_mix == "all_to_all":
            self.mix_mat = nn.Parameter(torch.eye(self.K) * 0.9 + 0.1 / self.K)
        else:
            self.ring_gate = None
            self.mix_mat = None

        # Final readout head
        self.out_norm = RMSNorm(self.d_read)
        self.head = nn.Linear(self.d_read, vocab_size, bias=False)
        self.state_skip = nn.Linear(self.D, vocab_size, bias=False)
        nn.init.normal_(self.state_skip.weight, std=0.01)

    def _partner_view(self, psi: torch.Tensor) -> torch.Tensor:
        """Fast/Slow split partner tensor aligned per bank using genome.slow_frac."""
        if self.K == 1:
            n_slow = max(1, min(self.D - 1, int(round(self.D * self.genome.slow_frac))))
            return torch.roll(psi, shifts=n_slow, dims=-1)
        banks = psi.view(*psi.shape[:-1], self.K, self.D_bank)
        n_slow = max(1, min(self.D_bank - 1, int(round(self.D_bank * self.genome.slow_frac))))
        return torch.roll(banks, shifts=n_slow, dims=-1).reshape_as(psi)

    def _mix_banks(self, psi: torch.Tensor) -> torch.Tensor:
        if self.K <= 1:
            return psi
        if self.ring_gate is not None:
            banks = psi.view(*psi.shape[:-1], self.K, self.D_bank)
            rolled = torch.roll(banks, shifts=1, dims=-2)
            g = torch.sigmoid(self.ring_gate).to(psi.dtype)
            return ((1.0 - g) * banks + g * rolled).reshape_as(psi)
        if self.mix_mat is not None:
            banks = psi.view(*psi.shape[:-1], self.K, self.D_bank)
            w = torch.softmax(self.mix_mat.float() * 3.0, dim=-1).to(psi.dtype)
            mixed = torch.einsum("ij,bjd->bid", w, banks)
            return mixed.reshape_as(psi)
        return psi

    def _apply_write(
        self, psi: torch.Tensor, h_w: torch.Tensor, cand_lin: nn.Linear, gate_lin: nn.Linear, use_gain: bool = True
    ) -> torch.Tensor:
        cand = STATE_BOUND * torch.tanh(cand_lin(h_w) / STATE_BOUND)
        gate = torch.sigmoid(gate_lin(h_w))
        part = self._partner_view(psi)
        err = cand - psi
        delta = self.write_graph([psi, cand, gate, part, err])
        if use_gain and self.gain_head is not None:
            raw_g = self.gain_head(h_w)
            gain = 1.0 + 0.5 * torch.tanh(raw_g)
            if self.genome.write_gain == "tiled":
                gain = gain.repeat_interleave(64, dim=-1)[..., : self.D]
            delta = delta * gain
        psi_next = _commit_state_v5(psi, delta, self.genome.commit_mode)
        return self._mix_banks(psi_next)

    def _run_queries_at(self, slot_idx: int, h: torch.Tensor, psi: torch.Tensor, tok_state: torch.Tensor) -> torch.Tensor:
        if self.n_queries == 0:
            return h
        part = None
        for qi, s_pos in enumerate(self.query_slots):
            if s_pos == slot_idx:
                if part is None:
                    part = self._partner_view(psi)
                q = torch.tanh(self.q_projs[qi](h))
                r_vec = self.read_graph([psi, q, tok_state, part])
                h = h + self.q_back[qi](r_vec)
        return h

    def _step(
        self,
        e_t: torch.Tensor,
        tok_state: torch.Tensor,
        psi: torch.Tensor,
        eff_iters: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.genome
        n_iters = self.recur_iters if eff_iters is None else max(1, int(eff_iters))
        # Initial hidden state combines incoming token + direct read of central Hilbert vector
        h_init = self.init_norm(e_t + self.state_in_proj(psi))
        h = h_init

        psi_work = psi
        wrote_early = False
        wm = g.write_mode
        ws = g.write_slot

        if n_iters == 1:
            h = self._run_queries_at(0, h, psi_work, tok_state)
            for li, blk in enumerate(self.blocks):
                h = h + self.res_scales[li] * blk(h, h_init)
                if wm in ("mid_immediate", "provisional_revise") and li == ws and not wrote_early:
                    psi_work = self._apply_write(psi_work, h, self.write_cand, self.write_gate, use_gain=True)
                    h = h + self.post_write_read(psi_work)
                    wrote_early = True
                h = self._run_queries_at(li + 1, h, psi_work, tok_state)
            h_final = h
        else:
            # Recurrent Latent Reasoning Core (n_iters shared iterations with input recall & optional soft halting!)
            h_acc = torch.zeros_like(h)
            rem = torch.ones(h.shape[:-1] + (1,), device=h.device, dtype=h.dtype)
            for it in range(n_iters):
                if it > 0 and self.recall_proj is not None:
                    h = h + self.recall_proj(h_init)
                h = self._run_queries_at(0, h, psi_work, tok_state)
                for li, blk in enumerate(self.blocks):
                    h = h + self.res_scales[li] * blk(h, h_init)
                    # On iteration 0, execute mid_immediate or provisional write!
                    if it == 0 and wm in ("mid_immediate", "provisional_revise") and li == ws and not wrote_early:
                        psi_work = self._apply_write(psi_work, h, self.write_cand, self.write_gate, use_gain=True)
                        h = h + self.post_write_read(psi_work)
                        wrote_early = True
                    h = self._run_queries_at(li + 1, h, psi_work, tok_state)
                if self.halt_head is not None:
                    if it + 1 < n_iters:
                        p_halt = torch.sigmoid(self.halt_head(h)) * rem
                        h_acc = h_acc + p_halt * h
                        rem = (rem - p_halt).clamp_min(0.0)
                    else:
                        h_acc = h_acc + rem * h
                else:
                    h_acc = h
            h_final = h_acc

        # Finalize persistent state commit
        if wm == "far_side" or not wrote_early:
            psi_new = self._apply_write(psi_work, h_final, self.write_cand, self.write_gate, use_gain=True)
        elif wm == "provisional_revise":
            # Revision pass refines the provisional state after deep thinking!
            psi_new = self._apply_write(psi_work, h_final, self.rev_cand, self.rev_gate, use_gain=False)
        else:
            psi_new = psi_work

        logits = self.head(self.out_norm(h_final)) + self.state_skip(psi_new)
        return logits, psi_new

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

        # Exact strict causal shifting (matches Evo4 & arena eval branches!)
        if init_state is None:
            prev = torch.cat(
                [torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]],
                dim=1,
            )
        else:
            prev = tokens

        # Build input table with explicit 5-bit signed encoding for tokens 0..31 + learned for 32..64 (BOS)
        b_emb = F.normalize(self.bit_proj(self.signed_bits).float(), dim=-1, eps=1e-6)
        e_tab = torch.cat((b_emb, self.tok_emb.weight.float()[32:]), dim=0)

        if init_state is None:
            psi = (STATE_BOUND * torch.tanh(self.init_psi.float().expand(B, -1) / STATE_BOUND)).to(dt)
        else:
            psi = init_state[0].to(dt)

        logits_list: list[torch.Tensor] = []
        max_abs = torch.zeros((), device=device, dtype=torch.float32) if return_diag else None
        sat_acc = torch.zeros((), device=device, dtype=torch.float32) if return_diag else None
        rms_acc = torch.zeros((self.K,), device=device, dtype=torch.float32) if return_diag else None

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            emb_all = F.embedding(prev, e_tab).to(dt)
            tok_state_all = self.tok_to_state(emb_all)
            for t in range(T):
                psi_prev = psi
                lg, psi = self._step(emb_all[:, t], tok_state_all[:, t], psi, eff_iters=override_recur_iters)
                logits_list.append(lg)
                if return_diag:
                    af = psi.float().abs()
                    max_abs = torch.maximum(max_abs, af.max())
                    sat_acc = sat_acc + (af > (STATE_BOUND - 0.1)).float().mean()
                    diff = (psi.float() - psi_prev.float()).view(B, self.K, self.D_bank)
                    rms_acc = rms_acc + torch.sqrt(diff.pow(2).mean(dim=(0, 2)) + 1e-12)

        logits = torch.stack(logits_list, dim=1).float()
        if return_final_state and return_diag:
            diag = {
                "max_abs_psi": max_abs,
                "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
                "saturation_frac": sat_acc / max(1, T),
                "bank_update_rms": rms_acc / max(1, T),
            }
            return logits, (psi, None), diag
        if return_final_state:
            return logits, (psi, None)
        if return_diag:
            diag = {
                "max_abs_psi": max_abs,
                "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
                "saturation_frac": sat_acc / max(1, T),
                "bank_update_rms": rms_acc / max(1, T),
            }
            return logits, diag
        return logits


def build_model_v5(g: GenomeV5, seed: int, device: torch.device) -> HilbertDeltaV50_OpenEvo:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    net = HilbertDeltaV50_OpenEvo(g).to(device)
    return net
