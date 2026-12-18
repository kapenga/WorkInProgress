"""Evo5 Differentiable Primitive Math Expression Graphs (AutoML-Zero style).

Allows neuroevolution to invent novel memory-read and memory-write equations
from elementary differentiable, NaN-safe vector primitives.

Every graph is a DAG over fixed-shape [B, D] registers:
  - Input registers 0 .. n_inputs-1 are supplied by the model (e.g., psi, cand, gate, partner, err).
  - Each instruction i = 0 .. L-1 produces register (n_inputs + i) by applying a primitive
    to earlier registers (strictly acyclic by construction!).
  - The final instruction produces the graph output (scaled by learned per-node alpha gains
    so gradient descent can tune the coefficients of evolution's invented equation!).
  - Dead-code elimination produces both canonical hashes and human-readable algebra strings!
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Unary primitives: f(a) -> [B, D]
UNARY_OPS: tuple[str, ...] = (
    "ident",
    "neg",
    "abs",
    "sq",
    "tanh",
    "sigmoid",
    "silu",
    "sin",
    "cos",
    "l2norm",
    "roll1",
    "swap_half",
    "grp_mean",
    "grp_inh",
)

# Binary primitives: f(a, b) -> [B, D]
BINARY_OPS: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "safe_div",
    "min",
    "max",
    "lerp",
    "einstein",
    "complex_mul",
    "dot_proj",
)

ALL_OPS: tuple[str, ...] = UNARY_OPS + BINARY_OPS


@dataclass(frozen=True)
class ExprNode:
    op: str
    a: int
    b: int = 0  # ignored for unary ops


def _validate_nodes(n_inputs: int, nodes: list[ExprNode]) -> tuple[ExprNode, ...]:
    if not nodes:
        return (ExprNode("ident", 0, 0),)
    cleaned = []
    for i, nd in enumerate(nodes):
        max_reg = n_inputs + i
        op = nd.op if nd.op in ALL_OPS else "ident"
        a = int(nd.a) % max_reg
        b = (int(nd.b) % max_reg) if op in BINARY_OPS else 0
        cleaned.append(ExprNode(op=op, a=a, b=b))
    return tuple(cleaned)


def prune_dead_nodes(n_inputs: int, nodes: tuple[ExprNode, ...]) -> tuple[ExprNode, ...]:
    """Keep only nodes reachable from the final output node (exact canonical DAG reduction)."""
    if not nodes:
        return (ExprNode("ident", 0, 0),)
    needed: set[int] = {len(nodes) - 1}
    stack = [len(nodes) - 1]
    while stack:
        idx = stack.pop()
        nd = nodes[idx]
        if nd.a >= n_inputs:
            p = nd.a - n_inputs
            if p not in needed:
                needed.add(p)
                stack.append(p)
        if nd.op in BINARY_OPS and nd.b >= n_inputs:
            p = nd.b - n_inputs
            if p not in needed:
                needed.add(p)
                stack.append(p)
    kept_idxs = sorted(needed)
    remap = {old_i: new_i for new_i, old_i in enumerate(kept_idxs)}

    def map_reg(r: int) -> int:
        if r < n_inputs:
            return r
        return n_inputs + remap[r - n_inputs]

    out = []
    for old_i in kept_idxs:
        nd = nodes[old_i]
        out.append(ExprNode(nd.op, map_reg(nd.a), map_reg(nd.b) if nd.op in BINARY_OPS else 0))
    return tuple(out)


def serialize_expr(nodes: tuple[ExprNode, ...]) -> list[list]:
    return [[nd.op, int(nd.a), int(nd.b)] for nd in nodes]


def deserialize_expr(n_inputs: int, raw: list) -> tuple[ExprNode, ...]:
    nodes = [ExprNode(str(item[0]), int(item[1]), int(item[2]) if len(item) > 2 else 0) for item in raw]
    return _validate_nodes(n_inputs, nodes)


def canonical_expr_repr(n_inputs: int, raw: list) -> list[list]:
    pruned = prune_dead_nodes(n_inputs, deserialize_expr(n_inputs, raw))
    return serialize_expr(pruned)


def expr_hash(n_inputs: int, raw: list) -> str:
    payload = json.dumps(canonical_expr_repr(n_inputs, raw), separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]


def expr_to_str(input_names: tuple[str, ...], raw: list, max_len: int = 120) -> str:
    """Human-readable algebraic formula for the active reachable subgraph."""
    n_in = len(input_names)
    pruned = prune_dead_nodes(n_in, deserialize_expr(n_in, raw))
    regs = list(input_names)
    sym_bin = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "safe_div": "/~",
        "min": "min",
        "max": "max",
        "lerp": "lerp",
        "einstein": "⊕e",
        "complex_mul": "⊗c",
        "dot_proj": "proj",
    }
    for nd in pruned:
        sa = regs[nd.a]
        if nd.op == "ident":
            regs.append(sa)
        elif nd.op == "neg":
            regs.append(f"(-{sa})")
        elif nd.op == "abs":
            regs.append(f"|{sa}|")
        elif nd.op == "sq":
            regs.append(f"({sa})²")
        elif nd.op in UNARY_OPS:
            regs.append(f"{nd.op}({sa})")
        else:
            sb = regs[nd.b]
            op_s = sym_bin[nd.op]
            if nd.op in ("add", "sub", "mul", "safe_div", "einstein", "complex_mul"):
                regs.append(f"({sa}{op_s}{sb})")
            else:
                regs.append(f"{op_s}({sa},{sb})")
    out = regs[-1]
    if len(out) > max_len:
        out = out[: max_len - 3] + "..."
    return out


# ---------------------------------------------------------------------------
# Seeded Classic & Experimental Programs
# ---------------------------------------------------------------------------
# Read inputs: (0=psi, 1=q, 2=tok, 3=partner)
READ_PROG_HADAMARD = [["mul", 0, 1]]
READ_PROG_COMPLEX = [["complex_mul", 0, 1]]
READ_PROG_DIFF_GATE = [["sub", 0, 1], ["abs", 4, 0], ["sigmoid", 5, 0], ["mul", 0, 6]]
READ_PROG_DIR_PROJ = [["l2norm", 1, 0], ["dot_proj", 0, 4]]
READ_PROG_FOURIER_MIX = [["mul", 0, 1], ["cos", 1, 0], ["mul", 3, 5], ["add", 4, 6]]

# Write inputs: (0=psi, 1=cand, 2=gate, 3=partner, 4=err) where err = cand - psi
# Output is delta added to psi (bounded smoothly in the caller)
WRITE_PROG_EMA = [["mul", 2, 4]]
WRITE_PROG_EINSTEIN_EMA = [
    ["mul", 2, 4],       # r5 = gate * (cand - psi)
    ["mul", 2, 3],       # r6 = gate * partner
    ["einstein", 5, 6],  # r7 = einstein(ema_delta, fast_partner)
]
WRITE_PROG_SURPRISE_CORR = [
    ["abs", 4, 0],       # r5 = |cand - psi|
    ["sigmoid", 5, 0],   # r6 = sigmoid(|err|)
    ["mul", 4, 6],       # r7 = err * sigmoid(|err|)
    ["mul", 2, 7],       # r8 = gate * surprise_err
]
WRITE_PROG_OCD_DIR = [
    ["l2norm", 3, 0],    # r5 = normalize(partner)
    ["dot_proj", 4, 5],  # r6 = <err, q> * q
    ["mul", 2, 6],       # r7 = gate * <err, q> * q
]
WRITE_PROG_COMPLEX_PHASE = [
    ["l2norm", 1, 0],        # r5 = norm(cand)
    ["complex_mul", 0, 5],   # r6 = rotated psi
    ["sub", 6, 0],           # r7 = rotated - psi
    ["mul", 2, 7],           # r8 = gate * (rotated - psi)
]
WRITE_PROG_COMP_INHIBIT = [
    ["grp_inh", 1, 0],   # r5 = competitive winner-take-all mask on cand
    ["mul", 4, 5],       # r6 = err * mask
    ["mul", 2, 6],       # r7 = gate * err * mask
]


def random_expr_prog(rng: random.Random, n_inputs: int, min_nodes: int = 2, max_nodes: int = 6) -> list[list]:
    n_nodes = rng.randint(min_nodes, max_nodes)
    nodes: list[ExprNode] = []
    for i in range(n_nodes):
        max_r = n_inputs + i
        if rng.random() < 0.42:
            op = rng.choice(UNARY_OPS)
            # Bias toward using the most recently created register to form connected trees
            a = (max_r - 1) if (i > 0 and rng.random() < 0.55) else rng.randrange(max_r)
            nodes.append(ExprNode(op, a, 0))
        else:
            op = rng.choice(BINARY_OPS)
            a = (max_r - 1) if (i > 0 and rng.random() < 0.55) else rng.randrange(max_r)
            b = rng.randrange(max_r)
            if max_r > 1 and b == a and rng.random() < 0.7:
                b = (a + rng.randrange(1, max_r)) % max_r
            nodes.append(ExprNode(op, a, b))
    return serialize_expr(prune_dead_nodes(n_inputs, tuple(nodes)))


def mutate_expr_prog(rng: random.Random, n_inputs: int, raw: list, max_nodes: int = 10) -> list[list]:
    """Structural & algebraic mutation: insert, delete, swap op, rewire operand, duplicate subgraph, or add skip."""
    nodes = list(deserialize_expr(n_inputs, raw))
    move = rng.choice(("swap_op", "rewire", "insert", "delete", "add_residual", "dup_subgraph"))

    if move == "swap_op" and nodes:
        idx = rng.randrange(len(nodes))
        nd = nodes[idx]
        max_r = n_inputs + idx
        if rng.random() < 0.45:
            nodes[idx] = ExprNode(rng.choice(UNARY_OPS), nd.a % max_r, 0)
        else:
            b = nd.b if nd.op in BINARY_OPS else rng.randrange(max_r)
            nodes[idx] = ExprNode(rng.choice(BINARY_OPS), nd.a % max_r, b % max_r)

    elif move == "rewire" and nodes:
        idx = rng.randrange(len(nodes))
        nd = nodes[idx]
        max_r = n_inputs + idx
        if nd.op in UNARY_OPS or rng.random() < 0.5:
            nodes[idx] = ExprNode(nd.op, rng.randrange(max_r), nd.b % max_r)
        else:
            nodes[idx] = ExprNode(nd.op, nd.a % max_r, rng.randrange(max_r))

    elif move == "insert" and len(nodes) < max_nodes:
        # Wrap the final output or an interior node with a new primitive
        pos = rng.randint(0, len(nodes))
        max_r = n_inputs + pos
        if rng.random() < 0.45:
            new_nd = ExprNode(rng.choice(UNARY_OPS), max(0, max_r - 1) if pos > 0 else rng.randrange(max_r), 0)
        else:
            a = max(0, max_r - 1) if pos > 0 else rng.randrange(max_r)
            b = rng.randrange(max_r)
            new_nd = ExprNode(rng.choice(BINARY_OPS), a, b)
        # Shift downstream register indices >= max_r by +1
        shifted = []
        for i, nd in enumerate(nodes):
            if i < pos:
                shifted.append(nd)
            else:
                na = nd.a + 1 if nd.a >= max_r else nd.a
                nb = nd.b + 1 if (nd.op in BINARY_OPS and nd.b >= max_r) else nd.b
                shifted.append(ExprNode(nd.op, na, nb))
        shifted.insert(pos, new_nd)
        nodes = shifted

    elif move == "delete" and len(nodes) > 1:
        idx = rng.randrange(len(nodes))
        del_reg = n_inputs + idx
        repl = nodes[idx].a  # bypass deleted node with its primary input
        new_nodes = []
        for i, nd in enumerate(nodes):
            if i == idx:
                continue
            def fix(r: int) -> int:
                if r == del_reg:
                    return repl
                if r > del_reg:
                    return r - 1
                return r
            new_nodes.append(ExprNode(nd.op, fix(nd.a), fix(nd.b) if nd.op in BINARY_OPS else 0))
        nodes = new_nodes

    elif move == "add_residual" and len(nodes) < max_nodes:
        # Combine final output with an earlier register via add/sub/lerp/einstein
        last_reg = n_inputs + len(nodes) - 1
        other_reg = rng.randrange(last_reg + 1)
        op = rng.choice(("add", "sub", "lerp", "einstein", "mul"))
        nodes.append(ExprNode(op, last_reg, other_reg))

    elif move == "dup_subgraph" and len(nodes) + 2 <= max_nodes:
        # Duplicate the last 1-2 nodes on a different input register and combine
        src = nodes[-1]
        max_r = n_inputs + len(nodes)
        alt_a = rng.randrange(max_r)
        alt_b = rng.randrange(max_r) if src.op in BINARY_OPS else 0
        nodes.append(ExprNode(src.op, alt_a, alt_b))
        nodes.append(ExprNode(rng.choice(("add", "mul", "lerp", "einstein")), max_r - 1, max_r))

    pruned = prune_dead_nodes(n_inputs, _validate_nodes(n_inputs, nodes))
    return serialize_expr(pruned[:max_nodes])


def crossover_expr_prog(rng: random.Random, n_inputs: int, raw_a: list, raw_b: list, max_nodes: int = 10) -> list[list]:
    """Splice two parent expression graphs by combining their outputs or taking prefix+suffix."""
    if rng.random() < 0.5:
        return list(raw_a) if rng.random() < 0.5 else list(raw_b)
    na = list(prune_dead_nodes(n_inputs, deserialize_expr(n_inputs, raw_a)))
    nb = list(prune_dead_nodes(n_inputs, deserialize_expr(n_inputs, raw_b)))
    if len(na) + len(nb) + 1 <= max_nodes:
        # Parallel combination of both parent subgraphs!
        off = len(na)
        combined = list(na)
        for nd in nb:
            a = nd.a + off if nd.a >= n_inputs else nd.a
            b = (nd.b + off if nd.b >= n_inputs else nd.b) if nd.op in BINARY_OPS else 0
            combined.append(ExprNode(nd.op, a, b))
        out_a = n_inputs + len(na) - 1
        out_b = n_inputs + len(na) + len(nb) - 1
        combined.append(ExprNode(rng.choice(("add", "lerp", "einstein", "mul")), out_a, out_b))
        return serialize_expr(prune_dead_nodes(n_inputs, tuple(combined)))
    # Otherwise splice prefix of A with suffix of B
    cut_a = rng.randint(1, len(na))
    cut_b = rng.randint(0, max(0, len(nb) - 1))
    spliced = na[:cut_a] + nb[cut_b:]
    return serialize_expr(prune_dead_nodes(n_inputs, _validate_nodes(n_inputs, spliced[:max_nodes])))


# ---------------------------------------------------------------------------
# Differentiable PyTorch Execution Module (100% CUDA-Graph & BF16 safe!)
# ---------------------------------------------------------------------------
def _apply_prim(op: str, a: torch.Tensor, b: torch.Tensor | None, alpha: torch.Tensor, lerp_w: torch.Tensor) -> torch.Tensor:
    if op == "ident":
        return a
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "sq":
        c = a.clamp(-4.0, 4.0)
        return c * c
    if op == "tanh":
        return torch.tanh(a)
    if op == "sigmoid":
        return torch.sigmoid(a)
    if op == "silu":
        return F.silu(a)
    if op == "sin":
        return torch.sin(a.clamp(-12.0, 12.0))
    if op == "cos":
        return torch.cos(a.clamp(-12.0, 12.0))
    if op == "l2norm":
        rms = torch.sqrt(a.float().pow(2).mean(dim=-1, keepdim=True) + 1e-4).to(a.dtype)
        return a / rms
    if op == "roll1":
        return torch.roll(a, shifts=1, dims=-1)
    if op == "swap_half":
        half = a.shape[-1] // 2
        return torch.cat((a[..., half:], a[..., :half]), dim=-1)
    if op == "grp_mean":
        D = a.shape[-1]
        g = 64 if (D % 64 == 0) else max(1, D // 4)
        ng = D // g
        return a.view(*a.shape[:-1], ng, g).mean(dim=-1, keepdim=True).expand(*a.shape[:-1], ng, g).reshape_as(a)
    if op == "grp_inh":
        # Competitive lateral inhibition across 64-dim groups (winner-take-all gate in [0, 2])
        D = a.shape[-1]
        g = 64 if (D % 64 == 0) else max(1, D // 4)
        ng = D // g
        x = a.view(*a.shape[:-1], ng, g)
        w = torch.softmax(x.float() * 2.0, dim=-1).to(a.dtype) * float(g)
        return w.reshape_as(a)

    # Binary ops
    assert b is not None
    if op == "add":
        return a + alpha * b
    if op == "sub":
        return a - alpha * b
    if op == "mul":
        return a * b
    if op == "safe_div":
        return a / (1.0 + b.clamp(-6.0, 6.0).pow(2))
    if op == "min":
        return torch.minimum(a, b)
    if op == "max":
        return torch.maximum(a, b)
    if op == "lerp":
        g = torch.sigmoid(lerp_w)
        return a + g * (b - a)
    if op == "einstein":
        ac = a.float().clamp(-2.95, 2.95)
        bc = b.float().clamp(-2.95, 2.95)
        return ((ac + bc) / (1.0 + (ac * bc).clamp(-8.0, 8.0) / 9.0)).to(a.dtype)
    if op == "complex_mul":
        # Adjacent pairs (2i, 2i+1) as complex numbers (ar + i*ai) * (br + i*bi)
        ar, ai = a[..., 0::2], a[..., 1::2]
        br, bi = b[..., 0::2], b[..., 1::2]
        rr = ar * br - ai * bi
        ri = ar * bi + ai * br
        return torch.stack((rr, ri), dim=-1).reshape_as(a)
    if op == "dot_proj":
        # Group-wise directional projection: (<a, b> / (||b||^2 + 1e-3)) * b
        D = a.shape[-1]
        g = 16 if (D % 16 == 0) else (8 if (D % 8 == 0) else D)
        ng = D // g
        ag = a.view(*a.shape[:-1], ng, g)
        bg = b.view(*b.shape[:-1], ng, g)
        denom = bg.float().pow(2).sum(dim=-1, keepdim=True).add(1e-3)
        proj = (ag.float() * bg.float()).sum(dim=-1, keepdim=True) / denom
        return (proj.to(a.dtype) * bg).reshape_as(a)
    return a


class DifferentiableExprGraph(nn.Module):
    """Executes an evolved primitive DAG over [B, D] tensors with learned per-node scalars."""

    def __init__(self, n_inputs: int, raw_nodes: list):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.nodes: tuple[ExprNode, ...] = prune_dead_nodes(self.n_inputs, deserialize_expr(self.n_inputs, raw_nodes))
        n = len(self.nodes)
        self.alphas = nn.Parameter(torch.ones(n))
        self.lerp_ws = nn.Parameter(torch.zeros(n))
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        regs: list[torch.Tensor] = list(inputs)
        for i, nd in enumerate(self.nodes):
            a = regs[nd.a]
            b = regs[nd.b] if nd.op in BINARY_OPS else None
            val = _apply_prim(nd.op, a, b, self.alphas[i], self.lerp_ws[i])
            # Soft smooth clamp to keep arbitrary evolved chains numerically bounded in BF16!
            val = 6.0 * torch.tanh(val / 6.0)
            regs.append(val)
        return self.out_scale * regs[-1]
