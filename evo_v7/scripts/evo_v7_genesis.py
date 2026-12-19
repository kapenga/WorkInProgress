"""HilbertDelta Evolution v7 — Neural Genesis (True Zero-Template Temporal Computational Graphs).

ZERO architectural templates. ZERO built-in memory banks. ZERO built-in readers/writers.
ZERO mandatory recurrence. ZERO HilbertDelta smuggling.

An organism is purely:
  1. External interface: Node 0 (INPUT token embedding) and Node N-1 (OUTPUT logits head).
  2. Internal computational nodes (1..N-2): independent dimension, raw math/neural op, optional bound.
  3. Directed temporal edges (src -> dst, delay, edge_type):
       - delay = 0: instantaneous (strictly src < dst -> guaranteed within-step DAG)
       - delay = 1: previous timestep t-1 (allowed anywhere: self-loops, backward feedback, cross-links)
       - delay in {2, 3, 4, 8}: older history tap t-k (honestly charged k * dim_src state floats!)

Automatic Exact FIR / IIR Compiler:
  - Acyclic / feedforward / finite-delay (FIR) subgraphs compile to 100% parallel [B, T, d] ops
    with ZERO sequential time loop!
  - Only nodes inside or bridging directed cycles (IIR true recurrence) execute inside `for t in range(T)`.
  - Exact streaming compatibility via `init_state` / `return_final_state` across ALL graphs.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 64
MAX_STATE_V7 = 4096
MAX_PARAMS_V7 = 25_000_000
MAX_NODES_V7 = 20

NODE_DIMS_V7: tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
DELAY_CHOICES_V7: tuple[int, ...] = (0, 1, 2, 3, 4, 8)
EDGE_TYPES_V7: tuple[str, ...] = ("direct", "scale", "linear")
NODE_BOUNDS_V7: tuple[str, ...] = ("none", "rmsnorm", "tanh_clamp")

MULTI_INPUT_OPS_V7: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "complex_mul",
    "einstein",
    "safe_div",
    "dot_proj",
    "min",
    "max",
    "concat_proj",
    "bilinear",
)

UNARY_OPS_V7: tuple[str, ...] = (
    "linear",
    "tanh",
    "silu",
    "relu",
    "sigmoid",
    "softsign",
    "sin",
    "cos",
    "abs",
    "sq",
    "rmsnorm",
    "softmax_grp",
    "roll1",
    "swap_half",
)

ALL_OPS_V7: tuple[str, ...] = MULTI_INPUT_OPS_V7 + UNARY_OPS_V7

ANATOMY_CLASSES_V7: tuple[str, ...] = (
    "pure_feedforward",
    "finite_delay_fir",
    "single_hub_recurrent",
    "dual_hub_recurrent",
    "multi_hub_recurrent",
    "tangled_feedback",
)


def _snap_dim(d: int, lo: int = 64, hi: int = 1024) -> int:
    c = max(lo, min(hi, int(d)))
    return min(NODE_DIMS_V7, key=lambda v: abs(v - c))


@dataclass(frozen=True)
class NodeGene:
    dim: int = 128
    op: str = "tanh"       # "input" for node 0, "output" for node N-1, else in ALL_OPS_V7
    bound: str = "none"    # none | rmsnorm | tanh_clamp

    def to_dict(self) -> dict:
        return {"dim": int(self.dim), "op": str(self.op), "bound": str(self.bound)}

    @classmethod
    def from_dict(cls, d: dict) -> "NodeGene":
        return cls(
            dim=int(d.get("dim", 128)),
            op=str(d.get("op", "tanh")),
            bound=str(d.get("bound", "none")),
        )


@dataclass(frozen=True)
class EdgeGene:
    src: int
    dst: int
    delay: int = 0         # 0 (same step, src < dst), 1 (t-1), or k in {2,3,4,8}
    etype: str = "direct"  # direct | scale | linear

    def to_dict(self) -> dict:
        return {"src": int(self.src), "dst": int(self.dst), "delay": int(self.delay), "etype": str(self.etype)}

    @classmethod
    def from_dict(cls, d: dict) -> "EdgeGene":
        return cls(
            src=int(d["src"]),
            dst=int(d["dst"]),
            delay=int(d.get("delay", 0)),
            etype=str(d.get("etype", "direct")),
        )


def _tarjan_sccs(n: int, adj: dict[int, list[int]]) -> list[list[int]]:
    index_counter = [0]
    stack: list[int] = []
    on_stack = [False] * n
    indices = [-1] * n
    lowlink = [0] * n
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj.get(v, ()):
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def _bfs(starts: set[int], adj: dict[int, list[int]]) -> set[int]:
    vis = set(starts)
    q = deque(starts)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in vis:
                vis.add(v)
                q.append(v)
    return vis


def _topo_sort_subset(nodes: set[int], edges: list[EdgeGene]) -> list[int]:
    """Topological sort of an acyclic node subset over ALL internal edges (including delay >= 1)."""
    indeg = {u: 0 for u in nodes}
    adj: dict[int, list[int]] = defaultdict(list)
    for e in edges:
        if e.src in nodes and e.dst in nodes:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
    q = deque(sorted(u for u, d in indeg.items() if d == 0))
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        # Safety fallback (should never happen because CORE absorbed all cycles!)
        return sorted(nodes)
    return order


@dataclass(frozen=True)
class GenesisGraphV7:
    """Pure, template-free temporal computational graph."""
    nodes: tuple[NodeGene, ...]
    edges: tuple[EdgeGene, ...]

    def __post_init__(self) -> None:
        raw_nodes = list(self.nodes)[:MAX_NODES_V7]
        if len(raw_nodes) < 2:
            raw_nodes = [NodeGene(128, "input", "none"), NodeGene(128, "output", "rmsnorm")]

        # Enforce strictly minimal external interface (Node 0 = input, Node N-1 = output)
        N = len(raw_nodes)
        clean_nodes: list[NodeGene] = []
        for i, nd in enumerate(raw_nodes):
            if i == 0:
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 256), "input", "none"))
            elif i == N - 1:
                b = nd.bound if nd.bound in ("none", "rmsnorm") else "rmsnorm"
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 512), "output", b))
            else:
                op = nd.op if nd.op in ALL_OPS_V7 else "tanh"
                b = nd.bound if nd.bound in NODE_BOUNDS_V7 else "none"
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 1024), op, b))

        # Clean edges: valid endpoints, no edges targeting INPUT(0) or leaving OUTPUT(N-1),
        # strict DAG rule (src < dst) for delay == 0, deduplicate (src, dst, delay)!
        seen_e: set[tuple[int, int, int]] = set()
        clean_edges: list[EdgeGene] = []
        for e in self.edges:
            s, d = int(e.src), int(e.dst)
            if s < 0 or s >= N - 1 or d <= 0 or d >= N:
                continue
            dl = int(e.delay)
            if dl not in DELAY_CHOICES_V7:
                dl = min(DELAY_CHOICES_V7, key=lambda v: abs(v - dl))
            if dl == 0 and s >= d:
                # Delay 0 cannot form backward/self edge; skip cleanly (never force delay=1 silently!)
                continue
            et = e.etype if e.etype in EDGE_TYPES_V7 else "direct"
            key = (s, d, dl)
            if key in seen_e:
                continue
            seen_e.add(key)
            clean_edges.append(EdgeGene(s, d, dl, et))

        # Sort edges canonically by (dst, delay, src)
        clean_edges.sort(key=lambda x: (x.dst, x.delay, x.src))

        # Prune dead nodes that aren't on any INPUT -> OUTPUT path (preserving canonical compactness!)
        fwd: dict[int, list[int]] = defaultdict(list)
        bwd: dict[int, list[int]] = defaultdict(list)
        for e in clean_edges:
            fwd[e.src].append(e.dst)
            bwd[e.dst].append(e.src)
        reach_in = _bfs({0}, fwd)
        reach_out = _bfs({N - 1}, bwd)
        live = sorted(reach_in & reach_out)

        if 0 in live and (N - 1) in live:
            remap = {old: new for new, old in enumerate(live)}
            pruned_nodes = [clean_nodes[old] for old in live]
            pruned_edges = [
                EdgeGene(remap[e.src], remap[e.dst], e.delay, e.etype)
                for e in clean_edges
                if e.src in remap and e.dst in remap
            ]
            # Enforce max persistent state <= MAX_STATE_V7 by shrinking largest delayed nodes if needed
            while True:
                max_d: dict[int, int] = defaultdict(int)
                for e in pruned_edges:
                    if e.delay >= 1:
                        max_d[e.src] = max(max_d[e.src], e.delay)
                tot_s = sum(max_d[u] * pruned_nodes[u].dim for u in max_d)
                if tot_s <= MAX_STATE_V7 or not max_d:
                    break
                # Shrink the biggest state-consuming delayed node (or shorten its max delay)
                worst_u = max(max_d.keys(), key=lambda u: max_d[u] * pruned_nodes[u].dim)
                if pruned_nodes[worst_u].dim > 64:
                    nd = pruned_nodes[worst_u]
                    pruned_nodes[worst_u] = NodeGene(_snap_dim(nd.dim // 2, 64, 1024), nd.op, nd.bound)
                else:
                    # Halve largest delay on worst_u
                    md = max_d[worst_u]
                    if md <= 1:
                        break
                    new_dl = max(1, md // 2)
                    new_pe = []
                    seen2: set[tuple[int, int, int]] = set()
                    for e in pruned_edges:
                        dl2 = new_dl if (e.src == worst_u and e.delay == md) else e.delay
                        k2 = (e.src, e.dst, dl2)
                        if k2 not in seen2:
                            seen2.add(k2)
                            new_pe.append(EdgeGene(e.src, e.dst, dl2, e.etype))
                    pruned_edges = new_pe
            pruned_edges.sort(key=lambda x: (x.dst, x.delay, x.src))
            object.__setattr__(self, "nodes", tuple(pruned_nodes))
            object.__setattr__(self, "edges", tuple(pruned_edges))
        else:
            # Disconnected dead graph (kept cleanly so caller can reject in < 0.1ms!)
            object.__setattr__(self, "nodes", tuple(clean_nodes))
            object.__setattr__(self, "edges", tuple(clean_edges))

    @property
    def is_connected(self) -> bool:
        N = len(self.nodes)
        if N < 2 or not self.edges:
            return False
        fwd: dict[int, list[int]] = defaultdict(list)
        for e in self.edges:
            fwd[e.src].append(e.dst)
        return (N - 1) in _bfs({0}, fwd)

    @property
    def delayed_node_max_delay(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for e in self.edges:
            if e.delay >= 1:
                out[e.src] = max(out.get(e.src, 0), e.delay)
        return out

    @property
    def total_state_floats(self) -> int:
        md = self.delayed_node_max_delay
        return int(sum(d * self.nodes[u].dim for u, d in md.items()))

    @property
    def recur_iters(self) -> int:
        return 1

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GenesisGraphV7":
        return cls(
            nodes=tuple(NodeGene.from_dict(x) for x in d.get("nodes", [])),
            edges=tuple(EdgeGene.from_dict(x) for x in d.get("edges", [])),
        )

    @property
    def canonical_key(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
        an = analyze_anatomy_v7(self)
        cls_tag = an["anatomy_class"][:7]
        return f"G7_{cls_tag}_N{len(self.nodes)}_E{len(self.edges)}_S{self.total_state_floats}_{h}"


def partition_graph_v7(g: GenesisGraphV7) -> dict:
    """Exact FIR / IIR partition into PRE_PARALLEL, RECURRENT_CORE, and POST_PARALLEL zones!"""
    N = len(g.nodes)
    fwd: dict[int, list[int]] = defaultdict(list)
    bwd: dict[int, list[int]] = defaultdict(list)
    self_loops: set[int] = set()
    for e in g.edges:
        fwd[e.src].append(e.dst)
        bwd[e.dst].append(e.src)
        if e.src == e.dst and e.delay >= 1:
            self_loops.add(e.src)

    sccs = _tarjan_sccs(N, fwd)
    cycle_nodes: set[int] = set(self_loops)
    for comp in sccs:
        if len(comp) > 1:
            cycle_nodes.update(comp)

    if not cycle_nodes:
        # 100% ACYCLIC (Pure feedforward OR finite-horizon FIR delay line): ZERO time loop!
        pre_set = set(range(1, N))
        pre_order = _topo_sort_subset(pre_set, list(g.edges))
        return {
            "cycle_nodes": set(),
            "pre_order": pre_order,
            "core_order": [],
            "post_order": [],
        }

    reach_from_cyc = _bfs(cycle_nodes, fwd)
    reach_to_cyc = _bfs(cycle_nodes, bwd)
    core_set = (reach_from_cyc & reach_to_cyc) - {0, N - 1}
    # Core executes in ascending node index (valid topological order for all delay == 0 edges!)
    core_order = sorted(core_set)

    # Nodes outside CORE reachable from CORE go to POST_PARALLEL; all others go to PRE_PARALLEL!
    post_set = (_bfs(core_set, fwd) - core_set) - {0}
    pre_set = set(range(1, N)) - core_set - post_set

    pre_order = _topo_sort_subset(pre_set, list(g.edges))
    post_order = _topo_sort_subset(post_set, list(g.edges))
    return {
        "cycle_nodes": cycle_nodes,
        "pre_order": pre_order,
        "core_order": core_order,
        "post_order": post_order,
    }


def analyze_anatomy_v7(g: GenesisGraphV7) -> dict:
    """Automatic unbiased structural anatomy & emergent-motif detector (for scientific tracking!)."""
    part = partition_graph_v7(g)
    cyc = part["cycle_nodes"]
    md = g.delayed_node_max_delay
    tot_state = g.total_state_floats
    delayed_edges = [e for e in g.edges if e.delay >= 1]
    backward_delayed = [e for e in delayed_edges if e.src > e.dst]
    recurrent_delayed_nodes = sorted(u for u in md.keys() if u in cyc)
    n_rec_hubs = len(recurrent_delayed_nodes)

    if not delayed_edges:
        acls = "pure_feedforward"
    elif not cyc:
        acls = "finite_delay_fir"
    elif backward_delayed:
        acls = "tangled_feedback"
    elif n_rec_hubs <= 1:
        acls = "single_hub_recurrent"
    elif n_rec_hubs == 2:
        acls = "dual_hub_recurrent"
    else:
        acls = "multi_hub_recurrent"

    # State concentration: fraction of persistent floats in the single largest state node (1.0 = single central vector!)
    if tot_state > 0 and md:
        largest_node_state = max(d * g.nodes[u].dim for u, d in md.items())
        state_conc = float(largest_node_state) / float(tot_state)
    else:
        state_conc = 0.0

    # Check emergent Hilbert-like or Delta-like motifs PURELY from raw graph connectivity!
    mul_ops = {"mul", "complex_mul", "bilinear", "dot_proj"}
    has_mul_on_rec = any(
        (e.src in cyc) and (g.nodes[e.dst].op in mul_ops)
        for e in g.edges
    )
    has_sub_on_rec = any(
        (e.src in cyc) and (g.nodes[e.dst].op == "sub")
        for e in g.edges
    )
    has_direct_rec_to_out = any(
        (e.src in cyc) and (e.dst == len(g.nodes) - 1)
        for e in g.edges
    )
    max_delay = max((e.delay for e in g.edges), default=0)

    return {
        "anatomy_class": acls,
        "is_recurrent": bool(len(cyc) > 0),
        "n_nodes": len(g.nodes),
        "n_edges": len(g.edges),
        "n_delayed_edges": len(delayed_edges),
        "n_cycle_nodes": len(cyc),
        "n_recurrent_hubs": n_rec_hubs,
        "max_delay": int(max_delay),
        "state_concentration": round(state_conc, 4),
        "pre_parallel_nodes": len(part["pre_order"]),
        "core_nodes": len(part["core_order"]),
        "post_parallel_nodes": len(part["post_order"]),
        "has_mul_on_recurrent": bool(has_mul_on_rec),
        "has_sub_on_recurrent": bool(has_sub_on_rec),
        "has_direct_rec_to_out": bool(has_direct_rec_to_out),
        "has_parallel_sandwich": bool(len(part["pre_order"]) >= 1 and len(part["core_order"]) >= 1 and len(part["post_order"]) >= 2),
    }


def graph_diagram_v7(g: GenesisGraphV7, max_len: int = 110) -> str:
    """Compact human-readable circuit diagram of an arbitrary alien temporal graph."""
    part = partition_graph_v7(g)
    cyc = part["cycle_nodes"]
    # List internal nodes + delayed feedback arcs cleanly
    nd_strs = []
    for i, nd in enumerate(g.nodes):
        if i == 0:
            nd_strs.append(f"0:IN({nd.dim})")
        elif i == len(g.nodes) - 1:
            nd_strs.append(f"{i}:OUT({nd.dim})")
        else:
            btag = "" if nd.bound == "none" else ("~" if nd.bound == "rmsnorm" else "!")
            ctag = "*" if i in cyc else ""
            nd_strs.append(f"{i}:{nd.op[:4]}{btag}({nd.dim}){ctag}")
    d_edges = [f"{e.src}->{e.dst}[t-{e.delay}]" for e in g.edges if e.delay >= 1]
    d_txt = " | D:" + ",".join(d_edges[:5]) + ("..." if len(d_edges) > 5 else "") if d_edges else " | ACYCLIC"
    s = " ".join(nd_strs) + d_txt
    return s if len(s) <= max_len else (s[: max_len - 3] + "...")


# ---------------------------------------------------------------------------
# Differentiable PyTorch Execution Engine (CUDA-Graph Safe, Zero Templates!)
# ---------------------------------------------------------------------------
class RMSNormV7(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        return (y * self.w.float()).to(x.dtype)


class EdgeModuleV7(nn.Module):
    """Directed edge transform: direct (0-param if same dim), scale, or full linear."""

    def __init__(self, src_dim: int, dst_dim: int, etype: str):
        super().__init__()
        self.src_dim = src_dim
        self.dst_dim = dst_dim
        self.etype = etype
        self.proj = None
        self.scale = None

        if etype == "linear" or src_dim != dst_dim:
            self.proj = nn.Linear(src_dim, dst_dim, bias=(etype == "linear"))
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(max(1.0, float(src_dim))))
            if self.proj.bias is not None:
                nn.init.zeros_(self.proj.bias)
        elif etype == "scale":
            self.scale = nn.Parameter(torch.ones(dst_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.proj is not None:
            return self.proj(x)
        if self.scale is not None:
            return x * self.scale.to(x.dtype)
        return x


class NodeModuleV7(nn.Module):
    """Pure raw computational node with arbitrary incoming edges and optional stabilization."""

    def __init__(self, gene: NodeGene, in_edges: list[EdgeGene], all_nodes: tuple[NodeGene, ...]):
        super().__init__()
        self.gene = gene
        self.dim = gene.dim
        self.op = gene.op
        self.bound = gene.bound
        self.in_edges = list(in_edges)

        # Build edge adapters (except concat_proj, which takes raw unprojected inputs!)
        self.edge_mods = nn.ModuleList()
        self.concat_linear = None
        if self.op == "concat_proj":
            in_tot = sum(all_nodes[e.src].dim for e in self.in_edges)
            self.concat_linear = nn.Linear(max(1, in_tot), self.dim, bias=True)
            nn.init.normal_(self.concat_linear.weight, std=1.0 / math.sqrt(max(1.0, float(in_tot))))
            nn.init.zeros_(self.concat_linear.bias)
        else:
            for e in self.in_edges:
                self.edge_mods.append(EdgeModuleV7(all_nodes[e.src].dim, self.dim, e.etype))

        # Op-specific raw weights (strictly minimal!)
        self.lin = None
        self.bil_u = None
        self.bil_v = None
        self.op_norm = None
        self.bound_norm = None

        if self.op == "linear":
            self.lin = nn.Linear(self.dim, self.dim, bias=True)
            nn.init.normal_(self.lin.weight, std=1.0 / math.sqrt(float(self.dim)))
            nn.init.zeros_(self.lin.bias)
        elif self.op == "bilinear":
            r = min(128, self.dim)
            self.bil_u = nn.Linear(self.dim, r, bias=False)
            self.bil_v = nn.Linear(self.dim, r, bias=False)
            self.lin = nn.Linear(r, self.dim, bias=False)
            nn.init.normal_(self.lin.weight, std=0.05)
        elif self.op == "rmsnorm":
            self.op_norm = RMSNormV7(self.dim)

        if self.bound == "rmsnorm":
            self.bound_norm = RMSNormV7(self.dim)

    def _apply_raw_op(self, raw_inputs: list[torch.Tensor]) -> torch.Tensor:
        if self.op == "concat_proj":
            cat = torch.cat(raw_inputs, dim=-1) if len(raw_inputs) > 1 else raw_inputs[0]
            return self.concat_linear(cat)

        xs = [em(x) for em, x in zip(self.edge_mods, raw_inputs)]
        if self.op == "add" or self.op == "output":
            y = xs[0]
            for x in xs[1:]:
                y = y + x
            return y
        if self.op == "sub":
            if len(xs) == 1:
                return -xs[0]
            y = xs[0]
            for x in xs[1:]:
                y = y - x
            return y
        if self.op == "mul":
            y = xs[0]
            for x in xs[1:]:
                y = y * x
            return y
        if self.op == "complex_mul":
            if len(xs) == 1:
                ar, ai = xs[0][..., 0::2], xs[0][..., 1::2]
                return torch.stack((-ai, ar), dim=-1).reshape_as(xs[0])
            y = xs[0]
            for x in xs[1:]:
                ar, ai = y[..., 0::2], y[..., 1::2]
                br, bi = x[..., 0::2], x[..., 1::2]
                y = torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=-1).reshape_as(y)
            return y
        if self.op == "einstein":
            y = xs[0].float().clamp(-2.95, 2.95)
            for x in xs[1:]:
                xc = x.float().clamp(-2.95, 2.95)
                y = ((y + xc) / (1.0 + (y * xc).clamp(-8.0, 8.0) / 9.0)).clamp(-2.95, 2.95)
            return y.to(xs[0].dtype)
        if self.op == "safe_div":
            a = xs[0].float()
            b = xs[1].float() if len(xs) > 1 else a
            return (a / (1.0 + b.clamp(-8.0, 8.0).pow(2))).to(xs[0].dtype)
        if self.op == "dot_proj":
            a = xs[0].float()
            b = xs[1].float() if len(xs) > 1 else a
            g = 16 if (self.dim % 16 == 0) else self.dim
            ng = self.dim // g
            ag = a.view(*a.shape[:-1], ng, g)
            bg = b.view(*b.shape[:-1], ng, g)
            denom = bg.pow(2).sum(dim=-1, keepdim=True).add(0.25)
            proj = (ag * bg).sum(dim=-1, keepdim=True) / denom
            return (proj * bg).reshape_as(a).to(xs[0].dtype)
        if self.op == "min":
            y = xs[0]
            for x in xs[1:]:
                y = torch.minimum(y, x)
            return y
        if self.op == "max":
            y = xs[0]
            for x in xs[1:]:
                y = torch.maximum(y, x)
            return y
        if self.op == "bilinear":
            a = xs[0]
            b = xs[1] if len(xs) > 1 else a
            return self.lin(self.bil_u(a) * self.bil_v(b))

        # Unary ops act on the sum of incoming edges!
        z = xs[0]
        for x in xs[1:]:
            z = z + x

        if self.op == "linear":
            return self.lin(z)
        if self.op == "tanh":
            return torch.tanh(z)
        if self.op == "silu":
            return F.silu(z)
        if self.op == "relu":
            return F.relu(z)
        if self.op == "sigmoid":
            return torch.sigmoid(z)
        if self.op == "softsign":
            zf = z.float()
            return (zf / (1.0 + zf.abs())).to(z.dtype)
        if self.op == "sin":
            return torch.sin(z.clamp(-12.0, 12.0))
        if self.op == "cos":
            return torch.cos(z.clamp(-12.0, 12.0))
        if self.op == "abs":
            return (torch.sqrt(z.float().pow(2) + 1e-4) - 0.01).to(z.dtype)
        if self.op == "sq":
            return z.clamp(-4.0, 4.0).pow(2)
        if self.op == "rmsnorm":
            return self.op_norm(z)
        if self.op == "softmax_grp":
            g = 32 if (self.dim % 32 == 0) else self.dim
            ng = self.dim // g
            xg = z.view(*z.shape[:-1], ng, g)
            w = torch.softmax(xg.float(), dim=-1).to(z.dtype) * float(g)
            return w.reshape_as(z)
        if self.op == "roll1":
            return torch.roll(z, shifts=1, dims=-1)
        if self.op == "swap_half":
            h = self.dim // 2
            return torch.cat((z[..., h:], z[..., :h]), dim=-1)
        return z

    def forward(self, raw_inputs: list[torch.Tensor]) -> torch.Tensor:
        y = self._apply_raw_op(raw_inputs)
        if self.bound == "rmsnorm" and self.bound_norm is not None:
            y = self.bound_norm(y)
        elif self.bound == "tanh_clamp":
            y = 3.0 * torch.tanh(y / 3.0)
        return y


class CompiledGenesisV7(nn.Module):
    """Compiles ANY valid GenesisGraphV7 into an exact FIR/IIR CUDA-Graph-safe PyTorch module."""

    def __init__(self, g: GenesisGraphV7, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.genome = g
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.N = len(g.nodes)
        self.d_in = g.nodes[0].dim
        self.d_out = g.nodes[-1].dim
        self.total_state_floats = g.total_state_floats
        self.recur_iters = 1  # Compatibility attribute for Arena v5 evaluator

        part = partition_graph_v7(g)
        self.pre_order: list[int] = part["pre_order"]
        self.core_order: list[int] = part["core_order"]
        self.post_order: list[int] = part["post_order"]
        self.cycle_nodes: set[int] = part["cycle_nodes"]

        # Delayed state specs (ordered deterministically by node id!)
        self.delayed_nodes: list[int] = sorted(g.delayed_node_max_delay.keys())
        self.max_delay: dict[int, int] = dict(g.delayed_node_max_delay)
        self.state_slices: list[tuple[int, int, int]] = [
            (u, self.max_delay[u], g.nodes[u].dim) for u in self.delayed_nodes
        ]

        # Standard Arena-matched token input interface (strictly apples-to-apples with yardsticks!)
        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_in)
        bits = torch.tensor(
            [[1.0 if (i & (1 << b)) else -1.0 for b in range(5)] for i in range(32)],
            dtype=torch.float32,
        )
        self.register_buffer("signed_bits", bits, persistent=False)
        self.bit_proj = nn.Linear(5, self.d_in, bias=False)
        self.in_norm = RMSNormV7(self.d_in)

        # Build arbitrary computational nodes 1 .. N-1
        edges_by_dst: dict[int, list[EdgeGene]] = defaultdict(list)
        for e in g.edges:
            edges_by_dst[e.dst].append(e)
        self.in_edges_map: dict[int, list[EdgeGene]] = {i: edges_by_dst.get(i, []) for i in range(1, self.N)}

        self.node_mods = nn.ModuleDict()
        for i in range(1, self.N):
            self.node_mods[str(i)] = NodeModuleV7(g.nodes[i], self.in_edges_map[i], g.nodes)

        self.head = nn.Linear(self.d_out, vocab_size, bias=False)

    def _unpack_init_hist(self, init_state, B: int, device: torch.device, dt: torch.dtype) -> dict[int, torch.Tensor]:
        hist: dict[int, torch.Tensor] = {}
        if init_state is None or init_state[0] is None or not self.state_slices:
            for u, md, d in self.state_slices:
                hist[u] = torch.zeros((B, md, d), device=device, dtype=dt)
            return hist
        flat = init_state[0].to(dt)
        offset = 0
        for u, md, d in self.state_slices:
            sz = md * d
            hist[u] = flat[:, offset : offset + sz].view(B, md, d)
            offset += sz
        return hist

    def _shift_seq(self, seq: torch.Tensor, hist_u: torch.Tensor, delay: int) -> torch.Tensor:
        """Exact causal shift of [B, T, d] by `delay >= 1` using initial history [B, md, d]."""
        T = seq.shape[1]
        if delay >= T:
            return hist_u[:, -delay : -delay + T if (delay > T) else None, :]
        prefix = hist_u[:, -delay:, :]
        return torch.cat((prefix, seq[:, :-delay, :]), dim=1)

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

        if init_state is None:
            prev = torch.cat(
                [torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]],
                dim=1,
            )
        else:
            prev = tokens

        b_emb = F.normalize(self.bit_proj(self.signed_bits).float(), dim=-1, eps=1e-6)
        e_tab = torch.cat((b_emb, self.tok_emb.weight.float()[32:]), dim=0)
        init_hist = self._unpack_init_hist(init_state, B, device, dt)

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            seq_vals: dict[int, torch.Tensor] = {}
            seq_vals[0] = self.in_norm(F.embedding(prev, e_tab).to(dt))

            # 1. PRE-PARALLEL ZONE (100% batched [B, T, d], ZERO time loop!)
            for u in self.pre_order:
                raw_ins = []
                for e in self.in_edges_map[u]:
                    if e.delay == 0:
                        raw_ins.append(seq_vals[e.src])
                    else:
                        raw_ins.append(self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay))
                seq_vals[u] = self.node_mods[str(u)](raw_ins)

            # 2. RECURRENT CORE ZONE (ONLY runs when genuine cycles exist!)
            if self.core_order:
                # Ring buffers stored as Python lists of [B, d] tensors (zero in-place mutation -> CUDA-Graph safe!)
                ring: dict[int, list[torch.Tensor]] = {}
                for u in self.delayed_nodes:
                    if u in self.core_order:
                        md = self.max_delay[u]
                        # ring[u][-1] = t-1, ring[u][-k] = t-k
                        ring[u] = [init_hist[u][:, i, :] for i in range(md)]
                # Pre-slice any PRE_PARALLEL tensors referenced by CORE edges (including delayed PRE->CORE!)
                pre_delayed_cache: dict[tuple[int, int], torch.Tensor] = {}
                for u in self.core_order:
                    for e in self.in_edges_map[u]:
                        if e.src not in self.core_order and e.delay >= 1:
                            key = (e.src, e.delay)
                            if key not in pre_delayed_cache:
                                pre_delayed_cache[key] = self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay)

                core_out_lists: dict[int, list[torch.Tensor]] = {u: [] for u in self.core_order}
                for t in range(T):
                    cur_t: dict[int, torch.Tensor] = {}
                    for u in self.core_order:
                        raw_ins = []
                        for e in self.in_edges_map[u]:
                            if e.delay == 0:
                                raw_ins.append(cur_t[e.src] if e.src in cur_t else seq_vals[e.src][:, t, :])
                            else:
                                if e.src in ring:
                                    raw_ins.append(ring[e.src][-e.delay])
                                else:
                                    raw_ins.append(pre_delayed_cache[(e.src, e.delay)][:, t, :])
                        val_u = self.node_mods[str(u)](raw_ins)
                        cur_t[u] = val_u
                        core_out_lists[u].append(val_u)
                    # Advance ring buffers after computing all core nodes at timestep t!
                    for u in ring:
                        ring[u].append(cur_t[u])
                        if len(ring[u]) > self.max_delay[u]:
                            ring[u].pop(0)

                for u in self.core_order:
                    seq_vals[u] = torch.stack(core_out_lists[u], dim=1)

            # 3. POST-PARALLEL ZONE (100% batched [B, T, d], ZERO time loop!)
            for u in self.post_order:
                raw_ins = []
                for e in self.in_edges_map[u]:
                    if e.delay == 0:
                        raw_ins.append(seq_vals[e.src])
                    else:
                        raw_ins.append(self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay))
                seq_vals[u] = self.node_mods[str(u)](raw_ins)

            logits = self.head(seq_vals[self.N - 1])

        logits_f = logits.float()

        final_flat = None
        if return_final_state:
            if self.state_slices:
                parts = []
                for u, md, d in self.state_slices:
                    combined = torch.cat((init_hist[u], seq_vals[u]), dim=1)[:, -md:, :]
                    parts.append(combined.reshape(B, md * d))
                final_flat = torch.cat(parts, dim=-1)
            else:
                final_flat = torch.zeros((B, 0), device=device, dtype=dt)

        if return_diag:
            max_abs = torch.zeros((), device=device, dtype=torch.float32)
            for u in self.delayed_nodes:
                max_abs = torch.maximum(max_abs, seq_vals[u].float().abs().max())
            # Also track peak internal activation across all live nodes for pure feedforward stability!
            max_act = torch.zeros((), device=device, dtype=torch.float32)
            for u in range(1, self.N):
                max_act = torch.maximum(max_act, seq_vals[u].float().abs().max())
            diag = {
                "max_abs_psi": max_abs,
                "max_abs_act": max_act,
                "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
                "saturation_frac": torch.zeros((), device=device, dtype=torch.float32),
                "bank_update_rms": torch.zeros((1,), device=device, dtype=torch.float32),
            }
            if return_final_state:
                return logits_f, (final_flat, None), diag
            return logits_f, diag

        if return_final_state:
            return logits_f, (final_flat, None)
        return logits_f


def build_model_v7(g: GenesisGraphV7, seed: int, device: torch.device) -> CompiledGenesisV7:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return CompiledGenesisV7(g).to(device)


# ---------------------------------------------------------------------------
# 100% Zero-Prior Random Alien Graph Sampler (NO Templates, NO Forced Recurrence!)
# ---------------------------------------------------------------------------
def sample_random_genesis_v7(rng: random.Random, max_state: int = 2048) -> GenesisGraphV7:
    """Samples a completely arbitrary directed temporal graph from raw nodes, edges, and delays.
    Can produce pure feedforward MLPs, FIR delay lines, 1-hub loops, multi-hub loops, or tangled aliens!"""
    for _attempt in range(30):
        n_internal = rng.randint(3, 12)
        N = n_internal + 2  # 0=INPUT, 1..n_internal, N-1=OUTPUT
        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))

        nodes = [NodeGene(d_in, "input", "none")]
        for _ in range(n_internal):
            dim = rng.choice((64, 96, 128, 192, 256, 384, 512))
            op = rng.choice(ALL_OPS_V7)
            # 50% unstabilized ("none"), 25% rmsnorm, 25% tanh_clamp — evolution must discover bounds if needed!
            bound = rng.choice(("none", "none", "rmsnorm", "tanh_clamp"))
            nodes.append(NodeGene(dim, op, bound))
        nodes.append(NodeGene(d_out, "output", rng.choice(("none", "rmsnorm"))))

        # Sample an unbiased random density & delay regime (including ~15% pure feedforward / zero-delay!)
        p_delay = rng.choice((0.0, 0.15, 0.25, 0.35, 0.50))
        edges: list[EdgeGene] = []
        # Draw random directed edges across all pairs
        n_edges = rng.randint(N, min(32, N * 3))
        for _ in range(n_edges):
            if rng.random() < p_delay:
                src = rng.randint(0, N - 2)
                dst = rng.randint(1, N - 1)
                delay = rng.choice((1, 1, 1, 2, 3, 4, 8))
            else:
                src = rng.randint(0, N - 2)
                dst = rng.randint(src + 1, N - 1)
                delay = 0
            etype = rng.choice(EDGE_TYPES_V7)
            edges.append(EdgeGene(src, dst, delay, etype))

        # Guarantee at least one random spanning wire from 0 -> ... -> N-1 so we don't spin forever on empty graphs
        if not GenesisGraphV7(tuple(nodes), tuple(edges)).is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_internal))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                dl = 0 if rng.random() < 0.85 else rng.choice((1, 2))
                edges.append(EdgeGene(a, b, dl, rng.choice(EDGE_TYPES_V7)))

        g = GenesisGraphV7(tuple(nodes), tuple(edges))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            return g

    # Minimal fallback (still completely unbiased random 3-node graph)
    return GenesisGraphV7(
        nodes=(NodeGene(128, "input", "none"), NodeGene(128, rng.choice(ALL_OPS_V7), "none"), NodeGene(128, "output", "rmsnorm")),
        edges=(EdgeGene(0, 1, 0, "linear"), EdgeGene(1, 2, 0, "linear")),
    )


# ---------------------------------------------------------------------------
# NEAT-Style Structural Graph Mutations & Subgraph Crossover (Stage B!)
# ---------------------------------------------------------------------------
def mutate_genesis_v7(parent: GenesisGraphV7, rng: random.Random, n_muts: int = 1, max_state: int = 4096) -> GenesisGraphV7:
    """Open structural mutations: add/del node, add/del edge, mutate delay/op/dim/bound/etype!"""
    cur = parent
    for _ in range(n_muts):
        nodes = list(cur.nodes)
        edges = list(cur.edges)
        N = len(nodes)
        mtype = rng.choice((
            "add_edge",
            "del_edge",
            "mutate_delay",
            "mutate_etype",
            "mutate_op",
            "mutate_dim",
            "mutate_bound",
            "add_node",
            "del_node",
        ))

        if mtype == "add_edge" and N >= 2:
            if rng.random() < 0.55:
                s = rng.randint(0, N - 2)
                d = rng.randint(s + 1, N - 1)
                dl = 0
            else:
                s = rng.randint(0, N - 2)
                d = rng.randint(1, N - 1)
                dl = rng.choice((1, 1, 1, 2, 3, 4, 8))
            edges.append(EdgeGene(s, d, dl, rng.choice(EDGE_TYPES_V7)))

        elif mtype == "del_edge" and len(edges) > 2:
            idx = rng.randrange(len(edges))
            cand_e = edges[:idx] + edges[idx + 1 :]
            if GenesisGraphV7(tuple(nodes), tuple(cand_e)).is_connected:
                edges = cand_e

        elif mtype == "mutate_delay" and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            opts = [d for d in DELAY_CHOICES_V7 if (d > 0 or e.src < e.dst) and d != e.delay]
            if opts:
                edges[idx] = EdgeGene(e.src, e.dst, rng.choice(opts), e.etype)

        elif mtype == "mutate_etype" and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            edges[idx] = EdgeGene(e.src, e.dst, e.delay, rng.choice(EDGE_TYPES_V7))

        elif mtype == "mutate_op" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGene(nd.dim, rng.choice(ALL_OPS_V7), nd.bound)

        elif mtype == "mutate_dim" and N >= 2:
            idx = rng.randint(0, N - 1)
            nd = nodes[idx]
            if idx == 0:
                new_d = rng.choice((64, 96, 128, 192, 256))
            elif idx == N - 1:
                new_d = rng.choice((64, 96, 128, 192, 256, 384, 512))
            else:
                cur_i = NODE_DIMS_V7.index(_snap_dim(nd.dim))
                step = rng.choice((-2, -1, 1, 2))
                new_d = NODE_DIMS_V7[max(0, min(len(NODE_DIMS_V7) - 1, cur_i + step))]
            nodes[idx] = NodeGene(new_d, nd.op, nd.bound)

        elif mtype == "mutate_bound" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGene(nd.dim, nd.op, rng.choice(NODE_BOUNDS_V7))

        elif mtype == "add_node" and N < MAX_NODES_V7 and edges:
            # Split an existing edge (s -> d, dl) by inserting a new node at position ins!
            idx = rng.randrange(len(edges))
            e = edges[idx]
            ins = rng.randint(1, N - 1) if e.delay > 0 else rng.randint(e.src + 1, e.dst)
            new_nd = NodeGene(rng.choice((64, 96, 128, 192, 256, 384, 512)), rng.choice(ALL_OPS_V7), rng.choice(NODE_BOUNDS_V7))
            nodes.insert(ins, new_nd)
            # Shift indices >= ins
            shifted: list[EdgeGene] = []
            for j, ej in enumerate(edges):
                s2 = ej.src + (1 if ej.src >= ins else 0)
                d2 = ej.dst + (1 if ej.dst >= ins else 0)
                if j == idx:
                    # Replace split edge with s2 -> ins -> d2 (preserving total delay!)
                    dl1 = e.delay if (s2 >= ins) else 0
                    dl2 = e.delay if (dl1 == 0 and (d2 <= ins or e.delay > 0)) else 0
                    if dl1 == 0 and s2 >= ins:
                        dl1 = 1
                    if dl2 == 0 and ins >= d2:
                        dl2 = 1
                    shifted.append(EdgeGene(s2, ins, dl1, e.etype))
                    shifted.append(EdgeGene(ins, d2, dl2, rng.choice(EDGE_TYPES_V7)))
                else:
                    shifted.append(EdgeGene(s2, d2, ej.delay, ej.etype))
            edges = shifted

        elif mtype == "del_node" and N > 3:
            rm = rng.randint(1, N - 2)
            ins_e = [e for e in edges if e.dst == rm and e.src != rm]
            outs_e = [e for e in edges if e.src == rm and e.dst != rm]
            rem_e = [e for e in edges if e.src != rm and e.dst != rm]
            # Bypass rm with direct connections from its predecessors to its successors
            for ie in ins_e[:3]:
                for oe in outs_e[:3]:
                    s, d = ie.src, oe.dst
                    dl = max(ie.delay, oe.delay)
                    if dl == 0 and s >= d:
                        dl = 1
                    rem_e.append(EdgeGene(s, d, dl, ie.etype))
            new_nodes = nodes[:rm] + nodes[rm + 1 :]
            new_edges = [
                EdgeGene(e.src - (1 if e.src > rm else 0), e.dst - (1 if e.dst > rm else 0), e.delay, e.etype)
                for e in rem_e
            ]
            if GenesisGraphV7(tuple(new_nodes), tuple(new_edges)).is_connected:
                nodes, edges = new_nodes, new_edges

        cand = GenesisGraphV7(tuple(nodes), tuple(edges))
        if cand.is_connected and cand.total_state_floats <= max_state:
            cur = cand
    return cur


def crossover_genesis_v7(pa: GenesisGraphV7, pb: GenesisGraphV7, rng: random.Random, max_state: int = 4096) -> GenesisGraphV7:
    """Subgraph splice: take prefix subgraph from Parent A and suffix subgraph from Parent B with bridge edges!"""
    na, nb = len(pa.nodes), len(pb.nodes)
    cut_a = rng.randint(1, max(1, na - 1))
    cut_b = rng.randint(1, max(1, nb - 1))

    left_nodes = list(pa.nodes[:cut_a])
    right_nodes = list(pb.nodes[cut_b:])
    if len(left_nodes) + len(right_nodes) > MAX_NODES_V7:
        keep_r = max(1, MAX_NODES_V7 - len(left_nodes))
        cut_b = nb - keep_r
        right_nodes = list(pb.nodes[cut_b:])

    off = len(left_nodes)
    nodes = left_nodes + right_nodes
    N = len(nodes)

    edges: list[EdgeGene] = []
    # Preserve internal edges of Parent A's prefix
    for e in pa.edges:
        if e.src < cut_a and e.dst < cut_a:
            edges.append(e)
        elif e.src < cut_a and e.dst >= cut_a:
            # Reconnect dangling outgoing edge into Parent B's suffix!
            dst_new = min(N - 1, off + rng.randrange(len(right_nodes)))
            dl = e.delay if (e.delay > 0 or e.src < dst_new) else 1
            edges.append(EdgeGene(e.src, dst_new, dl, e.etype))

    # Preserve internal edges of Parent B's suffix
    for e in pb.edges:
        if e.src >= cut_b and e.dst >= cut_b:
            edges.append(EdgeGene(off + (e.src - cut_b), off + (e.dst - cut_b), e.delay, e.etype))
        elif e.src < cut_b and e.dst >= cut_b:
            src_new = rng.randrange(len(left_nodes))
            dst_new = off + (e.dst - cut_b)
            dl = e.delay if (e.delay > 0 or src_new < dst_new) else 1
            edges.append(EdgeGene(src_new, dst_new, dl, e.etype))

    # Ensure at least one forward bridge
    if off < N:
        edges.append(EdgeGene(off - 1, off, 0, rng.choice(EDGE_TYPES_V7)))

    child = GenesisGraphV7(tuple(nodes), tuple(edges))
    if child.is_connected and child.total_state_floats <= max_state:
        return child
    return mutate_genesis_v7(pa, rng, n_muts=2, max_state=max_state)
