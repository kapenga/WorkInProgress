"""HilbertDelta Evolution v7 — Neural Genesis v2 (True Zero-Template Temporal Computational Graphs).

ZERO architectural templates. ZERO built-in memory banks. ZERO built-in readers/writers.
ZERO mandatory recurrence. ZERO HilbertDelta smuggling.

Incorporates all scientific audit fixes from Astra's review:
  1. Explicit ordered operand ports (`port in {0, 1}`) + strict arity enforcement for binary ops
     (`safe_div`, `dot_proj`, `bilinear`) BEFORE reachability pruning, cycle detection, hashing & compilation
     -> ZERO ignored operands, ZERO imaginary memory!
  2. Canonicalizes inactive edge/node aliases (unequal-width `scale`->`direct`, `concat_proj` `etype`->`direct`,
     order-invariant `port`->`0`, non-delayed `init_mode`->`zeros`) BEFORE deduplication!
  3. Evolvable initial state (`zeros | ones | rand_small | learned_vec | learned_scalar`) per delayed source node,
     unlocking multiplicative memory (`Psi_t = x_t * Psi_{t-1}`) and symmetry breaking!
  4. Honest separated anatomy metrics: persistent vector count, cyclic SCC count, multi-hop feedback flag,
     in-cycle vs readout-only multiplication/subtraction, and cyclic state concentration!
  5. Timing-preserving `add_node` / `del_node` mutations (delay-sum preservation) + `swap_ports` + `mutate_init`.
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
INIT_MODES_V7: tuple[str, ...] = ("zeros", "ones", "rand_small", "learned_vec", "learned_scalar")

# Strict 2-input binary ops (arity strictly enforced <= 2 with explicit ordered ports 0 & 1!)
BINARY_OPS_V7: tuple[str, ...] = ("safe_div", "dot_proj", "bilinear")
ORDERED_PORT_OPS_V7: tuple[str, ...] = ("sub", "safe_div", "dot_proj", "bilinear")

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

# Clean, non-overlapping anatomy classes defined strictly by actual persistent vector structure!
ANATOMY_CLASSES_V7: tuple[str, ...] = (
    "pure_feedforward",
    "finite_delay_fir",
    "single_vector_recurrent",
    "dual_vector_recurrent",
    "multi_vector_recurrent",
)


def _snap_dim(d: int, lo: int = 64, hi: int = 1024) -> int:
    c = max(lo, min(hi, int(d)))
    return min(NODE_DIMS_V7, key=lambda v: abs(v - c))


def _snap_delay(d: int) -> int:
    return min(DELAY_CHOICES_V7, key=lambda v: abs(v - int(d)))


@dataclass(frozen=True)
class NodeGene:
    dim: int = 128
    op: str = "tanh"          # "input" for node 0, "output" for node N-1, else in ALL_OPS_V7
    bound: str = "none"       # none | rmsnorm | tanh_clamp
    init_mode: str = "zeros"  # zeros | ones | rand_small | learned_vec | learned_scalar (for delayed sources)

    def to_dict(self) -> dict:
        return {
            "dim": int(self.dim),
            "op": str(self.op),
            "bound": str(self.bound),
            "init_mode": str(self.init_mode),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NodeGene":
        return cls(
            dim=int(d.get("dim", 128)),
            op=str(d.get("op", "tanh")),
            bound=str(d.get("bound", "none")),
            init_mode=str(d.get("init_mode", "zeros")),
        )


@dataclass(frozen=True)
class EdgeGene:
    src: int
    dst: int
    delay: int = 0         # 0 (same step, src < dst), 1 (t-1), or k in {2,3,4,8}
    etype: str = "direct"  # direct | scale | linear
    port: int = 0          # explicit operand slot (0 or 1 for ordered/binary ops; 0 otherwise)

    def to_dict(self) -> dict:
        return {
            "src": int(self.src),
            "dst": int(self.dst),
            "delay": int(self.delay),
            "etype": str(self.etype),
            "port": int(self.port),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EdgeGene":
        return cls(
            src=int(d["src"]),
            dst=int(d["dst"]),
            delay=int(d.get("delay", 0)),
            etype=str(d.get("etype", "direct")),
            port=int(d.get("port", 0)),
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
        return sorted(nodes)
    return order


def _enforce_arity_and_canonicalize(nodes: list[NodeGene], edges: list[EdgeGene]) -> list[EdgeGene]:
    """Enforce strict <=2 arity on binary ops with explicit operand ports AND canonicalize inactive aliases."""
    by_dst: dict[int, list[EdgeGene]] = defaultdict(list)
    for e in edges:
        dst_nd = nodes[e.dst]
        src_nd = nodes[e.src]
        # Canonicalize inactive edge adapters so equivalent circuits share one canonical_key!
        et = e.etype if e.etype in EDGE_TYPES_V7 else "direct"
        if dst_nd.op == "concat_proj":
            et = "direct"
        elif src_nd.dim != dst_nd.dim and et == "scale":
            et = "direct"
        pt = (1 if int(e.port) >= 1 else 0) if (dst_nd.op in ORDERED_PORT_OPS_V7) else 0
        by_dst[e.dst].append(EdgeGene(e.src, e.dst, e.delay, et, pt))

    out: list[EdgeGene] = []
    for dst in sorted(by_dst.keys()):
        elist = by_dst[dst]
        op = nodes[dst].op
        # Include explicit port in deduplication key for ordered operators (preserves distinct adapters on ports 0 & 1!)
        seen_k: set[tuple[int, int, int, int]] = set()
        dedup: list[EdgeGene] = []
        for e in elist:
            k = (e.src, e.dst, e.delay, e.port if op in ORDERED_PORT_OPS_V7 else 0)
            if k not in seen_k:
                seen_k.add(k)
                dedup.append(e)

        if op in BINARY_OPS_V7 and len(dedup) > 2:
            # Keep at most 1 edge in port 0 and 1 edge in port 1 (preserving port choice, NEVER ignoring executed edges!)
            p0 = [e for e in dedup if e.port == 0]
            p1 = [e for e in dedup if e.port == 1]
            kept: list[EdgeGene] = []
            if p0:
                kept.append(p0[0])
            if p1:
                kept.append(p1[0])
            for e in dedup:
                if len(kept) >= 2:
                    break
                if e not in kept:
                    kept.append(EdgeGene(e.src, e.dst, e.delay, e.etype, 1 if kept and kept[0].port == 0 else 0))
            dedup = kept
        elif op in BINARY_OPS_V7 and len(dedup) == 2 and dedup[0].port == dedup[1].port:
            # Make explicit ordered slots (0, 1) unambiguous
            dedup = [
                EdgeGene(dedup[0].src, dedup[0].dst, dedup[0].delay, dedup[0].etype, 0),
                EdgeGene(dedup[1].src, dedup[1].dst, dedup[1].delay, dedup[1].etype, 1),
            ]
        elif op in BINARY_OPS_V7 and len(dedup) == 1 and dedup[0].port != 0:
            dedup = [EdgeGene(dedup[0].src, dedup[0].dst, dedup[0].delay, dedup[0].etype, 0)]

        # Sort canonically: explicit port FIRST (so delayed edge in port 0 stays operand 0!), then delay, src!
        dedup.sort(key=lambda x: (x.port, x.delay, x.src))
        out.extend(dedup)

    out.sort(key=lambda x: (x.dst, x.port, x.delay, x.src))
    return out


@dataclass(frozen=True)
class GenesisGraphV7:
    """Pure, template-free temporal computational graph with exact arity & canonical aliases."""
    nodes: tuple[NodeGene, ...]
    edges: tuple[EdgeGene, ...]

    def __post_init__(self) -> None:
        raw_nodes = list(self.nodes)[:MAX_NODES_V7]
        if len(raw_nodes) < 2:
            raw_nodes = [NodeGene(128, "input", "none", "zeros"), NodeGene(128, "output", "rmsnorm", "zeros")]

        N = len(raw_nodes)
        clean_nodes: list[NodeGene] = []
        for i, nd in enumerate(raw_nodes):
            im = nd.init_mode if nd.init_mode in INIT_MODES_V7 else "zeros"
            if i == 0:
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 256), "input", "none", im))
            elif i == N - 1:
                b = nd.bound if nd.bound in ("none", "rmsnorm") else "rmsnorm"
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 512), "output", b, "zeros"))
            else:
                op = nd.op if nd.op in ALL_OPS_V7 else "tanh"
                b = nd.bound if nd.bound in NODE_BOUNDS_V7 else "none"
                clean_nodes.append(NodeGene(_snap_dim(nd.dim, 64, 1024), op, b, im))

        # 1. Validate endpoints & strict delay==0 DAG rule
        valid_edges: list[EdgeGene] = []
        for e in self.edges:
            s, d = int(e.src), int(e.dst)
            if s < 0 or s >= N - 1 or d <= 0 or d >= N:
                continue
            dl = _snap_delay(e.delay)
            if dl == 0 and s >= d:
                continue
            valid_edges.append(EdgeGene(s, d, dl, e.etype, int(e.port)))

        # 2. Enforce strict binary arity BEFORE pruning/cycles/hashing -> ZERO ignored edges!
        clean_edges = _enforce_arity_and_canonicalize(clean_nodes, valid_edges)

        # 3. Prune dead nodes not on any active INPUT -> OUTPUT path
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
                EdgeGene(remap[e.src], remap[e.dst], e.delay, e.etype, e.port)
                for e in clean_edges
                if e.src in remap and e.dst in remap
            ]

            # 4. Enforce persistent state cap <= MAX_STATE_V7
            while True:
                max_d: dict[int, int] = defaultdict(int)
                for e in pruned_edges:
                    if e.delay >= 1:
                        max_d[e.src] = max(max_d[e.src], e.delay)
                tot_s = sum(max_d[u] * pruned_nodes[u].dim for u in max_d)
                if tot_s <= MAX_STATE_V7 or not max_d:
                    break
                worst_u = max(max_d.keys(), key=lambda u: max_d[u] * pruned_nodes[u].dim)
                if pruned_nodes[worst_u].dim > 64:
                    nd = pruned_nodes[worst_u]
                    pruned_nodes[worst_u] = NodeGene(_snap_dim(nd.dim // 2, 64, 1024), nd.op, nd.bound, nd.init_mode)
                else:
                    md = max_d[worst_u]
                    if md <= 1:
                        break
                    new_dl = _snap_delay(max(1, md // 2))
                    pruned_edges = [
                        EdgeGene(e.src, e.dst, new_dl if (e.src == worst_u and e.delay == md) else e.delay, e.etype, e.port)
                        for e in pruned_edges
                    ]

            # 5. Re-canonicalize edge aliases (in case dims changed) & inactive init_mode on non-delayed nodes!
            pruned_edges = _enforce_arity_and_canonicalize(pruned_nodes, pruned_edges)
            delayed_srcs = {e.src for e in pruned_edges if e.delay >= 1}
            final_nodes = [
                NodeGene(nd.dim, nd.op, nd.bound, nd.init_mode if i in delayed_srcs else "zeros")
                for i, nd in enumerate(pruned_nodes)
            ]
            object.__setattr__(self, "nodes", tuple(final_nodes))
            object.__setattr__(self, "edges", tuple(pruned_edges))
        else:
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
    cyclic_sccs: list[list[int]] = []
    cycle_nodes: set[int] = set()
    for comp in sccs:
        if len(comp) > 1 or (len(comp) == 1 and comp[0] in self_loops):
            cyclic_sccs.append(sorted(comp))
            cycle_nodes.update(comp)

    if not cycle_nodes:
        pre_set = set(range(1, N))
        pre_order = _topo_sort_subset(pre_set, list(g.edges))
        return {
            "cycle_nodes": set(),
            "cyclic_sccs": [],
            "pre_order": pre_order,
            "core_order": [],
            "post_order": [],
        }

    reach_from_cyc = _bfs(cycle_nodes, fwd)
    reach_to_cyc = _bfs(cycle_nodes, bwd)
    core_set = (reach_from_cyc & reach_to_cyc) - {0, N - 1}
    core_order = sorted(core_set)

    post_set = (_bfs(core_set, fwd) - core_set) - {0}
    pre_set = set(range(1, N)) - core_set - post_set

    pre_order = _topo_sort_subset(pre_set, list(g.edges))
    post_order = _topo_sort_subset(post_set, list(g.edges))
    return {
        "cycle_nodes": cycle_nodes,
        "cyclic_sccs": cyclic_sccs,
        "pre_order": pre_order,
        "core_order": core_order,
        "post_order": post_order,
    }


def analyze_anatomy_v7(g: GenesisGraphV7) -> dict:
    """Honest, separated structural anatomy & emergent-motif analyzer (Astra v2 audit fixes!):
    - Counts feedback storage strictly from within-SCC feedback edges (excludes output delay taps!)
    - Reports `is_strict_single_vector` (1 feedback source, 1 total delayed slot, 0 extra FIR buffers!)
    - Counts multiply/complex_mul/bilinear/dot_proj ONLY when arity >= 2 (excludes 1-input identity/rotation!)
    """
    part = partition_graph_v7(g)
    cyc = part["cycle_nodes"]
    cyclic_sccs = part["cyclic_sccs"]
    scc_id: dict[int, int] = {}
    for cid, comp in enumerate(cyclic_sccs):
        for u in comp:
            scc_id[u] = cid

    md = g.delayed_node_max_delay
    delayed_edges = [e for e in g.edges if e.delay >= 1]
    in_deg = defaultdict(int)
    for e in g.edges:
        in_deg[e.dst] += 1

    # Strictly within-SCC feedback edges & feedback delay budget (excludes output/cross-SCC delay taps!)
    fb_max_delay: dict[int, int] = {}
    for e in delayed_edges:
        if e.src in scc_id and e.dst in scc_id and scc_id[e.src] == scc_id[e.dst]:
            fb_max_delay[e.src] = max(fb_max_delay.get(e.src, 0), e.delay)

    cycle_delayed_sources = sorted(fb_max_delay.keys())
    n_cycle_vecs = len(cycle_delayed_sources)

    if not delayed_edges:
        acls = "pure_feedforward"
    elif not cyc:
        acls = "finite_delay_fir"
    elif n_cycle_vecs <= 1:
        acls = "single_vector_recurrent"
    elif n_cycle_vecs == 2:
        acls = "dual_vector_recurrent"
    else:
        acls = "multi_vector_recurrent"

    # Strict Single Vector (pure HilbertDelta memory structure: 1 recurrent source, 1 total delayed slot, 0 extra buffers!)
    tot_delay_slots = sum(md.values())
    is_strict_single_vec = bool(
        (acls == "single_vector_recurrent")
        and (n_cycle_vecs == 1)
        and (len(md) == 1)
        and (tot_delay_slots == 1)
    )

    # Cyclic feedback state strictly from within-SCC feedback delays (separate from total allocated state!)
    cyc_state_by_node = {u: fb_max_delay[u] * g.nodes[u].dim for u in cycle_delayed_sources}
    cyc_state_tot = sum(cyc_state_by_node.values())
    if cyc_state_tot > 0:
        state_conc_rec = float(max(cyc_state_by_node.values())) / float(cyc_state_tot)
    else:
        state_conc_rec = 0.0

    # Multiply/sub ops strictly require arity >= 2 to count as genuine multi-signal interaction!
    mul_ops = {"mul", "complex_mul", "bilinear", "dot_proj"}
    has_mul_in_cycle = any(g.nodes[u].op in mul_ops and in_deg[u] >= 2 for u in cyc)
    has_mul_readout = any(
        (e.src in cyc) and (e.dst not in cyc) and (g.nodes[e.dst].op in mul_ops) and (in_deg[e.dst] >= 2)
        for e in g.edges
    )
    has_sub_in_cycle = any(g.nodes[u].op == "sub" and in_deg[u] >= 2 for u in cyc)
    has_sub_readout = any(
        (e.src in cyc) and (e.dst not in cyc) and (g.nodes[e.dst].op == "sub") and (in_deg[e.dst] >= 2)
        for e in g.edges
    )
    has_direct_rec_to_out = any((e.src in cyc) and (e.dst == len(g.nodes) - 1) for e in g.edges)
    has_multi_hop_fb = any(len(comp) > 1 for comp in cyclic_sccs)
    max_delay = max((e.delay for e in g.edges), default=0)
    non_zero_inits = sorted({g.nodes[u].init_mode for u in md.keys() if g.nodes[u].init_mode != "zeros"})

    return {
        "anatomy_class": acls,
        "is_strict_single_vector": is_strict_single_vec,
        "is_recurrent": bool(len(cyc) > 0),
        "n_nodes": len(g.nodes),
        "n_edges": len(g.edges),
        "n_delayed_edges": len(delayed_edges),
        "n_delayed_sources": len(md),
        "n_cycle_delayed_sources": n_cycle_vecs,
        "n_cyclic_sccs": len(cyclic_sccs),
        "n_cycle_nodes": len(cyc),
        "has_multi_hop_feedback": bool(has_multi_hop_fb),
        "max_delay": int(max_delay),
        "total_delay_slots": int(tot_delay_slots),
        "cyclic_state_floats": int(cyc_state_tot),
        "state_concentration": round(state_conc_rec, 4),
        "pre_parallel_nodes": len(part["pre_order"]),
        "core_nodes": len(part["core_order"]),
        "post_parallel_nodes": len(part["post_order"]),
        "has_mul_in_cycle": bool(has_mul_in_cycle),
        "has_mul_readout": bool(has_mul_readout),
        "has_sub_in_cycle": bool(has_sub_in_cycle),
        "has_sub_readout": bool(has_sub_readout),
        "has_mul_on_recurrent": bool(has_mul_in_cycle),
        "has_sub_on_recurrent": bool(has_sub_in_cycle),
        "has_direct_rec_to_out": bool(has_direct_rec_to_out),
        "has_parallel_sandwich": bool(len(part["pre_order"]) >= 1 and len(part["core_order"]) >= 1 and len(part["post_order"]) >= 2),
        "non_zero_inits": non_zero_inits,
    }


def graph_diagram_v7(g: GenesisGraphV7, max_len: int = 110) -> str:
    """Compact human-readable circuit diagram of an arbitrary alien temporal graph."""
    part = partition_graph_v7(g)
    cyc = part["cycle_nodes"]
    im_abbr = {"zeros": "", "ones": "@1", "rand_small": "@R", "learned_vec": "@Lv", "learned_scalar": "@Ls"}
    nd_strs = []
    for i, nd in enumerate(g.nodes):
        itag = im_abbr.get(nd.init_mode, "")
        if i == 0:
            nd_strs.append(f"0:IN({nd.dim}){itag}")
        elif i == len(g.nodes) - 1:
            nd_strs.append(f"{i}:OUT({nd.dim})")
        else:
            btag = "" if nd.bound == "none" else ("~" if nd.bound == "rmsnorm" else "!")
            ctag = "*" if i in cyc else ""
            nd_strs.append(f"{i}:{nd.op[:4]}{btag}({nd.dim}){ctag}{itag}")
    d_edges = [f"{e.src}->{e.dst}[t-{e.delay}]" for e in g.edges if e.delay >= 1]
    d_txt = " | D:" + ",".join(d_edges[:5]) + ("..." if len(d_edges) > 5 else "") if d_edges else " | ACYCLIC"
    s = " ".join(nd_strs) + d_txt
    return s if len(s) <= max_len else (s[: max_len - 3] + "...")


# ---------------------------------------------------------------------------
# Differentiable PyTorch Execution Engine (CUDA-Graph Safe, Evolvable Init!)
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
    """Pure raw computational node with ordered operand ports and optional stabilization."""

    def __init__(self, gene: NodeGene, in_edges: list[EdgeGene], all_nodes: tuple[NodeGene, ...]):
        super().__init__()
        self.gene = gene
        self.dim = gene.dim
        self.op = gene.op
        self.bound = gene.bound
        self.in_edges = list(in_edges)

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
            # Port 0 edges minus Port 1 edges (or xs[0] - sum(xs[1:]) if all share same port)
            p0 = [x for x, e in zip(xs, self.in_edges) if e.port == 0]
            p1 = [x for x, e in zip(xs, self.in_edges) if e.port == 1]
            if p0 and p1:
                a = p0[0]
                for t in p0[1:]:
                    a = a + t
                b = p1[0]
                for t in p1[1:]:
                    b = b + t
                return a - b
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
        self.recur_iters = 1

        part = partition_graph_v7(g)
        self.pre_order: list[int] = part["pre_order"]
        self.core_order: list[int] = part["core_order"]
        self.post_order: list[int] = part["post_order"]
        self.cycle_nodes: set[int] = part["cycle_nodes"]

        self.delayed_nodes: list[int] = sorted(g.delayed_node_max_delay.keys())
        self.max_delay: dict[int, int] = dict(g.delayed_node_max_delay)
        self.state_slices: list[tuple[int, int, int]] = [
            (u, self.max_delay[u], g.nodes[u].dim) for u in self.delayed_nodes
        ]

        # Evolvable initial state per delayed source node (zeros | ones | rand_small | learned_vec | learned_scalar)!
        self.init_params = nn.ParameterDict()
        for u, md, d in self.state_slices:
            im = g.nodes[u].init_mode
            if im == "learned_vec":
                self.init_params[str(u)] = nn.Parameter(torch.randn(1, md, d) * 0.1)
            elif im == "learned_scalar":
                self.init_params[str(u)] = nn.Parameter(torch.tensor(0.5))
            elif im == "rand_small":
                gen = torch.Generator()
                gen.manual_seed(70001 + u * 997 + d)
                buf = torch.randn((1, md, d), generator=gen) * 0.25
                self.register_buffer(f"init_rand_{u}", buf, persistent=False)

        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_in)
        bits = torch.tensor(
            [[1.0 if (i & (1 << b)) else -1.0 for b in range(5)] for i in range(32)],
            dtype=torch.float32,
        )
        self.register_buffer("signed_bits", bits, persistent=False)
        self.bit_proj = nn.Linear(5, self.d_in, bias=False)
        self.in_norm = RMSNormV7(self.d_in)

        edges_by_dst: dict[int, list[EdgeGene]] = defaultdict(list)
        for e in g.edges:
            edges_by_dst[e.dst].append(e)
        self.in_edges_map: dict[int, list[EdgeGene]] = {i: edges_by_dst.get(i, []) for i in range(1, self.N)}

        self.node_mods = nn.ModuleDict()
        for i in range(1, self.N):
            self.node_mods[str(i)] = NodeModuleV7(g.nodes[i], self.in_edges_map[i], g.nodes)

        self.head = nn.Linear(self.d_out, vocab_size, bias=False)

    def _default_init_hist(self, B: int, device: torch.device, dt: torch.dtype) -> dict[int, torch.Tensor]:
        hist: dict[int, torch.Tensor] = {}
        for u, md, d in self.state_slices:
            im = self.genome.nodes[u].init_mode
            if im == "ones":
                hist[u] = torch.ones((B, md, d), device=device, dtype=dt)
            elif im == "rand_small":
                buf = getattr(self, f"init_rand_{u}").to(device=device, dtype=dt)
                hist[u] = buf.expand(B, -1, -1)
            elif im == "learned_vec":
                p = (3.0 * torch.tanh(self.init_params[str(u)].float() / 3.0)).to(dt)
                hist[u] = p.expand(B, -1, -1)
            elif im == "learned_scalar":
                p = (3.0 * torch.tanh(self.init_params[str(u)].float() / 3.0)).to(dt)
                hist[u] = p.view(1, 1, 1).expand(B, md, d)
            else:
                hist[u] = torch.zeros((B, md, d), device=device, dtype=dt)
        return hist

    def _unpack_init_hist(self, init_state, B: int, device: torch.device, dt: torch.dtype) -> dict[int, torch.Tensor]:
        if init_state is None or init_state[0] is None or not self.state_slices:
            return self._default_init_hist(B, device, dt)
        flat = init_state[0].to(dt)
        hist: dict[int, torch.Tensor] = {}
        offset = 0
        for u, md, d in self.state_slices:
            sz = md * d
            hist[u] = flat[:, offset : offset + sz].view(B, md, d)
            offset += sz
        return hist

    def _shift_seq(self, seq: torch.Tensor, hist_u: torch.Tensor, delay: int) -> torch.Tensor:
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
                ring: dict[int, list[torch.Tensor]] = {}
                for u in self.delayed_nodes:
                    if u in self.core_order:
                        md = self.max_delay[u]
                        ring[u] = [init_hist[u][:, i, :] for i in range(md)]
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
# 100% Zero-Prior Random Alien Graph Sampler (Strict Arity + Evolvable Init!)
# ---------------------------------------------------------------------------
def sample_random_genesis_v7(rng: random.Random, max_state: int = 2048) -> GenesisGraphV7:
    """Samples a completely arbitrary directed temporal graph from raw nodes, ordered edges, delays & init modes."""
    for _attempt in range(30):
        n_internal = rng.randint(3, 12)
        N = n_internal + 2
        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))

        nodes = [NodeGene(d_in, "input", "none", rng.choice(INIT_MODES_V7))]
        for _ in range(n_internal):
            dim = rng.choice((64, 96, 128, 192, 256, 384, 512))
            op = rng.choice(ALL_OPS_V7)
            bound = rng.choice(("none", "none", "rmsnorm", "tanh_clamp"))
            init_mode = rng.choice(INIT_MODES_V7)
            nodes.append(NodeGene(dim, op, bound, init_mode))
        nodes.append(NodeGene(d_out, "output", rng.choice(("none", "rmsnorm")), "zeros"))

        p_delay = rng.choice((0.0, 0.15, 0.25, 0.35, 0.50))
        edges: list[EdgeGene] = []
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
            port = rng.choice((0, 1)) if nodes[dst].op in ORDERED_PORT_OPS_V7 else 0
            edges.append(EdgeGene(src, dst, delay, etype, port))

        if not GenesisGraphV7(tuple(nodes), tuple(edges)).is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_internal))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                dl = 0 if rng.random() < 0.85 else rng.choice((1, 2))
                pt = rng.choice((0, 1)) if nodes[b].op in ORDERED_PORT_OPS_V7 else 0
                edges.append(EdgeGene(a, b, dl, rng.choice(EDGE_TYPES_V7), pt))

        g = GenesisGraphV7(tuple(nodes), tuple(edges))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            return g

    return GenesisGraphV7(
        nodes=(
            NodeGene(128, "input", "none", "zeros"),
            NodeGene(128, rng.choice(ALL_OPS_V7), "none", "zeros"),
            NodeGene(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(EdgeGene(0, 1, 0, "linear", 0), EdgeGene(1, 2, 0, "linear", 0)),
    )


# ---------------------------------------------------------------------------
# NEAT-Style Structural Graph Mutations & Subgraph Crossover (Timing-Safe!)
# ---------------------------------------------------------------------------
def mutate_genesis_v7(parent: GenesisGraphV7, rng: random.Random, n_muts: int = 1, max_state: int = 4096) -> GenesisGraphV7:
    """Open structural mutations: add/del node (timing-preserving), add/del edge, delay, port swap, init_mode, op, dim, bound."""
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
            "swap_ports",
            "mutate_op",
            "mutate_dim",
            "mutate_bound",
            "mutate_init",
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
            pt = rng.choice((0, 1)) if nodes[d].op in ORDERED_PORT_OPS_V7 else 0
            # For binary ops already at arity 2, replace the chosen port cleanly rather than getting silently dropped!
            if nodes[d].op in BINARY_OPS_V7:
                edges = [e for e in edges if not (e.dst == d and e.port == pt)]
            edges.append(EdgeGene(s, d, dl, rng.choice(EDGE_TYPES_V7), pt))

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
                edges[idx] = EdgeGene(e.src, e.dst, rng.choice(opts), e.etype, e.port)

        elif mtype == "mutate_etype" and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            edges[idx] = EdgeGene(e.src, e.dst, e.delay, rng.choice(EDGE_TYPES_V7), e.port)

        elif mtype == "swap_ports":
            ord_dsts = [i for i in range(1, N - 1) if nodes[i].op in ORDERED_PORT_OPS_V7]
            if ord_dsts:
                d = rng.choice(ord_dsts)
                edges = [
                    EdgeGene(e.src, e.dst, e.delay, e.etype, 1 - e.port) if e.dst == d else e
                    for e in edges
                ]

        elif mtype == "mutate_op" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGene(nd.dim, rng.choice(ALL_OPS_V7), nd.bound, nd.init_mode)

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
            nodes[idx] = NodeGene(new_d, nd.op, nd.bound, nd.init_mode)

        elif mtype == "mutate_bound" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGene(nd.dim, nd.op, rng.choice(NODE_BOUNDS_V7), nd.init_mode)

        elif mtype == "mutate_init":
            d_srcs = sorted({e.src for e in edges if e.delay >= 1})
            if d_srcs:
                u = rng.choice(d_srcs)
                nd = nodes[u]
                opts = [m for m in INIT_MODES_V7 if m != nd.init_mode]
                nodes[u] = NodeGene(nd.dim, nd.op, nd.bound, rng.choice(opts))

        elif mtype == "add_node" and N < MAX_NODES_V7 and edges:
            # Split an existing edge while preserving exact total path delay (dl1 + dl2 == e.delay)!
            idx = rng.randrange(len(edges))
            e = edges[idx]
            if e.delay == 0:
                ins = rng.randint(e.src + 1, e.dst)
                dl1, dl2 = 0, 0
            else:
                # Choose an insertion index where either s2 < ins (dl1=0, dl2=e.delay) OR ins < d2 (dl1=e.delay, dl2=0)!
                cand_ins = []
                for pos in range(1, N):
                    s2 = e.src + (1 if e.src >= pos else 0)
                    d2 = e.dst + (1 if e.dst >= pos else 0)
                    if s2 < pos:
                        cand_ins.append((pos, 0, e.delay))
                    if pos < d2:
                        cand_ins.append((pos, e.delay, 0))
                if not cand_ins:
                    continue
                ins, dl1, dl2 = rng.choice(cand_ins)

            new_nd = NodeGene(
                rng.choice((64, 96, 128, 192, 256, 384, 512)),
                rng.choice(ALL_OPS_V7),
                rng.choice(NODE_BOUNDS_V7),
                rng.choice(INIT_MODES_V7),
            )
            nodes.insert(ins, new_nd)
            shifted: list[EdgeGene] = []
            for j, ej in enumerate(edges):
                s2 = ej.src + (1 if ej.src >= ins else 0)
                d2 = ej.dst + (1 if ej.dst >= ins else 0)
                if j == idx:
                    shifted.append(EdgeGene(s2, ins, dl1, e.etype, 0))
                    shifted.append(EdgeGene(ins, d2, dl2, rng.choice(EDGE_TYPES_V7), e.port))
                else:
                    shifted.append(EdgeGene(s2, d2, ej.delay, ej.etype, ej.port))
            edges = shifted

        elif mtype == "del_node" and N > 3:
            rm = rng.randint(1, N - 2)
            ins_e = [e for e in edges if e.dst == rm and e.src != rm]
            outs_e = [e for e in edges if e.src == rm and e.dst != rm]
            rem_e = [e for e in edges if e.src != rm and e.dst != rm]
            # Exact delay-sum preservation: reject unsupported sums (e.g. 5, 7, 16) instead of silently rounding!
            exact_ok = True
            for ie in ins_e[:3]:
                for oe in outs_e[:3]:
                    s, d = ie.src, oe.dst
                    dl_sum = ie.delay + oe.delay
                    if dl_sum not in DELAY_CHOICES_V7 or (dl_sum == 0 and s >= d):
                        exact_ok = False
                        break
                    rem_e.append(EdgeGene(s, d, dl_sum, ie.etype, oe.port))
                if not exact_ok:
                    break
            if exact_ok:
                new_nodes = nodes[:rm] + nodes[rm + 1 :]
                new_edges = [
                    EdgeGene(e.src - (1 if e.src > rm else 0), e.dst - (1 if e.dst > rm else 0), e.delay, e.etype, e.port)
                    for e in rem_e
                ]
                if GenesisGraphV7(tuple(new_nodes), tuple(new_edges)).is_connected:
                    nodes, edges = new_nodes, new_edges

        cand = GenesisGraphV7(tuple(nodes), tuple(edges))
        if cand.is_connected and cand.total_state_floats <= max_state:
            cur = cand
    return cur


def crossover_genesis_v7(pa: GenesisGraphV7, pb: GenesisGraphV7, rng: random.Random, max_state: int = 4096) -> GenesisGraphV7:
    """Subgraph splice: prefix from Parent A + suffix from Parent B with bridge edges."""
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
    for e in pa.edges:
        if e.src < cut_a and e.dst < cut_a:
            edges.append(e)
        elif e.src < cut_a and e.dst >= cut_a:
            dst_new = min(N - 1, off + rng.randrange(len(right_nodes)))
            dl = e.delay if (e.delay > 0 or e.src < dst_new) else 1
            edges.append(EdgeGene(e.src, dst_new, dl, e.etype, e.port))

    for e in pb.edges:
        if e.src >= cut_b and e.dst >= cut_b:
            edges.append(EdgeGene(off + (e.src - cut_b), off + (e.dst - cut_b), e.delay, e.etype, e.port))
        elif e.src < cut_b and e.dst >= cut_b:
            src_new = rng.randrange(len(left_nodes))
            dst_new = off + (e.dst - cut_b)
            dl = e.delay if (e.delay > 0 or src_new < dst_new) else 1
            edges.append(EdgeGene(src_new, dst_new, dl, e.etype, e.port))

    if off < N:
        edges.append(EdgeGene(off - 1, off, 0, rng.choice(EDGE_TYPES_V7), 0))

    child = GenesisGraphV7(tuple(nodes), tuple(edges))
    if child.is_connected and child.total_state_floats <= max_state:
        return child
    return mutate_genesis_v7(pa, rng, n_muts=2, max_state=max_state)
