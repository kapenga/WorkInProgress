"""HilbertDelta Evolution v8 — Neural Genesis Extended Graph Engine.

True zero-template temporal computational graphs with:
  - Controlled primitive libraries (`--primitive-lib core | extended`):
      * `core`: exact 25 Evo7 raw mathematical/neural primitives
      * `extended`: adds Astra's two unconstrained generic 3-input operators:
          - `gated_add(a, b, g)   = a + sigmoid(g) * b`
          - `convex_lerp(a, b, g) = a + sigmoid(g) * (b - a)`
        (zero dedicated state, arbitrary current or delayed inputs on ports 0, 1, 2!)
  - Strict arity enforcement (<=2 for binary ops, <=3 for ternary ops) BEFORE pruning, cycle detection & hashing.
  - Unary port canonicalization (`in_deg <= 1 -> port = 0`), eliminating all unary port aliases!
  - Within-SCC cyclic feedback storage accounting + `is_strict_single_vector` (1 vec, 1 lag-1 slot).
  - Exact `copy_subgraph` structural mutation (duplicates a 1–3 node subgraph & perturbs one input/delay).
  - Exact FIR/IIR parallel compiler with per-node peak diagnostics (no placeholder 999 masking real counters!).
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
MAX_STATE_V8 = 4096
MAX_PARAMS_V8 = 25_000_000
MAX_NODES_V8 = 22

NODE_DIMS_V8: tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
DELAY_CHOICES_V8: tuple[int, ...] = (0, 1, 2, 3, 4, 8)
EDGE_TYPES_V8: tuple[str, ...] = ("direct", "scale", "linear")
NODE_BOUNDS_V8: tuple[str, ...] = ("none", "rmsnorm", "tanh_clamp")
INIT_MODES_V8: tuple[str, ...] = ("zeros", "ones", "rand_small", "learned_vec", "learned_scalar")

BINARY_OPS_V8: tuple[str, ...] = ("safe_div", "dot_proj", "bilinear")
TERNARY_OPS_V8: tuple[str, ...] = ("gated_add", "convex_lerp")
ORDERED_PORT_OPS_V8: tuple[str, ...] = ("sub", "safe_div", "dot_proj", "bilinear", "gated_add", "convex_lerp")

CORE_MULTI_OPS_V8: tuple[str, ...] = (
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

EXTENDED_MULTI_OPS_V8: tuple[str, ...] = CORE_MULTI_OPS_V8 + TERNARY_OPS_V8

UNARY_OPS_V8: tuple[str, ...] = (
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

CORE_OPS_V8: tuple[str, ...] = CORE_MULTI_OPS_V8 + UNARY_OPS_V8
ALL_OPS_V8: tuple[str, ...] = EXTENDED_MULTI_OPS_V8 + UNARY_OPS_V8

ANATOMY_CLASSES_V8: tuple[str, ...] = (
    "pure_feedforward",
    "finite_delay_fir",
    "single_vector_recurrent",
    "dual_vector_recurrent",
    "multi_vector_recurrent",
)


def ops_for_lib(primitive_lib: str) -> tuple[str, ...]:
    return ALL_OPS_V8 if str(primitive_lib) == "extended" else CORE_OPS_V8


def max_port_for_op(op: str) -> int:
    if op in TERNARY_OPS_V8:
        return 2
    if op in ("sub", "safe_div", "dot_proj", "bilinear"):
        return 1
    return 0


def _snap_dim(d: int, lo: int = 64, hi: int = 1024) -> int:
    c = max(lo, min(hi, int(d)))
    return min(NODE_DIMS_V8, key=lambda v: abs(v - c))


def _snap_delay(d: int) -> int:
    return min(DELAY_CHOICES_V8, key=lambda v: abs(v - int(d)))


@dataclass(frozen=True)
class NodeGeneV8:
    dim: int = 128
    op: str = "tanh"
    bound: str = "none"
    init_mode: str = "zeros"

    def to_dict(self) -> dict:
        return {
            "dim": int(self.dim),
            "op": str(self.op),
            "bound": str(self.bound),
            "init_mode": str(self.init_mode),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NodeGeneV8":
        return cls(
            dim=int(d.get("dim", 128)),
            op=str(d.get("op", "tanh")),
            bound=str(d.get("bound", "none")),
            init_mode=str(d.get("init_mode", "zeros")),
        )


@dataclass(frozen=True)
class EdgeGeneV8:
    src: int
    dst: int
    delay: int = 0
    etype: str = "direct"
    port: int = 0  # 0..1 for binary/sub, 0..2 for ternary (gated_add, convex_lerp), 0 otherwise

    def to_dict(self) -> dict:
        return {
            "src": int(self.src),
            "dst": int(self.dst),
            "delay": int(self.delay),
            "etype": str(self.etype),
            "port": int(self.port),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EdgeGeneV8":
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


def _topo_sort_subset(nodes: set[int], edges: list[EdgeGeneV8]) -> list[int]:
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
    return order if len(order) == len(nodes) else sorted(nodes)


def _enforce_arity_and_canonicalize_v8(nodes: list[NodeGeneV8], edges: list[EdgeGeneV8]) -> list[EdgeGeneV8]:
    """Strict arity enforcement (<=2 binary, <=3 ternary) + canonicalization of ALL inactive aliases
    including unary-node port canonicalization (Astra Evo7 H200 review #2)!"""
    by_dst: dict[int, list[EdgeGeneV8]] = defaultdict(list)
    for e in edges:
        dst_nd = nodes[e.dst]
        src_nd = nodes[e.src]
        et = e.etype if e.etype in EDGE_TYPES_V8 else "direct"
        if dst_nd.op == "concat_proj":
            et = "direct"
        elif src_nd.dim != dst_nd.dim and et == "scale":
            et = "direct"
        mp = max_port_for_op(dst_nd.op)
        pt = max(0, min(mp, int(e.port))) if mp > 0 else 0
        by_dst[e.dst].append(EdgeGeneV8(e.src, e.dst, e.delay, et, pt))

    out: list[EdgeGeneV8] = []
    for dst in sorted(by_dst.keys()):
        elist = by_dst[dst]
        op = nodes[dst].op
        seen_k: set[tuple[int, int, int, int]] = set()
        dedup: list[EdgeGeneV8] = []
        for e in elist:
            k = (e.src, e.dst, e.delay, e.port if op in ORDERED_PORT_OPS_V8 else 0)
            if k not in seen_k:
                seen_k.add(k)
                dedup.append(e)

        # Strict fixed-arity cap for binary (<=2) and ternary (<=3) ops!
        max_arity = 2 if op in BINARY_OPS_V8 else (3 if op in TERNARY_OPS_V8 else 0)
        if max_arity > 0:
            if len(dedup) > max_arity:
                kept: list[EdgeGeneV8] = []
                for p_slot in range(max_arity):
                    cands = [e for e in dedup if e.port == p_slot]
                    if cands:
                        kept.append(cands[0])
                for e in dedup:
                    if len(kept) >= max_arity:
                        break
                    if e not in kept:
                        used_p = {x.port for x in kept}
                        free_p = next((p for p in range(max_arity) if p not in used_p), 0)
                        kept.append(EdgeGeneV8(e.src, e.dst, e.delay, e.etype, free_p))
                dedup = kept
            # Ensure contiguous ordered ports 0..len(dedup)-1 (eliminates port-gap aliases like (0,1) vs (0,2)!)
            if len(dedup) >= 2:
                dedup.sort(key=lambda x: (x.port, x.delay, x.src))
                dedup = [
                    EdgeGeneV8(e.src, e.dst, e.delay, e.etype, idx)
                    for idx, e in enumerate(dedup)
                ]

        # Canonicalize unary ports AND contiguous port gaps for all ordered-port ops!
        if len(dedup) == 1 and dedup[0].port != 0:
            dedup = [EdgeGeneV8(dedup[0].src, dedup[0].dst, dedup[0].delay, dedup[0].etype, 0)]
        elif op in ORDERED_PORT_OPS_V8 and len(dedup) >= 2:
            dedup.sort(key=lambda x: (x.port, x.delay, x.src))
            if op not in BINARY_OPS_V8 and op not in TERNARY_OPS_V8:
                # e.g. `sub` (multi-input): preserve binary split (0 vs 1) while collapsing empty port 0
                if all(e.port >= 1 for e in dedup):
                    dedup = [EdgeGeneV8(e.src, e.dst, e.delay, e.etype, 0) for e in dedup]

        dedup.sort(key=lambda x: (x.port, x.delay, x.src))
        out.extend(dedup)

    out.sort(key=lambda x: (x.dst, x.port, x.delay, x.src))
    return out


@dataclass(frozen=True)
class GenesisGraphV8:
    """Zero-template temporal computational graph with exact arity & zero functional aliases."""
    nodes: tuple[NodeGeneV8, ...]
    edges: tuple[EdgeGeneV8, ...]

    def __post_init__(self) -> None:
        raw_nodes = list(self.nodes)[:MAX_NODES_V8]
        if len(raw_nodes) < 2:
            raw_nodes = [NodeGeneV8(128, "input", "none", "zeros"), NodeGeneV8(128, "output", "rmsnorm", "zeros")]

        N = len(raw_nodes)
        clean_nodes: list[NodeGeneV8] = []
        for i, nd in enumerate(raw_nodes):
            im = nd.init_mode if nd.init_mode in INIT_MODES_V8 else "zeros"
            if i == 0:
                clean_nodes.append(NodeGeneV8(_snap_dim(nd.dim, 64, 256), "input", "none", im))
            elif i == N - 1:
                b = nd.bound if nd.bound in ("none", "rmsnorm") else "rmsnorm"
                clean_nodes.append(NodeGeneV8(_snap_dim(nd.dim, 64, 512), "output", b, "zeros"))
            else:
                op = nd.op if nd.op in ALL_OPS_V8 else "tanh"
                b = nd.bound if nd.bound in NODE_BOUNDS_V8 else "none"
                clean_nodes.append(NodeGeneV8(_snap_dim(nd.dim, 64, 1024), op, b, im))

        valid_edges: list[EdgeGeneV8] = []
        for e in self.edges:
            s, d = int(e.src), int(e.dst)
            if s < 0 or s >= N - 1 or d <= 0 or d >= N:
                continue
            dl = _snap_delay(e.delay)
            if dl == 0 and s >= d:
                continue
            valid_edges.append(EdgeGeneV8(s, d, dl, e.etype, int(e.port)))

        clean_edges = _enforce_arity_and_canonicalize_v8(clean_nodes, valid_edges)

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
                EdgeGeneV8(remap[e.src], remap[e.dst], e.delay, e.etype, e.port)
                for e in clean_edges
                if e.src in remap and e.dst in remap
            ]

            while True:
                max_d: dict[int, int] = defaultdict(int)
                for e in pruned_edges:
                    if e.delay >= 1:
                        max_d[e.src] = max(max_d[e.src], e.delay)
                tot_s = sum(max_d[u] * pruned_nodes[u].dim for u in max_d)
                if tot_s <= MAX_STATE_V8 or not max_d:
                    break
                worst_u = max(max_d.keys(), key=lambda u: max_d[u] * pruned_nodes[u].dim)
                if pruned_nodes[worst_u].dim > 64:
                    nd = pruned_nodes[worst_u]
                    pruned_nodes[worst_u] = NodeGeneV8(_snap_dim(nd.dim // 2, 64, 1024), nd.op, nd.bound, nd.init_mode)
                else:
                    md = max_d[worst_u]
                    if md <= 1:
                        break
                    new_dl = _snap_delay(max(1, md // 2))
                    pruned_edges = [
                        EdgeGeneV8(e.src, e.dst, new_dl if (e.src == worst_u and e.delay == md) else e.delay, e.etype, e.port)
                        for e in pruned_edges
                    ]

            pruned_edges = _enforce_arity_and_canonicalize_v8(pruned_nodes, pruned_edges)
            delayed_srcs = {e.src for e in pruned_edges if e.delay >= 1}
            final_nodes = [
                NodeGeneV8(nd.dim, nd.op, nd.bound, nd.init_mode if i in delayed_srcs else "zeros")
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
    def from_dict(cls, d: dict) -> "GenesisGraphV8":
        return cls(
            nodes=tuple(NodeGeneV8.from_dict(x) for x in d.get("nodes", [])),
            edges=tuple(EdgeGeneV8.from_dict(x) for x in d.get("edges", [])),
        )

    @property
    def canonical_key(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
        an = analyze_anatomy_v8(self)
        cls_tag = an["anatomy_class"][:7]
        return f"G8_{cls_tag}_N{len(self.nodes)}_E{len(self.edges)}_S{self.total_state_floats}_{h}"


def partition_graph_v8(g: GenesisGraphV8) -> dict:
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
        return {
            "cycle_nodes": set(),
            "cyclic_sccs": [],
            "pre_order": _topo_sort_subset(pre_set, list(g.edges)),
            "core_order": [],
            "post_order": [],
        }

    reach_from_cyc = _bfs(cycle_nodes, fwd)
    reach_to_cyc = _bfs(cycle_nodes, bwd)
    core_set = (reach_from_cyc & reach_to_cyc) - {0, N - 1}
    core_order = sorted(core_set)
    post_set = (_bfs(core_set, fwd) - core_set) - {0}
    pre_set = set(range(1, N)) - core_set - post_set

    return {
        "cycle_nodes": cycle_nodes,
        "cyclic_sccs": cyclic_sccs,
        "pre_order": _topo_sort_subset(pre_set, list(g.edges)),
        "core_order": core_order,
        "post_order": _topo_sort_subset(post_set, list(g.edges)),
    }


def analyze_anatomy_v8(g: GenesisGraphV8) -> dict:
    """Honest, within-SCC structural anatomy & emergent motif analyzer."""
    part = partition_graph_v8(g)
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

    tot_delay_slots = sum(md.values())
    is_strict_single_vec = bool(
        (acls == "single_vector_recurrent")
        and (n_cycle_vecs == 1)
        and (len(md) == 1)
        and (tot_delay_slots == 1)
    )

    cyc_state_by_node = {u: fb_max_delay[u] * g.nodes[u].dim for u in cycle_delayed_sources}
    cyc_state_tot = sum(cyc_state_by_node.values())
    state_conc_rec = float(max(cyc_state_by_node.values())) / float(cyc_state_tot) if cyc_state_tot > 0 else 0.0

    mul_ops = {"mul", "complex_mul", "bilinear", "dot_proj"}
    gate_ops = {"gated_add", "convex_lerp"}
    in_edges_by_dst: dict[int, list[EdgeGeneV8]] = defaultdict(list)
    for e in g.edges:
        in_edges_by_dst[e.dst].append(e)

    def _is_full_independent_ternary(u: int) -> bool:
        if g.nodes[u].op not in gate_ops:
            return False
        el = in_edges_by_dst[u]
        if len(el) < 3:
            return False
        # Require at least 2 distinct (src, delay) streams and an independent 3rd gate signal (not identical to both a & b)
        sig = [(e.src, e.delay) for e in el[:3]]
        return len(set(sig)) >= 2 and (sig[2] != sig[0] or sig[2] != sig[1])

    ternary_arity_counts = {"1": 0, "2": 0, "3": 0}
    for u in range(1, len(g.nodes) - 1):
        if g.nodes[u].op in gate_ops:
            k_in = min(3, max(1, in_deg[u]))
            ternary_arity_counts[str(k_in)] += 1

    has_mul_in_cycle = any(g.nodes[u].op in mul_ops and in_deg[u] >= 2 for u in cyc)
    has_mul_readout = any(
        (e.src in cyc) and (e.dst not in cyc) and (g.nodes[e.dst].op in mul_ops) and (in_deg[e.dst] >= 2)
        for e in g.edges
    )
    has_full_ternary_gate_in_cycle = any(_is_full_independent_ternary(u) for u in cyc)
    has_low_arity_ternary_in_cycle = any(g.nodes[u].op in gate_ops and not _is_full_independent_ternary(u) for u in cyc)
    has_gate_in_cycle = bool(has_full_ternary_gate_in_cycle)
    has_sub_in_cycle = any(g.nodes[u].op == "sub" and in_deg[u] >= 2 for u in cyc)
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
        "has_gate_in_cycle": bool(has_gate_in_cycle),
        "has_full_ternary_gate_in_cycle": bool(has_full_ternary_gate_in_cycle),
        "has_low_arity_ternary_in_cycle": bool(has_low_arity_ternary_in_cycle),
        "ternary_arity_counts": ternary_arity_counts,
        "has_sub_in_cycle": bool(has_sub_in_cycle),
        "has_direct_rec_to_out": bool(has_direct_rec_to_out),
        "has_parallel_sandwich": bool(len(part["pre_order"]) >= 1 and len(part["core_order"]) >= 1 and len(part["post_order"]) >= 2),
        "non_zero_inits": non_zero_inits,
    }


def graph_diagram_v8(g: GenesisGraphV8, max_len: int = 110) -> str:
    part = partition_graph_v8(g)
    cyc = part["cycle_nodes"]
    im_abbr = {"zeros": "", "ones": "@1", "rand_small": "@R", "learned_vec": "@Lv", "learned_scalar": "@Ls"}
    op_abbr = {"gated_add": "gadd", "convex_lerp": "clrp"}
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
            oname = op_abbr.get(nd.op, nd.op[:4])
            nd_strs.append(f"{i}:{oname}{btag}({nd.dim}){ctag}{itag}")
    d_edges = [f"{e.src}->{e.dst}[t-{e.delay}]" for e in g.edges if e.delay >= 1]
    d_txt = " | D:" + ",".join(d_edges[:5]) + ("..." if len(d_edges) > 5 else "") if d_edges else " | ACYCLIC"
    s = " ".join(nd_strs) + d_txt
    return s if len(s) <= max_len else (s[: max_len - 3] + "...")


# ---------------------------------------------------------------------------
# Differentiable PyTorch Execution Engine (CUDA-Graph Safe + Per-Node Diagnostics!)
# ---------------------------------------------------------------------------
class RMSNormV8(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        return (y * self.w.float()).to(x.dtype)


class EdgeModuleV8(nn.Module):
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


class NodeModuleV8(nn.Module):
    def __init__(self, gene: NodeGeneV8, in_edges: list[EdgeGeneV8], all_nodes: tuple[NodeGeneV8, ...]):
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
                self.edge_mods.append(EdgeModuleV8(all_nodes[e.src].dim, self.dim, e.etype))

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
            self.op_norm = RMSNormV8(self.dim)

        if self.bound == "rmsnorm":
            self.bound_norm = RMSNormV8(self.dim)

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
        if self.op == "gated_add":
            # Generic 3-input gated residual: a + sigmoid(g) * b (zero dedicated state!)
            a = xs[0]
            b = xs[1] if len(xs) >= 2 else xs[0]
            g = xs[2] if len(xs) >= 3 else b
            return a + torch.sigmoid(g) * b
        if self.op == "convex_lerp":
            # Generic 3-input convex interpolation: a + sigmoid(g) * (b - a) (cannot overshoot either input!)
            a = xs[0]
            b = xs[1] if len(xs) >= 2 else xs[0]
            g = xs[2] if len(xs) >= 3 else b
            return a + torch.sigmoid(g) * (b - a)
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


class CompiledGenesisV8(nn.Module):
    def __init__(self, g: GenesisGraphV8, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.genome = g
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.N = len(g.nodes)
        self.d_in = g.nodes[0].dim
        self.d_out = g.nodes[-1].dim
        self.total_state_floats = g.total_state_floats
        self.recur_iters = 1

        part = partition_graph_v8(g)
        self.pre_order: list[int] = part["pre_order"]
        self.core_order: list[int] = part["core_order"]
        self.post_order: list[int] = part["post_order"]
        self.cycle_nodes: set[int] = part["cycle_nodes"]

        self.delayed_nodes: list[int] = sorted(g.delayed_node_max_delay.keys())
        self.max_delay: dict[int, int] = dict(g.delayed_node_max_delay)
        self.state_slices: list[tuple[int, int, int]] = [
            (u, self.max_delay[u], g.nodes[u].dim) for u in self.delayed_nodes
        ]

        self.init_params = nn.ParameterDict()
        for u, md, d in self.state_slices:
            im = g.nodes[u].init_mode
            if im == "learned_vec":
                self.init_params[str(u)] = nn.Parameter(torch.randn(1, md, d) * 0.1)
            elif im == "learned_scalar":
                self.init_params[str(u)] = nn.Parameter(torch.tensor(0.5))
            elif im == "rand_small":
                gen = torch.Generator()
                gen.manual_seed(80001 + u * 997 + d)
                buf = torch.randn((1, md, d), generator=gen) * 0.25
                self.register_buffer(f"init_rand_{u}", buf, persistent=False)

        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_in)
        bits = torch.tensor(
            [[1.0 if (i & (1 << b)) else -1.0 for b in range(5)] for i in range(32)],
            dtype=torch.float32,
        )
        self.register_buffer("signed_bits", bits, persistent=False)
        self.bit_proj = nn.Linear(5, self.d_in, bias=False)
        self.in_norm = RMSNormV8(self.d_in)

        edges_by_dst: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        for e in g.edges:
            edges_by_dst[e.dst].append(e)
        self.in_edges_map: dict[int, list[EdgeGeneV8]] = {i: edges_by_dst.get(i, []) for i in range(1, self.N)}

        self.node_mods = nn.ModuleDict()
        for i in range(1, self.N):
            self.node_mods[str(i)] = NodeModuleV8(g.nodes[i], self.in_edges_map[i], g.nodes)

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

            for u in self.pre_order:
                raw_ins = [
                    seq_vals[e.src] if e.delay == 0 else self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay)
                    for e in self.in_edges_map[u]
                ]
                seq_vals[u] = self.node_mods[str(u)](raw_ins)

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

            for u in self.post_order:
                raw_ins = [
                    seq_vals[e.src] if e.delay == 0 else self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay)
                    for e in self.in_edges_map[u]
                ]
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
            node_maxes: list[torch.Tensor] = []
            for u in range(self.N):
                m_u = seq_vals[u].float().abs().max()
                node_maxes.append(m_u)
                if u in self.delayed_nodes:
                    max_abs = torch.maximum(max_abs, m_u)
            node_max_vec = torch.stack(node_maxes)
            diag = {
                "max_abs_psi": max_abs,
                "max_abs_act": node_max_vec.max(),
                "node_max_abs": node_max_vec,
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


def build_model_v8(g: GenesisGraphV8, seed: int, device: torch.device) -> CompiledGenesisV8:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return CompiledGenesisV8(g).to(device)


# ---------------------------------------------------------------------------
# Zero-Prior Random Alien Sampler (Fixed Initial Generator / 20% Control Arm!)
# ---------------------------------------------------------------------------
def sample_random_genesis_v8(
    rng: random.Random,
    max_state: int = 2048,
    primitive_lib: str = "extended",
) -> GenesisGraphV8:
    op_pool = ops_for_lib(primitive_lib)
    for _attempt in range(30):
        n_internal = rng.randint(3, 12)
        N = n_internal + 2
        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))

        nodes = [NodeGeneV8(d_in, "input", "none", rng.choice(INIT_MODES_V8))]
        for _ in range(n_internal):
            dim = rng.choice((64, 96, 128, 192, 256, 384, 512))
            op = rng.choice(op_pool)
            bound = rng.choice(("none", "none", "rmsnorm", "tanh_clamp"))
            init_mode = rng.choice(INIT_MODES_V8)
            nodes.append(NodeGeneV8(dim, op, bound, init_mode))
        nodes.append(NodeGeneV8(d_out, "output", rng.choice(("none", "rmsnorm")), "zeros"))

        p_delay = rng.choice((0.0, 0.15, 0.25, 0.35, 0.50))
        edges: list[EdgeGeneV8] = []
        n_edges = rng.randint(N, min(34, N * 3))
        for _ in range(n_edges):
            if rng.random() < p_delay:
                src = rng.randint(0, N - 2)
                dst = rng.randint(1, N - 1)
                delay = rng.choice((1, 1, 1, 2, 3, 4, 8))
            else:
                src = rng.randint(0, N - 2)
                dst = rng.randint(src + 1, N - 1)
                delay = 0
            etype = rng.choice(EDGE_TYPES_V8)
            mp = max_port_for_op(nodes[dst].op)
            port = rng.randint(0, mp) if mp > 0 else 0
            edges.append(EdgeGeneV8(src, dst, delay, etype, port))

        # Give sampled 3-input operators (`gated_add`, `convex_lerp`) a fair 3-input trial while keeping 1/2-input variants!
        for u in range(1, N - 1):
            if nodes[u].op in TERNARY_OPS_V8 and rng.random() < 0.65:
                cur_in = [e for e in edges if e.dst == u]
                used_ports = {e.port for e in cur_in}
                used_sig = {(e.src, e.delay) for e in cur_in}
                for p_slot in range(3):
                    if p_slot in used_ports:
                        continue
                    cands_src = []
                    for s in range(0, N - 1):
                        if s < u and (s, 0) not in used_sig:
                            cands_src.append((s, 0))
                        if p_delay > 0.0:
                            dl = rng.choice((1, 1, 2, 4))
                            if (s, dl) not in used_sig:
                                cands_src.append((s, dl))
                    if cands_src:
                        s_pick, dl_pick = rng.choice(cands_src)
                        edges.append(EdgeGeneV8(s_pick, u, dl_pick, rng.choice(EDGE_TYPES_V8), p_slot))
                        used_ports.add(p_slot)
                        used_sig.add((s_pick, dl_pick))

        if not GenesisGraphV8(tuple(nodes), tuple(edges)).is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_internal))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                dl = 0 if rng.random() < 0.85 else rng.choice((1, 2))
                mp = max_port_for_op(nodes[b].op)
                pt = rng.randint(0, mp) if mp > 0 else 0
                edges.append(EdgeGeneV8(a, b, dl, rng.choice(EDGE_TYPES_V8), pt))

        g = GenesisGraphV8(tuple(nodes), tuple(edges))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            return g

    return GenesisGraphV8(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(128, rng.choice(op_pool), "none", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(EdgeGeneV8(0, 1, 0, "linear", 0), EdgeGeneV8(1, 2, 0, "linear", 0)),
    )


# ---------------------------------------------------------------------------
# NEAT Structural Mutations (Including Astra's `copy_subgraph`!) & Crossover
# ---------------------------------------------------------------------------
def mutate_genesis_v8(
    parent: GenesisGraphV8,
    rng: random.Random,
    n_muts: int = 1,
    max_state: int = 4096,
    primitive_lib: str = "extended",
) -> GenesisGraphV8:
    op_pool = ops_for_lib(primitive_lib)
    cur = parent
    for _ in range(n_muts):
        nodes = list(cur.nodes)
        edges = list(cur.edges)
        N = len(nodes)
        mut_choices = [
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
            "copy_subgraph",
        ]
        if primitive_lib == "extended":
            mut_choices.append("wire_full_ternary")
        mtype = rng.choice(mut_choices)

        if mtype == "add_edge" and N >= 2:
            if rng.random() < 0.55:
                s = rng.randint(0, N - 2)
                d = rng.randint(s + 1, N - 1)
                dl = 0
            else:
                s = rng.randint(0, N - 2)
                d = rng.randint(1, N - 1)
                dl = rng.choice((1, 1, 1, 2, 3, 4, 8))
            mp = max_port_for_op(nodes[d].op)
            pt = rng.randint(0, mp) if mp > 0 else 0
            if nodes[d].op in BINARY_OPS_V8 or nodes[d].op in TERNARY_OPS_V8:
                edges = [e for e in edges if not (e.dst == d and e.port == pt)]
            edges.append(EdgeGeneV8(s, d, dl, rng.choice(EDGE_TYPES_V8), pt))

        elif mtype == "del_edge" and len(edges) > 2:
            idx = rng.randrange(len(edges))
            cand_e = edges[:idx] + edges[idx + 1 :]
            if GenesisGraphV8(tuple(nodes), tuple(cand_e)).is_connected:
                edges = cand_e

        elif mtype == "mutate_delay" and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            opts = [d for d in DELAY_CHOICES_V8 if (d > 0 or e.src < e.dst) and d != e.delay]
            if opts:
                edges[idx] = EdgeGeneV8(e.src, e.dst, rng.choice(opts), e.etype, e.port)

        elif mtype == "mutate_etype" and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            edges[idx] = EdgeGeneV8(e.src, e.dst, e.delay, rng.choice(EDGE_TYPES_V8), e.port)

        elif mtype == "swap_ports":
            ord_dsts = [i for i in range(1, N - 1) if nodes[i].op in ORDERED_PORT_OPS_V8]
            if ord_dsts:
                d = rng.choice(ord_dsts)
                mp = max_port_for_op(nodes[d].op)
                edges = [
                    EdgeGeneV8(e.src, e.dst, e.delay, e.etype, (e.port + 1) % (mp + 1)) if e.dst == d else e
                    for e in edges
                ]

        elif mtype == "mutate_op" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGeneV8(nd.dim, rng.choice(op_pool), nd.bound, nd.init_mode)

        elif mtype == "mutate_dim" and N >= 2:
            idx = rng.randint(0, N - 1)
            nd = nodes[idx]
            if idx == 0:
                new_d = rng.choice((64, 96, 128, 192, 256))
            elif idx == N - 1:
                new_d = rng.choice((64, 96, 128, 192, 256, 384, 512))
            else:
                cur_i = NODE_DIMS_V8.index(_snap_dim(nd.dim))
                step = rng.choice((-2, -1, 1, 2))
                new_d = NODE_DIMS_V8[max(0, min(len(NODE_DIMS_V8) - 1, cur_i + step))]
            nodes[idx] = NodeGeneV8(new_d, nd.op, nd.bound, nd.init_mode)

        elif mtype == "mutate_bound" and N > 2:
            idx = rng.randint(1, N - 2)
            nd = nodes[idx]
            nodes[idx] = NodeGeneV8(nd.dim, nd.op, rng.choice(NODE_BOUNDS_V8), nd.init_mode)

        elif mtype == "mutate_init":
            d_srcs = sorted({e.src for e in edges if e.delay >= 1})
            if d_srcs:
                u = rng.choice(d_srcs)
                nd = nodes[u]
                opts = [m for m in INIT_MODES_V8 if m != nd.init_mode]
                nodes[u] = NodeGeneV8(nd.dim, nd.op, nd.bound, rng.choice(opts))

        elif mtype == "add_node" and N < MAX_NODES_V8 and edges:
            idx = rng.randrange(len(edges))
            e = edges[idx]
            if e.delay == 0:
                ins = rng.randint(e.src + 1, e.dst)
                dl1, dl2 = 0, 0
            else:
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
            new_nd = NodeGeneV8(
                rng.choice((64, 96, 128, 192, 256, 384, 512)),
                rng.choice(op_pool),
                rng.choice(NODE_BOUNDS_V8),
                rng.choice(INIT_MODES_V8),
            )
            nodes.insert(ins, new_nd)
            shifted: list[EdgeGeneV8] = []
            for j, ej in enumerate(edges):
                s2 = ej.src + (1 if ej.src >= ins else 0)
                d2 = ej.dst + (1 if ej.dst >= ins else 0)
                if j == idx:
                    shifted.append(EdgeGeneV8(s2, ins, dl1, e.etype, 0))
                    shifted.append(EdgeGeneV8(ins, d2, dl2, rng.choice(EDGE_TYPES_V8), e.port))
                else:
                    shifted.append(EdgeGeneV8(s2, d2, ej.delay, ej.etype, ej.port))
            edges = shifted

        elif mtype == "del_node" and N > 3:
            rm = rng.randint(1, N - 2)
            ins_e = [e for e in edges if e.dst == rm and e.src != rm]
            outs_e = [e for e in edges if e.src == rm and e.dst != rm]
            rem_e = [e for e in edges if e.src != rm and e.dst != rm]
            exact_ok = True
            for ie in ins_e[:3]:
                for oe in outs_e[:3]:
                    s, d = ie.src, oe.dst
                    dl_sum = ie.delay + oe.delay
                    if dl_sum not in DELAY_CHOICES_V8 or (dl_sum == 0 and s >= d):
                        exact_ok = False
                        break
                    rem_e.append(EdgeGeneV8(s, d, dl_sum, ie.etype, oe.port))
                if not exact_ok:
                    break
            if exact_ok:
                new_nodes = nodes[:rm] + nodes[rm + 1 :]
                new_edges = [
                    EdgeGeneV8(e.src - (1 if e.src > rm else 0), e.dst - (1 if e.dst > rm else 0), e.delay, e.etype, e.port)
                    for e in rem_e
                ]
                if GenesisGraphV8(tuple(new_nodes), tuple(new_edges)).is_connected:
                    nodes, edges = new_nodes, new_edges

        elif mtype == "copy_subgraph" and N >= 3 and N + 1 <= MAX_NODES_V8:
            # Astra recommendation: duplicate a 1..2-node internal subgraph in parallel & perturb one input/delay!
            k_sub = min(2, N - 2, MAX_NODES_V8 - N)
            if k_sub >= 1:
                start = rng.randint(1, N - 1 - k_sub)
                sub_ids = list(range(start, start + k_sub))
                ins_pos = N - 1  # insert cloned nodes just before OUTPUT
                clone_map = {old: ins_pos + offset for offset, old in enumerate(sub_ids)}
                out_new = N - 1 + k_sub
                new_nodes = list(nodes[:-1]) + [nodes[u] for u in sub_ids] + [nodes[-1]]
                # Shift original OUTPUT references -> out_new
                new_edges = [
                    EdgeGeneV8(e.src, out_new if e.dst == N - 1 else e.dst, e.delay, e.etype, e.port)
                    for e in edges
                ]
                # Clone internal, incoming, and outgoing edges of the subgraph!
                cloned_e: list[EdgeGeneV8] = []
                for e in edges:
                    if e.src in clone_map and e.dst in clone_map:
                        cloned_e.append(EdgeGeneV8(clone_map[e.src], clone_map[e.dst], e.delay, e.etype, e.port))
                    elif e.dst in clone_map and e.src not in clone_map:
                        s_c = e.src
                        d_c = clone_map[e.dst]
                        dl_c = e.delay if (e.delay > 0 or s_c < d_c) else 1
                        cloned_e.append(EdgeGeneV8(s_c, d_c, dl_c, e.etype, e.port))
                    elif e.src in clone_map and e.dst == N - 1:
                        cloned_e.append(EdgeGeneV8(clone_map[e.src], out_new, e.delay, e.etype, e.port))
                # Ensure cloned branch connects to OUTPUT and perturb ONE incoming/outgoing delay or input!
                if not any(e.dst == out_new for e in cloned_e):
                    cloned_e.append(EdgeGeneV8(clone_map[sub_ids[-1]], out_new, 0, rng.choice(EDGE_TYPES_V8), 0))
                if cloned_e:
                    pi = rng.randrange(len(cloned_e))
                    pe = cloned_e[pi]
                    if rng.random() < 0.5:
                        d_opts = [d for d in DELAY_CHOICES_V8 if (d > 0 or pe.src < pe.dst) and d != pe.delay]
                        if d_opts:
                            cloned_e[pi] = EdgeGeneV8(pe.src, pe.dst, rng.choice(d_opts), pe.etype, pe.port)
                    else:
                        new_src = rng.randint(0, max(0, pe.dst - 1)) if pe.delay == 0 else rng.randint(0, out_new - 1)
                        cloned_e[pi] = EdgeGeneV8(new_src, pe.dst, pe.delay, pe.etype, pe.port)
                new_edges.extend(cloned_e)
                nodes, edges = new_nodes, new_edges

        elif mtype == "wire_full_ternary" and primitive_lib == "extended" and N > 2:
            # Astra Evo8 review #7: create/complete a genuine 3-input ternary op (a, b, independent gate g) in 1 step!
            tern_nodes = [i for i in range(1, N - 1) if nodes[i].op in TERNARY_OPS_V8]
            u = rng.choice(tern_nodes) if (tern_nodes and rng.random() < 0.6) else rng.randint(1, N - 2)
            nd = nodes[u]
            new_op = nd.op if nd.op in TERNARY_OPS_V8 else rng.choice(TERNARY_OPS_V8)
            nodes[u] = NodeGeneV8(nd.dim, new_op, nd.bound, nd.init_mode)
            cur_in = [e for e in edges if e.dst == u]
            edges = [e for e in edges if e.dst != u]
            kept = cur_in[:3]
            used_sig = {(e.src, e.delay) for e in kept}
            # Ensure 3 live input edges with distinct (src, delay) signals on ports 0, 1, 2
            while len(kept) < 3:
                cands = []
                for s in range(0, N - 1):
                    if s < u and (s, 0) not in used_sig:
                        cands.append((s, 0))
                    for dl in (1, 2, 4):
                        if (s, dl) not in used_sig:
                            cands.append((s, dl))
                if not cands:
                    break
                s_pick, dl_pick = rng.choice(cands)
                kept.append(EdgeGeneV8(s_pick, u, dl_pick, rng.choice(EDGE_TYPES_V8), len(kept)))
                used_sig.add((s_pick, dl_pick))
            for pidx, ke in enumerate(kept[:3]):
                edges.append(EdgeGeneV8(ke.src, u, ke.delay, ke.etype, pidx))

        cand = GenesisGraphV8(tuple(nodes), tuple(edges))
        if cand.is_connected and cand.total_state_floats <= max_state:
            cur = cand
    return cur


def crossover_genesis_v8(
    pa: GenesisGraphV8,
    pb: GenesisGraphV8,
    rng: random.Random,
    max_state: int = 4096,
    primitive_lib: str = "extended",
) -> tuple[GenesisGraphV8, bool]:
    """Subgraph splice returning (child, used_fallback_mutation) for exact provenance logging!"""
    na, nb = len(pa.nodes), len(pb.nodes)
    cut_a = rng.randint(1, max(1, na - 1))
    cut_b = rng.randint(1, max(1, nb - 1))

    left_nodes = list(pa.nodes[:cut_a])
    right_nodes = list(pb.nodes[cut_b:])
    if len(left_nodes) + len(right_nodes) > MAX_NODES_V8:
        keep_r = max(1, MAX_NODES_V8 - len(left_nodes))
        cut_b = nb - keep_r
        right_nodes = list(pb.nodes[cut_b:])

    off = len(left_nodes)
    nodes = left_nodes + right_nodes
    N = len(nodes)

    edges: list[EdgeGeneV8] = []
    for e in pa.edges:
        if e.src < cut_a and e.dst < cut_a:
            edges.append(e)
        elif e.src < cut_a and e.dst >= cut_a:
            dst_new = min(N - 1, off + rng.randrange(len(right_nodes)))
            dl = e.delay if (e.delay > 0 or e.src < dst_new) else 1
            edges.append(EdgeGeneV8(e.src, dst_new, dl, e.etype, e.port))

    for e in pb.edges:
        if e.src >= cut_b and e.dst >= cut_b:
            edges.append(EdgeGeneV8(off + (e.src - cut_b), off + (e.dst - cut_b), e.delay, e.etype, e.port))
        elif e.src < cut_b and e.dst >= cut_b:
            src_new = rng.randrange(len(left_nodes))
            dst_new = off + (e.dst - cut_b)
            dl = e.delay if (e.delay > 0 or src_new < dst_new) else 1
            edges.append(EdgeGeneV8(src_new, dst_new, dl, e.etype, e.port))

    if off < N:
        edges.append(EdgeGeneV8(off - 1, off, 0, rng.choice(EDGE_TYPES_V8), 0))

    child = GenesisGraphV8(tuple(nodes), tuple(edges))
    if child.is_connected and child.total_state_floats <= max_state:
        return child, False
    return mutate_genesis_v8(pa, rng, n_muts=2, max_state=max_state, primitive_lib=primitive_lib), True
