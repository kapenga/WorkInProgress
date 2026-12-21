"""HilbertDelta Evolution v9 (NM Labs) — Open Graph Engine with Optional Register, 2-Pass Feedback & Real Sparse Switchboard.

Key architectural capabilities (ALL optional — evolution chooses whether & where to use them!):
  1. Optional External 4 MiB Register Access (`reg_read`, `reg_write`):
       - `reg_read`: causal query `q_key` (16-dim) + conditional physical skip gate `r_prob` + value gate.
         Performs sparse 3-level hierarchical lookup (`O(n_l0 + 2*n_l1 + 2*n_leaf)`, NEVER dense 65k scan!)
         with differentiable unnormalized route probability `p0 * p1` (real address gradients from Step 0!).
         Distinguishes physical skipped reads (`r_prob < threshold` / skipped branch) from value-gated reads!
       - `reg_write`: up to 3 ports `(key_src, val_src, write_gate)` writing causally into a tiny
         `16`-slot per-episode sparse scratch buffer (`~1 KiB`/seq, ZERO 4 MiB copy per batch item/step!).
         Strict read-after-write semantics (`t' < t`) overriding ROM on matching keys.
  2. Optional 2-Pass Hidden-Subgraph Refinement Feedback (`FeedbackGeneV9`):
       - Runs a connected hidden subgraph `[start..end]` twice with shared weights per token.
       - Holds token input `x_t` and previous-token histories `h(t-1..t-8)` fixed across passes.
       - Pass 1 captures temporary activation at `src_node`; Pass 2 injects projected (optionally gated)
         feedback into `dst_node`. Persistent histories & scratch writes commit ONCE after Pass 2!
       - Supports `disable_fb_control=True` for exact compute-matched 2-pass-without-feedback ablation!
  3. Optional Real Sparse Switchboard / MoE (`SwitchboardGeneV9`):
       - Top-1 router over 2 or 4 shape-compatible stateless branches (optional cheap `identity` bypass;
         branches may include `silu`, `tanh`, `cos`, `bilinear`, `linear`, `reg_read`).
       - Multiplies selected branch by unnormalized `top1_p` -> exact non-zero task-loss gradient to router
         even with ZERO balancing loss!
       - True sparse dispatch (`sparse_mode=True`) runs ONLY tokens assigned to each branch (ZERO compute &
         ZERO register reads for skipped branches, ZERO dropped tokens, ZERO cross-sequence/future leakage!).
       - Verified against `dense_ref` (`sparse_mode=False`) for exact output & gradient parity (`< 1e-5`).
  4. Full Closed-Loop Structural Accounting & Connected Subgraph Copy Logging:
       - Separates `self_loops`, `multi_node_closed_loops` (src, dst, lag, scc_size), and `delayed_feedforward_edges`.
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

from evo_v8_genesis import (
    ALL_OPS_V8,
    ANATOMY_CLASSES_V8,
    BINARY_OPS_V8,
    CORE_OPS_V8,
    DELAY_CHOICES_V8,
    EDGE_TYPES_V8,
    INIT_MODES_V8,
    MAX_NODES_V8,
    MAX_PARAMS_V8,
    MAX_STATE_V8,
    NODE_BOUNDS_V8,
    NODE_DIMS_V8,
    ORDERED_PORT_OPS_V8,
    TERNARY_OPS_V8,
    VOCAB_SIZE,
    EdgeGeneV8,
    NodeGeneV8,
    NodeModuleV8,
    _bfs,
    _snap_delay,
    _snap_dim,
    _tarjan_sccs,
    _topo_sort_subset,
)
from evo_v9_worlds import (
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    PUBLIC_VAL_BASIS,
    REG_KEY_DIM,
    REG_SLOT_BYTES,
    REG_VAL_DIM,
    SCRATCH_ACTIVE_SLOTS,
    DeviceWorldStore,
)

REGISTER_OPS_V9: tuple[str, ...] = ("reg_read", "reg_write")
ANATOMY_CLASSES_V9: tuple[str, ...] = ANATOMY_CLASSES_V8


def _is_cuda_capturing(device: torch.device) -> bool:
    """Device-guarded CUDA Graph capture predicate (100% CPU-portable even when CUDA is hidden!)."""
    return (device.type == "cuda") and torch.cuda.is_current_stream_capturing()
ALL_OPS_V9: tuple[str, ...] = ALL_OPS_V8 + REGISTER_OPS_V9
ORDERED_PORT_OPS_V9: tuple[str, ...] = ORDERED_PORT_OPS_V8 + ("reg_write",)
BRANCH_OPS_V9: tuple[str, ...] = ("identity", "linear", "silu", "tanh", "cos", "relu", "reg_read")


def ops_for_lib_v9(primitive_lib: str = "evo9") -> tuple[str, ...]:
    if str(primitive_lib) == "core":
        return CORE_OPS_V8
    if str(primitive_lib) == "evo8":
        return ALL_OPS_V8
    return ALL_OPS_V9


def max_port_for_op_v9(op: str) -> int:
    if op in TERNARY_OPS_V8 or op == "reg_write":
        return 2
    if op in ("sub", "safe_div", "dot_proj", "bilinear"):
        return 1
    return 0


@dataclass(frozen=True)
class FeedbackGeneV9:
    """Optional 2-pass shared-weight refinement on a connected hidden subgraph `[start_node..end_node]`."""
    enabled: bool = False
    start_node: int = 1
    end_node: int = 1
    src_node: int = 1
    dst_node: int = 1
    gated: bool = True
    disable_fb_control: bool = False  # True = compute-matched 2-pass control with feedback path zeroed!

    def to_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "start_node": int(self.start_node),
            "end_node": int(self.end_node),
            "src_node": int(self.src_node),
            "dst_node": int(self.dst_node),
            "gated": bool(self.gated),
            "disable_fb_control": bool(self.disable_fb_control),
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "FeedbackGeneV9 | None":
        if not d or not d.get("enabled", False):
            return None
        return cls(
            enabled=True,
            start_node=int(d.get("start_node", 1)),
            end_node=int(d.get("end_node", 1)),
            src_node=int(d.get("src_node", 1)),
            dst_node=int(d.get("dst_node", 1)),
            gated=bool(d.get("gated", True)),
            disable_fb_control=bool(d.get("disable_fb_control", False)),
        )


@dataclass(frozen=True)
class SwitchboardGeneV9:
    """Optional sparse top-1 MoE switchboard attached to an internal node `node_idx`."""
    node_idx: int
    branch_ops: tuple[str, ...]  # length 2 or 4; branch 0 may be "identity" bypass!
    hidden_dim: int = 128

    def to_dict(self) -> dict:
        return {
            "node_idx": int(self.node_idx),
            "branch_ops": list(self.branch_ops),
            "hidden_dim": int(self.hidden_dim),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SwitchboardGeneV9":
        bops = tuple(str(x) for x in d.get("branch_ops", ("identity", "silu")))
        if len(bops) not in (2, 4):
            bops = (bops + ("silu", "tanh"))[:2]
        return cls(
            node_idx=int(d["node_idx"]),
            branch_ops=bops,
            hidden_dim=_snap_dim(int(d.get("hidden_dim", 128)), 64, 512),
        )


def _enforce_arity_and_canonicalize_v9(nodes: list[NodeGeneV8], edges: list[EdgeGeneV8]) -> list[EdgeGeneV8]:
    """Strict arity enforcement (<=2 binary, <=3 ternary & reg_write) + contiguous port canonicalization."""
    by_dst: dict[int, list[EdgeGeneV8]] = defaultdict(list)
    for e in edges:
        dst_nd = nodes[e.dst]
        src_nd = nodes[e.src]
        et = e.etype if e.etype in EDGE_TYPES_V8 else "direct"
        if dst_nd.op == "concat_proj":
            et = "direct"
        elif src_nd.dim != dst_nd.dim and et == "scale":
            et = "direct"
        mp = max_port_for_op_v9(dst_nd.op)
        pt = max(0, min(mp, int(e.port))) if mp > 0 else 0
        by_dst[e.dst].append(EdgeGeneV8(e.src, e.dst, e.delay, et, pt))

    out: list[EdgeGeneV8] = []
    for dst in sorted(by_dst.keys()):
        elist = by_dst[dst]
        op = nodes[dst].op
        seen_k: set[tuple[int, int, int, int]] = set()
        dedup: list[EdgeGeneV8] = []
        for e in elist:
            k = (e.src, e.dst, e.delay, e.port if op in ORDERED_PORT_OPS_V9 else 0)
            if k not in seen_k:
                seen_k.add(k)
                dedup.append(e)

        max_arity = 2 if op in BINARY_OPS_V8 else (3 if (op in TERNARY_OPS_V8 or op == "reg_write") else 0)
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
            if len(dedup) >= 2:
                dedup.sort(key=lambda x: (x.port, x.delay, x.src))
                dedup = [EdgeGeneV8(e.src, e.dst, e.delay, e.etype, idx) for idx, e in enumerate(dedup)]

        if len(dedup) == 1 and dedup[0].port != 0:
            dedup = [EdgeGeneV8(dedup[0].src, dedup[0].dst, dedup[0].delay, dedup[0].etype, 0)]
        elif op in ORDERED_PORT_OPS_V9 and len(dedup) >= 2:
            dedup.sort(key=lambda x: (x.port, x.delay, x.src))
            if op not in BINARY_OPS_V8 and op not in TERNARY_OPS_V8 and op != "reg_write":
                if all(e.port >= 1 for e in dedup):
                    dedup = [EdgeGeneV8(e.src, e.dst, e.delay, e.etype, 0) for e in dedup]

        dedup.sort(key=lambda x: (x.port, x.delay, x.src))
        out.extend(dedup)

    out.sort(key=lambda x: (x.dst, x.port, x.delay, x.src))
    return out


@dataclass(frozen=True)
class GenesisGraphV9:
    """Zero-template Evo9 temporal computational graph with optional register, 2-pass feedback & switchboards."""
    nodes: tuple[NodeGeneV8, ...]
    edges: tuple[EdgeGeneV8, ...]
    feedback: FeedbackGeneV9 | None = None
    switchboards: tuple[SwitchboardGeneV9, ...] = ()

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
                op = nd.op if nd.op in ALL_OPS_V9 else "tanh"
                b = nd.bound if nd.bound in NODE_BOUNDS_V8 else "none"
                clean_nodes.append(NodeGeneV8(_snap_dim(nd.dim, 64, 1024), op, b, im))

        raw_edges: list[EdgeGeneV8] = []
        for e in self.edges:
            if not (0 <= e.src < N and 0 < e.dst < N):
                continue
            if e.src == N - 1:
                continue
            dl = _snap_delay(e.delay)
            if dl == 0 and e.src >= e.dst:
                continue
            raw_edges.append(EdgeGeneV8(e.src, e.dst, dl, e.etype, int(e.port)))

        active_edges = _enforce_arity_and_canonicalize_v9(clean_nodes, raw_edges)

        # Prune dead nodes not on any directed path INPUT -> OUTPUT.
        # Represent causal write->future-read scratch dependencies so live `reg_write` nodes feeding
        # live `reg_read` nodes (or switchboards containing `reg_read`) are NEVER pruned away!
        fwd_adj: dict[int, list[int]] = defaultdict(list)
        rev_adj: dict[int, list[int]] = defaultdict(list)
        for e in active_edges:
            fwd_adj[e.src].append(e.dst)
            rev_adj[e.dst].append(e.src)

        reach_fwd = _bfs({0}, fwd_adj)
        sb_reg_nodes = {sb.node_idx for sb in self.switchboards if "reg_read" in sb.branch_ops and 0 < sb.node_idx < N - 1}
        write_nodes = [i for i in range(1, N - 1) if clean_nodes[i].op == "reg_write" and i in reach_fwd]
        read_nodes = [i for i in range(1, N - 1) if (clean_nodes[i].op == "reg_read" or i in sb_reg_nodes) and i in reach_fwd]
        # Only backward reachability traverses causal write->read scratch dependencies:
        # every surviving node MUST still have real incoming edges from INPUT!
        for wn in write_nodes:
            for rn in read_nodes:
                if wn != rn:
                    rev_adj[rn].append(wn)

        reach_bwd = _bfs({N - 1}, rev_adj)
        live = (reach_fwd & reach_bwd) | {0, N - 1}
        live_sorted = sorted(live)
        remap = {old: new for new, old in enumerate(live_sorted)}

        pruned_nodes = [clean_nodes[old] for old in live_sorted]
        pruned_edges = [
            EdgeGeneV8(remap[e.src], remap[e.dst], e.delay, e.etype, e.port)
            for e in active_edges
            if e.src in live and e.dst in live
        ]
        pruned_edges = _enforce_arity_and_canonicalize_v9(pruned_nodes, pruned_edges)

        # Canonicalize inactive init_mode on nodes with NO outgoing delayed edges!
        delayed_srcs = {e.src for e in pruned_edges if e.delay >= 1}
        final_nodes: list[NodeGeneV8] = []
        for i, nd in enumerate(pruned_nodes):
            im = nd.init_mode if i in delayed_srcs else "zeros"
            final_nodes.append(NodeGeneV8(nd.dim, nd.op, nd.bound, im))

        # Remap & canonicalize optional 2-pass FeedbackGeneV9 (strictly internal nodes 1..M-2!)
        M = len(final_nodes)
        clean_fb: FeedbackGeneV9 | None = None
        if self.feedback is not None and self.feedback.enabled and M >= 3:
            s_old, e_old = self.feedback.start_node, self.feedback.end_node
            src_old, dst_old = self.feedback.src_node, self.feedback.dst_node
            if src_old in remap and dst_old in remap:
                src_n, dst_n = remap[src_old], remap[dst_old]
                if 1 <= src_n <= M - 2 and 1 <= dst_n <= M - 2:
                    st_n = remap[s_old] if s_old in remap else min(src_n, dst_n)
                    en_n = remap[e_old] if e_old in remap else max(src_n, dst_n)
                    st_n = max(1, min(st_n, dst_n, src_n))
                    en_n = min(M - 2, max(en_n, dst_n, src_n))
                    # Keep 2-pass subgraph compact (<= 4 nodes)
                    if en_n - st_n <= 3:
                        clean_fb = FeedbackGeneV9(
                            enabled=True,
                            start_node=st_n,
                            end_node=en_n,
                            src_node=src_n,
                            dst_node=dst_n,
                            gated=bool(self.feedback.gated),
                            disable_fb_control=bool(self.feedback.disable_fb_control),
                        )

        # Remap & canonicalize optional SwitchboardGeneV9 list (at most 1 per live internal node, max 2 total!)
        sb_by_node: dict[int, SwitchboardGeneV9] = {}
        for sb in self.switchboards:
            if sb.node_idx in remap:
                ni = remap[sb.node_idx]
                if 1 <= ni <= M - 2 and ni not in sb_by_node and len(sb_by_node) < 2:
                    bops = tuple(op if op in BRANCH_OPS_V9 else "silu" for op in sb.branch_ops)
                    if len(bops) not in (2, 4):
                        bops = (bops + ("silu", "tanh"))[:2]
                    sb_by_node[ni] = SwitchboardGeneV9(ni, bops, _snap_dim(sb.hidden_dim, 64, 512))
        clean_sbs = tuple(sb_by_node[k] for k in sorted(sb_by_node.keys()))

        object.__setattr__(self, "nodes", tuple(final_nodes))
        object.__setattr__(self, "edges", tuple(pruned_edges))
        object.__setattr__(self, "feedback", clean_fb)
        object.__setattr__(self, "switchboards", clean_sbs)

    @property
    def is_connected(self) -> bool:
        N = len(self.nodes)
        adj: dict[int, list[int]] = defaultdict(list)
        for e in self.edges:
            adj[e.src].append(e.dst)
        return (N - 1) in _bfs({0}, adj)

    @property
    def delayed_node_max_delay(self) -> dict[int, int]:
        md: dict[int, int] = {}
        for e in self.edges:
            if e.delay >= 1:
                md[e.src] = max(md.get(e.src, 0), e.delay)
        return md

    @property
    def delay_state_floats(self) -> int:
        """Persistent delay-history state floats (governed by `max_state`, e.g. 2,048 floats)."""
        md = self.delayed_node_max_delay
        return sum(self.nodes[u].dim * d for u, d in md.items())

    @property
    def total_state_floats(self) -> int:
        """Alias for `delay_state_floats` (delay-history budget; scratch buffer is tracked separately!)."""
        return self.delay_state_floats

    @property
    def has_reg_writer(self) -> bool:
        return any(nd.op == "reg_write" for nd in self.nodes)

    @property
    def scratch_state_floats(self) -> int:
        """Per-episode writable scratch FP32 elements (`16 * (16 + 16 + 1) = 528` floats) when `reg_write` is present."""
        return SCRATCH_ACTIVE_SLOTS * (REG_KEY_DIM + REG_VAL_DIM + 1) if self.has_reg_writer else 0

    @property
    def scratch_state_bytes(self) -> int:
        """Exact live bytes of per-episode scratch state (`528 * 4 B + 1 int64 cursor = 2,120 B`)."""
        return (self.scratch_state_floats * 4 + 8) if self.has_reg_writer else 0

    @property
    def combined_live_state_bytes(self) -> int:
        """Combined live recurrent bytes per row: FP32 delay histories + per-episode scratch + int64 cursor."""
        return self.delay_state_floats * 4 + self.scratch_state_bytes

    @property
    def uses_register(self) -> bool:
        if any(nd.op in REGISTER_OPS_V9 for nd in self.nodes):
            return True
        return any("reg_read" in sb.branch_ops for sb in self.switchboards)

    @property
    def has_switchboard(self) -> bool:
        return len(self.switchboards) > 0

    @property
    def has_2pass_feedback(self) -> bool:
        return self.feedback is not None and self.feedback.enabled

    @property
    def recur_iters(self) -> int:
        return 1  # Evo5 TTC probe compatibility; 2-pass refinement is handled via FeedbackGeneV9!

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "feedback": self.feedback.to_dict() if self.feedback is not None else None,
            "switchboards": [s.to_dict() for s in self.switchboards],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GenesisGraphV9":
        return cls(
            nodes=tuple(NodeGeneV8.from_dict(x) for x in d["nodes"]),
            edges=tuple(EdgeGeneV8.from_dict(x) for x in d["edges"]),
            feedback=FeedbackGeneV9.from_dict(d.get("feedback")),
            switchboards=tuple(SwitchboardGeneV9.from_dict(x) for x in d.get("switchboards", [])),
        )

    @property
    def canonical_key(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
        an = analyze_anatomy_v9(self)
        tags = ""
        if self.uses_register:
            tags += "R"
        if self.has_2pass_feedback:
            tags += "F"
        if self.has_switchboard:
            tags += "S"
        t_str = f"_{tags}" if tags else ""
        return f"G9_{an['anatomy_class'][:6]}{t_str}_N{len(self.nodes)}_S{self.total_state_floats}_{h}"


def partition_graph_v9(g: GenesisGraphV9) -> dict:
    """Partition nodes into `pre_order` (parallel), `core_order` (sequential), and `post_order` (parallel).
    Any node inside a cyclic SCC, inside an active 2-pass Feedback subgraph, OR using `reg_write` (causal
    scratch write) + downstream `reg_read` runs in `core_order` so read-after-write is 100% causal!"""
    N = len(g.nodes)
    all_adj: dict[int, list[int]] = defaultdict(list)
    for e in g.edges:
        all_adj[e.src].append(e.dst)

    sccs = _tarjan_sccs(N, all_adj)
    self_loops = {e.src for e in g.edges if e.src == e.dst and e.delay >= 1}
    cyclic_sccs: list[list[int]] = []
    cycle_nodes: set[int] = set()
    for comp in sccs:
        if len(comp) > 1 or (len(comp) == 1 and comp[0] in self_loops):
            cyclic_sccs.append(sorted(comp))
            cycle_nodes.update(comp)

    # Nodes forced into sequential per-token core: cyclic SCCs + 2-pass feedback subgraph + scratch write/read!
    forced_core = set(cycle_nodes)
    if g.feedback is not None and g.feedback.enabled:
        forced_core.update(range(g.feedback.start_node, g.feedback.end_node + 1))
    has_reg_write = any(nd.op == "reg_write" for nd in g.nodes)
    if has_reg_write:
        for i, nd in enumerate(g.nodes):
            if nd.op in REGISTER_OPS_V9:
                forced_core.add(i)
        for sb in g.switchboards:
            if "reg_read" in sb.branch_ops:
                forced_core.add(sb.node_idx)

    if not forced_core:
        non_in = set(range(1, N))
        return {
            "pre_order": _topo_sort_subset(non_in, list(g.edges)),
            "core_order": [],
            "post_order": [],
            "cycle_nodes": set(),
            "cyclic_sccs": [],
        }

    # Convex closure over ALL edges (delay==0 AND delay>=1!) so no delayed edge can ever cross
    # core -> pre or post -> core, and pre/post stay strictly acyclic over ALL edges!
    bwd: dict[int, list[int]] = defaultdict(list)
    for e in g.edges:
        bwd[e.dst].append(e.src)
    core_set = (_bfs(forced_core, all_adj) & _bfs(forced_core, bwd)) - {0, N - 1}
    post_set = (_bfs(core_set, all_adj) - core_set) - {0}
    pre_set = (set(range(1, N)) - core_set - post_set) - {0}

    return {
        "pre_order": _topo_sort_subset(pre_set, list(g.edges)),
        "core_order": sorted(core_set),
        "post_order": _topo_sort_subset(post_set, list(g.edges)),
        "cycle_nodes": cycle_nodes,
        "cyclic_sccs": cyclic_sccs,
    }


def analyze_anatomy_v9(g: GenesisGraphV9) -> dict:
    """Honest Evo9 anatomy analyzer: closed loops vs self-loops vs delayed FF, register, feedback, switchboard."""
    part = partition_graph_v9(g)
    cyc = part["cycle_nodes"]
    cyclic_sccs = part["cyclic_sccs"]
    scc_id: dict[int, int] = {}
    scc_size: dict[int, int] = {}
    for cid, comp in enumerate(cyclic_sccs):
        for u in comp:
            scc_id[u] = cid
            scc_size[u] = len(comp)

    md = g.delayed_node_max_delay
    delayed_edges = [e for e in g.edges if e.delay >= 1]
    in_deg = defaultdict(int)
    in_edges_by_dst: dict[int, list[EdgeGeneV8]] = defaultdict(list)
    for e in g.edges:
        in_deg[e.dst] += 1
        in_edges_by_dst[e.dst].append(e)

    fb_max_delay: dict[int, int] = {}
    self_loops_list: list[dict] = []
    multi_node_closed_loops: list[dict] = []
    delayed_ff_edges: list[dict] = []

    for e in delayed_edges:
        if e.src == e.dst:
            fb_max_delay[e.src] = max(fb_max_delay.get(e.src, 0), e.delay)
            self_loops_list.append({"node": e.src, "op": g.nodes[e.src].op, "lag": e.delay})
        elif e.src in scc_id and e.dst in scc_id and scc_id[e.src] == scc_id[e.dst]:
            fb_max_delay[e.src] = max(fb_max_delay.get(e.src, 0), e.delay)
            multi_node_closed_loops.append({
                "src": e.src, "dst": e.dst, "lag": e.delay, "scc_size": scc_size[e.src],
            })
        else:
            delayed_ff_edges.append({"src": e.src, "dst": e.dst, "lag": e.delay})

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
        (acls == "single_vector_recurrent") and (n_cycle_vecs == 1) and (len(md) == 1) and (tot_delay_slots == 1)
    )
    cyc_state_by_node = {u: fb_max_delay[u] * g.nodes[u].dim for u in cycle_delayed_sources}
    cyc_state_tot = sum(cyc_state_by_node.values())
    state_conc_rec = float(max(cyc_state_by_node.values())) / float(cyc_state_tot) if cyc_state_tot > 0 else 0.0

    mul_ops = {"mul", "complex_mul", "bilinear", "dot_proj"}
    gate_ops = {"gated_add", "convex_lerp"}

    def _is_full_ternary(u: int) -> bool:
        if g.nodes[u].op not in gate_ops:
            return False
        el = in_edges_by_dst[u]
        if len(el) < 3:
            return False
        sig = [(e.src, e.delay) for e in el[:3]]
        return len(set(sig)) >= 2 and (sig[2] != sig[0] or sig[2] != sig[1])

    n_reg_read = sum(1 for nd in g.nodes if nd.op == "reg_read") + sum(
        1 for sb in g.switchboards if "reg_read" in sb.branch_ops
    )
    n_reg_write = sum(1 for nd in g.nodes if nd.op == "reg_write")
    sb_branches = sum(len(sb.branch_ops) for sb in g.switchboards)

    # Compact structural signature (for structural novelty distance!)
    op_hist = tuple(sorted(nd.op for nd in g.nodes[1:-1]))
    sig_str = f"{acls}|R{int(g.uses_register)}|F{int(g.has_2pass_feedback)}|S{len(g.switchboards)}|L{len(multi_node_closed_loops)}|{','.join(op_hist)}"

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
        "self_loops": self_loops_list,
        "multi_node_closed_loops": multi_node_closed_loops,
        "delayed_feedforward_edges": delayed_ff_edges,
        "has_multi_hop_feedback": bool(len(multi_node_closed_loops) > 0),
        "max_delay": max((e.delay for e in g.edges), default=0),
        "total_delay_slots": int(tot_delay_slots),
        "cyclic_state_floats": int(cyc_state_tot),
        "state_concentration": round(state_conc_rec, 4),
        "pre_parallel_nodes": len(part["pre_order"]),
        "core_nodes": len(part["core_order"]),
        "post_parallel_nodes": len(part["post_order"]),
        "has_mul_in_cycle": any(g.nodes[u].op in mul_ops and in_deg[u] >= 2 for u in cyc),
        "has_full_ternary_gate_in_cycle": any(_is_full_ternary(u) for u in cyc),
        "has_gate_in_cycle": any(_is_full_ternary(u) for u in cyc),
        "has_sub_in_cycle": any(g.nodes[u].op == "sub" and in_deg[u] >= 2 for u in cyc),
        "uses_register": bool(g.uses_register),
        "n_reg_reads": int(n_reg_read),
        "n_reg_writes": int(n_reg_write),
        "has_2pass_feedback": bool(g.has_2pass_feedback),
        "has_switchboard": bool(g.has_switchboard),
        "n_switchboards": len(g.switchboards),
        "n_switchboard_branches": int(sb_branches),
        "non_zero_inits": sorted({g.nodes[u].init_mode for u in md.keys() if g.nodes[u].init_mode != "zeros"}),
        "structural_signature": sig_str,
    }


def graph_diagram_v9(g: GenesisGraphV9) -> str:
    part = partition_graph_v9(g)
    cyc = part["cycle_nodes"]
    sb_map = {sb.node_idx: sb for sb in g.switchboards}
    init_tag = {"zeros": "", "ones": "@1", "rand_small": "@R", "learned_vec": "@Lv", "learned_scalar": "@Ls"}
    op_abbr = {"gated_add": "gadd", "convex_lerp": "clrp", "reg_read": "R_RD", "reg_write": "R_WR"}
    bits = []
    for i, nd in enumerate(g.nodes):
        star = "*" if i in cyc else ""
        b_ch = "~" if nd.bound == "rmsnorm" else ("!" if nd.bound == "tanh_clamp" else "")
        it = init_tag.get(nd.init_mode, "")
        sb_s = f"[SW{len(sb_map[i].branch_ops)}]" if i in sb_map else ""
        if i == 0:
            bits.append(f"0:IN({nd.dim}){it}")
        elif i == len(g.nodes) - 1:
            bits.append(f"{i}:OUT({nd.dim})")
        else:
            lbl = op_abbr.get(nd.op, nd.op[:4])
            bits.append(f"{i}:{lbl}{b_ch}({nd.dim}){star}{it}{sb_s}")
    if g.feedback is not None and g.feedback.enabled:
        bits.append(f"2P[{g.feedback.start_node}..{g.feedback.end_node}:{g.feedback.src_node}->{g.feedback.dst_node}]")
    dels = [f"{e.src}->{e.dst}[t-{e.delay}]" for e in g.edges if e.delay >= 1]
    d_str = "D:" + ",".join(dels[:4]) + ("..." if len(dels) > 4 else "") if dels else "ACYCLIC"
    return " ".join(bits[:6]) + (" ..." if len(bits) > 6 else "") + f" | {d_str}"


def structural_distance_v9(sig_a: str, sig_b: str) -> float:
    """Jaccard + discrete feature distance between two structural signatures (for novelty niche!)."""
    pa = sig_a.split("|")
    pb = sig_b.split("|")
    if len(pa) < 6 or len(pb) < 6:
        return 1.0 if sig_a != sig_b else 0.0
    disc = sum(1.0 for a, b in zip(pa[:5], pb[:5]) if a != b) / 5.0
    sa = set(pa[5].split(",")) if pa[5] else set()
    sb = set(pb[5].split(",")) if pb[5] else set()
    jacc = 1.0 - (len(sa & sb) / max(1, len(sa | sb)))
    return 0.55 * disc + 0.45 * jacc


# ---------------------------------------------------------------------------
# Sparse 3-Level External Register Read / Write Modules (O(1) Sparse, ZERO 65k Scan!)
# ---------------------------------------------------------------------------
class SparseRegisterReadV9(nn.Module):
    """Differentiable 3-level sparse indexed lookup over the 4 MiB external store + 16-slot causal scratch!

    Distinguishes:
      - `physical_skip`: read gate `r_prob < skip_thresh` (or world_id < 0 / disable_reads) -> 0 bytes read!
      - `value_gated`:   read executed physically, then output gate `v_gate` attenuated value!
    """

    def __init__(self, in_dim: int, out_dim: int, bound: str = "none"):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.bound = bound
        self.q_proj = nn.Linear(in_dim, REG_KEY_DIM, bias=True)
        self.skip_head = nn.Linear(in_dim, 1, bias=True)
        # Positive initial bias so fresh register nodes read cleanly and only physically skip when learned (< 0.25)!
        nn.init.zeros_(self.skip_head.weight)
        nn.init.constant_(self.skip_head.bias, 2.0)
        self.val_gate = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.constant_(self.val_gate.bias, 1.0)
        # Public world-independent value-bus alphabet (like ASCII readout wires) + payload[16] + conf + found!
        self.register_buffer("pub_val_basis", torch.tensor(PUBLIC_VAL_BASIS, dtype=torch.float32), persistent=False)
        self.out_proj = nn.Linear(REG_VAL_DIM + 64 + 2, out_dim, bias=True)
        self.norm = nn.RMSNorm(out_dim) if bound == "rmsnorm" else None
        # Upper BSP routing uses fixed deterministic hypercube temperatures (no zero-gradient dead params!);
        # Leaf softmax sharpness `log_tl` is learned directly via end-to-end CE gradients!
        self.t0_const = 4.0
        self.t1_const = 4.0
        self.log_tl = nn.Parameter(torch.tensor(math.log(2.0)))

    def forward_read(
        self,
        x: torch.Tensor,
        world_store: DeviceWorldStore | None,
        world_ids: torch.Tensor | None,
        scratch_k: torch.Tensor | None = None,
        scratch_v: torch.Tensor | None = None,
        scratch_valid: torch.Tensor | None = None,
        disable_reads: bool = False,
        stats_acc: dict | None = None,
    ) -> torch.Tensor:
        """True O(1) sparse 3-level lookup: compacts ONLY active non-skipped positions BEFORE gathering,
        NEVER materializes/casts whole 4 MiB worlds, and returns exact 0.0 on legacy/skipped rows!"""
        orig_ndim = x.ndim
        dt = x.dtype
        device = x.device
        capturing = _is_cuda_capturing(device)
        with torch.amp.autocast("cuda", enabled=False):
            x_f = x.float()
            if orig_ndim == 2:
                x3 = x_f.unsqueeze(1)  # [N, 1, D]
            else:
                x3 = x_f               # [B, T, D]
            B, T, _ = x3.shape
            M = B * T

            # Causal read-skip decision & value gate
            r_prob = torch.sigmoid(self.skip_head(x3)).squeeze(-1)  # [B, T]
            v_gate = torch.sigmoid(self.val_gate(x3))               # [B, T, out_dim]

            if disable_reads or (world_store is None and scratch_k is None):
                if stats_acc is not None and not capturing:
                    stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + M
                    stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                z = torch.zeros((B, T, self.out_dim), device=device, dtype=dt)
                return z.squeeze(1) if orig_ndim == 2 else z

            q_key = F.normalize(self.q_proj(x3), dim=-1, eps=1e-6)  # [B, T, 16]

            # Legacy episodes (`world_id < 0`) NEVER touch external ROM!
            if world_ids is not None and world_store is not None:
                has_world = (world_ids >= 0).unsqueeze(1).expand(B, T)
            else:
                has_world = torch.zeros((B, T), device=device, dtype=torch.bool)

            # During training keep smooth differentiable gate on all world tokens so noisy early reads
            # never kill q_proj; during eval physically skip `r_prob < 0.25` (0 bytes gathered!).
            if self.training:
                phys_mask = has_world
            else:
                phys_mask = has_world & (r_prob >= 0.25)

            rom_val = torch.zeros((B, T, REG_VAL_DIM), device=device, dtype=torch.float32)
            rom_conf = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
            bytes_per_lookup = 0
            n_phys = 0
            mat_gather_bytes = 0

            if world_store is not None and world_ids is not None:
                # Compact ONLY active eligible positions BEFORE indexing the external store!
                # Zero intermediate tensors ever scale as `B * 65,536`!
                phys_flat = phys_mask.reshape(M)
                active_idx = torch.nonzero(phys_flat, as_tuple=False).squeeze(-1)
                n_phys = int(active_idx.numel())

                if n_phys > 0:
                    n_l0, n_l1, n_leaf = world_store.n_l0, world_store.n_l1, world_store.n_leaf
                    W_store = int(world_store.keys.shape[0])
                    is_large_store = (n_l0 * n_l1) > 128
                    if self.training and not is_large_store:
                        # Smooth full-table training over the compact 512-slot store so q_proj always gets
                        # a clean gradient from the true slot at random init; eval() ALWAYS runs strict top-4/top-4!
                        k0_sel = n_l0
                        k1_sel = n_l0 * n_l1
                    else:
                        k0_sel = min(4, n_l0)
                        k1_sel = min(4, k0_sel * n_l1)
                    bytes_per_lookup = (n_l0 + k0_sel * n_l1) * REG_KEY_DIM * 2 + (k1_sel * n_leaf) * REG_SLOT_BYTES

                    q_act = q_key.reshape(M, REG_KEY_DIM)[active_idx]  # [N_act, 16]
                    w_act = world_ids.unsqueeze(1).expand(B, T).reshape(M)[active_idx].clamp(0, W_store - 1)  # [N_act]
                    tl = self.log_tl.clamp(-0.5, 3.8).exp()

                    # Level 0: direct slice ONLY active rows' L0 directory `[N_act, n_l0, 16]` (2 KiB/tok on 4 MiB!)
                    l0_raw = world_store.l0_keys[w_act]  # [N_act, n_l0, 16] fp16/fp32
                    mat_gather_bytes += int(l0_raw.numel() * l0_raw.element_size())
                    l0_k = l0_raw.float()
                    occ0 = (l0_k.abs().sum(dim=-1) > 1e-3)  # [N_act, n_l0]
                    s0 = (torch.einsum("nd,ngd->ng", q_act, l0_k) * self.t0_const).masked_fill(~occ0, -1e4)
                    p0 = F.softmax(s0, dim=-1)
                    top0_p, top0_i = torch.topk(p0, k=k0_sel, dim=-1)  # [N_act, k0]

                    # Level 1: direct fancy-index ONLY selected `k0` super-pages `[N_act, k0, n_l1, 16]` (4 KiB/tok!)
                    l1_raw = world_store.l1_keys[w_act.unsqueeze(1), top0_i]  # [N_act, k0, n_l1, 16]
                    mat_gather_bytes += int(l1_raw.numel() * l1_raw.element_size())
                    l1_sel = l1_raw.float()
                    occ1 = (l1_sel.abs().sum(dim=-1) > 1e-3)
                    s1 = (torch.einsum("nd,nkmd->nkm", q_act, l1_sel) * self.t1_const).masked_fill(~occ1, -1e4)
                    p1_in = F.softmax(s1, dim=-1) * occ1.float()
                    p1_joint = (top0_p.unsqueeze(-1) * p1_in).reshape(n_phys, k0_sel * n_l1)
                    _, top1_flat_i = torch.topk(p1_joint, k=k1_sel, dim=-1)  # [N_act, k1]

                    k0_pos = top1_flat_i // n_l1
                    g1_id = top1_flat_i % n_l1
                    g0_id = torch.gather(top0_i, -1, k0_pos)
                    page_id = g0_id * n_l1 + g1_id  # [N_act, k1]

                    # Level 2 (Leaf): zero-copy paged view -> direct fancy-index ONLY `k1` leaf pages (8 KiB/tok!)
                    keys_paged_v = world_store.keys.view(W_store, n_l0 * n_l1, n_leaf, REG_KEY_DIM)
                    vals_paged_v = world_store.vals.view(W_store, n_l0 * n_l1, n_leaf, REG_VAL_DIM)
                    lk_raw = keys_paged_v[w_act.unsqueeze(1), page_id]  # [N_act, k1, n_leaf, 16]
                    lv_raw = vals_paged_v[w_act.unsqueeze(1), page_id]  # [N_act, k1, n_leaf, 16]
                    mat_gather_bytes += int(lk_raw.numel() * lk_raw.element_size() + lv_raw.numel() * lv_raw.element_size())
                    leaf_k = lk_raw.float()
                    leaf_v = lv_raw.float()
                    occ_l = (leaf_k.abs().sum(dim=-1) > 1e-3)  # [N_act, k1, n_leaf]

                    sim_raw = torch.einsum("nd,nkld->nkl", q_act, leaf_k)  # [N_act, k1, n_leaf]
                    joint_s = (sim_raw * tl).masked_fill(~occ_l, -1e4).reshape(n_phys, k1_sel * n_leaf)
                    has_any_occ = occ_l.any(dim=(-1, -2)).unsqueeze(-1).float()  # [N_act, 1]
                    w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ
                    val_act = torch.einsum("nm,nmd->nd", w_leaf, leaf_v.reshape(n_phys, k1_sel * n_leaf, REG_VAL_DIM))
                    best_sim = sim_raw.masked_fill(~occ_l, -1.0).amax(dim=(-1, -2)).unsqueeze(-1)
                    conf_act = torch.sigmoid((best_sim - 0.55) * 10.0) * has_any_occ

                    r_act = r_prob.reshape(M)[active_idx].unsqueeze(-1)
                    val_act = val_act * r_act
                    conf_act = conf_act * r_act

                    rom_val_flat = rom_val.reshape(M, REG_VAL_DIM).clone()
                    rom_conf_flat = rom_conf.reshape(M, 1).clone()
                    rom_val_flat[active_idx] = val_act
                    rom_conf_flat[active_idx] = conf_act
                    rom_val = rom_val_flat.view(B, T, REG_VAL_DIM)
                    rom_conf = rom_conf_flat.view(B, T, 1)

            # Merge causal per-episode writable scratch (`t' < t`) if provided (overrides ROM on strong key match!)
            out_val = rom_val
            out_conf = rom_conf
            has_scratch_hard = torch.zeros((B, T), device=device, dtype=torch.bool)
            if scratch_k is not None and scratch_v is not None and scratch_valid is not None:
                # scratch_k: [B, K_s, 16], scratch_v: [B, K_s, 16], scratch_valid: [B, K_s]
                vld_f = scratch_valid.float()  # exact {0.0, 1.0} in forward; carries straight-through d(wg) in backward!
                has_valid_row = (vld_f.sum(dim=-1, keepdim=True) > 0.5)  # [B, 1]
                has_scratch_hard = has_valid_row.expand(B, T)
                if bool(has_valid_row.any().item()):
                    sk_sim = torch.einsum("btd,bkd->btk", q_key, scratch_k.float())
                    sk_shift = (sk_sim - sk_sim.amax(dim=-1, keepdim=True)) * 10.0
                    sk_exp = torch.exp(sk_shift) * vld_f.unsqueeze(1)
                    sk_w = sk_exp / sk_exp.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    sk_sim_m = sk_sim.masked_fill(vld_f.unsqueeze(1) <= 0.5, -1.0)
                    sk_best = sk_sim_m.amax(dim=-1, keepdim=True)
                    has_mass = vld_f.sum(dim=-1, keepdim=True).clamp(0.0, 1.0).unsqueeze(1)
                    sk_conf = torch.sigmoid((sk_best - 0.65) * 10.0) * has_mass * has_valid_row.unsqueeze(1).float()
                    sk_val = torch.einsum("btk,bkd->btd", sk_w, scratch_v.float())
                    out_val = (1.0 - sk_conf) * out_val + sk_conf * sk_val
                    out_conf = torch.maximum(out_conf, sk_conf)
                if self.training and scratch_v.requires_grad:
                    # Exact 0.0 in forward (invalid slots have sv == 0.0), first-order nonzero d/d(wg) in backward
                    # so closed scratch gates (`wg < 0.5`) on empty slots receive credit from later reads!
                    inv_mask = (1.0 - vld_f.detach()).unsqueeze(-1)  # [B, K_s, 1]
                    closed_st_val = (scratch_v.float() * inv_mask).sum(dim=1, keepdim=True) / float(max(1, scratch_v.shape[1]))
                    out_val = out_val + closed_st_val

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

            # Strictly zero out bias on inactive/legacy rows (exact 0.0 parity with store=None!),
            # while preserving the linear gradient path `F.linear(feat, W, None)` for closed-gate straight-through!
            active_any_hard = (phys_mask | has_scratch_hard).unsqueeze(-1).float()
            found_flag = (out_conf > 0.5).float()
            bus_dec = torch.einsum("btd,vd->btv", out_val, self.pub_val_basis)
            feat = torch.cat((out_val, bus_dec, out_conf, found_flag), dim=-1)
            y = F.linear(feat, self.out_proj.weight, None)
            if self.out_proj.bias is not None:
                y = y + self.out_proj.bias * active_any_hard
            y = y * v_gate
            if self.bound == "rmsnorm" and self.norm is not None:
                y = torch.where(active_any_hard > 0.5, self.norm(y), y)
            elif self.bound == "tanh_clamp":
                y = 4.0 * torch.tanh(y / 4.0)
            y = y.to(dt)
        return y.squeeze(1) if orig_ndim == 2 else y


class SparseRegisterWriteV9(nn.Module):
    """Causal per-episode writable scratch writer (`reg_write`): writes `(k, v)` into a `16`-slot buffer."""

    def __init__(self, in_dims: list[int], out_dim: int, bound: str = "none"):
        super().__init__()
        self.out_dim = int(out_dim)
        self.bound = bound
        self.k_proj = nn.Linear(in_dims[0], REG_KEY_DIM, bias=True)
        self.v_proj = nn.Linear(in_dims[1] if len(in_dims) > 1 else in_dims[0], REG_VAL_DIM, bias=True)
        self.g_proj = nn.Linear(in_dims[2] if len(in_dims) > 2 else in_dims[0], 1, bias=True)
        self.out_proj = nn.Linear(REG_VAL_DIM, out_dim, bias=True)
        self.norm = nn.RMSNorm(out_dim) if bound == "rmsnorm" else None

    def propose_write(self, ins: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(node_out [B, D], k_vec [B, 16], v_vec [B, 16], w_gate [B])`."""
        x0 = ins[0]
        x1 = ins[1] if len(ins) > 1 else x0
        x2 = ins[2] if len(ins) > 2 else x0
        dt = x0.dtype
        k_vec = F.normalize(self.k_proj(x0).float(), dim=-1, eps=1e-6)
        v_vec = self.v_proj(x1).float()
        w_gate = torch.sigmoid(self.g_proj(x2).float()).squeeze(-1)
        y = self.out_proj((v_vec * w_gate.unsqueeze(-1)).to(dt))
        if self.bound == "rmsnorm" and self.norm is not None:
            y = self.norm(y)
        elif self.bound == "tanh_clamp":
            y = 4.0 * torch.tanh(y / 4.0)
        return y, k_vec, v_vec, w_gate


# ---------------------------------------------------------------------------
# Real Sparse Switchboard / Top-1 MoE Module (Zero Host Sync in Graph Mode, Exact Dense Parity!)
# ---------------------------------------------------------------------------
class _BranchExpertV9(nn.Module):
    def __init__(self, op: str, dim: int, hidden_dim: int):
        super().__init__()
        self.op = op
        self.dim = int(dim)
        if op == "identity":
            self.w1 = None
            self.w2 = None
            self.reg = None
        elif op == "reg_read":
            self.w1 = None
            self.w2 = None
            self.reg = SparseRegisterReadV9(dim, dim, bound="none")
        else:
            self.w1 = nn.Linear(dim, hidden_dim, bias=True)
            self.w2 = nn.Linear(hidden_dim, dim, bias=True)
            self.reg = None

    def forward(
        self,
        x: torch.Tensor,
        world_store: DeviceWorldStore | None = None,
        world_ids: torch.Tensor | None = None,
        scratch_k: torch.Tensor | None = None,
        scratch_v: torch.Tensor | None = None,
        scratch_valid: torch.Tensor | None = None,
        disable_reads: bool = False,
        stats_acc: dict | None = None,
    ) -> torch.Tensor:
        if self.op == "identity":
            return x
        if self.op == "reg_read" and self.reg is not None:
            return self.reg.forward_read(
                x, world_store, world_ids, scratch_k, scratch_v, scratch_valid,
                disable_reads=disable_reads, stats_acc=stats_acc,
            )
        h = self.w1(x)
        if self.op == "silu":
            h = F.silu(h)
        elif self.op == "tanh":
            h = torch.tanh(h)
        elif self.op == "cos":
            h = torch.cos(h)
        elif self.op == "relu":
            h = F.relu(h)
        return self.w2(h)


class SwitchboardModuleV9(nn.Module):
    """Top-1 Sparse Switchboard with exact task-loss router gradient (NO probability renormalization!).

    Supports:
      - `sparse_mode=True`  (default timed path): executes ONLY tokens routed to each branch!
        Skipped branches run ZERO ops and ZERO register reads; ZERO dropped tokens; strictly per-token causal!
      - `sparse_mode=False` (`dense_ref` oracle): runs all branches densely and selects `top1_idx`!
      - `forced_branch` (for unit testing forced routes & all-to-one collapse!).
    """

    def __init__(self, gene: SwitchboardGeneV9, dim: int):
        super().__init__()
        self.gene = gene
        self.dim = int(dim)
        self.n_branches = len(gene.branch_ops)
        self.router = nn.Linear(dim, self.n_branches, bias=True)
        nn.init.normal_(self.router.weight, std=0.05)
        nn.init.zeros_(self.router.bias)
        self.branches = nn.ModuleList([_BranchExpertV9(op, dim, gene.hidden_dim) for op in gene.branch_ops])

    def active_vs_total_params(self) -> tuple[int, int]:
        r_p = sum(p.numel() for p in self.router.parameters())
        b_ps = [sum(p.numel() for p in b.parameters()) for b in self.branches]
        tot = r_p + sum(b_ps)
        avg_act = r_p + (sum(b_ps) // max(1, len(b_ps)))
        return int(avg_act), int(tot)

    def forward(
        self,
        x: torch.Tensor,
        world_store: DeviceWorldStore | None = None,
        world_ids: torch.Tensor | None = None,
        scratch_k: torch.Tensor | None = None,
        scratch_v: torch.Tensor | None = None,
        scratch_valid: torch.Tensor | None = None,
        sparse_mode: bool = True,
        forced_branch: int | None = None,
        disable_reads: bool = False,
        stats_acc: dict | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape  # [B, T, D] or [B, D]
        is_seq = (x.ndim == 3)
        B = orig_shape[0]
        T = orig_shape[1] if is_seq else 1
        N = B * T
        dt = x.dtype
        x_flat = x.reshape(N, self.dim)

        logits = self.router(x_flat).float()
        probs = F.softmax(logits, dim=-1)  # [N, E]
        if forced_branch is not None:
            fb = int(forced_branch) % self.n_branches
            top1_idx = torch.full((N,), fb, device=x.device, dtype=torch.long)
            top1_p = probs[:, fb]
        else:
            top1_p, top1_idx = probs.max(dim=-1)  # UNNORMALIZED probability -> exact gradient to router!

        if stats_acc is not None and (not _is_cuda_capturing(x.device)):
            bc = torch.bincount(top1_idx, minlength=self.n_branches).detach().cpu().tolist()
            prev_bc = stats_acc.get("sw_branch_counts", [0] * self.n_branches)
            if len(prev_bc) == self.n_branches:
                stats_acc["sw_branch_counts"] = [a + b for a, b in zip(prev_bc, bc)]
            else:
                stats_acc["sw_branch_counts"] = bc
            byp = sum(bc[e] for e, op in enumerate(self.gene.branch_ops) if op == "identity")
            stats_acc["sw_bypass_toks"] = stats_acc.get("sw_bypass_toks", 0) + byp
            stats_acc["sw_total_toks"] = stats_acc.get("sw_total_toks", 0) + N

        # Expand batch-level metadata to flat token index when needed
        wid_flat = (
            world_ids.unsqueeze(1).expand(B, T).reshape(N)
            if (world_ids is not None)
            else None
        )
        sk_flat = scratch_k.unsqueeze(1).expand(B, T, -1, -1).reshape(N, SCRATCH_ACTIVE_SLOTS, REG_KEY_DIM) if scratch_k is not None else None
        sv_flat = scratch_v.unsqueeze(1).expand(B, T, -1, -1).reshape(N, SCRATCH_ACTIVE_SLOTS, REG_VAL_DIM) if scratch_v is not None else None
        svld_flat = scratch_valid.unsqueeze(1).expand(B, T, -1).reshape(N, SCRATCH_ACTIVE_SLOTS) if scratch_valid is not None else None

        if (not sparse_mode) or _is_cuda_capturing(x.device):
            # Dense correctness reference (or static-shape fallback if ever inside graph capture)
            outs = []
            for e, br in enumerate(self.branches):
                ye = br(
                    x_flat, world_store=world_store, world_ids=wid_flat,
                    scratch_k=sk_flat, scratch_v=sv_flat, scratch_valid=svld_flat,
                    disable_reads=disable_reads, stats_acc=None,
                )
                outs.append(ye)
            stacked = torch.stack(outs, dim=1)  # [N, E, D]
            sel = stacked[torch.arange(N, device=x.device), top1_idx]
            y = sel * top1_p.to(dt).unsqueeze(-1)
            return y.view(orig_shape)

        # TRUE SPARSE EXECUTION: only compute tokens routed to each branch (skipped branches do ZERO work & 0 reads!)
        y_flat = torch.zeros_like(x_flat)
        for e, br in enumerate(self.branches):
            idx_e = torch.nonzero(top1_idx == e, as_tuple=False).squeeze(-1)
            if idx_e.numel() == 0:
                continue
            xe = x_flat.index_select(0, idx_e)
            we = wid_flat.index_select(0, idx_e) if wid_flat is not None else None
            ske = sk_flat.index_select(0, idx_e) if sk_flat is not None else None
            sve = sv_flat.index_select(0, idx_e) if sv_flat is not None else None
            svle = svld_flat.index_select(0, idx_e) if svld_flat is not None else None
            ye = br(
                xe, world_store=world_store, world_ids=we,
                scratch_k=ske, scratch_v=sve, scratch_valid=svle,
                disable_reads=disable_reads, stats_acc=stats_acc,
            )
            pe = top1_p.index_select(0, idx_e).to(dt).unsqueeze(-1)
            y_flat.index_copy_(0, idx_e, (ye * pe).to(dt))

        # Track skipped register reads from tokens routed to non-register branches!
        if stats_acc is not None and any(op == "reg_read" for op in self.gene.branch_ops):
            reg_idxs = [e for e, op in enumerate(self.gene.branch_ops) if op == "reg_read"]
            routed_to_reg = sum(int((top1_idx == e).sum().item()) for e in reg_idxs)
            stats_acc["sw_skipped_reg_reads"] = stats_acc.get("sw_skipped_reg_reads", 0) + (N - routed_to_reg)

        return y_flat.view(orig_shape)


# ---------------------------------------------------------------------------
# Compiled Executable Evo9 Open Graph (FIR/IIR + Register + 2-Pass Feedback + Sparse Switchboard)
# ---------------------------------------------------------------------------
class CompiledGenesisV9(nn.Module):
    def __init__(self, g: GenesisGraphV9, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.g = g
        self.N = len(g.nodes)
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.d_in = g.nodes[0].dim
        self.d_out = g.nodes[-1].dim

        self.part = partition_graph_v9(g)
        self.pre_order: list[int] = self.part["pre_order"]
        self.core_order: list[int] = self.part["core_order"]
        self.post_order: list[int] = self.part["post_order"]

        self.in_edges_map: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        for e in g.edges:
            self.in_edges_map[e.dst].append(e)

        self.max_delay = g.delayed_node_max_delay
        self.delayed_nodes = sorted(self.max_delay.keys())
        self.state_slices: list[tuple[int, int, int]] = [(u, self.max_delay[u], g.nodes[u].dim) for u in self.delayed_nodes]
        self.delay_state_floats = g.delay_state_floats
        self.total_state_floats = g.total_state_floats
        self.scratch_state_floats = g.scratch_state_floats
        self.scratch_state_bytes = g.scratch_state_bytes
        self.combined_live_state_bytes = g.combined_live_state_bytes
        self.uses_register = g.uses_register
        self.has_switchboard = g.has_switchboard
        self.has_2pass_feedback = g.has_2pass_feedback

        # Input embedding (5-bit projection for 0..31 + learned for 32..64 + fixed public register-bus alphabet!)
        self.tok_emb = nn.Embedding(vocab_size + 1, self.d_in)
        nn.init.normal_(self.tok_emb.weight, std=0.04)
        self.bit_proj = nn.Linear(5, self.d_in, bias=False)
        nn.init.normal_(self.bit_proj.weight, std=0.35)
        bits = torch.tensor([[(i >> b) & 1 for b in range(5)] for i in range(32)], dtype=torch.float32) * 2.0 - 1.0
        self.register_buffer("signed_bits", bits, persistent=False)
        # World-independent public token-bus code (identical for register & zero-register models — zero world info!)
        bus_tab = torch.zeros((vocab_size + 1, REG_KEY_DIM * 2), dtype=torch.float32)
        bus_tab[:64, :REG_KEY_DIM] = torch.tensor(PUBLIC_ENT_KEY_BASIS, dtype=torch.float32)
        bus_tab[:64, REG_KEY_DIM:] = torch.tensor(PUBLIC_REL_KEY_BASIS, dtype=torch.float32)
        self.register_buffer("pub_tok_bus", bus_tab, persistent=False)
        self.bus_in_proj = nn.Linear(REG_KEY_DIM * 2, self.d_in, bias=False)
        nn.init.normal_(self.bus_in_proj.weight, std=0.15)
        self.in_norm = nn.RMSNorm(self.d_in)

        # Node initializations
        self.init_vecs = nn.ParameterDict()
        self.init_scalars = nn.ParameterDict()
        for u in self.delayed_nodes:
            im = g.nodes[u].init_mode
            d_u = g.nodes[u].dim
            if im == "learned_vec":
                self.init_vecs[str(u)] = nn.Parameter(torch.randn(d_u) * 0.10)
            elif im == "learned_scalar":
                self.init_scalars[str(u)] = nn.Parameter(torch.tensor(0.25))
            elif im == "rand_small":
                self.register_buffer(f"rand_init_{u}", torch.randn(d_u) * 0.15, persistent=True)

        # Build node modules (standard Evo8 op OR Evo9 `reg_read` / `reg_write`)
        self.node_mods = nn.ModuleDict()
        self.reg_read_mods = nn.ModuleDict()
        self.reg_write_mods = nn.ModuleDict()
        self.reg_in_adapters = nn.ModuleDict()

        for u in range(1, self.N):
            nd = g.nodes[u]
            in_e = self.in_edges_map[u]
            in_dims = [g.nodes[e.src].dim for e in in_e]
            if nd.op == "reg_read":
                # Combine incoming edges linearly to `nd.dim` then execute SparseRegisterReadV9
                self.reg_in_adapters[str(u)] = NodeModuleV8(NodeGeneV8(nd.dim, "add", "none", "zeros"), in_e, g.nodes)
                self.reg_read_mods[str(u)] = SparseRegisterReadV9(nd.dim, nd.dim, bound=nd.bound)
            elif nd.op == "reg_write":
                self.reg_write_mods[str(u)] = SparseRegisterWriteV9(in_dims, nd.dim, bound=nd.bound)
            else:
                self.node_mods[str(u)] = NodeModuleV8(nd, in_e, g.nodes)

        # Optional 2-Pass Hidden-Subgraph Feedback projection (and optional gate!)
        self.fb_gene = g.feedback
        if self.fb_gene is not None and self.fb_gene.enabled:
            d_src = g.nodes[self.fb_gene.src_node].dim
            d_dst = g.nodes[self.fb_gene.dst_node].dim
            self.fb_proj = nn.Linear(d_src, d_dst, bias=False)
            nn.init.normal_(self.fb_proj.weight, std=0.05 / math.sqrt(max(1, d_src)))
            self.fb_gate = nn.Linear(d_src + d_dst, d_dst, bias=True) if self.fb_gene.gated else None
            if self.fb_gate is not None:
                nn.init.zeros_(self.fb_gate.weight)
                nn.init.zeros_(self.fb_gate.bias)
        else:
            self.fb_proj = None
            self.fb_gate = None

        # Optional Sparse Switchboards
        self.switchboard_mods = nn.ModuleDict()
        for sb in g.switchboards:
            self.switchboard_mods[str(sb.node_idx)] = SwitchboardModuleV9(sb, g.nodes[sb.node_idx].dim)

        self.head = nn.Linear(self.d_out, vocab_size, bias=True)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def active_vs_total_params(self) -> tuple[int, int]:
        tot = sum(p.numel() for p in self.parameters())
        saved = 0
        for sb_m in self.switchboard_mods.values():
            act_s, tot_s = sb_m.active_vs_total_params()
            saved += (tot_s - act_s)
        return max(1, tot - saved), tot

    def _default_init_for_node(self, u: int, B: int, md: int, d: int, device: torch.device, dt: torch.dtype) -> torch.Tensor:
        im = self.g.nodes[u].init_mode
        if im == "ones":
            return torch.ones((B, md, d), device=device, dtype=dt) * 0.5
        if im == "rand_small":
            buf = getattr(self, f"rand_init_{u}").to(device=device, dtype=dt)
            return buf.view(1, 1, d).expand(B, md, d).contiguous()
        if im == "learned_vec":
            v = self.init_vecs[str(u)].to(device=device, dtype=dt)
            return v.view(1, 1, d).expand(B, md, d).contiguous()
        if im == "learned_scalar":
            sc = self.init_scalars[str(u)].to(device=device, dtype=dt)
            return sc.view(1, 1, 1).expand(B, md, d).contiguous()
        return torch.zeros((B, md, d), device=device, dtype=dt)

    def _unpack_init_hist(
        self, init_state: tuple[torch.Tensor, None] | None, B: int, device: torch.device, dt: torch.dtype
    ) -> dict[int, torch.Tensor]:
        if init_state is None or self.total_state_floats == 0:
            return {u: self._default_init_for_node(u, B, md, d, device, dt) for u, md, d in self.state_slices}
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

    def _eval_node(
        self,
        u: int,
        raw_ins: list[torch.Tensor],
        world_store: DeviceWorldStore | None,
        world_ids: torch.Tensor | None,
        scratch_k: torch.Tensor | None,
        scratch_v: torch.Tensor | None,
        scratch_valid: torch.Tensor | None,
        sparse_mode: bool,
        forced_branch: int | None,
        disable_reads: bool,
        stats_acc: dict | None,
    ) -> tuple[torch.Tensor, tuple | None]:
        su = str(u)
        write_prop = None
        if su in self.reg_read_mods:
            h_in = self.reg_in_adapters[su](raw_ins)
            val = self.reg_read_mods[su].forward_read(
                h_in, world_store, world_ids, scratch_k, scratch_v, scratch_valid,
                disable_reads=disable_reads, stats_acc=stats_acc,
            )
        elif su in self.reg_write_mods:
            val, wk, wv, wg = self.reg_write_mods[su].propose_write(raw_ins)
            write_prop = (wk, wv, wg)
        else:
            val = self.node_mods[su](raw_ins)

        if su in self.switchboard_mods:
            val = self.switchboard_mods[su](
                val, world_store=world_store, world_ids=world_ids,
                scratch_k=scratch_k, scratch_v=scratch_v, scratch_valid=scratch_valid,
                sparse_mode=sparse_mode, forced_branch=forced_branch,
                disable_reads=disable_reads, stats_acc=stats_acc,
            )
        return val, write_prop

    def forward_logits(
        self,
        tokens: torch.Tensor,
        init_state: tuple[torch.Tensor, None] | None = None,
        return_final_state: bool = False,
        return_diag: bool = False,
        force_fp32: bool = False,
        override_recur_iters: int | None = None,
        world_store: DeviceWorldStore | None = None,
        world_ids: torch.Tensor | None = None,
        disable_reads: bool = False,
        disable_feedback: bool = False,
        sparse_mode: bool = True,
        forced_branch: int | None = None,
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
        e_tab = torch.cat((b_emb, self.tok_emb.weight.float()[32:]), dim=0) + self.bus_in_proj(self.pub_tok_bus).float()
        init_hist = self._unpack_init_hist(init_state, B, device, dt)

        stats_acc: dict | None = {} if (return_diag and not _is_cuda_capturing(device)) else None

        # Per-episode tiny causal scratch buffer carried cleanly across streaming chunks (`init_state[1]`),
        # cloned on unpack so branched replays never alias parent state, and reset on fresh episodes (`init_state=None`)!
        has_writer = len(self.reg_write_mods) > 0
        if has_writer:
            prev_sc = init_state[1] if (init_state is not None and len(init_state) > 1 and isinstance(init_state[1], dict)) else None
            if prev_sc is not None:
                sk = prev_sc["sk"].to(device=device, dtype=torch.float32).clone()
                sv = prev_sc["sv"].to(device=device, dtype=torch.float32).clone()
                svld = prev_sc["svld"].to(device=device, dtype=torch.float32).clone()
                s_ptr = prev_sc["s_ptr"].to(device=device, dtype=torch.long).clone()
            else:
                sk = torch.zeros((B, SCRATCH_ACTIVE_SLOTS, REG_KEY_DIM), device=device, dtype=torch.float32)
                sv = torch.zeros((B, SCRATCH_ACTIVE_SLOTS, REG_VAL_DIM), device=device, dtype=torch.float32)
                svld = torch.zeros((B, SCRATCH_ACTIVE_SLOTS), device=device, dtype=torch.float32)
                s_ptr = torch.zeros((B,), device=device, dtype=torch.long)
        else:
            sk, sv, svld, s_ptr = None, None, None, None

        fb_active = (self.fb_gene is not None and self.fb_gene.enabled)
        fb_zero_ctrl = disable_feedback or (self.fb_gene is not None and self.fb_gene.disable_fb_control)
        fb_nodes = set(range(self.fb_gene.start_node, self.fb_gene.end_node + 1)) if fb_active else set()

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            seq_vals: dict[int, torch.Tensor] = {}
            seq_vals[0] = self.in_norm(F.embedding(prev, e_tab).to(dt))

            for u in self.pre_order:
                raw_ins = [
                    seq_vals[e.src] if e.delay == 0 else self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay)
                    for e in self.in_edges_map[u]
                ]
                val_u, _ = self._eval_node(
                    u, raw_ins, world_store, world_ids, None, None, None,
                    sparse_mode, forced_branch, disable_reads, stats_acc,
                )
                seq_vals[u] = val_u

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
                if fb_active and self.fb_gene is not None and self.fb_proj is not None:
                    fb_pre = [u for u in self.core_order if u < self.fb_gene.start_node]
                    fb_sub = [u for u in self.core_order if self.fb_gene.start_node <= u <= self.fb_gene.end_node]
                    fb_post = [u for u in self.core_order if u > self.fb_gene.end_node]
                else:
                    fb_pre, fb_sub, fb_post = self.core_order, [], []

                for t in range(T):
                    cur_t: dict[int, torch.Tensor] = {}
                    pending_writes: list[tuple] = []

                    def _gather_ins(node_u: int) -> list[torch.Tensor]:
                        ins_u = []
                        for e in self.in_edges_map[node_u]:
                            if e.delay == 0:
                                ins_u.append(cur_t[e.src] if e.src in cur_t else seq_vals[e.src][:, t, :])
                            else:
                                ins_u.append(ring[e.src][-e.delay] if e.src in ring else pre_delayed_cache[(e.src, e.delay)][:, t, :])
                        return ins_u

                    # 1) Nodes strictly before feedback subgraph (or entire core_order when 1-pass)
                    for u in fb_pre:
                        val_u, wprop = self._eval_node(
                            u, _gather_ins(u), world_store, world_ids, sk, sv, svld,
                            sparse_mode, forced_branch, disable_reads, stats_acc,
                        )
                        cur_t[u] = val_u
                        if wprop is not None:
                            pending_writes.append(wprop)

                    # 2) Optional 2-Pass Hidden-Subgraph Feedback `[start..end]` with shared weights!
                    # Token input `x_t` and `ring` histories remain fixed; persistent commit happens ONCE after Pass 2!
                    if fb_sub and self.fb_gene is not None and self.fb_proj is not None:
                        # Pass 1 over feedback subgraph (provisional, no scratch writes committed yet)
                        for u in fb_sub:
                            val_u, _ = self._eval_node(
                                u, _gather_ins(u), world_store, world_ids, sk, sv, svld,
                                sparse_mode, forced_branch, disable_reads, stats_acc,
                            )
                            cur_t[u] = val_u

                        src_act = cur_t[self.fb_gene.src_node]
                        dst_prev = cur_t[self.fb_gene.dst_node]
                        # Forward-matched zero-feedback control: computes both fb_proj and fb_gate in forward
                        # before detaching and zeroing (saves backward work through fb_proj/fb_gate).
                        fb_raw = self.fb_proj(src_act)
                        if self.fb_gate is not None:
                            g_fb = torch.sigmoid(self.fb_gate(torch.cat((src_act, dst_prev), dim=-1)))
                            fb_delta = g_fb * fb_raw
                        else:
                            fb_delta = fb_raw
                        if fb_zero_ctrl:
                            fb_delta = fb_delta.detach() * 0.0

                        # Pass 2 over feedback subgraph using shared weights (injects fb_delta at dst_node)
                        for u in fb_sub:
                            val_u, wprop = self._eval_node(
                                u, _gather_ins(u), world_store, world_ids, sk, sv, svld,
                                sparse_mode, forced_branch, disable_reads, stats_acc,
                            )
                            if u == self.fb_gene.dst_node:
                                val_u = val_u + fb_delta
                            cur_t[u] = val_u
                            if wprop is not None:
                                pending_writes.append(wprop)

                    # 3) Downstream core nodes after feedback subgraph (run ONCE using final Pass-2 activations!)
                    for u in fb_post:
                        val_u, wprop = self._eval_node(
                            u, _gather_ins(u), world_store, world_ids, sk, sv, svld,
                            sparse_mode, forced_branch, disable_reads, stats_acc,
                        )
                        cur_t[u] = val_u
                        if wprop is not None:
                            pending_writes.append(wprop)

                    # Commit persistent histories & scratch writes ONCE per token!
                    for u in self.core_order:
                        core_out_lists[u].append(cur_t[u])
                    for u in ring:
                        ring[u].append(cur_t[u])
                        if len(ring[u]) > self.max_delay[u]:
                            ring[u].pop(0)
                    if has_writer and pending_writes and sk is not None and sv is not None and svld is not None and s_ptr is not None:
                        b_ar = torch.arange(B, device=device)
                        for wk, wv, wg in pending_writes:
                            # Exact hard forward decision `do_w = (wg >= 0.5)` + causal cursor `s_ptr`.
                            # Differentiable straight-through `w_st` has exact value in {0.0, 1.0} in forward
                            # and exact gradient `d(w_st)/d(wg) = 1.0` in backward for BOTH open AND closed gates
                            # (including skipping a destructive overwrite on rollover!).
                            do_w = (wg >= 0.5)  # [B] bool
                            if self.training or bool(do_w.any().item()):
                                slot_idx = s_ptr % SCRATCH_ACTIVE_SLOTS  # [B] per-row isolated cursor!
                                sk = sk.clone()
                                sv = sv.clone()
                                svld = svld.clone()
                                w_st = do_w.float() + (wg - wg.detach())  # [B] exact {0,1} fwd, grad = d(wg)
                                w_st_v = w_st.unsqueeze(-1)               # [B, 1]
                                old_k = sk[b_ar, slot_idx]
                                old_v = sv[b_ar, slot_idx]
                                old_vld = svld[b_ar, slot_idx]
                                sk[b_ar, slot_idx] = w_st_v * wk + (1.0 - w_st_v) * old_k
                                sv[b_ar, slot_idx] = w_st_v * wv + (1.0 - w_st_v) * old_v
                                svld[b_ar, slot_idx] = w_st + (1.0 - w_st) * old_vld
                                s_ptr = (s_ptr + do_w.long()) % SCRATCH_ACTIVE_SLOTS
                                if stats_acc is not None and bool(do_w.any().item()):
                                    stats_acc["scratch_writes"] = stats_acc.get("scratch_writes", 0) + int(do_w.sum().item())

                for u in self.core_order:
                    seq_vals[u] = torch.stack(core_out_lists[u], dim=1)

            for u in self.post_order:
                raw_ins = [
                    seq_vals[e.src] if e.delay == 0 else self._shift_seq(seq_vals[e.src], init_hist[e.src], e.delay)
                    for e in self.in_edges_map[u]
                ]
                val_u, _ = self._eval_node(
                    u, raw_ins, world_store, world_ids, None, None, None,
                    sparse_mode, forced_branch, disable_reads, stats_acc,
                )
                seq_vals[u] = val_u

            logits = self.head(seq_vals[self.N - 1])

        logits_f = logits.float()
        if not return_final_state and not return_diag:
            return logits_f

        out_state = None
        if return_final_state:
            sc_out = (
                {
                    "sk": sk.detach().clone(),
                    "sv": sv.detach().clone(),
                    "svld": svld.detach().clone(),
                    "s_ptr": s_ptr.detach().clone(),
                }
                if (has_writer and sk is not None and sv is not None and svld is not None and s_ptr is not None)
                else None
            )
            if self.total_state_floats == 0:
                out_state = (torch.zeros((B, 0), device=device, dtype=torch.float32), sc_out)
            else:
                chunks = []
                for u, md, d in self.state_slices:
                    su = seq_vals[u]
                    if T >= md:
                        tail = su[:, -md:, :]
                    else:
                        tail = torch.cat((init_hist[u][:, -(md - T) :, :], su), dim=1)
                    chunks.append(tail.reshape(B, md * d).float())
                out_state = (torch.cat(chunks, dim=-1), sc_out)

        diag = None
        if return_diag:
            node_peaks = []
            max_psi = torch.tensor(0.0, device=device)
            for u in range(self.N):
                pk = seq_vals[u].detach().float().abs().max()
                node_peaks.append(pk)
                if u in self.max_delay:
                    # Sticky NaN-preserving max!
                    max_psi = torch.where(torch.isfinite(max_psi) & torch.isfinite(pk), torch.maximum(max_psi, pk), torch.tensor(float("nan"), device=device))
            diag = {
                "max_abs_psi": max_psi,
                "node_max_abs": torch.stack(node_peaks),
                "pre_clamp_exceedances": torch.tensor(0.0, device=device),
                "saturation_frac": torch.tensor(0.0, device=device),
                "bank_update_rms": torch.zeros((max(1, len(self.delayed_nodes)),), device=device),
                "reg_stats": stats_acc or {},
            }

        if return_final_state and return_diag:
            return logits_f, out_state, diag
        if return_final_state:
            return logits_f, out_state
        return logits_f, diag


def build_model_v9(g: GenesisGraphV9, seed: int, device: torch.device) -> CompiledGenesisV9:
    torch.manual_seed(seed)
    return CompiledGenesisV9(g).to(device)


# ---------------------------------------------------------------------------
# Open Sampling, Local/Structural Mutations (with Donor Logging) & Crossover
# ---------------------------------------------------------------------------
def sample_random_genesis_v9(
    rng: random.Random,
    max_state: int = 2048,
    primitive_lib: str = "evo9",
    allow_register: bool = True,
    allow_feedback: bool = True,
    allow_switchboard: bool = True,
) -> GenesisGraphV9:
    """Open zero-template graph generator: register, recurrence, 2-pass feedback, and switchboard are ALL optional!"""
    base_ops = list(ops_for_lib_v9(primitive_lib))
    if not allow_register:
        base_ops = [op for op in base_ops if op not in REGISTER_OPS_V9]

    for _attempt in range(32):
        n_internal = rng.randint(2, 9)
        N = n_internal + 2
        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))

        # ~35% of random graphs stay strictly zero-register so both register-free & register-using species flourish!
        use_reg_this = allow_register and (primitive_lib == "evo9") and (rng.random() < 0.65)
        op_pool = base_ops if use_reg_this else [op for op in base_ops if op not in REGISTER_OPS_V9]

        nodes = [NodeGeneV8(d_in, "input", "none", rng.choice(INIT_MODES_V8))]
        for _ in range(n_internal):
            dim = rng.choice((64, 96, 128, 192, 256, 384, 512))
            if use_reg_this and rng.random() < 0.14:
                op = rng.choices(REGISTER_OPS_V9, weights=(0.75, 0.25), k=1)[0]
            else:
                op = rng.choice(op_pool)
            bound = rng.choice(("none", "none", "rmsnorm", "tanh_clamp"))
            init_mode = rng.choice(INIT_MODES_V8)
            nodes.append(NodeGeneV8(dim, op, bound, init_mode))
        nodes.append(NodeGeneV8(d_out, "output", rng.choice(("none", "rmsnorm")), "zeros"))

        p_delay = rng.choice((0.0, 0.15, 0.25, 0.35, 0.50))
        edges: list[EdgeGeneV8] = []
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
            etype = rng.choice(EDGE_TYPES_V8)
            mp = max_port_for_op_v9(nodes[dst].op)
            port = rng.randint(0, mp) if mp > 0 else 0
            edges.append(EdgeGeneV8(src, dst, delay, etype, port))

        # Fair 3-input wiring for ternary & reg_write ops
        for u in range(1, N - 1):
            if (nodes[u].op in TERNARY_OPS_V8 or nodes[u].op == "reg_write") and rng.random() < 0.65:
                cur_in = [e for e in edges if e.dst == u]
                used_p = {e.port for e in cur_in}
                used_sig = {(e.src, e.delay) for e in cur_in}
                for p_slot in range(3):
                    if p_slot in used_p:
                        continue
                    cands = [(s, 0) for s in range(0, u) if (s, 0) not in used_sig]
                    if p_delay > 0.0:
                        for s in range(0, N - 1):
                            dl = rng.choice((1, 1, 2, 4))
                            if (s, dl) not in used_sig:
                                cands.append((s, dl))
                    if cands:
                        sp, dp = rng.choice(cands)
                        edges.append(EdgeGeneV8(sp, u, dp, rng.choice(EDGE_TYPES_V8), p_slot))
                        used_p.add(p_slot)
                        used_sig.add((sp, dp))

        if not GenesisGraphV9(tuple(nodes), tuple(edges)).is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_internal))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                dl = 0 if rng.random() < 0.85 else rng.choice((1, 2))
                mp = max_port_for_op_v9(nodes[b].op)
                edges.append(EdgeGeneV8(a, b, dl, rng.choice(EDGE_TYPES_V8), rng.randint(0, mp) if mp > 0 else 0))

        # Optional 2-pass feedback (~12% of random graphs; 1-pass remains default!)
        fb = None
        if allow_feedback and n_internal >= 2 and rng.random() < 0.12:
            st = rng.randint(1, N - 2)
            en = min(N - 2, st + rng.randint(0, min(2, N - 2 - st)))
            fb = FeedbackGeneV9(True, st, en, en, st, gated=(rng.random() < 0.7), disable_fb_control=False)

        # Optional sparse switchboard (~14% of random graphs; default ordinary graph!)
        sbs = []
        if allow_switchboard and rng.random() < 0.14:
            ni = rng.randint(1, N - 2)
            n_br = rng.choice((2, 4))
            br_pool = [op for op in BRANCH_OPS_V9 if (allow_register or op != "reg_read")]
            bops = []
            if rng.random() < 0.70:
                bops.append("identity")
            while len(bops) < n_br:
                bops.append(rng.choice([op for op in br_pool if op != "identity"]))
            sbs.append(SwitchboardGeneV9(ni, tuple(bops), rng.choice((64, 96, 128, 192))))

        g = GenesisGraphV9(tuple(nodes), tuple(edges), feedback=fb, switchboards=tuple(sbs))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            return g

    return GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(128, rng.choice(base_ops), "none", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(EdgeGeneV8(0, 1, 0, "linear", 0), EdgeGeneV8(1, 2, 0, "linear", 0)),
    )


def mutate_genesis_v9(
    parent: GenesisGraphV9,
    rng: random.Random,
    n_muts: int = 1,
    max_state: int = 4096,
    primitive_lib: str = "evo9",
    mode: str = "mixed",  # "local" | "structural" | "mixed"
    allow_register: bool = True,
    allow_feedback: bool = True,
    allow_switchboard: bool = True,
) -> tuple[GenesisGraphV9, dict]:
    """Mutate an Evo9 graph, returning `(child, mutation_meta)` including donor & surviving edges for subgraph copies!"""
    op_pool = list(ops_for_lib_v9(primitive_lib))
    if not allow_register:
        op_pool = [op for op in op_pool if op not in REGISTER_OPS_V9]

    local_ops = ["mutate_delay", "mutate_etype", "swap_ports", "mutate_op", "mutate_dim", "mutate_bound", "mutate_init", "add_edge", "del_edge"]
    struct_ops = ["add_node", "del_node", "copy_subgraph", "wire_full_ternary"]
    if allow_register and primitive_lib == "evo9":
        struct_ops.append("toggle_register")
    if allow_feedback:
        struct_ops.append("toggle_feedback")
    if allow_switchboard:
        struct_ops.append("toggle_switchboard")

    choices = local_ops if mode == "local" else (struct_ops if mode == "structural" else (local_ops + struct_ops))

    cur = parent
    applied_ops: list[str] = []
    copy_log: dict = {}

    for _ in range(n_muts):
        nodes = list(cur.nodes)
        edges = list(cur.edges)
        fb = cur.feedback
        sbs = list(cur.switchboards)
        N = len(nodes)
        mtype = rng.choice(choices)
        applied_ops.append(mtype)

        if mtype == "add_edge" and N >= 2:
            if rng.random() < 0.55:
                s = rng.randint(0, N - 2)
                d = rng.randint(s + 1, N - 1)
                dl = 0
            else:
                s = rng.randint(0, N - 2)
                d = rng.randint(1, N - 1)
                dl = rng.choice((1, 1, 1, 2, 3, 4, 8))
            mp = max_port_for_op_v9(nodes[d].op)
            pt = rng.randint(0, mp) if mp > 0 else 0
            if nodes[d].op in BINARY_OPS_V8 or nodes[d].op in TERNARY_OPS_V8 or nodes[d].op == "reg_write":
                edges = [e for e in edges if not (e.dst == d and e.port == pt)]
            edges.append(EdgeGeneV8(s, d, dl, rng.choice(EDGE_TYPES_V8), pt))

        elif mtype == "del_edge" and len(edges) > 2:
            idx = rng.randrange(len(edges))
            cand_e = edges[:idx] + edges[idx + 1 :]
            if GenesisGraphV9(tuple(nodes), tuple(cand_e), fb, tuple(sbs)).is_connected:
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
            ord_dsts = [i for i in range(1, N - 1) if nodes[i].op in ORDERED_PORT_OPS_V9]
            if ord_dsts:
                d = rng.choice(ord_dsts)
                mp = max_port_for_op_v9(nodes[d].op)
                edges = [EdgeGeneV8(e.src, e.dst, e.delay, e.etype, (e.port + 1) % (mp + 1)) if e.dst == d else e for e in edges]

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
                new_d = NODE_DIMS_V8[max(0, min(len(NODE_DIMS_V8) - 1, cur_i + rng.choice((-2, -1, 1, 2))))]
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
                nodes[u] = NodeGeneV8(nd.dim, nd.op, nd.bound, rng.choice([m for m in INIT_MODES_V8 if m != nd.init_mode]))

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
            new_nd = NodeGeneV8(rng.choice((64, 96, 128, 192, 256, 384, 512)), rng.choice(op_pool), rng.choice(NODE_BOUNDS_V8), rng.choice(INIT_MODES_V8))
            nodes.insert(ins, new_nd)
            shifted = []
            for j, ej in enumerate(edges):
                s2 = ej.src + (1 if ej.src >= ins else 0)
                d2 = ej.dst + (1 if ej.dst >= ins else 0)
                if j == idx:
                    shifted.append(EdgeGeneV8(s2, ins, dl1, e.etype, 0))
                    shifted.append(EdgeGeneV8(ins, d2, dl2, rng.choice(EDGE_TYPES_V8), e.port))
                else:
                    shifted.append(EdgeGeneV8(s2, d2, ej.delay, ej.etype, ej.port))
            edges = shifted
            if fb is not None:
                fb = FeedbackGeneV9(
                    True,
                    fb.start_node + (1 if fb.start_node >= ins else 0),
                    fb.end_node + (1 if fb.end_node >= ins else 0),
                    fb.src_node + (1 if fb.src_node >= ins else 0),
                    fb.dst_node + (1 if fb.dst_node >= ins else 0),
                    fb.gated, fb.disable_fb_control,
                )
            sbs = [SwitchboardGeneV9(sb.node_idx + (1 if sb.node_idx >= ins else 0), sb.branch_ops, sb.hidden_dim) for sb in sbs]

        elif mtype == "del_node" and N > 3:
            rm = rng.randint(1, N - 2)
            ins_e = [e for e in edges if e.dst == rm and e.src != rm]
            outs_e = [e for e in edges if e.src == rm and e.dst != rm]
            rem_e = [e for e in edges if e.src != rm and e.dst != rm]
            exact_ok = True
            for ie in ins_e[:3]:
                for oe in outs_e[:3]:
                    dl_sum = ie.delay + oe.delay
                    if dl_sum not in DELAY_CHOICES_V8 or (dl_sum == 0 and ie.src >= oe.dst):
                        exact_ok = False
                        break
                    rem_e.append(EdgeGeneV8(ie.src, oe.dst, dl_sum, ie.etype, oe.port))
                if not exact_ok:
                    break
            if exact_ok:
                new_nodes = nodes[:rm] + nodes[rm + 1 :]
                new_edges = [
                    EdgeGeneV8(e.src - (1 if e.src > rm else 0), e.dst - (1 if e.dst > rm else 0), e.delay, e.etype, e.port)
                    for e in rem_e
                ]
                new_sbs = [SwitchboardGeneV9(sb.node_idx - (1 if sb.node_idx > rm else 0), sb.branch_ops, sb.hidden_dim) for sb in sbs if sb.node_idx != rm]
                new_fb = None if (fb is not None and (fb.src_node == rm or fb.dst_node == rm)) else (
                    FeedbackGeneV9(
                        True,
                        fb.start_node - (1 if fb.start_node > rm else 0),
                        fb.end_node - (1 if fb.end_node > rm else 0),
                        fb.src_node - (1 if fb.src_node > rm else 0),
                        fb.dst_node - (1 if fb.dst_node > rm else 0),
                        fb.gated, fb.disable_fb_control,
                    ) if fb is not None else None
                )
                if GenesisGraphV9(tuple(new_nodes), tuple(new_edges), new_fb, tuple(new_sbs)).is_connected:
                    nodes, edges, fb, sbs = new_nodes, new_edges, new_fb, new_sbs

        elif mtype == "copy_subgraph" and N >= 3 and N + 1 <= MAX_NODES_V8:
            # Connected subgraph copy preserving internal delays & operand port order, logging donor & surviving edges!
            k_sub = min(3, N - 2, MAX_NODES_V8 - N)
            if k_sub >= 1:
                seed_u = rng.randint(1, N - 2)
                adj_u: dict[int, set[int]] = defaultdict(set)
                for e in edges:
                    if 1 <= e.src <= N - 2 and 1 <= e.dst <= N - 2:
                        adj_u[e.src].add(e.dst)
                        adj_u[e.dst].add(e.src)
                sub_set = {seed_u}
                frontier = list(adj_u[seed_u])
                while len(sub_set) < k_sub and frontier:
                    nxt = rng.choice(frontier)
                    sub_set.add(nxt)
                    frontier = [x for x in (set(frontier) | adj_u[nxt]) if x not in sub_set]
                sub_ids = sorted(sub_set)
                ins_pos = N - 1
                clone_map = {old: ins_pos + off for off, old in enumerate(sub_ids)}
                out_new = N - 1 + len(sub_ids)
                new_nodes = list(nodes[:-1]) + [nodes[u] for u in sub_ids] + [nodes[-1]]
                new_edges = [EdgeGeneV8(e.src, out_new if e.dst == N - 1 else e.dst, e.delay, e.etype, e.port) for e in edges]
                cloned_e: list[EdgeGeneV8] = []
                for e in edges:
                    if e.src in clone_map and e.dst in clone_map:
                        cloned_e.append(EdgeGeneV8(clone_map[e.src], clone_map[e.dst], e.delay, e.etype, e.port))
                    elif e.dst in clone_map and e.src not in clone_map:
                        dl_c = e.delay if (e.delay > 0 or e.src < clone_map[e.dst]) else 1
                        cloned_e.append(EdgeGeneV8(e.src, clone_map[e.dst], dl_c, e.etype, e.port))
                    elif e.src in clone_map and e.dst == N - 1:
                        cloned_e.append(EdgeGeneV8(clone_map[e.src], out_new, e.delay, e.etype, e.port))
                if not any(e.dst == out_new for e in cloned_e):
                    cloned_e.append(EdgeGeneV8(clone_map[sub_ids[-1]], out_new, 0, rng.choice(EDGE_TYPES_V8), 0))
                new_edges.extend(cloned_e)
                copy_log = {
                    "donor_id": cur.canonical_key,
                    "donor_nodes": sub_ids,
                    "cloned_edges_proposed": len(cloned_e),
                }
                nodes, edges = new_nodes, new_edges

        elif mtype == "wire_full_ternary" and N > 2:
            tern_ops = TERNARY_OPS_V8 + (("reg_write",) if (allow_register and primitive_lib == "evo9") else ())
            u = rng.randint(1, N - 2)
            nd = nodes[u]
            new_op = nd.op if nd.op in tern_ops else rng.choice(tern_ops)
            nodes[u] = NodeGeneV8(nd.dim, new_op, nd.bound, nd.init_mode)
            cur_in = [e for e in edges if e.dst == u]
            edges = [e for e in edges if e.dst != u]
            kept = cur_in[:3]
            used_sig = {(e.src, e.delay) for e in kept}
            while len(kept) < 3:
                cands = [(s, 0) for s in range(0, u) if (s, 0) not in used_sig]
                for s in range(0, N - 1):
                    for dl in (1, 2, 4):
                        if (s, dl) not in used_sig:
                            cands.append((s, dl))
                if not cands:
                    break
                sp, dp = rng.choice(cands)
                kept.append(EdgeGeneV8(sp, u, dp, rng.choice(EDGE_TYPES_V8), len(kept)))
                used_sig.add((sp, dp))
            for pidx, ke in enumerate(kept[:3]):
                edges.append(EdgeGeneV8(ke.src, u, ke.delay, ke.etype, pidx))

        elif mtype == "toggle_register" and allow_register and N > 2:
            reg_nodes = [i for i in range(1, N - 1) if nodes[i].op in REGISTER_OPS_V9]
            if reg_nodes and rng.random() < 0.35:
                u = rng.choice(reg_nodes)
                nd = nodes[u]
                nodes[u] = NodeGeneV8(nd.dim, rng.choice(ALL_OPS_V8), nd.bound, nd.init_mode)
            else:
                u = rng.randint(1, N - 2)
                nd = nodes[u]
                nodes[u] = NodeGeneV8(nd.dim, rng.choices(REGISTER_OPS_V9, weights=(0.8, 0.2), k=1)[0], nd.bound, nd.init_mode)

        elif mtype == "toggle_feedback" and allow_feedback and N >= 3:
            if fb is not None and rng.random() < 0.45:
                fb = None
            else:
                st = rng.randint(1, N - 2)
                en = min(N - 2, st + rng.randint(0, min(2, N - 2 - st)))
                fb = FeedbackGeneV9(True, st, en, en, st, gated=(rng.random() < 0.7), disable_fb_control=False)

        elif mtype == "toggle_switchboard" and allow_switchboard and N >= 3:
            if sbs and rng.random() < 0.45:
                sbs.pop(rng.randrange(len(sbs)))
            else:
                ni = rng.randint(1, N - 2)
                n_br = rng.choice((2, 4))
                br_pool = [op for op in BRANCH_OPS_V9 if (allow_register or op != "reg_read")]
                bops = ["identity"] if rng.random() < 0.70 else []
                while len(bops) < n_br:
                    bops.append(rng.choice([op for op in br_pool if op != "identity"]))
                sbs = [x for x in sbs if x.node_idx != ni] + [SwitchboardGeneV9(ni, tuple(bops), rng.choice((64, 96, 128, 192)))]

        cand = GenesisGraphV9(tuple(nodes), tuple(edges), fb, tuple(sbs))
        if cand.is_connected and cand.total_state_floats <= max_state:
            if copy_log and "surviving_edges" not in copy_log:
                copy_log["surviving_edges"] = len(cand.edges) - len(cur.edges)
            cur = cand

    return cur, {"mut_ops": applied_ops, "copy_subgraph": copy_log}


def crossover_genesis_v9(
    pa: GenesisGraphV9,
    pb: GenesisGraphV9,
    rng: random.Random,
    max_state: int = 4096,
    primitive_lib: str = "evo9",
) -> tuple[GenesisGraphV9, bool, dict]:
    """Subgraph splice returning `(child, used_fallback_mut, cross_meta)` — preserves switchboards & feedback!"""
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

    # Carry over compatible switchboards & feedback from both donors
    sbs: list[SwitchboardGeneV9] = []
    for sb in pa.switchboards:
        if 1 <= sb.node_idx < cut_a:
            sbs.append(sb)
    for sb in pb.switchboards:
        if cut_b <= sb.node_idx < nb - 1:
            sbs.append(SwitchboardGeneV9(off + (sb.node_idx - cut_b), sb.branch_ops, sb.hidden_dim))

    fb = None
    if pa.feedback is not None and pa.feedback.end_node < cut_a:
        fb = pa.feedback
    elif pb.feedback is not None and pb.feedback.start_node >= cut_b:
        fb = FeedbackGeneV9(
            True,
            off + (pb.feedback.start_node - cut_b),
            off + (pb.feedback.end_node - cut_b),
            off + (pb.feedback.src_node - cut_b),
            off + (pb.feedback.dst_node - cut_b),
            pb.feedback.gated, pb.feedback.disable_fb_control,
        )

    child = GenesisGraphV9(tuple(nodes), tuple(edges), feedback=fb, switchboards=tuple(sbs))
    if child.is_connected and child.total_state_floats <= max_state:
        return child, False, {"donor_a": pa.canonical_key, "donor_b": pb.canonical_key, "cut_a": cut_a, "cut_b": cut_b, "surviving_edges": len(child.edges)}

    fb_child, mmeta = mutate_genesis_v9(pa, rng, n_muts=2, max_state=max_state, primitive_lib=primitive_lib)
    return fb_child, True, {"fallback_from": pa.canonical_key, **mmeta}


# ---------------------------------------------------------------------------
# Read-Only Evo8 Reference Genomes (Embedded Standalone — NEVER Bred!)
# ---------------------------------------------------------------------------
_EVO8_REF_DICTS: dict[str, dict] = {
    "ref_evo8_7c608ee3": {
        "nodes": [
            {"dim": 96, "op": "input", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "gated_add", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 256, "op": "abs", "bound": "tanh_clamp", "init_mode": "zeros"},
            {"dim": 256, "op": "gated_add", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 512, "op": "cos", "bound": "tanh_clamp", "init_mode": "zeros"},
            {"dim": 96, "op": "rmsnorm", "bound": "none", "init_mode": "zeros"},
            {"dim": 512, "op": "min", "bound": "none", "init_mode": "learned_scalar"},
            {"dim": 256, "op": "max", "bound": "tanh_clamp", "init_mode": "rand_small"},
            {"dim": 128, "op": "convex_lerp", "bound": "none", "init_mode": "ones"},
            {"dim": 384, "op": "rmsnorm", "bound": "none", "init_mode": "learned_vec"},
            {"dim": 192, "op": "output", "bound": "rmsnorm", "init_mode": "zeros"},
        ],
        "edges": [
            {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 1, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 2, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 2, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
            {"src": 2, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
            {"src": 0, "dst": 4, "delay": 0, "etype": "linear", "port": 0},
            {"src": 4, "dst": 4, "delay": 1, "etype": "direct", "port": 1},
            {"src": 4, "dst": 5, "delay": 1, "etype": "linear", "port": 0},
            {"src": 3, "dst": 5, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 6, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 6, "delay": 1, "etype": "direct", "port": 1},
            {"src": 0, "dst": 7, "delay": 0, "etype": "direct", "port": 0},
            {"src": 6, "dst": 7, "delay": 0, "etype": "direct", "port": 0},
            {"src": 4, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 5, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 7, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 11, "dst": 8, "delay": 3, "etype": "direct", "port": 0},
            {"src": 8, "dst": 9, "delay": 0, "etype": "linear", "port": 0},
            {"src": 9, "dst": 9, "delay": 1, "etype": "scale", "port": 0},
            {"src": 3, "dst": 9, "delay": 2, "etype": "linear", "port": 0},
            {"src": 7, "dst": 9, "delay": 2, "etype": "linear", "port": 0},
            {"src": 6, "dst": 10, "delay": 0, "etype": "scale", "port": 0},
            {"src": 9, "dst": 10, "delay": 0, "etype": "direct", "port": 0},
            {"src": 10, "dst": 10, "delay": 2, "etype": "linear", "port": 0},
            {"src": 2, "dst": 11, "delay": 0, "etype": "direct", "port": 0},
            {"src": 10, "dst": 11, "delay": 0, "etype": "direct", "port": 1},
            {"src": 12, "dst": 12, "delay": 1, "etype": "scale", "port": 0},
            {"src": 10, "dst": 12, "delay": 3, "etype": "direct", "port": 0},
            {"src": 9, "dst": 13, "delay": 0, "etype": "linear", "port": 0},
            {"src": 11, "dst": 13, "delay": 0, "etype": "linear", "port": 0},
            {"src": 12, "dst": 13, "delay": 0, "etype": "direct", "port": 0},
        ],
    },
    "ref_evo8_d17194ce": {
        "nodes": [
            {"dim": 96, "op": "input", "bound": "none", "init_mode": "zeros"},
            {"dim": 64, "op": "gated_add", "bound": "none", "init_mode": "learned_scalar"},
            {"dim": 256, "op": "cos", "bound": "none", "init_mode": "zeros"},
            {"dim": 64, "op": "linear", "bound": "none", "init_mode": "zeros"},
            {"dim": 512, "op": "convex_lerp", "bound": "none", "init_mode": "ones"},
            {"dim": 64, "op": "output", "bound": "none", "init_mode": "zeros"},
        ],
        "edges": [
            {"src": 0, "dst": 1, "delay": 0, "etype": "direct", "port": 0},
            {"src": 4, "dst": 1, "delay": 2, "etype": "direct", "port": 1},
            {"src": 1, "dst": 1, "delay": 2, "etype": "linear", "port": 2},
            {"src": 1, "dst": 2, "delay": 0, "etype": "direct", "port": 0},
            {"src": 0, "dst": 3, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 3, "delay": 0, "etype": "linear", "port": 0},
            {"src": 2, "dst": 4, "delay": 0, "etype": "linear", "port": 0},
            {"src": 4, "dst": 4, "delay": 1, "etype": "direct", "port": 1},
            {"src": 3, "dst": 4, "delay": 0, "etype": "direct", "port": 2},
            {"src": 2, "dst": 5, "delay": 0, "etype": "direct", "port": 0},
            {"src": 4, "dst": 5, "delay": 0, "etype": "direct", "port": 0},
        ],
    },
    "ref_evo8_90224e68": {
        "nodes": [
            {"dim": 96, "op": "input", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "gated_add", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 512, "op": "abs", "bound": "tanh_clamp", "init_mode": "zeros"},
            {"dim": 256, "op": "gated_add", "bound": "none", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 256, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            {"dim": 512, "op": "abs", "bound": "tanh_clamp", "init_mode": "zeros"},
            {"dim": 96, "op": "output", "bound": "rmsnorm", "init_mode": "zeros"},
        ],
        "edges": [
            {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 1, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 2, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 2, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
            {"src": 2, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
            {"src": 0, "dst": 4, "delay": 0, "etype": "linear", "port": 0},
            {"src": 4, "dst": 4, "delay": 1, "etype": "direct", "port": 1},
            {"src": 4, "dst": 5, "delay": 0, "etype": "linear", "port": 0},
            {"src": 3, "dst": 5, "delay": 1, "etype": "direct", "port": 1},
            {"src": 1, "dst": 6, "delay": 0, "etype": "linear", "port": 0},
            {"src": 1, "dst": 6, "delay": 1, "etype": "direct", "port": 1},
            {"src": 6, "dst": 7, "delay": 0, "etype": "direct", "port": 0},
            {"src": 1, "dst": 7, "delay": 4, "etype": "direct", "port": 0},
            {"src": 2, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 4, "dst": 8, "delay": 0, "etype": "linear", "port": 0},
            {"src": 5, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 6, "dst": 8, "delay": 0, "etype": "direct", "port": 0},
            {"src": 3, "dst": 8, "delay": 2, "etype": "linear", "port": 0},
            {"src": 7, "dst": 8, "delay": 2, "etype": "linear", "port": 0},
        ],
    },
}


def build_evo8_reference_genomes_v9() -> dict[str, GenesisGraphV9]:
    """Return read-only Evo8 reference genomes (`7c608ee3`, `d17194ce`, `90224e68`), zero-register."""
    return {name: GenesisGraphV9.from_dict(d) for name, d in _EVO8_REF_DICTS.items()}
