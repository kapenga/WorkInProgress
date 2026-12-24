"""Unified Versioned Compositional Graph IR, Seed Blueprint Library, Internal Register & Verifier.

One versioned representation (`schema_version = "ever_evo_graph_v1"`) supports:
  - Primitives (all Evo8/Evo9 ops + internal `reg_read` anywhere in the graph + separate `vreg_read` backend)
  - Reusable subgraphs (`kind = "subgraph"`) and intact recurrent cells (`kind = "cell"`)
  - Exact lossless expansion (`expand_component` / `expand_compiled_model`) preserving BOTH outputs
    and recurrent delay state before mutation!
  - Compositional graph edits: insert, duplicate, replace, bypass, rewire, and expand!
  - Internal external-register access: hidden activations generate addresses, and retrieved vectors enter
    intermediate computation, recurrent state, or subsequent queries — while preserving Evo10's output
    adapter as an explicit baseline and keeping the grouped vector register as a separate experimental backend.
  - Extensible operation / cell / host registries so adding a new op, cell, or host never requires forking a runner.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
import copy
import math
from pathlib import Path
import sys
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure sibling `scripts/` is importable when running from repo root or standalone package
_ROOT_CANDS = (Path(__file__).resolve().parent.parent / "scripts", Path(__file__).resolve().parent / "scripts")
for _sc in _ROOT_CANDS:
    if _sc.exists() and str(_sc) not in sys.path:
        sys.path.insert(0, str(_sc))

from evo_v8_genesis import (
    ALL_OPS_V8,
    BINARY_OPS_V8,
    DELAY_CHOICES_V8,
    EDGE_TYPES_V8,
    INIT_MODES_V8,
    NODE_BOUNDS_V8,
    NODE_DIMS_V8,
    ORDERED_PORT_OPS_V8,
    TERNARY_OPS_V8,
    VOCAB_SIZE,
    EdgeGeneV8,
    NodeGeneV8,
    NodeModuleV8,
    _snap_dim,
)
from evo_v9_genesis import (
    GenesisGraphV9,
    SparseRegisterReadV9,
    build_evo8_reference_genomes_v9,
)
from evo_v9_worlds import (
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    PUBLIC_VAL_BASIS,
    REG_KEY_DIM,
    REG_VAL_DIM,
    DeviceWorldStore,
)
from evo_v6_topology import build_yardsticks_v6
from ever_evo.config import CampaignPolicy, canonical_sha256

GRAPH_IR_SCHEMA_VERSION = "ever_evo_graph_v1"

# Extensible registries (register new primitives/cells/hosts at runtime without forking runners!)
PRIMITIVE_OPS_V1: set[str] = set(ALL_OPS_V8) | {"reg_read", "vreg_read", "state_query_gate", "input", "output"}
EXECUTABLE_PRIMITIVE_OPS_V1: set[str] = set(ALL_OPS_V8) | {"reg_read", "state_query_gate", "input", "output"}
ORDERED_PORT_OPS_V1: set[str] = set(ORDERED_PORT_OPS_V8) | {"state_query_gate"}
STATE_QUERY_GATE_MODES_V1: tuple[str, ...] = ("vector", "scalar")
STATE_QUERY_GATE_SOURCES_V1: tuple[str, ...] = ("both", "token", "state", "external")
STATE_QUERY_GATE_BIAS_POOL_V1: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
QUERY_STATE_INTERVENTIONS_V1: tuple[str, ...] = ("none", "zero_query_state", "shuffle_query_state")
# Exact maximum incoming-edge arity actually consumed by NodeModuleV8 / StateQueryGateNodeV1
EXECUTABLE_MAX_ARITY_V1: dict[str, int] = {
    "bilinear": 2,
    "safe_div": 2,
    "dot_proj": 2,
    "gated_add": 3,
    "convex_lerp": 3,
    "state_query_gate": 3,
}
CUSTOM_OP_FACTORIES: dict[str, Callable[[int, str, str], nn.Module]] = {}


def register_custom_op(op_name: str, factory: Callable[[int, str, str], nn.Module], *, ordered_ports: bool = False, max_arity: int | None = None) -> None:
    """Register a new primitive op cleanly into Ever_Evo without editing or forking any runner."""
    PRIMITIVE_OPS_V1.add(str(op_name))
    EXECUTABLE_PRIMITIVE_OPS_V1.add(str(op_name))
    CUSTOM_OP_FACTORIES[str(op_name)] = factory
    if ordered_ports:
        ORDERED_PORT_OPS_V1.add(str(op_name))
    if max_arity is not None:
        EXECUTABLE_MAX_ARITY_V1[str(op_name)] = int(max_arity)


def max_port_for_op_v1(op: str) -> int:
    if op in TERNARY_OPS_V8 or op == "state_query_gate":
        return 2
    if op in ("sub", "safe_div", "dot_proj", "bilinear"):
        return 1
    return 0


HOST_FAMILIES_V1: dict[str, str] = {
    "gru_internal_reg": "gru",
    "hilbert_internal_reg": "hilbert_evo5",
    "evo8_d17194ce_internal_reg": "evo8_d17194ce",
    "evo8_7c608ee3_internal_reg": "evo8_7c608ee3",
}
AVAILABLE_INTERNAL_HOSTS_V1: tuple[str, ...] = tuple(HOST_FAMILIES_V1.keys())


# ---------------------------------------------------------------------------
# Versioned Blueprint & Graph Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PortSpec:
    name: str
    dim: int
    role: str = "activation"     # activation | state | query | value | gate
    dtype: str = "float32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PortSpec":
        return cls(
            name=str(d["name"]),
            dim=int(d["dim"]),
            role=str(d.get("role", "activation")),
            dtype=str(d.get("dtype", "float32")),
        )


@dataclass(frozen=True)
class GraphNodeV1:
    """One node in an `EverEvoGraph`: either a primitive op or an intact composite blueprint instance."""
    dim: int = 128
    op: str = "tanh"                               # primitive op OR "component"
    bound: str = "none"                            # none | rmsnorm | tanh_clamp
    init_mode: str = "zeros"                       # zeros | ones | rand_small | learned_vec | learned_scalar
    component_id: str | None = None                # when op == "component": references BlueprintSpec.blueprint_id
    component_version: int = 1
    component_spec: dict[str, Any] | None = None   # embedded immutable constituent graph for self-contained replay & expansion!
    use_pub_bus: bool = True                       # for op == "reg_read": include causal public token bus features alongside hidden query
    query_state_intervention: str = "none"         # for op == "reg_read": "none" | "zero_query_state" | "shuffle_query_state"
    gate_mode: str = "vector"                      # for op == "state_query_gate": "vector" | "scalar"
    gate_source: str = "both"                      # for op == "state_query_gate": "both" | "token" | "state" | "external"
    gate_bias_init: float = -2.0                   # for op == "state_query_gate": evolvable initial gate bias

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "dim": int(self.dim),
            "op": str(self.op),
            "bound": str(self.bound),
            "init_mode": str(self.init_mode),
        }
        if self.op == "component":
            d["component_id"] = self.component_id
            d["component_version"] = int(self.component_version)
            d["component_spec"] = self.component_spec
        if self.op in ("reg_read", "vreg_read"):
            d["use_pub_bus"] = bool(self.use_pub_bus)
            if str(self.query_state_intervention) != "none":
                d["query_state_intervention"] = str(self.query_state_intervention)
        if self.op == "state_query_gate":
            d["gate_mode"] = str(self.gate_mode)
            d["gate_source"] = str(self.gate_source)
            d["gate_bias_init"] = round(float(self.gate_bias_init), 4)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphNodeV1":
        return cls(
            dim=int(d.get("dim", 128)),
            op=str(d.get("op", "tanh")),
            bound=str(d.get("bound", "none")),
            init_mode=str(d.get("init_mode", "zeros")),
            component_id=d.get("component_id"),
            component_version=int(d.get("component_version", 1)),
            component_spec=d.get("component_spec"),
            use_pub_bus=bool(d.get("use_pub_bus", True)),
            query_state_intervention=str(d.get("query_state_intervention", "none")),
            gate_mode=str(d.get("gate_mode", "vector")),
            gate_source=str(d.get("gate_source", "both")),
            gate_bias_init=float(d.get("gate_bias_init", -2.0)),
        )


@dataclass(frozen=True)
class GraphEdgeV1:
    src: int
    dst: int
    delay: int = 0
    etype: str = "direct"        # direct | scale | linear
    port: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": int(self.src),
            "dst": int(self.dst),
            "delay": int(self.delay),
            "etype": str(self.etype),
            "port": int(self.port),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphEdgeV1":
        return cls(
            src=int(d["src"]),
            dst=int(d["dst"]),
            delay=int(d.get("delay", 0)),
            etype=str(d.get("etype", "direct")),
            port=int(d.get("port", 0)),
        )


@dataclass
class BlueprintSpec:
    """First-class versioned executable neural blueprint in the Ever_Evo library.

    Different names/metadata for the exact same executable structure resolve to the exact same `canonical_hash`!
    """
    blueprint_id: str
    version: int
    name: str
    kind: str                                      # primitive | subgraph | cell | adapter | backend
    input_ports: list[PortSpec]
    output_ports: list[PortSpec]
    shape_rules: dict[str, Any]
    delay_semantics: dict[str, Any]
    init_policy: str
    permitted_mutations: list[str]
    constituent_graph: dict[str, Any]              # {"nodes": [...], "edges": [...], "entry_nodes": [...], "exit_node": int}
    parentage: dict[str, Any]                      # {"source_arch_ids": [...], "parent_blueprints": [...], "weights_inherited": False}
    evidence_ids: list[str]
    cost: dict[str, Any]
    validation_status: str = "observed"
    approximation_note: str = "exact"
    source_spec: dict[str, Any] = field(default_factory=dict)

    @property
    def canonical_hash(self) -> str:
        """Pure executable structural hash — strictly independent of human name, notes, or evidence IDs!"""
        cg = self.constituent_graph or {}
        norm_nodes = []
        for n in cg.get("nodes", []):
            nd_core: dict[str, Any] = {
                "dim": int(n.get("dim", 128)),
                "op": str(n.get("op", "tanh")),
                "bound": str(n.get("bound", "none")),
                "init_mode": str(n.get("init_mode", "zeros")),
                "use_pub_bus": bool(n.get("use_pub_bus", True)) if n.get("op") in ("reg_read", "vreg_read") else None,
            }
            if n.get("op") in ("reg_read", "vreg_read") and str(n.get("query_state_intervention", "none")) != "none":
                nd_core["query_state_intervention"] = str(n.get("query_state_intervention"))
            if n.get("op") == "state_query_gate":
                nd_core["gate_mode"] = str(n.get("gate_mode", "vector"))
                nd_core["gate_source"] = str(n.get("gate_source", "both"))
                nd_core["gate_bias_init"] = round(float(n.get("gate_bias_init", -2.0)), 4)
            norm_nodes.append(nd_core)
        norm_edges = sorted(
            [
                {
                    "src": int(e["src"]),
                    "dst": int(e["dst"]),
                    "delay": int(e.get("delay", 0)),
                    "etype": str(e.get("etype", "direct")),
                    "port": int(e.get("port", 0)),
                }
                for e in cg.get("edges", [])
            ],
            key=lambda x: (x["dst"], x["port"], x["delay"], x["src"], x["etype"]),
        )
        structural_core = {
            "schema_version": GRAPH_IR_SCHEMA_VERSION,
            "kind": str(self.kind),
            "input_dims": [int(p.dim) for p in self.input_ports],
            "output_dims": [int(p.dim) for p in self.output_ports],
            "shape_rules": self.shape_rules,
            "init_policy": str(self.init_policy),
            "nodes": norm_nodes,
            "edges": norm_edges,
            "entry_nodes": list(cg.get("entry_nodes", [0])),
            "exit_node": int(cg.get("exit_node", max(0, len(norm_nodes) - 1))),
        }
        return canonical_sha256(structural_core)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GRAPH_IR_SCHEMA_VERSION,
            "blueprint_id": str(self.blueprint_id),
            "version": int(self.version),
            "canonical_hash": self.canonical_hash,
            "name": str(self.name),
            "kind": str(self.kind),
            "input_ports": [p.to_dict() for p in self.input_ports],
            "output_ports": [p.to_dict() for p in self.output_ports],
            "shape_rules": dict(self.shape_rules),
            "delay_semantics": dict(self.delay_semantics),
            "init_policy": str(self.init_policy),
            "permitted_mutations": list(self.permitted_mutations),
            "constituent_graph": copy.deepcopy(self.constituent_graph),
            "parentage": dict(self.parentage),
            "evidence_ids": list(self.evidence_ids),
            "cost": dict(self.cost),
            "validation_status": str(self.validation_status),
            "approximation_note": str(self.approximation_note),
            "source_spec": copy.deepcopy(self.source_spec),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BlueprintSpec":
        return cls(
            blueprint_id=str(d["blueprint_id"]),
            version=int(d.get("version", 1)),
            name=str(d.get("name", d["blueprint_id"])),
            kind=str(d.get("kind", "subgraph")),
            input_ports=[PortSpec.from_dict(p) for p in d.get("input_ports", [])],
            output_ports=[PortSpec.from_dict(p) for p in d.get("output_ports", [])],
            shape_rules=dict(d.get("shape_rules", {"conversion": "linear_proj"})),
            delay_semantics=dict(d.get("delay_semantics", {})),
            init_policy=str(d.get("init_policy", "zeros")),
            permitted_mutations=list(d.get("permitted_mutations", [])),
            constituent_graph=copy.deepcopy(d.get("constituent_graph", {})),
            parentage=dict(d.get("parentage", {"weights_inherited": False})),
            evidence_ids=list(d.get("evidence_ids", [])),
            cost=dict(d.get("cost", {})),
            validation_status=str(d.get("validation_status", "observed")),
            approximation_note=str(d.get("approximation_note", "exact")),
            source_spec=copy.deepcopy(d.get("source_spec", {})),
        )


@dataclass(frozen=True)
class EverEvoGraph:
    """Unified versioned temporal computational graph supporting primitives, subgraphs, cells, and internal register."""
    nodes: tuple[GraphNodeV1, ...]
    edges: tuple[GraphEdgeV1, ...]
    schema_version: str = GRAPH_IR_SCHEMA_VERSION
    name: str = "unnamed_graph"
    parent_ids: tuple[str, ...] = ()
    root_founders: tuple[str, ...] = ()
    is_access_disabled_control: bool = False
    is_historical_control: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def representation_hash(self) -> str:
        """Unexpanded representation hash (preserves composite component wrapping for provenance)."""
        core = {
            "schema_version": self.schema_version,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": sorted([e.to_dict() for e in self.edges], key=lambda x: (x["dst"], x["port"], x["delay"], x["src"], x["etype"])),
            "is_access_disabled_control": bool(self.is_access_disabled_control),
        }
        return canonical_sha256(core)

    @property
    def executable_hash(self) -> str:
        """Fully lowered executable graph identity: equivalent wrapped, expanded, and renamed graphs match identically!

        Preserves exact lowered node dims/ops/bounds/init_modes/use_pub_bus, ordered edge ports,
        delays, edge types, and `is_access_disabled_control`.
        """
        if any(n.op == "component" for n in self.nodes):
            try:
                exp = expand_all_components(self, _for_hashing=True)
            except Exception:
                return self.representation_hash
        else:
            exp = self
        norm_nodes = []
        for n in exp.nodes:
            nd_core: dict[str, Any] = {
                "dim": int(n.dim),
                "op": str(n.op),
                "bound": str(n.bound),
                "init_mode": str(n.init_mode),
                "use_pub_bus": bool(n.use_pub_bus) if n.op in ("reg_read", "vreg_read") else None,
            }
            if n.op in ("reg_read", "vreg_read") and str(n.query_state_intervention) != "none":
                nd_core["query_state_intervention"] = str(n.query_state_intervention)
            if n.op == "state_query_gate":
                nd_core["gate_mode"] = str(n.gate_mode)
                nd_core["gate_source"] = str(n.gate_source)
                nd_core["gate_bias_init"] = round(float(n.gate_bias_init), 4)
            norm_nodes.append(nd_core)
        norm_edges = sorted(
            [e.to_dict() for e in exp.edges],
            key=lambda x: (x["dst"], x["port"], x["delay"], x["src"], x["etype"]),
        )
        core = {
            "schema_version": self.schema_version,
            "executable_lowered": True,
            "nodes": norm_nodes,
            "edges": norm_edges,
            "is_access_disabled_control": bool(self.is_access_disabled_control),
        }
        return canonical_sha256(core)

    @property
    def canonical_hash(self) -> str:
        """Canonical scheduling/deduplication identity == fully lowered `executable_hash`."""
        return self.executable_hash

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "canonical_hash": self.canonical_hash,
            "executable_hash": self.executable_hash,
            "representation_hash": self.representation_hash,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "parent_ids": list(self.parent_ids),
            "root_founders": list(self.root_founders),
            "is_access_disabled_control": bool(self.is_access_disabled_control),
            "is_historical_control": bool(self.is_historical_control),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EverEvoGraph":
        return cls(
            nodes=tuple(GraphNodeV1.from_dict(n) for n in d["nodes"]),
            edges=tuple(GraphEdgeV1.from_dict(e) for e in d["edges"]),
            schema_version=str(d.get("schema_version", GRAPH_IR_SCHEMA_VERSION)),
            name=str(d.get("name", "unnamed_graph")),
            parent_ids=tuple(str(x) for x in d.get("parent_ids", ())),
            root_founders=tuple(str(x) for x in d.get("root_founders", ())),
            is_access_disabled_control=bool(d.get("is_access_disabled_control", False)),
            is_historical_control=bool(d.get("is_historical_control", False)),
            metadata=dict(d.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Graph Expansion & Compositional Edits (Lossless Before Mutation!)
# ---------------------------------------------------------------------------
def expand_component(graph: EverEvoGraph, comp_idx: int, *, _for_hashing: bool = False) -> tuple[EverEvoGraph, dict[str, Any]]:
    """Expand a composite (`op == 'component'`) node into editable internal primitive nodes.

    Returns `(expanded_graph, mapping)` where `mapping` records the exact node/edge correspondence
    so weights and recurrent state can be transferred losslessly via `expand_compiled_model(...)`!
    """
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    if not (0 < comp_idx < len(nodes) - 1):
        raise ValueError(f"comp_idx={comp_idx} must refer to an internal component node")
    nd = nodes[comp_idx]
    if nd.op != "component" or not isinstance(nd.component_spec, dict):
        raise ValueError(f"Node {comp_idx} is not an expandable component (op='{nd.op}')")

    cg = nd.component_spec
    sub_nodes = [GraphNodeV1.from_dict(x) for x in cg["nodes"]]
    sub_edges = [GraphEdgeV1.from_dict(x) for x in cg["edges"]]
    entry_nodes = list(cg.get("entry_nodes", [0]))
    exit_local = int(cg.get("exit_node", len(sub_nodes) - 1))
    k = len(sub_nodes)
    assert k >= 1 and 0 <= exit_local < k

    # Build new node list: replace `comp_idx` with `sub_nodes[0..k-1]`, shifting indices > comp_idx by +(k-1)
    shift = k - 1
    def _remap_outer(idx: int) -> int:
        if idx < comp_idx:
            return idx
        if idx > comp_idx:
            return idx + shift
        raise AssertionError("comp_idx handled explicitly")

    new_nodes = nodes[:comp_idx] + sub_nodes + nodes[comp_idx + 1 :]
    new_edges: list[GraphEdgeV1] = []
    outer_edge_map: list[tuple[int, int]] = []  # (old_outer_edge_idx, new_edge_idx)
    sub_edge_map: list[tuple[int, int]] = []    # (sub_edge_idx, new_edge_idx)

    for oi, e in enumerate(edges):
        if e.src == comp_idx and e.dst == comp_idx:
            # Self-loop on composite node -> from exit_local back to entry_nodes[0] with same delay/etype/port!
            new_idx = len(new_edges)
            new_edges.append(GraphEdgeV1(comp_idx + exit_local, comp_idx + entry_nodes[0], e.delay, e.etype, e.port))
            outer_edge_map.append((oi, new_idx))
        elif e.dst == comp_idx:
            # Incoming outer edge -> route to entry_nodes[e.port % len(entry_nodes)] with port=0
            target_local = entry_nodes[e.port % len(entry_nodes)]
            new_idx = len(new_edges)
            new_edges.append(GraphEdgeV1(_remap_outer(e.src), comp_idx + target_local, e.delay, e.etype, 0))
            outer_edge_map.append((oi, new_idx))
        elif e.src == comp_idx:
            # Outgoing outer edge -> source becomes exit_local!
            new_idx = len(new_edges)
            new_edges.append(GraphEdgeV1(comp_idx + exit_local, _remap_outer(e.dst), e.delay, e.etype, e.port))
            outer_edge_map.append((oi, new_idx))
        else:
            new_idx = len(new_edges)
            new_edges.append(GraphEdgeV1(_remap_outer(e.src), _remap_outer(e.dst), e.delay, e.etype, e.port))
            outer_edge_map.append((oi, new_idx))

    for si, se in enumerate(sub_edges):
        new_idx = len(new_edges)
        new_edges.append(GraphEdgeV1(comp_idx + se.src, comp_idx + se.dst, se.delay, se.etype, se.port))
        sub_edge_map.append((si, new_idx))

    expanded = EverEvoGraph(
        nodes=tuple(new_nodes),
        edges=tuple(new_edges),
        schema_version=graph.schema_version,
        name=f"{graph.name}_exp{comp_idx}",
        parent_ids=() if _for_hashing else (graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        is_historical_control=graph.is_historical_control,
        metadata={} if _for_hashing else {**graph.metadata, "expanded_component": nd.component_id, "expanded_at_idx": comp_idx},
    )
    mapping = {
        "comp_idx": comp_idx,
        "sub_offset": comp_idx,
        "sub_count": k,
        "exit_global": comp_idx + exit_local,
        "entry_globals": [comp_idx + x for x in entry_nodes],
        "outer_edge_map": outer_edge_map,
        "sub_edge_map": sub_edge_map,
        "old_node_count": len(nodes),
    }
    return expanded, mapping


def expand_all_components(graph: EverEvoGraph, *, _for_hashing: bool = False) -> EverEvoGraph:
    """Recursively expand all composite component nodes until every node is a primitive."""
    cur = graph
    for _ in range(32):
        c_idx = next((i for i, nd in enumerate(cur.nodes) if nd.op == "component"), None)
        if c_idx is None:
            return cur
        cur, _ = expand_component(cur, c_idx, _for_hashing=_for_hashing)
    raise RuntimeError("Exceeded max component expansion depth (possible circular blueprint reference)")


def insert_component(
    graph: EverEvoGraph,
    blueprint: BlueprintSpec,
    *,
    attach_src: int,
    attach_dst: int,
    as_composite: bool = True,
    residual_bypass: bool = True,
    dst_port: int = 0,
    delay_in: int = 0,
    delay_out: int = 0,
) -> EverEvoGraph:
    """Insert a blueprint component cleanly between `attach_src` and `attach_dst` (before output node)."""
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    out_idx = len(nodes) - 1
    if not (0 <= attach_src < out_idx and 0 < attach_dst <= out_idx):
        raise ValueError(f"Invalid attach points src={attach_src}, dst={attach_dst} for N={len(nodes)}")

    # Insert new node right before output node (index = out_idx), shifting output to out_idx + 1
    new_idx = out_idx
    remapped_edges: list[GraphEdgeV1] = []
    for e in edges:
        ns = e.src + 1 if e.src == out_idx else e.src
        nd = e.dst + 1 if e.dst == out_idx else e.dst
        remapped_edges.append(GraphEdgeV1(ns, nd, e.delay, e.etype, e.port))

    eff_dst = attach_dst + 1 if attach_dst == out_idx else attach_dst
    out_dim = int(blueprint.output_ports[0].dim) if blueprint.output_ports else int(nodes[attach_src].dim)
    comp_node = GraphNodeV1(
        dim=out_dim,
        op="component",
        bound="none",
        init_mode=blueprint.init_policy,
        component_id=blueprint.blueprint_id,
        component_version=blueprint.version,
        component_spec=copy.deepcopy(blueprint.constituent_graph),
    )
    new_nodes = nodes[:out_idx] + [comp_node, nodes[out_idx]]
    remapped_edges.append(GraphEdgeV1(attach_src, new_idx, delay_in, "linear", 0))
    remapped_edges.append(GraphEdgeV1(new_idx, eff_dst, delay_out, "linear", dst_port))
    if not residual_bypass:
        remapped_edges = [e for e in remapped_edges if not (e.src == attach_src and e.dst == eff_dst and e.delay == 0)]

    res = EverEvoGraph(
        nodes=tuple(new_nodes),
        edges=tuple(remapped_edges),
        schema_version=graph.schema_version,
        name=f"{graph.name}+ins({blueprint.blueprint_id})",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        is_historical_control=False,
        metadata={**graph.metadata, "inserted_blueprint": blueprint.blueprint_id, "inserted_version": blueprint.version},
    )
    return res if as_composite else expand_component(res, new_idx)[0]


def duplicate_component(graph: EverEvoGraph, node_idx: int) -> EverEvoGraph:
    """Duplicate an internal node or component into a parallel sibling branch."""
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    out_idx = len(nodes) - 1
    if not (0 < node_idx < out_idx):
        raise ValueError(f"Cannot duplicate non-internal node {node_idx}")
    new_idx = out_idx
    remapped: list[GraphEdgeV1] = []
    extra: list[GraphEdgeV1] = []
    for e in edges:
        ns = e.src + 1 if e.src == out_idx else e.src
        nd = e.dst + 1 if e.dst == out_idx else e.dst
        remapped.append(GraphEdgeV1(ns, nd, e.delay, e.etype, e.port))
        if e.src == node_idx and e.dst == node_idx:
            extra.append(GraphEdgeV1(new_idx, new_idx, e.delay, e.etype, e.port))
        elif e.dst == node_idx:
            extra.append(GraphEdgeV1(ns, new_idx, e.delay, e.etype, e.port))
        elif e.src == node_idx:
            extra.append(GraphEdgeV1(new_idx, nd, e.delay, e.etype, e.port))
    new_nodes = nodes[:out_idx] + [copy.deepcopy(nodes[node_idx]), nodes[out_idx]]
    return EverEvoGraph(
        nodes=tuple(new_nodes),
        edges=tuple(remapped + extra),
        schema_version=graph.schema_version,
        name=f"{graph.name}_dup{node_idx}",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        metadata={**graph.metadata, "duplicated_node": node_idx},
    )


def blueprint_contains_reg_read(bp: BlueprintSpec | dict[str, Any]) -> bool:
    """True iff a blueprint's constituent graph contains an executable associative `reg_read` node."""
    cg = (bp.constituent_graph if isinstance(bp, BlueprintSpec) else (bp.get("constituent_graph") or {})) or {}
    return any(str(n.get("op", "")) == "reg_read" for n in (cg.get("nodes") or []))


def blueprint_contains_vreg_read(bp: BlueprintSpec | dict[str, Any]) -> bool:
    """True iff a blueprint's constituent graph contains an unwired `vreg_read` backend node."""
    cg = (bp.constituent_graph if isinstance(bp, BlueprintSpec) else (bp.get("constituent_graph") or {})) or {}
    return any(str(n.get("op", "")) == "vreg_read" for n in (cg.get("nodes") or []))


def has_delayed_query_dependency(graph: EverEvoGraph) -> dict[str, Any]:
    """Verify full backward dependency cone from EVERY `reg_read` node after full component expansion.

    Returns `{"has_delayed_dependency": bool, "delayed_edges": [...], "reg_nodes": [...]}`.
    A true token-only direct reader MUST have `has_delayed_dependency == False` (zero delayed edges
    anywhere in the backward dependency cone reaching any `reg_read` node!).
    """
    exp = expand_all_components(graph, _for_hashing=True)
    reg_nodes = [i for i, nd in enumerate(exp.nodes) if nd.op == "reg_read"]
    if not reg_nodes:
        return {"has_delayed_dependency": False, "delayed_edges": [], "reg_nodes": []}
    rev: dict[int, list[GraphEdgeV1]] = defaultdict(list)
    for e in exp.edges:
        rev[e.dst].append(e)
    seen = set(reg_nodes)
    stk = list(reg_nodes)
    delayed: list[str] = []
    while stk:
        u = stk.pop()
        for e in rev.get(u, ()):
            if e.delay >= 1:
                delayed.append(f"{e.src}->{e.dst}[d={e.delay}]")
            if e.src not in seen:
                seen.add(e.src)
                stk.append(e.src)
    return {
        "has_delayed_dependency": len(delayed) > 0,
        "delayed_edges": sorted(set(delayed)),
        "reg_nodes": reg_nodes,
    }


def replace_register_adapter(
    graph: EverEvoGraph,
    adapter_bp: BlueprintSpec,
    *,
    as_composite: bool = True,
) -> EverEvoGraph:
    """Replace an existing internal register reader node in-place with a compatible reader `adapter_bp`.

    Guarantees:
      - Controls the exact number of register readers (replaces the existing 1 reader rather than
        stacking a second reader onto a host that already reads memory!).
      - Enforces FULL backward-cone direct-mode purity on BOTH packed AND expanded/mutated graphs:
        when `adapter_bp` specifies `direct_token_only_query=True` (e.g. `DirectRegisterReader`),
        connects a dedicated token-only query path (`input node 0 -> target_idx, delay=0, linear`)
        and detaches any stateful incoming query paths into `target_idx` while preserving ALL
        unrelated host recurrence intact, then verifies `has_delayed_query_dependency(res) == False`!
    """
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    out_idx = len(nodes) - 1

    def _node_is_reader(nd: GraphNodeV1) -> bool:
        if nd.op == "reg_read":
            return True
        if nd.op == "component" and isinstance(nd.component_spec, dict):
            return any(str(sn.get("op", "")) == "reg_read" for sn in (nd.component_spec.get("nodes") or []))
        return False

    reader_idxs = [i for i in range(1, out_idx) if _node_is_reader(nodes[i])]
    if not reader_idxs:
        a_src = 0 if bool((adapter_bp.delay_semantics or {}).get("direct_token_only_query", False)) else (1 if out_idx > 2 else 0)
        a_dst = (out_idx - 1) if out_idx > 2 else out_idx
        return insert_component(graph, adapter_bp, attach_src=a_src, attach_dst=a_dst, as_composite=as_composite)

    target_idx = reader_idxs[0]
    out_dim = int(adapter_bp.output_ports[0].dim) if adapter_bp.output_ports else int(nodes[target_idx].dim)
    nodes[target_idx] = GraphNodeV1(
        dim=out_dim,
        op="component",
        bound="none",
        init_mode=adapter_bp.init_policy,
        component_id=adapter_bp.blueprint_id,
        component_version=adapter_bp.version,
        component_spec=copy.deepcopy(adapter_bp.constituent_graph),
    )

    is_direct_only = bool(
        (adapter_bp.delay_semantics or {}).get("direct_token_only_query", False)
        or adapter_bp.blueprint_id == "bp_adapter_direct_register_reader_v1"
    )

    fixed_edges: list[GraphEdgeV1] = []
    if is_direct_only:
        # Dedicated token-only query path directly from input node 0 -> DirectRegisterReader:
        # preserves ALL unrelated host hidden stems & recurrent loops while guaranteeing EXACT 0.0
        # recurrent-state dependency on BOTH packed and expanded/mutated parent graphs!
        for e in edges:
            if e.dst == target_idx:
                continue  # detach all prior stateful/stem incoming query edges to the replaced reader
            et = "linear" if (e.src == target_idx and nodes[e.src].dim != nodes[e.dst].dim) else e.etype
            fixed_edges.append(GraphEdgeV1(e.src, e.dst, e.delay, et, e.port))
        fixed_edges.append(GraphEdgeV1(0, target_idx, 0, "linear", 0))
    else:
        for e in edges:
            et = e.etype
            if (e.src == target_idx or e.dst == target_idx) and nodes[e.src].dim != nodes[e.dst].dim:
                et = "linear"
            port = 0 if e.dst == target_idx else e.port
            fixed_edges.append(GraphEdgeV1(e.src, e.dst, e.delay, et, port))

    res = EverEvoGraph(
        nodes=tuple(nodes),
        edges=tuple(fixed_edges),
        schema_version=graph.schema_version,
        name=f"{graph.name}_radp({adapter_bp.blueprint_id})",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        is_historical_control=False,
        metadata={
            **graph.metadata,
            "replaced_register_node": target_idx,
            "reader_blueprint_id": adapter_bp.blueprint_id,
            "reader_blueprint_version": adapter_bp.version,
            "direct_token_only_query": is_direct_only,
        },
    )
    out_g = res if as_composite else expand_component(res, target_idx)[0]
    if is_direct_only:
        dep_chk = has_delayed_query_dependency(out_g)
        if dep_chk["has_delayed_dependency"]:
            raise ValueError(
                f"DirectRegisterReader placement retained delayed query dependency: {dep_chk['delayed_edges']}"
            )
    return out_g


def replace_component(graph: EverEvoGraph, node_idx: int, new_blueprint: BlueprintSpec) -> EverEvoGraph:
    """Replace an internal node with another blueprint, reconciling shape rules via linear edges where needed."""
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    if not (0 < node_idx < len(nodes) - 1):
        raise ValueError(f"Cannot replace non-internal node {node_idx}")
    out_dim = int(new_blueprint.output_ports[0].dim) if new_blueprint.output_ports else nodes[node_idx].dim
    nodes[node_idx] = GraphNodeV1(
        dim=out_dim,
        op="component",
        bound="none",
        init_mode=new_blueprint.init_policy,
        component_id=new_blueprint.blueprint_id,
        component_version=new_blueprint.version,
        component_spec=copy.deepcopy(new_blueprint.constituent_graph),
    )
    fixed_edges: list[GraphEdgeV1] = []
    for e in edges:
        et = e.etype
        if (e.src == node_idx or e.dst == node_idx) and nodes[e.src].dim != nodes[e.dst].dim:
            et = "linear"
        fixed_edges.append(GraphEdgeV1(e.src, e.dst, e.delay, et, e.port))
    return EverEvoGraph(
        nodes=tuple(nodes),
        edges=tuple(fixed_edges),
        schema_version=graph.schema_version,
        name=f"{graph.name}_rep{node_idx}({new_blueprint.blueprint_id})",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        metadata={**graph.metadata, "replaced_node": node_idx, "replacement": new_blueprint.blueprint_id},
    )


def bypass_component(graph: EverEvoGraph, node_idx: int) -> EverEvoGraph:
    """Add direct bypass edges around an internal node (`src -> dst`) and detach its outgoing edges."""
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    if not (0 < node_idx < len(nodes) - 1):
        raise ValueError(f"Cannot bypass non-internal node {node_idx}")
    in_srcs = [e for e in edges if e.dst == node_idx and e.src != node_idx]
    out_dsts = [e for e in edges if e.src == node_idx and e.dst != node_idx]
    kept = [e for e in edges if e.src != node_idx and e.dst != node_idx]
    for ei in in_srcs:
        for eo in out_dsts:
            et = "linear" if nodes[ei.src].dim != nodes[eo.dst].dim else eo.etype
            kept.append(GraphEdgeV1(ei.src, eo.dst, ei.delay + eo.delay, et, eo.port))
    return EverEvoGraph(
        nodes=tuple(nodes),
        edges=tuple(kept),
        schema_version=graph.schema_version,
        name=f"{graph.name}_byp{node_idx}",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        metadata={**graph.metadata, "bypassed_node": node_idx},
    )


def apply_query_state_ablation(graph: EverEvoGraph, intervention: str) -> EverEvoGraph:
    """Apply a query-state ablation (`zero_query_state` or `shuffle_query_state`) to every `reg_read` node.

    Preserves the host recurrent architecture, parameter count, and causal W=4 public token bus while
    either zeroing or deterministically cross-episode shuffling the hidden/recurrent query vector entering
    each internal `reg_read` node.
    """
    iv = str(intervention)
    if iv not in ("zero_query_state", "shuffle_query_state"):
        raise ValueError(f"Unsupported query-state ablation '{iv}' (expected 'zero_query_state' or 'shuffle_query_state')")

    patched_count = 0

    def _patch_spec_nodes(spec: dict[str, Any]) -> dict[str, Any]:
        nonlocal patched_count
        out_spec = copy.deepcopy(spec)
        new_sub_nodes: list[dict[str, Any]] = []
        for sn in (out_spec.get("nodes") or []):
            sn_c = dict(sn)
            if str(sn_c.get("op", "")) == "reg_read":
                sn_c["query_state_intervention"] = iv
                patched_count += 1
            elif str(sn_c.get("op", "")) == "component" and isinstance(sn_c.get("component_spec"), dict):
                sn_c["component_spec"] = _patch_spec_nodes(sn_c["component_spec"])
            new_sub_nodes.append(sn_c)
        out_spec["nodes"] = new_sub_nodes
        return out_spec

    new_nodes: list[GraphNodeV1] = []
    for nd in graph.nodes:
        if nd.op == "reg_read":
            patched_count += 1
            new_nodes.append(
                GraphNodeV1(
                    dim=nd.dim,
                    op=nd.op,
                    bound=nd.bound,
                    init_mode=nd.init_mode,
                    component_id=nd.component_id,
                    component_version=nd.component_version,
                    component_spec=nd.component_spec,
                    use_pub_bus=nd.use_pub_bus,
                    query_state_intervention=iv,
                    gate_mode=nd.gate_mode,
                    gate_source=nd.gate_source,
                    gate_bias_init=nd.gate_bias_init,
                )
            )
        elif nd.op == "component" and isinstance(nd.component_spec, dict):
            new_nodes.append(
                GraphNodeV1(
                    dim=nd.dim,
                    op=nd.op,
                    bound=nd.bound,
                    init_mode=nd.init_mode,
                    component_id=nd.component_id,
                    component_version=nd.component_version,
                    component_spec=_patch_spec_nodes(nd.component_spec),
                    use_pub_bus=nd.use_pub_bus,
                    query_state_intervention=nd.query_state_intervention,
                    gate_mode=nd.gate_mode,
                    gate_source=nd.gate_source,
                    gate_bias_init=nd.gate_bias_init,
                )
            )
        else:
            new_nodes.append(nd)

    if patched_count == 0:
        raise ValueError("Graph contains no reg_read node for query_state ablation")

    return EverEvoGraph(
        nodes=tuple(new_nodes),
        edges=graph.edges,
        schema_version=graph.schema_version,
        name=f"{graph.name}_qiv({iv})",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        is_historical_control=graph.is_historical_control,
        metadata={**graph.metadata, "query_state_intervention": iv},
    )


def rewire_edge(
    graph: EverEvoGraph,
    edge_idx: int,
    *,
    new_src: int | None = None,
    new_dst: int | None = None,
    new_delay: int | None = None,
    new_etype: str | None = None,
    new_port: int | None = None,
) -> EverEvoGraph:
    edges = list(graph.edges)
    if not (0 <= edge_idx < len(edges)):
        raise ValueError(f"Invalid edge_idx={edge_idx}")
    old = edges[edge_idx]
    edges[edge_idx] = GraphEdgeV1(
        src=old.src if new_src is None else int(new_src),
        dst=old.dst if new_dst is None else int(new_dst),
        delay=old.delay if new_delay is None else int(new_delay),
        etype=old.etype if new_etype is None else str(new_etype),
        port=old.port if new_port is None else int(new_port),
    )
    return EverEvoGraph(
        nodes=graph.nodes,
        edges=tuple(edges),
        schema_version=graph.schema_version,
        name=f"{graph.name}_rew{edge_idx}",
        parent_ids=(graph.canonical_hash,),
        root_founders=graph.root_founders,
        is_access_disabled_control=graph.is_access_disabled_control,
        metadata={**graph.metadata, "rewired_edge": edge_idx},
    )


# ---------------------------------------------------------------------------
# Strict Static Graph Verifier (Outer + Expanded Ops, Arity, Causality, Policy)
# ---------------------------------------------------------------------------
def _estimate_expanded_params_v1(exp: EverEvoGraph, vocab_size: int = VOCAB_SIZE) -> int:
    """Fast static parameter upper-bound check before compilation (prevents OOM on huge graphs)."""
    if not exp.nodes:
        return 0
    tot = (vocab_size + 1) * int(exp.nodes[0].dim) + int(exp.nodes[-1].dim) * vocab_size
    in_by_dst: dict[int, list[GraphEdgeV1]] = defaultdict(list)
    for e in exp.edges:
        in_by_dst[e.dst].append(e)
    for i, nd in enumerate(exp.nodes):
        d = int(nd.dim)
        if nd.op == "reg_read":
            tot += (d + (4 * REG_KEY_DIM * 2 if nd.use_pub_bus else 0)) * d + d * 128 + 4096
        elif nd.op == "state_query_gate":
            g_in = (2 * d) if nd.gate_source == "both" else d
            g_out = 1 if nd.gate_mode == "scalar" else d
            tot += (2 * d * d) + (g_in * g_out) + (2 * d) + g_out
        elif nd.op in ("linear", "bilinear"):
            tot += (3 * d * d) if nd.op == "bilinear" else (d * d)
        elif nd.op == "concat_proj":
            in_d = sum(int(exp.nodes[e.src].dim) for e in in_by_dst.get(i, ()))
            tot += in_d * d
        for e in in_by_dst.get(i, ()):
            sd = int(exp.nodes[e.src].dim)
            if e.etype == "linear" or sd != d:
                tot += sd * d
            elif e.etype == "scale":
                tot += d
    return int(tot)


def verify_graph_v1(graph: EverEvoGraph, policy: CampaignPolicy | None = None) -> dict[str, Any]:
    """Validate structural, causal, shape, port, executable-arity, and campaign-policy soundness.

    Strictly checks BOTH the outer graph AND every node/edge after component expansion, rejects
    unwired `vreg_read` until a real vector-table runtime is attached, and enforces exact consumed
    operand arity so trailing inputs (such as a register read) can NEVER be silently discarded.
    """
    pol = policy or CampaignPolicy()
    errors: list[str] = []

    # 1) Validate outer nodes & edges first
    for i, nd in enumerate(graph.nodes):
        if nd.op == "component":
            if not isinstance(nd.component_spec, dict) or not nd.component_spec.get("nodes"):
                errors.append(f"node[{i}]: component missing constituent_graph nodes")
        elif nd.op == "vreg_read":
            errors.append(
                f"node[{i}]: vreg_read requires dedicated vector-table store/codec (not wired to associative DeviceWorldStore)"
            )
        elif nd.op not in EXECUTABLE_PRIMITIVE_OPS_V1:
            errors.append(f"node[{i}]: unknown op '{nd.op}'")
        if nd.dim <= 0 or nd.dim > 2048:
            errors.append(f"node[{i}]: invalid dim {nd.dim}")
        if nd.bound not in NODE_BOUNDS_V8:
            errors.append(f"node[{i}]: invalid bound '{nd.bound}'")
        if nd.init_mode not in INIT_MODES_V8:
            errors.append(f"node[{i}]: invalid init_mode '{nd.init_mode}'")
        if nd.query_state_intervention not in QUERY_STATE_INTERVENTIONS_V1:
            errors.append(f"node[{i}]: invalid query_state_intervention '{nd.query_state_intervention}'")
        elif nd.query_state_intervention != "none" and nd.op not in ("reg_read", "vreg_read"):
            errors.append(f"node[{i}]: query_state_intervention '{nd.query_state_intervention}' only allowed on reg_read")
        if nd.op == "state_query_gate":
            if nd.gate_mode not in STATE_QUERY_GATE_MODES_V1:
                errors.append(f"node[{i}]: invalid state_query_gate gate_mode '{nd.gate_mode}'")
            if nd.gate_source not in STATE_QUERY_GATE_SOURCES_V1:
                errors.append(f"node[{i}]: invalid state_query_gate gate_source '{nd.gate_source}'")
            if not math.isfinite(float(nd.gate_bias_init)) or abs(float(nd.gate_bias_init)) > 6.0:
                errors.append(f"node[{i}]: invalid state_query_gate gate_bias_init '{nd.gate_bias_init}'")

    N_raw = len(graph.nodes)
    if N_raw < 2:
        errors.append("graph must have at least 2 nodes (input and output)")
    else:
        if graph.nodes[0].op != "input":
            errors.append(f"node[0] must have op='input', got '{graph.nodes[0].op}'")
        if graph.nodes[-1].op != "output":
            errors.append(f"node[-1] must have op='output', got '{graph.nodes[-1].op}'")

    for ei, e in enumerate(graph.edges):
        if not (0 <= e.src < N_raw and 0 <= e.dst < N_raw):
            errors.append(f"edge[{ei}]: endpoint out of bounds ({e.src}->{e.dst}, N={N_raw})")
        if e.dst == 0:
            errors.append(f"edge[{ei}]: incoming edge to input node 0 forbidden")
        if e.delay < 0 or e.delay > 16:
            errors.append(f"edge[{ei}]: non-causal or excessive delay {e.delay}")
        if e.delay == 0 and e.src == e.dst:
            errors.append(f"edge[{ei}]: zero-delay self-loop on node {e.src} violates causality")
        if e.etype not in EDGE_TYPES_V8:
            errors.append(f"edge[{ei}]: invalid etype '{e.etype}'")

    if errors:
        return {"valid": False, "errors": errors}

    # 2) Expand ALL components and validate EVERY expanded node, edge, port, and executable arity!
    try:
        exp = expand_all_components(graph)
    except Exception as exc:
        return {"valid": False, "errors": [f"component expansion failed: {exc}"]}

    N = len(exp.nodes)
    if N > pol.max_nodes:
        errors.append(f"expanded node count {N} exceeds max_nodes={pol.max_nodes}")

    for i, nd in enumerate(exp.nodes):
        if nd.op == "vreg_read":
            errors.append(
                f"expanded node[{i}]: vreg_read requires dedicated vector-table store/codec (not wired to associative DeviceWorldStore)"
            )
        elif nd.op not in EXECUTABLE_PRIMITIVE_OPS_V1:
            errors.append(f"expanded node[{i}]: unknown op '{nd.op}'")
        if i == 0 and nd.op != "input":
            errors.append(f"expanded node[0] must be 'input', got '{nd.op}'")
        if i == N - 1 and nd.op != "output":
            errors.append(f"expanded node[{N-1}] must be 'output', got '{nd.op}'")
        if i not in (0, N - 1) and nd.op in ("input", "output"):
            errors.append(f"expanded internal node[{i}] cannot have op '{nd.op}'")
        if nd.dim <= 0 or nd.dim > 2048:
            errors.append(f"expanded node[{i}]: invalid dim {nd.dim} (must be in [1, 2048])")
        if nd.bound not in NODE_BOUNDS_V8:
            errors.append(f"expanded node[{i}]: invalid bound '{nd.bound}'")
        if nd.init_mode not in INIT_MODES_V8:
            errors.append(f"expanded node[{i}]: invalid init_mode '{nd.init_mode}'")
        if nd.query_state_intervention not in QUERY_STATE_INTERVENTIONS_V1:
            errors.append(f"expanded node[{i}]: invalid query_state_intervention '{nd.query_state_intervention}'")
        elif nd.query_state_intervention != "none" and nd.op not in ("reg_read", "vreg_read"):
            errors.append(f"expanded node[{i}]: query_state_intervention '{nd.query_state_intervention}' only allowed on reg_read")
        if nd.op == "state_query_gate":
            if nd.gate_mode not in STATE_QUERY_GATE_MODES_V1:
                errors.append(f"expanded node[{i}]: invalid state_query_gate gate_mode '{nd.gate_mode}'")
            if nd.gate_source not in STATE_QUERY_GATE_SOURCES_V1:
                errors.append(f"expanded node[{i}]: invalid state_query_gate gate_source '{nd.gate_source}'")
            if not math.isfinite(float(nd.gate_bias_init)) or abs(float(nd.gate_bias_init)) > 6.0:
                errors.append(f"expanded node[{i}]: invalid state_query_gate gate_bias_init '{nd.gate_bias_init}'")

    in_by_dst: dict[int, list[tuple[int, GraphEdgeV1]]] = defaultdict(list)
    for ei, e in enumerate(exp.edges):
        if not (0 <= e.src < N and 0 <= e.dst < N):
            errors.append(f"expanded edge[{ei}]: endpoint out of bounds ({e.src}->{e.dst}, N={N})")
            continue
        if e.dst == 0:
            errors.append(f"expanded edge[{ei}]: incoming edge to input node 0 forbidden")
        if e.delay < 0 or e.delay > 16:
            errors.append(f"expanded edge[{ei}]: non-causal or excessive delay {e.delay}")
        if e.delay == 0 and e.src == e.dst:
            errors.append(f"expanded edge[{ei}]: zero-delay self-loop on node {e.src}")
        if e.etype not in EDGE_TYPES_V8:
            errors.append(f"expanded edge[{ei}]: invalid etype '{e.etype}'")
        in_by_dst[e.dst].append((ei, e))

    if errors:
        return {"valid": False, "errors": errors}

    # Exact ordered-port & executable-arity enforcement (matches CompiledEverEvoModel sort key!)
    consumed_edges: list[GraphEdgeV1] = []
    for dst in range(N):
        elist = sorted(in_by_dst.get(dst, ()), key=lambda pair: (pair[1].port, pair[1].delay, pair[1].src, pair[0]))
        op = exp.nodes[dst].op
        mp = max_port_for_op_v1(op)
        for _, e in elist:
            if e.port < 0 or (mp > 0 and e.port > mp):
                errors.append(f"expanded node[{dst}] ({op}): invalid port {e.port} (max={mp})")
        max_ar = EXECUTABLE_MAX_ARITY_V1.get(op)
        if max_ar is not None and len(elist) > max_ar:
            dropped = [f"{e.src}->{e.dst}(d={e.delay},p={e.port})" for _, e in elist[max_ar:]]
            errors.append(
                f"expanded node[{dst}] ({op}): {len(elist)} incoming edges exceed executable arity {max_ar}; "
                f"trailing edges {dropped} would be silently discarded"
            )
            elist = elist[:max_ar]
        consumed_edges.extend(e for _, e in elist)

    est_params = _estimate_expanded_params_v1(exp)
    if est_params > pol.max_params:
        errors.append(f"estimated parameters {est_params} exceed max_params={pol.max_params}")

    # 3) Zero-delay subgraph MUST be a strict DAG (causal topological execution!)
    z_adj: dict[int, list[int]] = defaultdict(list)
    indeg = [0] * N
    for e in exp.edges:
        if e.delay == 0:
            z_adj[e.src].append(e.dst)
            indeg[e.dst] += 1
    q = deque([i for i in range(N) if indeg[i] == 0])
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in z_adj.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != N:
        errors.append("zero-delay cycle detected (non-causal instantaneous feedback loop!)")

    # 4) Reachability strictly over ACTUALLY CONSUMED edges!
    adj: dict[int, list[int]] = defaultdict(list)
    rev: dict[int, list[int]] = defaultdict(list)
    for e in consumed_edges:
        adj[e.src].append(e.dst)
        rev[e.dst].append(e.src)

    def _reach(start: int, gmap: dict[int, list[int]]) -> set[int]:
        seen = {start}
        stk = [start]
        while stk:
            u = stk.pop()
            for w in gmap.get(u, ()):
                if w not in seen:
                    seen.add(w)
                    stk.append(w)
        return seen

    from_in = _reach(0, adj)
    to_out = _reach(N - 1, rev)
    live = from_in & to_out
    if 0 not in live or (N - 1) not in live:
        errors.append("no live executed path from input node 0 to output node N-1")

    cyc_delayed_edges = [
        f"{e.src}->{e.dst}[d={e.delay}]"
        for e in consumed_edges
        if e.delay >= 1 and e.src in live and e.dst in live and (e.src in _reach(e.dst, adj))
    ]
    has_feedback_cycle = len(cyc_delayed_edges) >= 1

    # Reachable LIVE associative external read (NEVER count unwired vreg_read!)
    reg_nodes_live = [
        i for i in live
        if exp.nodes[i].op == "reg_read" and len(in_by_dst.get(i, ())) >= 1
    ]
    has_reachable_external_read = len(reg_nodes_live) >= 1

    # Compute total delay state floats
    max_delay_by_src: dict[int, int] = defaultdict(int)
    for e in consumed_edges:
        if e.delay >= 1 and e.src in live and e.dst in live:
            max_delay_by_src[e.src] = max(max_delay_by_src[e.src], e.delay)
    total_state_floats = sum(int(exp.nodes[u].dim) * int(d) for u, d in max_delay_by_src.items())
    if total_state_floats > pol.max_state_floats:
        errors.append(f"total_state_floats={total_state_floats} exceeds max_state_floats={pol.max_state_floats}")

    # Campaign eligibility checks (exempting disabled twins & historical controls when configured!)
    exempt = (
        (graph.is_access_disabled_control and pol.exempt_disabled_controls)
        or (graph.is_historical_control and pol.exempt_historical_controls)
    )
    if not exempt:
        if pol.require_feedback_cycle and not has_feedback_cycle:
            errors.append("campaign policy requires a live delayed feedback cycle (pure feedforward/delay-line rejected)")
        if pol.require_reachable_external_read and not has_reachable_external_read:
            errors.append("campaign policy requires a reachable external register read capable of affecting the output")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "expanded_node_count": N,
        "estimated_params": est_params,
        "live_nodes": sorted(live),
        "topo_order": topo,
        "has_feedback_cycle": has_feedback_cycle,
        "cycle_delayed_edges": cyc_delayed_edges,
        "has_reachable_external_read": has_reachable_external_read,
        "live_register_nodes": reg_nodes_live,
        "total_state_floats": total_state_floats,
    }


# ---------------------------------------------------------------------------
# Internal Register Node Module (Usable ANYWHERE Inside an EverEvoGraph!)
# ---------------------------------------------------------------------------
class InternalRegReadNodeV1(nn.Module):
    """Associative 3-level BSP register read node usable at ANY internal graph position!

    Hidden activations generate the query key + skip gate + value gate (optionally fused with the
    causal W=4 public token bus window `[prev[t-3], prev[t-2], prev[t-1], prev[t]]`, strictly zero
    host recurrent state), and retrieved vectors feed directly into downstream hidden states,
    recurrent loops, or subsequent queries — NEVER seeing target addresses or oracle answers during training.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bound: str = "rmsnorm",
        use_pub_bus: bool = True,
        bus_window: int = 4,
        query_state_intervention: str = "none",
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.use_pub_bus = bool(use_pub_bus)
        if str(query_state_intervention) not in QUERY_STATE_INTERVENTIONS_V1:
            raise ValueError(f"Unsupported query_state_intervention '{query_state_intervention}'")
        self.query_state_intervention = str(query_state_intervention)
        self.bus_window = max(1, int(bus_window)) if self.use_pub_bus else 0
        self.bus_extra = (self.bus_window * REG_KEY_DIM * 2) if self.use_pub_bus else 0
        # Balance hidden-query and causal W=4 public-bus streams at equal unit RMS in FP32, with a
        # learnable `h_scale` (init 0.25 when public bus is enabled so early queries lock onto the
        # causal W=4 token bus cleanly while allowing state-informed/multi-hop readers to grow freely).
        self.h_proj = nn.Linear(self.in_dim, self.out_dim, bias=True)
        self.h_norm = nn.RMSNorm(self.out_dim, eps=1e-5)
        if self.use_pub_bus:
            self.bus_proj = nn.Linear(self.bus_extra, self.out_dim, bias=True)
            self.bus_norm = nn.RMSNorm(self.out_dim, eps=1e-5)
            self.h_scale = nn.Parameter(torch.tensor(0.25))
        else:
            self.bus_proj = None
            self.bus_norm = None
            self.h_scale = None
        self.in_norm = nn.RMSNorm(self.out_dim, eps=1e-5)
        self.reader = SparseRegisterReadV9(self.out_dim, self.out_dim, bound=bound)

    def _forward_read_precomp(self, x: torch.Tensor, precomp: tuple[Any, ...]) -> torch.Tensor:
        """Mathematically equivalent compact-store training read using pre-gathered world tensors.

        Eliminates per-timestep CUDA->CPU sync barriers (`torch.nonzero`/`.item()`) and redundant
        512-slot gathers inside the `for t in range(T)` loop while matching `SparseRegisterReadV9.forward_read`
        to `< 1e-5` (forward and backward). Used ONLY during `self.training` on compact stores with
        `stats_acc=None`; `eval()` and 4 MiB stores always run strict 3-level top-4/top-4 sparse routing.
        """
        has_world, active_idx, n_phys, all_k, all_v, all_occ, has_any_occ = precomp
        dt = x.dtype
        device = x.device
        B = x.shape[0]
        rd = self.reader
        with torch.amp.autocast("cuda", enabled=False):
            x_f = x.float()
            r_prob = torch.sigmoid(rd.skip_head(x_f)).squeeze(-1)  # [B]
            v_gate = torch.sigmoid(rd.val_gate(x_f))               # [B, out_dim]
            q_key = F.normalize(rd.q_proj(x_f), dim=-1, eps=1e-6)  # [B, 16]

            rom_val = torch.zeros((B, REG_VAL_DIM), device=device, dtype=torch.float32)
            rom_conf = torch.zeros((B, 1), device=device, dtype=torch.float32)

            if n_phys > 0:
                tl = rd.log_tl.clamp(-0.5, 3.8).exp()
                q_act = q_key[active_idx]                                  # [N_act, 16]
                sim_raw = torch.einsum("nd,nsd->ns", q_act, all_k)         # [N_act, S]
                joint_s = (sim_raw * tl).masked_fill(~all_occ, -1e4)
                w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ
                val_act = torch.einsum("ns,nsd->nd", w_leaf, all_v)        # [N_act, 16]
                best_sim = sim_raw.masked_fill(~all_occ, -1.0).amax(dim=-1, keepdim=True)
                conf_act = torch.sigmoid((best_sim - 0.55) * 10.0) * has_any_occ
                r_act = r_prob[active_idx].unsqueeze(-1)
                val_act = val_act * r_act
                conf_act = conf_act * r_act
                rom_val = rom_val.index_copy(0, active_idx, val_act)
                rom_conf = rom_conf.index_copy(0, active_idx, conf_act)

            active_any_hard = has_world.unsqueeze(-1).float()
            found_flag = (rom_conf > 0.5).float()
            bus_dec = torch.einsum("bd,vd->bv", rom_val, rd.pub_val_basis)
            feat = torch.cat((rom_val, bus_dec, rom_conf, found_flag), dim=-1)
            y = F.linear(feat, rd.out_proj.weight, None)
            if rd.out_proj.bias is not None:
                y = y + rd.out_proj.bias * active_any_hard
            y = y * v_gate
            if rd.bound == "rmsnorm" and rd.norm is not None:
                y = torch.where(active_any_hard > 0.5, rd.norm(y), y)
            elif rd.bound == "tanh_clamp":
                y = 4.0 * torch.tanh(y / 4.0)
            return y.to(dt)

    def forward(
        self,
        h_in: torch.Tensor,
        pub_bus_t: torch.Tensor | None,
        world_store: DeviceWorldStore | None,
        world_ids: torch.Tensor | None,
        disable_reads: bool = False,
        stats_acc: dict[str, Any] | None = None,
        precomp_train_store: tuple[Any, ...] | None = None,
    ) -> torch.Tensor:
        out_dt = h_in.dtype
        # Execute query projection & fusion in full FP32 (matching Evo10HostedModel / SparseRegisterReadV9)
        # so 16-dim unit-sphere cosine addressing never suffers bf16 7-bit mantissa quantization noise!
        with torch.amp.autocast("cuda", enabled=False):
            hf = h_in.float()
            iv = str(self.query_state_intervention)
            if iv == "zero_query_state":
                # Zero the hidden/recurrent query branch completely (leaves causal W=4 token bus intact!)
                xh = torch.zeros((hf.shape[0], self.out_dim), device=hf.device, dtype=torch.float32)
            else:
                if iv == "shuffle_query_state":
                    # Deterministic cross-episode permutation matching feedback_probe.py (or feature roll when B==1)
                    if hf.shape[0] >= 2:
                        hf = torch.roll(hf, shifts=1, dims=0)
                    else:
                        hf = torch.roll(hf, shifts=max(1, hf.shape[-1] // 2), dims=-1)
                xh = self.h_norm(self.h_proj(hf))
            if self.use_pub_bus and self.bus_proj is not None and self.bus_norm is not None:
                if pub_bus_t is None:
                    bus_f = torch.zeros((hf.shape[0], self.bus_extra), device=hf.device, dtype=torch.float32)
                else:
                    bus_f = pub_bus_t.float()
                    if bus_f.shape[-1] < self.bus_extra:
                        pad = torch.zeros((bus_f.shape[0], self.bus_extra - bus_f.shape[-1]), device=bus_f.device, dtype=torch.float32)
                        bus_f = torch.cat((pad, bus_f), dim=-1)
                xb = self.bus_norm(self.bus_proj(bus_f))
                hs = self.h_scale.float() if self.h_scale is not None else 1.0
                x = self.in_norm(xb + hs * xh)
            else:
                x = self.in_norm(xh)
            if self.training and (not disable_reads) and (stats_acc is None) and (precomp_train_store is not None):
                y = self._forward_read_precomp(x, precomp_train_store)
            else:
                y = self.reader.forward_read(x, world_store=world_store, world_ids=world_ids, disable_reads=disable_reads, stats_acc=stats_acc)
        return y.to(out_dt)


class StateQueryGateNodeV1(nn.Module):
    """Experimental evolvable state-to-query gate controlling recurrent contributions to memory addressing!

    Implements:
        q_token = tok_proj(x_token)
        q_state = state_proj(x_state)
        gate = sigmoid(gate_proj(gate_in))     # scalar [B, 1] or vector [B, dim], evolvable bias init!
        query = bound(q_token + gate * q_state)

    Supports scalar and vector gates, alternative gate sources (`both`, `token`, `state`, `external`),
    and independently evolvable `gate_bias_init`. When only 1 input arrives (e.g. token-only wiring),
    returns `bound(q_token)` cleanly without crashing.
    """

    def __init__(
        self,
        dim: int,
        bound: str = "rmsnorm",
        gate_mode: str = "vector",
        gate_source: str = "both",
        gate_bias_init: float = -2.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.bound = str(bound)
        self.gate_mode = str(gate_mode if gate_mode in STATE_QUERY_GATE_MODES_V1 else "vector")
        self.gate_source = str(gate_source if gate_source in STATE_QUERY_GATE_SOURCES_V1 else "both")
        self.gate_bias_init = float(gate_bias_init)
        self.tok_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.state_proj = nn.Linear(self.dim, self.dim, bias=True)
        g_in_dim = (2 * self.dim) if self.gate_source == "both" else self.dim
        g_out_dim = 1 if self.gate_mode == "scalar" else self.dim
        self.gate_proj = nn.Linear(g_in_dim, g_out_dim, bias=True)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.constant_(self.gate_proj.bias, self.gate_bias_init)
        self.norm: nn.Module | None = nn.RMSNorm(self.dim, eps=1e-5) if self.bound == "rmsnorm" else None

    def forward(
        self,
        x_token: torch.Tensor,
        x_state: torch.Tensor | None = None,
        x_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_tok = self.tok_proj(x_token)
        if x_state is None:
            out = q_tok
        else:
            q_st = self.state_proj(x_state)
            if self.gate_source == "token":
                g_in = q_tok
            elif self.gate_source == "state":
                g_in = q_st
            elif self.gate_source == "external":
                g_in = x_ext if x_ext is not None else q_tok
            else:
                g_in = torch.cat((q_tok, q_st), dim=-1)
            gate = torch.sigmoid(self.gate_proj(g_in))
            out = q_tok + gate * q_st
        if self.bound == "rmsnorm" and self.norm is not None:
            out = self.norm(out)
        elif self.bound == "tanh_clamp":
            out = torch.tanh(out)
        return out


class _EdgeTransformV1(nn.Module):
    def __init__(self, src_dim: int, dst_dim: int, etype: str):
        super().__init__()
        self.src_dim = int(src_dim)
        self.dst_dim = int(dst_dim)
        self.etype = str(etype)
        self.proj: nn.Linear | None = None
        self.scale: nn.Parameter | None = None
        if self.etype == "linear":
            self.proj = nn.Linear(self.src_dim, self.dst_dim, bias=False)
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(max(1, self.src_dim)))
        elif self.etype == "scale" and self.src_dim == self.dst_dim:
            self.scale = nn.Parameter(torch.ones(self.dst_dim))
        elif self.src_dim != self.dst_dim:
            self.proj = nn.Linear(self.src_dim, self.dst_dim, bias=False)
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(max(1, self.src_dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.proj is not None:
            return self.proj(x)
        if self.scale is not None:
            return x * self.scale
        return x


class CompiledEverEvoModel(nn.Module):
    """Executable PyTorch model compiled from an `EverEvoGraph`.

    Supports BOTH intact composite nodes AND expanded primitive graphs with identical per-primitive
    execution semantics, so `expand_compiled_model(model, comp_idx)` preserves outputs AND recurrent
    state to floating-point precision (`< 1e-5`) before any mutation!
    """

    def __init__(self, graph: EverEvoGraph, *, vocab_size: int = VOCAB_SIZE, seed: int = 42, policy: CampaignPolicy | None = None):
        super().__init__()
        torch.manual_seed(int(seed))
        self.original_graph = graph
        self.expanded_graph = expand_all_components(graph)
        # Compiler checks structural validity (ops, arity, DAG, vreg guard); campaign size budgets (`max_nodes`,
        # `max_params`, `max_state_floats`) are enforced by `verify_graph_v1(g, cfg.campaign)` unless passed explicitly!
        compile_pol = policy or CampaignPolicy(
            require_feedback_cycle=False,
            require_reachable_external_read=False,
            max_nodes=256,
            max_params=1_000_000_000,
            max_state_floats=65_536,
        )
        v_rep = verify_graph_v1(self.expanded_graph, compile_pol)
        if not v_rep["valid"]:
            raise ValueError(f"Cannot compile invalid EverEvoGraph: {v_rep['errors']}")

        self.vocab_size = int(vocab_size)
        self.bos_id = self.vocab_size
        self.N = len(self.expanded_graph.nodes)
        self.topo_order: list[int] = list(v_rep["topo_order"])
        self.live_nodes: set[int] = set(v_rep["live_nodes"])
        self.access_disabled_default = bool(graph.is_access_disabled_control)
        self.uses_register = bool(v_rep["has_reachable_external_read"]) and (not self.access_disabled_default)

        # Input embedding (5-bit signed Boolean + token embedding, matching Evo8/Evo9!)
        in_dim = int(self.expanded_graph.nodes[0].dim)
        self.tok_emb = nn.Embedding(self.vocab_size + 1, in_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.05)

        # World-independent public token bus table for internal `reg_read` nodes
        bus_tab = torch.zeros((self.vocab_size + 1, REG_KEY_DIM * 2), dtype=torch.float32)
        bus_tab[:64, :REG_KEY_DIM] = torch.tensor(PUBLIC_ENT_KEY_BASIS, dtype=torch.float32)
        bus_tab[:64, REG_KEY_DIM:] = torch.tensor(PUBLIC_REL_KEY_BASIS, dtype=torch.float32)
        self.register_buffer("pub_tok_bus", bus_tab, persistent=False)

        # Group incoming edges by dst (sorted by port, delay, src so ordered ports match Evo8/Evo9 exactly!)
        self.in_edges_by_dst: dict[int, list[tuple[int, GraphEdgeV1]]] = defaultdict(list)
        for ei, e in enumerate(self.expanded_graph.edges):
            self.in_edges_by_dst[e.dst].append((ei, e))
        for dst in list(self.in_edges_by_dst.keys()):
            self.in_edges_by_dst[dst].sort(key=lambda pair: (pair[1].port, pair[1].delay, pair[1].src, pair[0]))

        # Per-edge transforms used ONLY for `reg_read`, `state_query_gate`, `output`, and custom ops
        self.edge_mods = nn.ModuleList([
            _EdgeTransformV1(
                self.expanded_graph.nodes[e.src].dim,
                self.expanded_graph.nodes[e.dst].dim,
                e.etype,
            )
            if (
                e.dst == self.N - 1
                or self.expanded_graph.nodes[e.dst].op in ("reg_read", "vreg_read", "state_query_gate")
                or self.expanded_graph.nodes[e.dst].op in CUSTOM_OP_FACTORIES
            )
            else nn.Identity()
            for e in self.expanded_graph.edges
        ])

        all_v8_nodes = tuple(
            NodeGeneV8(dim=nd.dim, op=("add" if nd.op in ("reg_read", "vreg_read", "state_query_gate") else nd.op), bound=nd.bound, init_mode=nd.init_mode)
            for nd in self.expanded_graph.nodes
        )

        # Per-node modules
        self.node_mods = nn.ModuleList()
        for i, nd in enumerate(self.expanded_graph.nodes):
            if i == 0:
                self.node_mods.append(nn.Identity())
            elif i == self.N - 1:
                self.node_mods.append(nn.RMSNorm(nd.dim) if nd.bound == "rmsnorm" else nn.Identity())
            elif nd.op == "reg_read":
                self.node_mods.append(
                    InternalRegReadNodeV1(
                        nd.dim,
                        nd.dim,
                        bound=nd.bound,
                        use_pub_bus=nd.use_pub_bus,
                        query_state_intervention=nd.query_state_intervention,
                    )
                )
            elif nd.op == "state_query_gate":
                self.node_mods.append(
                    StateQueryGateNodeV1(
                        nd.dim,
                        bound=nd.bound,
                        gate_mode=nd.gate_mode,
                        gate_source=nd.gate_source,
                        gate_bias_init=nd.gate_bias_init,
                    )
                )
            elif nd.op == "vreg_read":
                raise ValueError("Cannot compile unwired vreg_read inside associative CompiledEverEvoModel")
            elif nd.op in CUSTOM_OP_FACTORIES:
                self.node_mods.append(CUSTOM_OP_FACTORIES[nd.op](nd.dim, nd.bound, nd.init_mode))
            else:
                v8_edges = [
                    EdgeGeneV8(e.src, e.dst, e.delay, e.etype, e.port)
                    for _, e in self.in_edges_by_dst.get(i, ())
                ]
                self.node_mods.append(NodeModuleV8(all_v8_nodes[i], v8_edges, all_v8_nodes))

        # Evolvable initial state buffers/parameters for delayed source nodes
        self.bus_window = 4 if any(nd.op == "reg_read" and nd.use_pub_bus for nd in self.expanded_graph.nodes) else 1
        self.max_delay_by_src: dict[int, int] = defaultdict(int)
        for e in self.expanded_graph.edges:
            if e.delay >= 1:
                self.max_delay_by_src[e.src] = max(self.max_delay_by_src[e.src], e.delay)
        self.delayed_srcs: list[int] = sorted(self.max_delay_by_src.keys())
        self.total_state_floats = int(sum(self.expanded_graph.nodes[u].dim * self.max_delay_by_src[u] for u in self.delayed_srcs))
        self.native_state_floats = self.total_state_floats
        self.adapter_state_floats = 0
        self.tok_hist_state_bytes = int((self.bus_window - 1) * 8) if self.bus_window > 1 else 0
        self.combined_live_state_bytes = self.total_state_floats * 4 + self.tok_hist_state_bytes

        self.init_params = nn.ParameterDict()
        for u in self.delayed_srcs:
            im = self.expanded_graph.nodes[u].init_mode
            d = self.expanded_graph.nodes[u].dim
            if im == "learned_vec":
                self.init_params[f"n{u}"] = nn.Parameter(torch.zeros(d))
            elif im == "learned_scalar":
                self.init_params[f"n{u}"] = nn.Parameter(torch.zeros(1))
            elif im == "rand_small":
                gen = torch.Generator(device="cpu").manual_seed(10007 + u * 31)
                self.register_buffer(
                    f"init_rand_n{u}",
                    torch.randn((1, d), generator=gen, dtype=torch.float32) * 0.1,
                    persistent=False,
                )

        out_dim = int(self.expanded_graph.nodes[-1].dim)
        self.out_head = nn.Linear(out_dim, self.vocab_size, bias=False)
        nn.init.normal_(self.out_head.weight, std=0.05)

    def _init_node_state(self, u: int, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        d = self.expanded_graph.nodes[u].dim
        im = self.expanded_graph.nodes[u].init_mode
        if im == "ones":
            return torch.ones((B, d), device=device, dtype=dtype)
        if im == "rand_small":
            buf = getattr(self, f"init_rand_n{u}", None)
            if buf is not None:
                return buf.to(device=device, dtype=dtype).expand(B, d).clone()
            gen = torch.Generator(device="cpu").manual_seed(10007 + u * 31)
            v = torch.randn((1, d), generator=gen, dtype=torch.float32) * 0.1
            return v.to(device=device, dtype=dtype).expand(B, d).clone()
        if im == "learned_vec" and f"n{u}" in self.init_params:
            return self.init_params[f"n{u}"].to(dtype=dtype).unsqueeze(0).expand(B, d).clone()
        if im == "learned_scalar" and f"n{u}" in self.init_params:
            return self.init_params[f"n{u}"].to(dtype=dtype).expand(B, d).clone()
        return torch.zeros((B, d), device=device, dtype=dtype)

    def _init_history(self, B: int, device: torch.device, dtype: torch.dtype) -> dict[int, list[torch.Tensor]]:
        hist: dict[int, list[torch.Tensor]] = {}
        for u in self.delayed_srcs:
            base = self._init_node_state(u, B, device, dtype)
            # hist[u][0] = h_u(t-1), hist[u][d-1] = h_u(t-d)
            hist[u] = [base.clone() for _ in range(self.max_delay_by_src[u])]
        return hist

    def _pack_state(self, hist: dict[int, list[torch.Tensor]], B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if not self.delayed_srcs:
            return torch.zeros((B, 0), device=device, dtype=dtype)
        parts: list[torch.Tensor] = []
        for u in self.delayed_srcs:
            for slot in hist[u]:
                parts.append(slot)
        return torch.cat(parts, dim=-1)

    def _unpack_state(self, flat: torch.Tensor) -> dict[int, list[torch.Tensor]]:
        hist: dict[int, list[torch.Tensor]] = {}
        off = 0
        for u in self.delayed_srcs:
            d = self.expanded_graph.nodes[u].dim
            k = self.max_delay_by_src[u]
            slots: list[torch.Tensor] = []
            for _ in range(k):
                slots.append(flat[:, off : off + d])
                off += d
            hist[u] = slots
        return hist

    def forward_logits(
        self,
        tokens: torch.Tensor,
        init_state: tuple[torch.Tensor, dict | None] | None = None,
        return_final_state: bool = False,
        return_diag: bool = False,
        return_hidden_trace: bool = False,
        force_fp32: bool = False,
        world_store: DeviceWorldStore | None = None,
        world_ids: torch.Tensor | None = None,
        disable_reads: bool | None = None,
        **kwargs,
    ):
        B, T = tokens.shape
        device = tokens.device
        use_bf16 = (device.type == "cuda") and (not force_fp32)
        dt = torch.bfloat16 if use_bf16 else torch.float32
        eff_disable = True if self.access_disabled_default else bool(disable_reads or False)

        if init_state is None:
            prev = torch.cat([torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]], dim=1)
            hist = self._init_history(B, device, dt)
        else:
            prev = tokens
            hist = self._unpack_state(init_state[0].to(device=device, dtype=dt))

        reg_stats: dict[str, Any] = {"physical_reads": 0, "total_sites": 0, "bytes_read_total": 0}
        max_abs = torch.zeros((), device=device, dtype=torch.float32)
        hidden_trace: dict[int, list[torch.Tensor]] = defaultdict(list) if return_hidden_trace else {}

        # Pre-gather compact training world store ONCE per batch (instead of 64x inside `for t in range(T)`!)
        precomp_train_store: tuple[Any, ...] | None = None
        if (
            self.training
            and (not eff_disable)
            and (not return_diag)
            and world_store is not None
            and world_ids is not None
            and (world_store.n_l0 * world_store.n_l1) <= 128
        ):
            has_world = (world_ids >= 0)
            active_idx = torch.nonzero(has_world, as_tuple=False).squeeze(-1)
            n_phys = int(active_idx.numel())
            if n_phys > 0:
                w_act = world_ids[active_idx].clamp(0, int(world_store.keys.shape[0]) - 1)
                all_k = world_store.keys[w_act].float()
                all_v = world_store.vals[w_act].float()
                all_occ = (all_k.abs().sum(dim=-1) > 1e-3)
                has_any_occ = all_occ.any(dim=-1, keepdim=True).float()
                precomp_train_store = (has_world, active_idx, n_phys, all_k, all_v, all_occ, has_any_occ)
            else:
                precomp_train_store = (has_world, active_idx, 0, None, None, None, None)

        eff_stats_acc = reg_stats if return_diag else None

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            emb_seq = self.tok_emb(prev).to(dt)              # [B, T, d0]
            if self.bus_window > 1:
                pad_len = self.bus_window - 1
                aux_in = init_state[1] if (init_state is not None and isinstance(init_state, tuple) and len(init_state) > 1) else None
                if isinstance(aux_in, dict) and "tok_hist" in aux_in and torch.is_tensor(aux_in["tok_hist"]):
                    tok_hist = aux_in["tok_hist"].to(device=device, dtype=torch.long)
                else:
                    tok_hist = torch.full((B, pad_len), self.bos_id, device=device, dtype=torch.long)
                prev_padded = torch.cat((tok_hist, prev), dim=1)  # [B, T + pad_len]
                bus_pad = F.embedding(prev_padded, self.pub_tok_bus)  # [B, T + pad_len, 32]
                bus_seq = (
                    bus_pad.unfold(1, self.bus_window, 1)
                    .permute(0, 1, 3, 2)
                    .reshape(B, T, self.bus_window * REG_KEY_DIM * 2)
                )
                next_aux: dict[str, torch.Tensor] | None = {"tok_hist": prev_padded[:, -pad_len:].detach()}
            else:
                bus_seq = F.embedding(prev, self.pub_tok_bus)    # [B, T, 32]
                next_aux = None
            out_seq: list[torch.Tensor] = []

            for t in range(T):
                cur: dict[int, torch.Tensor] = {0: emb_seq[:, t]}
                bus_t = bus_seq[:, t]
                for u in self.topo_order:
                    if u == 0:
                        continue
                    nd = self.expanded_graph.nodes[u]
                    inc = self.in_edges_by_dst.get(u, ())
                    if not inc:
                        val = torch.zeros((B, nd.dim), device=device, dtype=dt)
                    else:
                        if u == self.N - 1:
                            in_vecs = [self.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                            agg = sum(in_vecs[1:], in_vecs[0])
                            val = self.node_mods[u](agg)
                        elif nd.op == "reg_read":
                            in_vecs = [self.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                            agg = sum(in_vecs[1:], in_vecs[0])
                            val = self.node_mods[u](
                                agg,
                                pub_bus_t=bus_t,
                                world_store=world_store,
                                world_ids=world_ids,
                                disable_reads=eff_disable,
                                stats_acc=eff_stats_acc,
                                precomp_train_store=precomp_train_store,
                            )
                        elif nd.op == "state_query_gate":
                            in_vecs = [self.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                            x_tok = in_vecs[0]
                            x_st = in_vecs[1] if len(in_vecs) >= 2 else None
                            x_ext = in_vecs[2] if len(in_vecs) >= 3 else None
                            val = self.node_mods[u](x_tok, x_st, x_ext)
                        elif nd.op in CUSTOM_OP_FACTORIES:
                            in_vecs = [self.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                            val = self.node_mods[u](in_vecs)
                        else:
                            raw_vecs = [cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1] for _, e in inc]
                            val = self.node_mods[u](raw_vecs)
                    cur[u] = val
                    if return_diag:
                        max_abs = torch.maximum(max_abs, val.detach().float().abs().max())
                    if return_hidden_trace:
                        hidden_trace[u].append(val.detach().float())

                # Commit causal delay ring buffers after all zero-delay nodes finish step t!
                for u in self.delayed_srcs:
                    k = self.max_delay_by_src[u]
                    if k == 1:
                        hist[u] = [cur[u]]
                    else:
                        hist[u] = [cur[u]] + hist[u][:-1]

                out_seq.append(cur[self.N - 1])

            out_all = torch.stack(out_seq, dim=1)
            logits = self.out_head(out_all).float()

        diag = {
            "max_abs_psi": max_abs,
            "nonfinite": bool((not torch.isfinite(logits).all().item()) or (not torch.isfinite(max_abs).item())),
            "pre_clamp_exceedances": torch.zeros((), device=device, dtype=torch.float32),
            "saturation_frac": torch.zeros((), device=device, dtype=torch.float32),
            "bank_update_rms": torch.zeros((1,), device=device, dtype=torch.float32),
            "reg_stats": reg_stats,
        }
        if return_hidden_trace:
            diag["hidden_trace"] = {u: torch.stack(vs, dim=1) for u, vs in hidden_trace.items()}
        final_state = (self._pack_state(hist, B, device, dt), next_aux)

        if return_final_state and (return_diag or return_hidden_trace):
            return logits, final_state, diag
        if return_final_state:
            return logits, final_state
        if return_diag or return_hidden_trace:
            return logits, diag
        return logits


def _dense_precomp_read_v1(
    mod: InternalRegReadNodeV1,
    x: torch.Tensor,
    has_world_f: torch.Tensor,
    all_k: torch.Tensor,
    all_v: torch.Tensor,
    all_occ: torch.Tensor,
    has_any_occ: torch.Tensor,
) -> torch.Tensor:
    """100% static-shape, sync-free dense masked compact-store read (zero `nonzero`, zero `.item()`).

    Mathematically identical to `InternalRegReadNodeV1._forward_read_precomp` and `SparseRegisterReadV9`
    on compact training stores while remaining 100% `torch.cuda.CUDAGraph` capturable!
    """
    dt = x.dtype
    rd = mod.reader
    with torch.amp.autocast("cuda", enabled=False):
        x_f = x.float()
        r_prob = torch.sigmoid(rd.skip_head(x_f)).squeeze(-1).unsqueeze(-1)  # [B, 1]
        v_gate = torch.sigmoid(rd.val_gate(x_f))                              # [B, D]
        q_key = F.normalize(rd.q_proj(x_f), dim=-1, eps=1e-6)                 # [B, 16]

        tl = rd.log_tl.clamp(-0.5, 3.8).exp()
        sim_raw = torch.einsum("bd,bsd->bs", q_key, all_k)                    # [B, S]
        joint_s = (sim_raw * tl).masked_fill(~all_occ, -1e4)
        w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ
        rom_val = torch.einsum("bs,bsd->bd", w_leaf, all_v) * r_prob * has_world_f
        best_sim = sim_raw.masked_fill(~all_occ, -1.0).amax(dim=-1, keepdim=True)
        rom_conf = torch.sigmoid((best_sim - 0.55) * 10.0) * has_any_occ * r_prob * has_world_f

        found_flag = (rom_conf > 0.5).float()
        bus_dec = torch.einsum("bd,vd->bv", rom_val, rd.pub_val_basis)
        feat = torch.cat((rom_val, bus_dec, rom_conf, found_flag), dim=-1)
        y = F.linear(feat, rd.out_proj.weight, None)
        if rd.out_proj.bias is not None:
            y = y + rd.out_proj.bias * has_world_f
        y = y * v_gate
        if rd.bound == "rmsnorm" and rd.norm is not None:
            y = torch.where(has_world_f > 0.5, rd.norm(y), y)
        elif rd.bound == "tanh_clamp":
            y = 4.0 * torch.tanh(y / 4.0)
        return y.to(dt)


class StaticGraphTrainModule(nn.Module):
    """Static-shape, sync-free training forward wrapper around `CompiledEverEvoModel` for `torch.cuda.CUDAGraph`.

    Eliminates all per-timestep Python op dispatch during CUDA Graph replay (~4x single-stream and
    ~12x multi-stream H200 speedup with ~1s capture time) while matching `CompiledEverEvoModel.forward_logits`
    identically across all node ops, `state_query_gate`, `query_state_intervention`, and `access_disabled_default`.
    Used strictly for compact-store training; `eval()` and 4 MiB stores always run strict sparse 3-level routing.
    """

    def __init__(self, net: CompiledEverEvoModel, ws_keys: torch.Tensor, ws_vals: torch.Tensor):
        super().__init__()
        self.net = net
        self.register_buffer("ws_keys_f", ws_keys.float(), persistent=False)
        self.register_buffer("ws_vals_f", ws_vals.float(), persistent=False)
        self.n_worlds = int(ws_keys.shape[0])

    def forward(self, tokens: torch.Tensor, world_ids: torch.Tensor, *, force_fp32: bool = False) -> torch.Tensor:
        net = self.net
        B, T = tokens.shape
        device = tokens.device
        use_bf16 = (device.type == "cuda") and (not force_fp32)
        dt = torch.bfloat16 if use_bf16 else torch.float32

        bos = torch.full((B, 1), net.bos_id, device=device, dtype=torch.long)
        prev = torch.cat((bos, tokens[:, :-1]), dim=1)
        hist = net._init_history(B, device, dt)

        has_world = (world_ids >= 0)
        has_world_f = has_world.unsqueeze(-1).float()
        w_safe = world_ids.clamp(0, max(0, self.n_worlds - 1))
        all_k = self.ws_keys_f[w_safe]                                        # [B, S, 16]
        all_v = self.ws_vals_f[w_safe]                                        # [B, S, 16]
        all_occ = (all_k.abs().sum(dim=-1) > 1e-3) & has_world.unsqueeze(-1)  # [B, S]
        has_any_occ = all_occ.any(dim=-1, keepdim=True).float()               # [B, 1]
        eff_disable = bool(net.access_disabled_default)

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            emb_seq = net.tok_emb(prev).to(dt)
            if net.bus_window > 1:
                pad_len = net.bus_window - 1
                tok_hist = torch.full((B, pad_len), net.bos_id, device=device, dtype=torch.long)
                prev_padded = torch.cat((tok_hist, prev), dim=1)
                bus_pad = F.embedding(prev_padded, net.pub_tok_bus)
                bus_seq = (
                    bus_pad.unfold(1, net.bus_window, 1)
                    .permute(0, 1, 3, 2)
                    .reshape(B, T, net.bus_window * REG_KEY_DIM * 2)
                )
            else:
                bus_seq = F.embedding(prev, net.pub_tok_bus)

            out_seq: list[torch.Tensor] = []
            for t in range(T):
                cur: dict[int, torch.Tensor] = {0: emb_seq[:, t]}
                bus_t = bus_seq[:, t]
                for u in net.topo_order:
                    if u == 0:
                        continue
                    nd = net.expanded_graph.nodes[u]
                    inc = net.in_edges_by_dst.get(u, ())
                    if not inc:
                        val = torch.zeros((B, nd.dim), device=device, dtype=dt)
                    elif u == net.N - 1:
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        val = net.node_mods[u](sum(in_vecs[1:], in_vecs[0]))
                    elif nd.op == "reg_read":
                        if eff_disable:
                            val = torch.zeros((B, nd.dim), device=device, dtype=dt)
                        else:
                            in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                            agg = sum(in_vecs[1:], in_vecs[0])
                            rmod: InternalRegReadNodeV1 = net.node_mods[u]  # type: ignore[assignment]
                            with torch.amp.autocast("cuda", enabled=False):
                                hf = agg.float()
                                iv = str(rmod.query_state_intervention)
                                if iv == "zero_query_state":
                                    xh = torch.zeros((hf.shape[0], rmod.out_dim), device=hf.device, dtype=torch.float32)
                                else:
                                    if iv == "shuffle_query_state":
                                        if hf.shape[0] >= 2:
                                            hf = torch.roll(hf, shifts=1, dims=0)
                                        else:
                                            hf = torch.roll(hf, shifts=max(1, hf.shape[-1] // 2), dims=-1)
                                    xh = rmod.h_norm(rmod.h_proj(hf))
                                if rmod.use_pub_bus and rmod.bus_proj is not None and rmod.bus_norm is not None:
                                    xb = rmod.bus_norm(rmod.bus_proj(bus_t.float()))
                                    hs = rmod.h_scale.float() if rmod.h_scale is not None else 1.0
                                    x_in = rmod.in_norm(xb + hs * xh)
                                else:
                                    x_in = rmod.in_norm(xh)
                                val = _dense_precomp_read_v1(rmod, x_in, has_world_f, all_k, all_v, all_occ, has_any_occ).to(dt)
                    elif nd.op == "state_query_gate":
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        val = net.node_mods[u](
                            in_vecs[0],
                            in_vecs[1] if len(in_vecs) >= 2 else None,
                            in_vecs[2] if len(in_vecs) >= 3 else None,
                        )
                    elif nd.op in CUSTOM_OP_FACTORIES:
                        in_vecs = [net.edge_mods[ei](cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1]) for ei, e in inc]
                        val = net.node_mods[u](in_vecs)
                    else:
                        raw_vecs = [cur[e.src] if e.delay == 0 else hist[e.src][e.delay - 1] for _, e in inc]
                        val = net.node_mods[u](raw_vecs)
                    cur[u] = val

                for u in net.delayed_srcs:
                    k = net.max_delay_by_src[u]
                    hist[u] = [cur[u]] if k == 1 else ([cur[u]] + hist[u][:-1])
                out_seq.append(cur[net.N - 1])

            return net.out_head(torch.stack(out_seq, dim=1)).float()


def expand_compiled_model(
    model: CompiledEverEvoModel,
    comp_idx: int,
) -> tuple[CompiledEverEvoModel, EverEvoGraph]:
    """Expand a composite component node in `model.original_graph` AND preserve exact weights & recurrent state!

    Because `CompiledEverEvoModel` already lowers composite nodes deterministically into the exact same
    primitive subgraph, expanding `comp_idx` in the graph and copying the exact `state_dict` yields
    bit/float-exact identical outputs and recurrent state before any subsequent mutation!
    """
    exp_g, _ = expand_component(model.original_graph, comp_idx)
    new_m = CompiledEverEvoModel(exp_g, vocab_size=model.vocab_size, seed=0)
    # Match exact module weights & training/eval mode (both models expand to the exact same expanded_graph!)
    new_m.load_state_dict(model.state_dict(), strict=True)
    new_m.train(model.training)
    return new_m, exp_g


@torch.no_grad()
def verify_compiled_model_v1(
    model: CompiledEverEvoModel,
    world_store: DeviceWorldStore | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Runtime behavioral verification: prefix causality, chunked streaming replay, and episode isolation."""
    dev = device or next(model.parameters()).device
    model.eval()
    B, T = 2, 10
    toks = torch.randint(0, 64, (B, T), device=dev, dtype=torch.long)
    wids = torch.tensor([0, -1], device=dev, dtype=torch.long)

    # 1) Prefix causality: mutating tokens[:, 5:] MUST give exact 0.0 diff on logits[:, :6]
    toks_mut = toks.clone()
    toks_mut[:, 5:] = (toks_mut[:, 5:] + 1) % 64
    la = model.forward_logits(toks, world_store=world_store, world_ids=wids, force_fp32=True)
    lb = model.forward_logits(toks_mut, world_store=world_store, world_ids=wids, force_fp32=True)
    causality_diff = float((la[:, :6] - lb[:, :6]).abs().max().item())

    # 2) Chunked streaming replay: full == chunk1 + chunk2 with carried state!
    l_p1, st1 = model.forward_logits(toks[:, :5], world_store=world_store, world_ids=wids, force_fp32=True, return_final_state=True)
    l_p2 = model.forward_logits(toks[:, 4:9], init_state=st1, world_store=world_store, world_ids=wids, force_fp32=True)
    stream_diff = float((la - torch.cat((l_p1, l_p2), dim=1)).abs().max().item())

    # 3) Episode isolation: mutating batch row 1 MUST give exact 0.0 diff on batch row 0
    #    (unless an explicit cross-episode `shuffle_query_state` causal ablation is active!)
    has_shuffle_iv = any(
        isinstance(m, InternalRegReadNodeV1) and str(m.query_state_intervention) == "shuffle_query_state"
        for m in model.node_mods
    )
    toks_ep = toks.clone()
    toks_ep[1] = (toks_ep[1] + 7) % 64
    lc = model.forward_logits(toks_ep, world_store=world_store, world_ids=wids, force_fp32=True)
    episode_iso_diff = float((la[0] - lc[0]).abs().max().item())

    ok = (causality_diff == 0.0) and (stream_diff < 1e-4) and (has_shuffle_iv or episode_iso_diff == 0.0)
    return {
        "valid": ok,
        "causality_max_diff": causality_diff,
        "streaming_max_diff": stream_diff,
        "episode_isolation_max_diff": episode_iso_diff,
        "episode_isolation_skipped_for_shuffle_intervention": has_shuffle_iv,
    }


@torch.no_grad()
def verify_external_register_functional(
    graph: EverEvoGraph,
    world_store: DeviceWorldStore,
    *,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Forced-open two-world + disabled-control functional check for structural external-register capability.

    Distinguishes structural capability (forced-open reads MUST alter logits &/or internal state across
    distinct worlds and differ from `disable_reads=True`) from learned selective skipping during training!
    """
    dev = device or torch.device("cpu")
    model = CompiledEverEvoModel(graph, seed=seed).to(dev).eval()
    # Force all internal reg_read gates open temporarily on this diagnostic instance!
    n_reg_mods = 0
    for mod in model.node_mods:
        if isinstance(mod, InternalRegReadNodeV1):
            n_reg_mods += 1
            mod.reader.skip_head.weight.zero_()
            mod.reader.skip_head.bias.fill_(20.0)
            mod.reader.val_gate.weight.zero_()
            mod.reader.val_gate.bias.fill_(20.0)
    if n_reg_mods == 0:
        return {
            "functional": False,
            "n_reg_nodes": 0,
            "physical_reads": 0,
            "world_logit_diff": 0.0,
            "world_state_diff": 0.0,
            "disabled_logit_diff": 0.0,
        }

    tokens = torch.arange(16, device=dev, dtype=torch.long).reshape(2, 8) % 64
    la, sta, da = model.forward_logits(
        tokens, world_store=world_store, world_ids=torch.tensor([0, 1], device=dev, dtype=torch.long),
        return_final_state=True, return_diag=True, force_fp32=True,
    )
    lb, stb, _ = model.forward_logits(
        tokens, world_store=world_store, world_ids=torch.tensor([1, 0], device=dev, dtype=torch.long),
        return_final_state=True, return_diag=True, force_fp32=True,
    )
    ld, _, dd = model.forward_logits(
        tokens, world_store=world_store, world_ids=torch.tensor([0, 1], device=dev, dtype=torch.long),
        disable_reads=True, return_final_state=True, return_diag=True, force_fp32=True,
    )
    w_logit_diff = float((la - lb).abs().max().item())
    w_state_diff = float((sta[0] - stb[0]).abs().max().item()) if sta[0].numel() > 0 else 0.0
    dis_logit_diff = float((la - ld).abs().max().item())
    phys_reads = int(da["reg_stats"].get("physical_reads", 0))
    dis_reads = int(dd["reg_stats"].get("physical_reads", 0))
    functional = (phys_reads > 0) and (dis_reads == 0) and (w_logit_diff > 1e-6) and (dis_logit_diff > 1e-6)
    return {
        "functional": functional,
        "n_reg_nodes": n_reg_mods,
        "physical_reads": phys_reads,
        "disabled_physical_reads": dis_reads,
        "world_logit_diff": round(w_logit_diff, 6),
        "world_state_diff": round(w_state_diff, 6),
        "disabled_logit_diff": round(dis_logit_diff, 6),
    }


# ---------------------------------------------------------------------------
# Seed Blueprint Library (GRU, Evo5 HilbertDelta Cell, Evo8 Motifs, Evo10 Reader, VReg Backend)
# ---------------------------------------------------------------------------
def build_seed_blueprint_library(dim: int = 128) -> list[BlueprintSpec]:
    """Build the initial executable NM Labs blueprint library with exact parentage & approximation labels."""
    d = _snap_dim(dim, 64, 512)
    evo8_refs = build_evo8_reference_genomes_v9()
    evo5_ys = build_yardsticks_v6()["yardstick_evo5_gen27"]

    # 1. Exact Standard GRU Recurrent Cell (expandable into primitive ops: r-gate, z-gate, candidate, convex_lerp!)
    # Subgraph nodes:
    #   0: linear (input adapter)
    #   1: sigmoid (reset gate r_t from [x_t, h_{t-1}])
    #   2: mul (r_t * h_{t-1})
    #   3: tanh (candidate n_t from [x_t, r_t * h_{t-1}])
    #   4: linear (update gate logit z_t from [x_t, h_{t-1}])
    #   5: convex_lerp (h_t = h_{t-1} + sigmoid(z_t) * (n_t - h_{t-1}))
    bp_gru = BlueprintSpec(
        blueprint_id="bp_cell_gru_v1",
        version=1,
        name="Standard GRU Recurrent Cell",
        kind="cell",
        input_ports=[PortSpec("x_in", d, "activation")],
        output_ports=[PortSpec("h_out", d, "state")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256, 384, 512]},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "change_bound", "change_init_mode", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 5,
            "nodes": [
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "sigmoid", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "mul", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "tanh", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "convex_lerp", "bound": "none", "init_mode": "zeros"},
            ],
            "edges": [
                {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
                {"src": 5, "dst": 1, "delay": 1, "etype": "linear", "port": 0},
                {"src": 1, "dst": 2, "delay": 0, "etype": "direct", "port": 0},
                {"src": 5, "dst": 2, "delay": 1, "etype": "direct", "port": 0},
                {"src": 0, "dst": 3, "delay": 0, "etype": "linear", "port": 0},
                {"src": 2, "dst": 3, "delay": 0, "etype": "linear", "port": 0},
                {"src": 0, "dst": 4, "delay": 0, "etype": "linear", "port": 0},
                {"src": 5, "dst": 4, "delay": 1, "etype": "linear", "port": 0},
                {"src": 5, "dst": 5, "delay": 1, "etype": "direct", "port": 0},
                {"src": 3, "dst": 5, "delay": 0, "etype": "direct", "port": 1},
                {"src": 4, "dst": 5, "delay": 0, "etype": "direct", "port": 2},
            ],
        },
        parentage={"source_arch_ids": ["classic_gru_reference"], "parent_blueprints": [], "weights_inherited": False},
        evidence_ids=[],
        cost={"state_floats": d, "register_backend": "none", "bytes_per_read": 0},
        validation_status="established",
        approximation_note="exact_primitive_decomposition",
    )

    # 2. Identifiable HilbertDelta Cell extracted from the Evo5 Gen27 reference!
    # Faithfully implements the Gen27 error-driven Einstein write mechanism:
    #   err = cand - psi_{t-1}
    #   g_err = gate * err
    #   disp = einstein(g_err, gate) -> psi_t = tanh_clamp(psi_{t-1} + disp)
    #   read_out = einstein(h_in, psi_t)[rmsnorm]
    # Explicitly preserves the full Evo5 Gen27 `GenomeV6` spec in `source_spec` and labels the single-bank
    # composable cell extraction cleanly in `approximation_note`!
    bp_hilbert_evo5 = BlueprintSpec(
        blueprint_id="bp_cell_hilbert_delta_evo5_v1",
        version=1,
        name="Evo5 Gen27 HilbertDelta Einstein-Delta Cell",
        kind="cell",
        input_ports=[PortSpec("x_in", d, "activation")],
        output_ports=[PortSpec("h_out", d, "state")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256, 384, 512]},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "change_bound", "change_init_mode", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 6,
            "nodes": [
                {"dim": d, "op": "silu", "bound": "rmsnorm", "init_mode": "zeros"},       # 0: candidate projection
                {"dim": d, "op": "sigmoid", "bound": "none", "init_mode": "zeros"},       # 1: learned write gate g
                {"dim": d, "op": "sub", "bound": "none", "init_mode": "zeros"},           # 2: prediction error err = cand - psi_{t-1}
                {"dim": d, "op": "mul", "bound": "none", "init_mode": "zeros"},           # 3: gated error g * err
                {"dim": d, "op": "einstein", "bound": "none", "init_mode": "zeros"},      # 4: Gen27 Einstein combine (g*err) (+) g
                {"dim": d, "op": "add", "bound": "tanh_clamp", "init_mode": "zeros"},     # 5: central Hilbert vector psi_t commit
                {"dim": d, "op": "einstein", "bound": "rmsnorm", "init_mode": "zeros"},   # 6: Einstein state read interaction
            ],
            "edges": [
                {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
                {"src": 5, "dst": 1, "delay": 1, "etype": "linear", "port": 0},
                {"src": 0, "dst": 2, "delay": 0, "etype": "direct", "port": 0},
                {"src": 5, "dst": 2, "delay": 1, "etype": "direct", "port": 1},
                {"src": 1, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
                {"src": 2, "dst": 3, "delay": 0, "etype": "direct", "port": 0},
                {"src": 3, "dst": 4, "delay": 0, "etype": "direct", "port": 0},
                {"src": 1, "dst": 4, "delay": 0, "etype": "scale", "port": 0},
                {"src": 5, "dst": 5, "delay": 1, "etype": "direct", "port": 0},
                {"src": 4, "dst": 5, "delay": 0, "etype": "direct", "port": 0},
                {"src": 0, "dst": 6, "delay": 0, "etype": "direct", "port": 0},
                {"src": 5, "dst": 6, "delay": 0, "etype": "direct", "port": 0},
            ],
        },
        parentage={"source_arch_ids": ["yardstick_evo5_gen27"], "parent_blueprints": [], "weights_inherited": False, "design_provenance": ["yardstick_evo5_gen27"]},
        evidence_ids=[],
        cost={"state_floats": d, "register_backend": "none", "bytes_per_read": 0},
        validation_status="established",
        approximation_note=(
            "single_bank_composable_extraction: preserves Gen27's error-driven (g*err) (+) g Einstein write "
            "and bounded psi commit in EverEvoGraph primitives; omits the full 2.38M GenomeV6 2x512 partner-bank "
            "SwiGLU/CompInhibit stack (exact full GenomeV6 parameters preserved in source_spec)."
        ),
        source_spec={"genome_v6": evo5_ys.to_dict()},
    )

    # 3. Extracted Evo8 Mechanism #1: Gated-Add Self-Loop -> Temporal Bilinear Interaction
    # Exact mechanism from founder `G8_single__N5_E8_S384_3c54ae58` inherited into `7c608ee3` & `54cc0007`!
    bp_evo8_gb = BlueprintSpec(
        blueprint_id="bp_subgraph_evo8_gated_bilinear_v1",
        version=1,
        name="Evo8 Gated-Add + Lag-1 Bilinear Temporal Comparator",
        kind="subgraph",
        input_ports=[PortSpec("x_in", d, "activation")],
        output_ports=[PortSpec("h_out", d, "activation")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256, 384]},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "change_delay", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 1,
            "nodes": [
                {"dim": d, "op": "gated_add", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "bilinear", "bound": "rmsnorm", "init_mode": "zeros"},
            ],
            "edges": [
                {"src": 0, "dst": 0, "delay": 1, "etype": "direct", "port": 1},
                {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
                {"src": 0, "dst": 1, "delay": 1, "etype": "direct", "port": 1},
            ],
        },
        parentage={
            "source_arch_ids": ["G8_single__N5_E8_S384_3c54ae58", "G8_multi_v_N14_E32_S4096_7c608ee3"],
            "parent_blueprints": [],
            "weights_inherited": False,
        },
        evidence_ids=["evo8:G8_multi_v_N14_E32_S4096_7c608ee3:r2:s2201", "evo8:G8_multi_v_N14_E32_S4096_7c608ee3:r2:s2202"],
        cost={"state_floats": d, "register_backend": "none", "bytes_per_read": 0},
        validation_status="observed",
        approximation_note="exact_subgraph_from_evo8_7c608ee3_nodes_1_2",
        source_spec={"evo8_7c608ee3_graph": evo8_refs["ref_evo8_7c608ee3"].to_dict()},
    )

    # 4. Extracted Evo8 Mechanism #2: EXACT 3-Node Multi-Lag Min/Max/RMSNorm Envelope Branch from Markov donor 86ed1ec5
    # Matches `genesis_census.jsonl` nodes [2, 3, 5] of `G8_multi_v_N7_E12_S2048_86ed1ec5`:
    #   node 2 -> local 0: min[none, init=learned_scalar], self-loop (d=1, scale)
    #   node 3 -> local 1: max[tanh_clamp, init=rand_small], 0->1 (d=0, direct), self-loop (d=2, linear)
    #   node 5 -> local 2: rmsnorm[none, init=learned_vec], 1->2 (d=3, direct), self-loop (d=1, scale)
    bp_evo8_mm = BlueprintSpec(
        blueprint_id="bp_subgraph_evo8_minmax_branch_v1",
        version=1,
        name="Evo8 Multi-Lag Min/Max/RMSNorm Envelope Branch (86ed1ec5)",
        kind="subgraph",
        input_ports=[PortSpec("x_in", d, "activation")],
        output_ports=[PortSpec("h_out", d, "activation")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256]},
        delay_semantics={"max_internal_delay": 3, "has_internal_feedback_cycle": True, "state_floats": d * 5},
        init_policy="learned_scalar",
        permitted_mutations=["scale_dim", "change_delay", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 2,
            "nodes": [
                {"dim": d, "op": "min", "bound": "none", "init_mode": "learned_scalar"},
                {"dim": d, "op": "max", "bound": "tanh_clamp", "init_mode": "rand_small"},
                {"dim": d, "op": "rmsnorm", "bound": "none", "init_mode": "learned_vec"},
            ],
            "edges": [
                {"src": 0, "dst": 0, "delay": 1, "etype": "scale", "port": 0},
                {"src": 0, "dst": 1, "delay": 0, "etype": "direct", "port": 0},
                {"src": 1, "dst": 1, "delay": 2, "etype": "linear", "port": 0},
                {"src": 1, "dst": 2, "delay": 3, "etype": "direct", "port": 0},
                {"src": 2, "dst": 2, "delay": 1, "etype": "scale", "port": 0},
            ],
        },
        parentage={
            "source_arch_ids": ["G8_multi_v_N7_E12_S2048_86ed1ec5", "G8_multi_v_N14_E32_S4096_7c608ee3"],
            "parent_blueprints": [],
            "weights_inherited": False,
        },
        evidence_ids=["evo8:G8_multi_v_N7_E12_S2048_86ed1ec5:r2:s2201", "evo8:G8_multi_v_N7_E12_S2048_86ed1ec5:r2:s2202"],
        cost={"state_floats": d * 5, "register_backend": "none", "bytes_per_read": 0},
        validation_status="observed",
        approximation_note="exact_3node_delay_envelope_from_markov_donor_86ed1ec5_nodes_2_3_5",
    )

    # 4b. Extracted Evo8 Mechanism #3: EXACT `d17194ce` Gated-Add + Cos + Convex-Lerp Recurrent Cell!
    # Matches `genesis_census.jsonl` internal nodes [1, 2, 3, 4] of `G8_dual_ve_N6_E11_S1152_d17194ce`
    # behind a clean linear input adapter (local 0) so multi-input hosts feed `gated_add` at exact arity 3:
    #   local 0: linear (entry adapter)
    #   local 1: gated_add[none, init=learned_scalar] (0->1 p0, 4->1 d=2 direct p1, 1->1 d=2 linear p2)
    #   local 2: cos[none, init=zeros] (1->2 d=0 direct)
    #   local 3: linear[none, init=zeros] (0->3 d=0 linear, 1->3 d=0 linear)
    #   local 4: convex_lerp[none, init=ones] (2->4 d=0 linear p0, 4->4 d=1 direct p1, 3->4 d=0 direct p2)
    bp_evo8_d17 = BlueprintSpec(
        blueprint_id="bp_cell_evo8_d17194ce_v1",
        version=1,
        name="Evo8 d17194ce Gated-Add + Cos + Convex-Lerp Recurrent Cell",
        kind="cell",
        input_ports=[PortSpec("x_in", d, "activation")],
        output_ports=[PortSpec("h_out", d, "state")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256, 384, 512]},
        delay_semantics={"max_internal_delay": 2, "has_internal_feedback_cycle": True, "state_floats": d * 4},
        init_policy="learned_scalar",
        permitted_mutations=["scale_dim", "change_delay", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 4,
            "nodes": [
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "gated_add", "bound": "none", "init_mode": "learned_scalar"},
                {"dim": d, "op": "cos", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},
                {"dim": d, "op": "convex_lerp", "bound": "none", "init_mode": "ones"},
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
            ],
        },
        parentage={
            "source_arch_ids": ["G8_dual_ve_N6_E11_S1152_d17194ce"],
            "parent_blueprints": [],
            "weights_inherited": False,
        },
        evidence_ids=["evo8:G8_dual_ve_N6_E11_S1152_d17194ce:r2:s2201", "evo8:G8_dual_ve_N6_E11_S1152_d17194ce:r2:s2202"],
        cost={"state_floats": d * 4, "register_backend": "none", "bytes_per_read": 0},
        validation_status="observed",
        approximation_note="exact_internal_cell_from_evo8_d17194ce_nodes_1_2_3_4_with_linear_entry_adapter",
        source_spec={"evo8_d17194ce_graph": evo8_refs["ref_evo8_d17194ce"].to_dict()},
    )

    # 5. Evo10 Associative Register Reader (with internal recurrent state feedback — usable anywhere in the graph!)
    bp_evo10_reader = BlueprintSpec(
        blueprint_id="bp_adapter_evo10_assoc_reader_v1",
        version=1,
        name="Evo10 Associative BSP Reader + Recurrent State Feedback",
        kind="adapter",
        input_ports=[PortSpec("query_in", d, "query")],
        output_ports=[PortSpec("val_out", d, "value")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256]},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "toggle_pub_bus", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 1,
            "nodes": [
                {"dim": d, "op": "reg_read", "bound": "rmsnorm", "init_mode": "zeros", "use_pub_bus": True},
                {"dim": d, "op": "gated_add", "bound": "tanh_clamp", "init_mode": "zeros"},
            ],
            "edges": [
                {"src": 1, "dst": 0, "delay": 1, "etype": "linear", "port": 0},   # recurrent feedback steers next address!
                {"src": 0, "dst": 1, "delay": 0, "etype": "direct", "port": 1},
                {"src": 1, "dst": 1, "delay": 1, "etype": "direct", "port": 0},
            ],
        },
        parentage={"source_arch_ids": ["evo10:tok+st/rec_upd/R1/W4/D128"], "parent_blueprints": [], "weights_inherited": False, "design_provenance": ["evo10:gate0_v3_balanced_rtx5000"]},
        evidence_ids=[],
        cost={"state_floats": d, "register_backend": "associative_bsp_4mb", "bytes_per_read": 8832},
        validation_status="experimental",
        approximation_note=(
            "internal_graph_form: implements causal hidden+pub_bus associative BSP query with lag-1 recurrent "
            "adapter feedback inside EverEvoGraph; exact Evo10 output-adapter wrapper also preserved in evo_v10_hosts.py."
        ),
    )

    # 6. Experimental Grouped Vector-Register Backend (kept strictly separate with its own codec & cost accounting!)
    bp_vreg_backend = BlueprintSpec(
        blueprint_id="bp_backend_evo10_vreg_v1",
        version=1,
        name="Experimental Grouped Vector-to-Register Backend (vreg_v1)",
        kind="backend",
        input_ports=[PortSpec("addr_vec", 256, "query")],
        output_ports=[PortSpec("val_vec", 256, "value")],
        shape_rules={"conversion": "fixed_256", "groups": [256, 64, 16, 4, 1], "codecs": ["vreg_v1_struct", "vreg_v1_perm"]},
        delay_semantics={"max_internal_delay": 0, "has_internal_feedback_cycle": False, "state_floats": 0},
        init_policy="zeros",
        permitted_mutations=["change_groups", "change_addr_mode"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 0,
            "nodes": [{"dim": 256, "op": "vreg_read", "bound": "rmsnorm", "init_mode": "zeros", "use_pub_bus": False}],
            "edges": [],
        },
        parentage={"source_arch_ids": ["evo10:vreg_decomp_pubkey_page_G1"], "parent_blueprints": [], "weights_inherited": False, "design_provenance": ["evo10:vreg_decomp_struct_rtx5000"]},
        evidence_ids=[],
        cost={
            "state_floats": 0,
            "register_backend": "vector_table_4mb_experimental",
            "payload_bytes_per_hard_read": 1024,
            "index_bytes_per_pubkey_page_read": 8192,
            "total_materialized_hard_bytes": 9216,
            "soft_interp_bytes": 335872,
        },
        validation_status="experimental",
        approximation_note=(
            "separate_experimental_backend: uses Evo10 vector-table codec (`evo_v10_vector_register.py`) "
            "with distinct index (8,192 B page keys) + payload (1,024 B hard / 335,872 B soft) accounting."
        ),
    )

    # 7. Distinct Candidate Register Blueprints from Evo10 Discovery (all kept `experimental` until validated in Ever_Evo!)
    # 7a. DirectRegisterReader: reliable, inexpensive token-driven associative retrieval (zero state contamination)
    bp_direct_reader = BlueprintSpec(
        blueprint_id="bp_adapter_direct_register_reader_v1",
        version=1,
        name="DirectRegisterReader (Evo10 Token-Driven Associative Reader)",
        kind="adapter",
        input_ports=[PortSpec("tok_query_in", d, "query")],
        output_ports=[PortSpec("val_out", d, "value")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256], "evo10_reference_dim": 128},
        delay_semantics={"max_internal_delay": 0, "has_internal_feedback_cycle": False, "state_floats": 0, "direct_token_only_query": True},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "toggle_pub_bus", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 1,
            "nodes": [
                {"dim": d, "op": "linear", "bound": "rmsnorm", "init_mode": "zeros"},
                {"dim": d, "op": "reg_read", "bound": "rmsnorm", "init_mode": "zeros", "use_pub_bus": True},
            ],
            "edges": [
                {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
            ],
        },
        parentage={
            "source_arch_ids": ["evo10:IF10_tok_rec_R1_W4_D128_e5ebac2d", "evo10:IF10_tok_rec_R1_W4_D128_6803ddb1"],
            "parent_blueprints": [],
            "weights_inherited": False,
            "design_provenance": ["evo10:h200_evo10_interface_v3:direct_specialist"],
        },
        evidence_ids=[],
        cost={"state_floats": 0, "register_backend": "associative_bsp_4mb", "bytes_per_read": 8824},
        validation_status="experimental",
        approximation_note=(
            "internal_graph_adaptation: faithful token-only associative retrieval path (zero recurrent state "
            "entering query; 90.4%-95.3% direct BOTH across Evo10 hosts) adapted to internal EverEvoGraph reg_read; "
            "exact Evo10 output-adapter genes preserved in evo_v10_hosts.py / imported via import_evo10_dev_archive."
        ),
        source_spec={
            "evo10_reference_interface": {
                "interface_id": "IF10_tok_rec_R1_W4_D128_e5ebac2d",
                "query_source": "recent_tokens",
                "return_path": "recurrent_update",
                "n_reads": 1,
                "query_window": 4,
                "adapter_dim": 128,
                "skip_bias_init": 2.0,
                "val_gate_bias_init": 1.0,
                "state_ema_bias": 0.0,
                "query_delay_tap": 0,
            }
        },
    )

    # 7b. RecurrentRegisterReader: state-informed sequential retrieval loop inspired by Evo10 D192 discovery!
    # Preserves ungated state+token query fusion -> reg_read -> recurrent adapter update (52%/58%-60% H1/H2 CF on Evo5!)
    bp_recurrent_reader = BlueprintSpec(
        blueprint_id="bp_adapter_recurrent_register_reader_v1",
        version=1,
        name="RecurrentRegisterReader (Evo10 State-Informed Sequential Reader)",
        kind="adapter",
        input_ports=[PortSpec("ctx_query_in", d, "query")],
        output_ports=[PortSpec("val_state_out", d, "state")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256], "evo10_reference_dim": 192},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "toggle_pub_bus", "change_delay", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 3,
            "nodes": [
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},                    # 0: token/host query stem
                {"dim": d, "op": "add", "bound": "rmsnorm", "init_mode": "zeros"},                    # 1: ungated tok + prev_state query fusion
                {"dim": d, "op": "reg_read", "bound": "rmsnorm", "init_mode": "zeros", "use_pub_bus": True},  # 2: BSP register lookup
                {"dim": d, "op": "gated_add", "bound": "tanh_clamp", "init_mode": "zeros"},           # 3: persistent recurrent adapter state (tanh_clamp avoids RMSNorm(0)^T grad overflow on legacy rows!)
            ],
            "edges": [
                {"src": 0, "dst": 1, "delay": 0, "etype": "direct", "port": 0},
                {"src": 3, "dst": 1, "delay": 1, "etype": "linear", "port": 0},   # previous retrieved state steers next query!
                {"src": 1, "dst": 2, "delay": 0, "etype": "linear", "port": 0},
                {"src": 3, "dst": 3, "delay": 1, "etype": "direct", "port": 0},   # recurrent carry
                {"src": 2, "dst": 3, "delay": 0, "etype": "direct", "port": 1},   # retrieved knowledge enters state
                {"src": 0, "dst": 3, "delay": 0, "etype": "linear", "port": 2},   # context-dependent state update gate
            ],
        },
        parentage={
            "source_arch_ids": ["evo10:host_evo5_gen27:tok+st/rec_upd/R1/W4/D192", "evo10:host_evo8_d17194ce:tok+st/rec_upd/R1/W4/D128"],
            "parent_blueprints": [],
            "weights_inherited": False,
            "design_provenance": ["evo10:h200_evo10_interface_v3:state_aware_d192"],
        },
        evidence_ids=[],
        cost={"state_floats": d, "register_backend": "associative_bsp_4mb", "bytes_per_read": 8832},
        validation_status="experimental",
        approximation_note=(
            "internal_graph_adaptation: ungated state-informed sequential retrieval loop (tokens + lag-1 adapter "
            "state -> reg_read -> recurrent state update) modeled after Evo10 host_evo5_gen27 tok+st/rec_upd/R1/W4/D192 "
            "(dev Q=47.71%, Know=59.3%, BOTH=80.2%, H1CF/H2CF=52%/58%-60% at 8,832 B/tok); exact D192 scalar gate biases "
            "and delay taps are recovered from Evo10 dev JSONs via import_evo10_dev_archive."
        ),
        source_spec={
            "evo10_observed_class": {
                "host_id": "host_evo5_gen27",
                "query_source": "recent_tokens_plus_state",
                "return_path": "recurrent_update",
                "n_reads": 1,
                "query_window": 4,
                "adapter_dim": 192,
                "exact_gene_json_recovered": False,
            }
        },
    )

    # 7c. GatedRegisterReader: experimental hypothesis adding learned `state_query_gate` over recurrent query input!
    bp_gated_reader = BlueprintSpec(
        blueprint_id="bp_adapter_gated_register_reader_v1",
        version=1,
        name="GatedRegisterReader (Experimental State-to-Query Gated Reader)",
        kind="adapter",
        input_ports=[PortSpec("ctx_query_in", d, "query")],
        output_ports=[PortSpec("val_state_out", d, "state")],
        shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256], "gate_modes": list(STATE_QUERY_GATE_MODES_V1), "gate_sources": list(STATE_QUERY_GATE_SOURCES_V1)},
        delay_semantics={"max_internal_delay": 1, "has_internal_feedback_cycle": True, "state_floats": d},
        init_policy="zeros",
        permitted_mutations=["scale_dim", "toggle_pub_bus", "mutate_state_query_gate", "change_delay", "change_bound", "expand_internals"],
        constituent_graph={
            "entry_nodes": [0],
            "exit_node": 3,
            "nodes": [
                {"dim": d, "op": "linear", "bound": "none", "init_mode": "zeros"},
                {
                    "dim": d, "op": "state_query_gate", "bound": "rmsnorm", "init_mode": "zeros",
                    "gate_mode": "vector", "gate_source": "both", "gate_bias_init": -2.0,
                },
                {"dim": d, "op": "reg_read", "bound": "rmsnorm", "init_mode": "zeros", "use_pub_bus": True},
                {"dim": d, "op": "gated_add", "bound": "tanh_clamp", "init_mode": "zeros"},
            ],
            "edges": [
                {"src": 0, "dst": 1, "delay": 0, "etype": "direct", "port": 0},   # q_token path
                {"src": 3, "dst": 1, "delay": 1, "etype": "linear", "port": 1},   # q_state path (gated!)
                {"src": 1, "dst": 2, "delay": 0, "etype": "linear", "port": 0},
                {"src": 3, "dst": 3, "delay": 1, "etype": "direct", "port": 0},
                {"src": 2, "dst": 3, "delay": 0, "etype": "direct", "port": 1},
                {"src": 0, "dst": 3, "delay": 0, "etype": "linear", "port": 2},
            ],
        },
        parentage={
            "source_arch_ids": ["evo10:d17194ce_causal_feedback_probe", "evo10:host_evo5_gen27:tok+st/rec_upd/R1/W4/D192"],
            "parent_blueprints": ["bp_adapter_direct_register_reader_v1", "bp_adapter_recurrent_register_reader_v1"],
            "weights_inherited": False,
            "design_provenance": ["docs/ever_evo/evidence/feedback_probe_d17194ce_1800_rtx5000.json"],
        },
        evidence_ids=[],
        cost={"state_floats": d, "register_backend": "associative_bsp_4mb", "bytes_per_read": 8832},
        validation_status="experimental",
        approximation_note=(
            "experimental_hypothesis: combines DirectRegisterReader and RecurrentRegisterReader via an evolvable "
            "state_query_gate (query = q_token + sigmoid(gate_proj(q_token, q_state)) * q_state; scalar/vector modes, "
            "alternative gate sources, evolvable gate_bias_init=-2.0 default); unvalidated until matched Ever_Evo trials."
        ),
    )

    return [
        bp_gru, bp_hilbert_evo5, bp_evo8_gb, bp_evo8_mm, bp_evo8_d17,
        bp_evo10_reader, bp_vreg_backend,
        bp_direct_reader, bp_recurrent_reader, bp_gated_reader,
    ]


def make_internal_register_recurrent_host(
    host_kind: str = "gru_internal_reg",
    dim: int = 128,
    *,
    access_disabled: bool = False,
    reader_mode: str = "default",
) -> EverEvoGraph:
    """Build a clean, valid recurrent `EverEvoGraph` with an INTERNAL `reg_read` BEFORE hidden recurrent state & readout!

    Every host uses its historically faithful recurrent cell (GRU, Evo5 Gen27 HilbertDelta,
    Evo8 d17194ce gated_add+cos+convex_lerp, or Evo8 7c608ee3 gated_add+bilinear).
    Optional `reader_mode`:
      - `"default"`: original unified internal `reg_read` wiring (backward-compatible exact hashes)
      - `"direct"`: `DirectRegisterReader` (token-only associative query, zero recurrent state into query)
      - `"recurrent"`: `RecurrentRegisterReader` (ungated state-informed sequential reader loop)
      - `"gated"`: `GatedRegisterReader` (experimental learned `state_query_gate` over recurrent query input)
    """
    d = _snap_dim(dim, 64, 512)
    lib = {bp.blueprint_id: bp for bp in build_seed_blueprint_library(dim=d)}
    if host_kind == "hilbert_internal_reg":
        cell_bp = lib["bp_cell_hilbert_delta_evo5_v1"]
        root_name = "seed_hilbert_internal_reg"
    elif host_kind == "evo8_d17194ce_internal_reg":
        cell_bp = lib["bp_cell_evo8_d17194ce_v1"]
        root_name = "seed_evo8_d17194ce_internal_reg"
    elif host_kind == "evo8_7c608ee3_internal_reg":
        cell_bp = lib["bp_subgraph_evo8_gated_bilinear_v1"]
        root_name = "seed_evo8_7c608ee3_internal_reg"
    elif host_kind == "gru_internal_reg":
        cell_bp = lib["bp_cell_gru_v1"]
        root_name = "seed_gru_internal_reg"
    else:
        raise ValueError(f"Unknown internal-register host_kind '{host_kind}'; expected one of {AVAILABLE_INTERNAL_HOSTS_V1}")

    rm = str(reader_mode or "default")
    if rm == "default":
        # Topology (node 3 is ALWAYS the expandable recurrent component; all edges honor executable arity!):
        #   0: input [d]
        #   1: pre-read hidden projection `silu` [d] (also receives delayed feedback from recurrent cell node 3!)
        #   2: INTERNAL `reg_read` [d] (reads hidden state + causal pub_bus -> feeds into recurrent cell node 3!)
        #   3: composite recurrent cell [d] (GRU, HilbertDelta, Evo8 d17194ce, or Evo8 7c608ee3)
        #   4: post-memory hidden transform `tanh` [d]
        #   5: output [d]
        nodes = (
            GraphNodeV1(dim=d, op="input", bound="none", init_mode="zeros"),
            GraphNodeV1(dim=d, op="silu", bound="rmsnorm", init_mode="zeros"),
            GraphNodeV1(dim=d, op="reg_read", bound="rmsnorm", init_mode="zeros", use_pub_bus=True),
            GraphNodeV1(
                dim=d,
                op="component",
                bound="none",
                init_mode=cell_bp.init_policy,
                component_id=cell_bp.blueprint_id,
                component_version=cell_bp.version,
                component_spec=copy.deepcopy(cell_bp.constituent_graph),
            ),
            GraphNodeV1(dim=d, op="tanh", bound="rmsnorm", init_mode="zeros"),
            GraphNodeV1(dim=d, op="output", bound="rmsnorm", init_mode="zeros"),
        )
        edges = (
            GraphEdgeV1(0, 1, 0, "linear", 0),   # token -> hidden pre-read
            GraphEdgeV1(3, 1, 1, "linear", 0),   # delayed recurrent state -> pre-read hidden (steers next query!)
            GraphEdgeV1(1, 2, 0, "linear", 0),   # hidden activation -> INTERNAL reg_read query!
            GraphEdgeV1(1, 3, 0, "direct", 0),   # hidden activation -> recurrent cell (p=0)
            GraphEdgeV1(2, 3, 0, "linear", 0),   # retrieved vector -> enters recurrent cell state!
            GraphEdgeV1(3, 4, 0, "linear", 0),   # recurrent state -> post-memory hidden transform
            GraphEdgeV1(4, 5, 0, "direct", 0),   # post-memory hidden -> output
            GraphEdgeV1(2, 5, 0, "linear", 0),   # auxiliary skip from retrieved vector to output
        )
        return EverEvoGraph(
            nodes=nodes,
            edges=edges,
            name=f"{root_name}{'_dis' if access_disabled else ''}",
            root_founders=(root_name,),
            is_access_disabled_control=bool(access_disabled),
            metadata={
                "host_kind": host_kind,
                "host_family": HOST_FAMILIES_V1[host_kind],
                "internal_register_node": 2,
                "recurrent_cell_node": 3,
                "post_cell_node": 4,
            },
        )

    reader_map = {
        "direct": "bp_adapter_direct_register_reader_v1",
        "recurrent": "bp_adapter_recurrent_register_reader_v1",
        "gated": "bp_adapter_gated_register_reader_v1",
    }
    if rm not in reader_map:
        raise ValueError(f"Unknown reader_mode '{rm}'; expected one of ('default', 'direct', 'recurrent', 'gated')")
    reader_bp = lib[reader_map[rm]]
    nodes = (
        GraphNodeV1(dim=d, op="input", bound="none", init_mode="zeros"),
        GraphNodeV1(dim=d, op="silu", bound="rmsnorm", init_mode="zeros"),
        GraphNodeV1(
            dim=d,
            op="component",
            bound="none",
            init_mode=reader_bp.init_policy,
            component_id=reader_bp.blueprint_id,
            component_version=reader_bp.version,
            component_spec=copy.deepcopy(reader_bp.constituent_graph),
        ),
        GraphNodeV1(
            dim=d,
            op="component",
            bound="none",
            init_mode=cell_bp.init_policy,
            component_id=cell_bp.blueprint_id,
            component_version=cell_bp.version,
            component_spec=copy.deepcopy(cell_bp.constituent_graph),
        ),
        GraphNodeV1(dim=d, op="tanh", bound="rmsnorm", init_mode="zeros"),
        GraphNodeV1(dim=d, op="output", bound="rmsnorm", init_mode="zeros"),
    )
    # In `direct` mode, node 1 stays purely token-driven (ZERO delayed host state into reader query!)
    # In `recurrent` and `gated` modes, delayed host state also enters node 1 alongside the adapter's internal loop!
    edge_list = [
        GraphEdgeV1(0, 1, 0, "linear", 0),
        GraphEdgeV1(1, 2, 0, "linear", 0),
        GraphEdgeV1(1, 3, 0, "direct", 0),
        GraphEdgeV1(2, 3, 0, "linear", 0),
        GraphEdgeV1(3, 4, 0, "linear", 0),
        GraphEdgeV1(4, 5, 0, "direct", 0),
        GraphEdgeV1(2, 5, 0, "linear", 0),
    ]
    if rm != "direct":
        edge_list.insert(1, GraphEdgeV1(3, 1, 1, "linear", 0))
    return EverEvoGraph(
        nodes=nodes,
        edges=tuple(edge_list),
        name=f"{root_name}_{rm}{'_dis' if access_disabled else ''}",
        root_founders=(f"{root_name}_{rm}",),
        is_access_disabled_control=bool(access_disabled),
        metadata={
            "host_kind": host_kind,
            "host_family": HOST_FAMILIES_V1[host_kind],
            "reader_mode": rm,
            "reader_blueprint_id": reader_bp.blueprint_id,
            "internal_register_node": 2,
            "recurrent_cell_node": 3,
            "post_cell_node": 4,
        },
    )


def ever_evo_graph_from_evo8_genome(genome_dict: dict[str, Any], name: str = "evo8_imported", root_founders: tuple[str, ...] = ()) -> EverEvoGraph:
    """Convert any saved Evo8 `GenesisGraph` JSON cleanly into an `EverEvoGraph` (marked historical_control=True)."""
    nodes = tuple(GraphNodeV1.from_dict(n) for n in genome_dict["nodes"])
    edges = tuple(GraphEdgeV1.from_dict(e) for e in genome_dict["edges"])
    return EverEvoGraph(
        nodes=nodes,
        edges=edges,
        name=name,
        root_founders=root_founders,
        is_historical_control=True,
        metadata={"imported_from": "evo8"},
    )
