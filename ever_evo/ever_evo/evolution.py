"""Genuine Continuous Evolution Engine for Ever_Evo: Niches, Measured Parents, Crossover & Markov Prior.

Fixes all v1 exploration limitations:
  - Performance-selected parent sampling from measured `ever_evo` winners (changing winners changes parents!)
  - Persistent quality-diversity niches (overall, fast, compact-state, retrieval, per-host specialists)
  - Comparable multi-seed promotion (promotes promising 1-seed explorers to complete 2-seed confirmation)
  - Ancestry / founder-share caps preventing lineage collapse
  - True structural mutation suite (8+ arity-safe causality-preserving operators, NOT one fixed duplicate!)
  - Unrelated-parent subgraph crossover grafting connected motifs between distinct founder families
  - Component inheritance drawing from `established`, `validated`, and `observed` blueprints (EXCLUDING
    unvalidated `experimental` blueprints!)
  - Independent primitive exploration (strictly honoring `EXECUTABLE_MAX_ARITY_V1` so `reg_read` is NEVER
    discarded by binary ops like `bilinear`), optionally blended with an empirical Markov prior fit on
    measured Ever_Evo winners
  - Deduplication by executable graph + evaluation contract signature (explicit `allow_replication` opt-in)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import random
import statistics
from typing import Any

from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    LEGACY_QUARANTINED_PROTOCOL_VERSION,
    CampaignPolicy,
    canonical_sha256,
)
from ever_evo.db import EverEvoStore
from ever_evo.graph_ir import (
    AVAILABLE_INTERNAL_HOSTS_V1,
    EXECUTABLE_MAX_ARITY_V1,
    BlueprintSpec,
    EverEvoGraph,
    GraphEdgeV1,
    GraphNodeV1,
    PortSpec,
    build_seed_blueprint_library,
    bypass_component,
    duplicate_component,
    expand_all_components,
    expand_component,
    insert_component,
    make_internal_register_recurrent_host,
    max_port_for_op_v1,
    rewire_edge,
    verify_graph_v1,
)

# Variadic, binary, and ternary primitive pools for open evolution
VARIADIC_OPS: tuple[str, ...] = (
    "add", "mul", "einstein", "complex_mul", "min", "max",
    "tanh", "silu", "relu", "sigmoid", "softsign", "sin", "cos", "abs", "rmsnorm", "linear",
)
BINARY_EXACT_OPS: tuple[str, ...] = ("bilinear", "safe_div", "dot_proj")
TERNARY_EXACT_OPS: tuple[str, ...] = ("gated_add", "convex_lerp")
ALL_MUTABLE_OPS: tuple[str, ...] = VARIADIC_OPS + BINARY_EXACT_OPS + TERNARY_EXACT_OPS + ("sub",)
BOUNDS_POOL: tuple[str, ...] = ("none", "rmsnorm", "tanh_clamp")
INIT_POOL: tuple[str, ...] = ("zeros", "ones", "rand_small", "learned_vec", "learned_scalar")
ETYPES_POOL: tuple[str, ...] = ("direct", "scale", "linear")

# Library statuses eligible for ordinary evolutionary reuse (explicitly EXCLUDES unvalidated `experimental`!)
ELIGIBLE_LIBRARY_STATUSES: tuple[str, ...] = ("established", "validated", "observed")


def compute_eval_contract_sha256(
    canonical_hash: str,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    eval_n: int,
    split: str,
    seed_offset: int,
    arena_mix: str,
    eval_protocol: str = EVER_EVO_EVAL_PROTOCOL_VERSION,
) -> str:
    """Canonical deduplication key for `(executable_graph, evaluation_contract)`."""
    return canonical_sha256({
        "canonical_hash": str(canonical_hash),
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": int(eval_n),
        "split": str(split),
        "seed_offset": int(seed_offset),
        "arena_mix": str(arena_mix),
        "eval_protocol": str(eval_protocol),
    })


# ---------------------------------------------------------------------------
# Measured Population Archive & Persistent Quality-Diversity Niches
# ---------------------------------------------------------------------------
def build_measured_population_archive(
    store: EverEvoStore,
    *,
    policy: CampaignPolicy | None = None,
    min_seeds_confirmed: int = 2,
) -> dict[str, Any]:
    """Aggregate measured, stable, non-quarantined `ever_evo` graphs into persistent niches."""
    pol = policy or CampaignPolicy()
    rows = store.query_experiments(
        source_version="ever_evo",
        stable_only=True,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        # Quarantine old compact-scorer protocol rows from parent selection & promotion!
        proto = r.get("protocol") or {}
        if proto.get("eval_protocol_version") == LEGACY_QUARANTINED_PROTOCOL_VERSION:
            continue
        if not (r.get("genome") or {}).get("nodes"):
            continue
        by_hash[str(r["canonical_hash"])].append(r)

    entries: list[dict[str, Any]] = []
    for ch, grp in sorted(by_hash.items()):
        by_seed: dict[int, dict[str, Any]] = {}
        for r in grp:
            by_seed[int(r["seed"])] = r
        st = [by_seed[s] for s in sorted(by_seed)]
        rep = st[0]
        try:
            g_obj = EverEvoGraph.from_dict(rep["genome"])
            if not verify_graph_v1(g_obj, pol)["valid"]:
                continue
        except Exception:
            continue

        q_vals = [float(r["metrics"].get("quality_q", 0.0)) for r in st]
        leg_vals = [float(r["metrics"].get("evo8_legacy_overall", 0.0)) for r in st]
        swap_vals = [float((r["metrics"].get("world_swap_probe") or {}).get("both_correct_frac", 0.0)) for r in st]
        tps_vals = [float(r["cost"].get("tokens_per_second", 0.0)) for r in st]
        st_vals = [float(r["cost"].get("total_state_floats", 0.0)) for r in st]
        p_vals = [float(r["cost"].get("parameters", 0.0)) for r in st]

        entries.append({
            "canonical_hash": ch,
            "arch_id": rep["arch_id"],
            "host_id": rep.get("host_id") or rep.get("anatomy_class") or "ever_evo",
            "origin": rep.get("origin", ""),
            "seeds": sorted(by_seed.keys()),
            "n_seeds": len(by_seed),
            "confirmed": len(by_seed) >= int(min_seeds_confirmed),
            "quality_q": float(statistics.mean(q_vals)) if q_vals else 0.0,
            "legacy_overall": float(statistics.mean(leg_vals)) if leg_vals else 0.0,
            "swap_both": float(statistics.mean(swap_vals)) if swap_vals else 0.0,
            "tokens_per_second": float(statistics.mean(tps_vals)) if tps_vals else 0.0,
            "state_floats": int(round(statistics.mean(st_vals))) if st_vals else 0,
            "parameters": int(round(statistics.mean(p_vals))) if p_vals else 0,
            "root_founders": list(rep.get("root_founders") or [ch[:12]]),
            "parent_ids": list(rep.get("parent_ids") or []),
            "exp_ids": [r["exp_id"] for r in st],
            "graph": g_obj,
        })

    # Rank overall (multi-seed confirmed gets slight tie-preference over unconfirmed single-seed)
    entries.sort(key=lambda e: (-e["quality_q"], -int(e["confirmed"]), e["canonical_hash"]))

    niches: dict[str, list[dict[str, Any]]] = {
        "overall": entries[:8],
        "fast": [],
        "compact_state": [],
        "retrieval": [],
    }
    if entries:
        tps_sorted = sorted(e["tokens_per_second"] for e in entries)
        tps_cut = max(pol.fast_niche_tps, tps_sorted[int(0.66 * (len(tps_sorted) - 1))]) if tps_sorted[-1] > 0 else 0.0
        fast_cands = [e for e in entries if e["tokens_per_second"] >= tps_cut] or sorted(entries, key=lambda e: (-e["tokens_per_second"], -e["quality_q"]))[:4]
        niches["fast"] = sorted(fast_cands, key=lambda e: (-e["quality_q"], -e["tokens_per_second"], e["canonical_hash"]))[:4]

        st_sorted = sorted(e["state_floats"] for e in entries)
        st_cut = min(512, st_sorted[int(0.33 * (len(st_sorted) - 1))]) if st_sorted else 512
        comp_cands = [e for e in entries if e["state_floats"] <= max(st_cut, st_sorted[0])]
        niches["compact_state"] = sorted(comp_cands, key=lambda e: (-e["quality_q"], e["state_floats"], e["canonical_hash"]))[:4]

        niches["retrieval"] = sorted(entries, key=lambda e: (-e["swap_both"], -e["quality_q"], e["canonical_hash"]))[:4]

        # Per-host specialist niches
        by_host: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in entries:
            by_host[e["host_id"]].append(e)
        for hid, hlist in sorted(by_host.items()):
            niches[f"specialist:{hid}"] = sorted(hlist, key=lambda e: (-e["quality_q"], e["canonical_hash"]))[:2]

    return {
        "n_measured_archs": len(entries),
        "n_confirmed_archs": sum(1 for e in entries if e["confirmed"]),
        "entries": entries,
        "niches": niches,
    }


def select_parents_with_ancestry_cap(
    archive: dict[str, Any],
    rng: random.Random,
    *,
    k: int = 4,
    max_founder_share: float = 0.50,
) -> list[dict[str, Any]]:
    """Performance-selected parent sampling across persistent niches with strict ancestry/founder-share caps!

    Changing measured winners changes the ranked niche pool -> directly changes selected parents under
    an identical RNG seed.
    """
    entries: list[dict[str, Any]] = list(archive.get("entries") or [])
    if not entries:
        return []

    # Build deduplicated niche elite pool preserving exact performance order!
    pool: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for nname in sorted((archive.get("niches") or {}).keys()):
        for e in archive["niches"][nname]:
            if e["canonical_hash"] not in seen_h:
                seen_h.add(e["canonical_hash"])
                pool.append(e)
    for e in entries:
        if e["canonical_hash"] not in seen_h:
            seen_h.add(e["canonical_hash"])
            pool.append(e)

    # Sort pool primarily by quality_q (with confirmed multi-seed bonus) so top winners are always first!
    pool.sort(key=lambda e: (-(e["quality_q"] + (0.005 if e["confirmed"] else 0.0)), e["canonical_hash"]))

    selected: list[dict[str, Any]] = []
    founder_counts: Counter[str] = Counter()
    max_per_founder = max(1, int(max(1, k) * max_founder_share))

    def _founder_key(e: dict[str, Any]) -> str:
        rfs = e.get("root_founders") or [e["canonical_hash"][:12]]
        return str(sorted(rfs)[0])

    # First slot: deterministic top-performing parent (guarantees sensitivity to the best measured winner!)
    top_e = pool[0]
    selected.append(top_e)
    founder_counts[_founder_key(top_e)] += 1

    # Remaining slots: tournament selection respecting founder cap!
    attempts = 0
    while len(selected) < k and attempts < k * 8:
        attempts += 1
        elig = [e for e in pool if founder_counts[_founder_key(e)] < max_per_founder]
        if not elig:
            elig = pool
        t_sz = min(3, len(elig))
        cands = [elig[rng.randrange(len(elig))] for _ in range(t_sz)]
        winner = max(cands, key=lambda e: (e["quality_q"], int(e["confirmed"]), e["swap_both"], -pool.index(e)))
        selected.append(winner)
        founder_counts[_founder_key(winner)] += 1

    return selected


def select_multiseed_confirmation_candidates(
    archive: dict[str, Any],
    *,
    target_seeds: tuple[int, ...],
    max_promote: int = 2,
) -> list[dict[str, Any]]:
    """Select promising partial-seed niche leaders needing remaining seeds for comparable multi-seed evidence."""
    req = [int(s) for s in target_seeds]
    if len(req) < 2:
        return []
    out: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for nname in ("overall", "retrieval", "fast", "compact_state"):
        for e in (archive.get("niches") or {}).get(nname, ()):
            ch = e["canonical_hash"]
            if ch in seen_h:
                continue
            missing = [s for s in req if s not in set(e["seeds"])]
            if missing:
                seen_h.add(ch)
                out.append({
                    "entry": e,
                    "missing_seeds": missing,
                    "niche": nname,
                })
                if len(out) >= max_promote:
                    return out
    return out


# ---------------------------------------------------------------------------
# Lightweight Empirical Markov Op Prior (Fit Strictly on Measured Winners!)
# ---------------------------------------------------------------------------
def fit_markov_op_prior(archive: dict[str, Any]) -> dict[str, Any]:
    """Fit an empirical primitive-op & op-pair transition prior strictly from measured top winners."""
    entries = list(archive.get("entries") or [])
    if len(entries) < 4:
        return {"active": False, "op_weights": {}, "pair_weights": {}}
    top_n = max(3, len(entries) // 2)
    top = entries[:top_n]
    op_cnt: Counter[str] = Counter()
    pair_cnt: Counter[tuple[str, str]] = Counter()
    for e in top:
        g = expand_all_components(e["graph"])
        w = max(0.05, float(e["quality_q"]) + 0.1)
        for nd in g.nodes:
            if nd.op in ALL_MUTABLE_OPS:
                op_cnt[nd.op] += w
        for ed in g.edges:
            op_u = g.nodes[ed.src].op
            op_v = g.nodes[ed.dst].op
            if op_u in ALL_MUTABLE_OPS and op_v in ALL_MUTABLE_OPS:
                pair_cnt[(op_u, op_v)] += w
    return {
        "active": bool(op_cnt),
        "n_top": top_n,
        "op_weights": dict(op_cnt),
        "pair_weights": {f"{u}->{v}": round(float(c), 4) for (u, v), c in pair_cnt.most_common(32)},
    }


def _weighted_choice(rng: random.Random, items: tuple[str, ...], weights: dict[str, float] | None = None, blend_uniform: float = 0.5) -> str:
    if not weights:
        return rng.choice(items)
    if rng.random() < blend_uniform:
        return rng.choice(items)
    ws = [float(weights.get(it, 0.05)) + 0.05 for it in items]
    tot = sum(ws)
    r = rng.random() * tot
    acc = 0.0
    for it, w in zip(items, ws):
        acc += w
        if r <= acc:
            return it
    return items[-1]


# ---------------------------------------------------------------------------
# Open Primitive Scratch Generator (Arity-Safe & Guaranteed Live reg_read!)
# ---------------------------------------------------------------------------
def sample_primitive_scratch_graph(
    rng: random.Random,
    *,
    dim: int = 64,
    policy: CampaignPolicy | None = None,
    markov_prior: dict[str, Any] | None = None,
) -> EverEvoGraph:
    """Build a fresh, valid, arity-safe primitive graph with delayed recurrence and live internal `reg_read`.

    Strictly honors `EXECUTABLE_MAX_ARITY_V1` on every node (e.g., `bilinear`/`safe_div`/`dot_proj`
    ALWAYS receive EXACTLY 2 inputs where one input carries `reg_read`, NEVER discarding the register!).
    """
    pol = policy or CampaignPolicy()
    op_w = (markov_prior or {}).get("op_weights") if (markov_prior or {}).get("active") else None
    all_ops = ("gated_add", "convex_lerp", "tanh", "silu", "bilinear", "einstein", "mul", "complex_mul", "min", "max", "cos", "dot_proj", "safe_div", "sub")

    for _ in range(24):
        op_a = _weighted_choice(rng, all_ops, op_w, blend_uniform=0.5)
        op_b = _weighted_choice(rng, VARIADIC_OPS, op_w, blend_uniform=0.5)
        op_pre = rng.choice(("silu", "tanh", "add", "linear", "rmsnorm"))
        bnd_a = rng.choice(BOUNDS_POOL)
        bnd_b = rng.choice(("rmsnorm", "tanh_clamp"))
        init_a = rng.choice(INIT_POOL)
        delay_fb = rng.choice((1, 2))
        extra_post = rng.random() < 0.45

        # Node layout:
        #   0: input
        #   1: pre-read fusion node (variadic `op_pre`: takes token 0 + delayed feedback from recurrent state!)
        #   2: internal `reg_read` (takes pre-read 1 -> reads external BSP store!)
        #   3: core recurrent/interaction node `op_a` (strictly arity-matched to `EXECUTABLE_MAX_ARITY_V1[op_a]`!)
        #   4: readout/recurrent accumulator `op_b` (variadic! carries delayed self/cross feedback when `op_a` is exact-binary!)
        #   [optional 5: extra nonlinearity]
        #   last: output
        nodes: list[GraphNodeV1] = [
            GraphNodeV1(dim=dim, op="input", bound="none", init_mode="zeros"),
            GraphNodeV1(dim=dim, op=op_pre, bound="rmsnorm", init_mode="zeros"),
            GraphNodeV1(dim=dim, op="reg_read", bound="rmsnorm", init_mode="zeros", use_pub_bus=True),
            GraphNodeV1(dim=dim, op=op_a, bound=bnd_a, init_mode=init_a),
            GraphNodeV1(dim=dim, op=op_b, bound=bnd_b, init_mode=rng.choice(("zeros", "rand_small"))),
        ]
        edges: list[GraphEdgeV1] = [
            GraphEdgeV1(0, 1, 0, rng.choice(("linear", "direct")), 0),
            GraphEdgeV1(1, 2, 0, "linear", 0),
        ]

        max_ar_a = EXECUTABLE_MAX_ARITY_V1.get(op_a)
        if max_ar_a == 2:
            # EXACT 2 inputs to binary op (`bilinear` / `safe_div` / `dot_proj`):
            #   port 0: pre-read hidden (node 1, which receives delayed feedback from node 4!)
            #   port 1: internal reg_read (node 2) -> GUARANTEED consumed, ZERO dropped inputs!
            edges.append(GraphEdgeV1(1, 3, 0, rng.choice(("direct", "linear")), 0))
            edges.append(GraphEdgeV1(2, 3, 0, rng.choice(("direct", "linear")), 1))
            # Feedback cycle closes through node 4 -> node 1 (and optional self-loop on variadic node 4)
            edges.append(GraphEdgeV1(3, 4, 0, rng.choice(("direct", "linear")), 0))
            edges.append(GraphEdgeV1(4, 1, delay_fb, "linear", 0))
            if rng.random() < 0.5:
                edges.append(GraphEdgeV1(4, 4, 1, rng.choice(("direct", "scale")), 0))
        elif max_ar_a == 3:
            # EXACT 3 inputs to ternary op (`gated_add` / `convex_lerp`):
            #   port 0: pre-read hidden (node 1)
            #   port 1: internal reg_read (node 2)
            #   port 2: delayed self-state (node 3, d=delay_fb)
            edges.append(GraphEdgeV1(1, 3, 0, "linear", 0))
            edges.append(GraphEdgeV1(2, 3, 0, "direct", 1))
            edges.append(GraphEdgeV1(3, 3, delay_fb, rng.choice(("direct", "linear")), 2))
            edges.append(GraphEdgeV1(3, 1, 1, "linear", 0))
            edges.append(GraphEdgeV1(3, 4, 0, "linear", 0))
        elif op_a == "sub":
            edges.append(GraphEdgeV1(1, 3, 0, "direct", 0))
            edges.append(GraphEdgeV1(2, 3, 0, "linear", 1))
            edges.append(GraphEdgeV1(3, 3, delay_fb, "scale", 1))
            edges.append(GraphEdgeV1(3, 1, 1, "linear", 0))
            edges.append(GraphEdgeV1(3, 4, 0, "linear", 0))
        else:
            # Variadic op: freely combines input, reg_read, and delayed self-feedback!
            edges.append(GraphEdgeV1(1, 3, 0, "linear", 0))
            edges.append(GraphEdgeV1(2, 3, 0, "direct", 0))
            edges.append(GraphEdgeV1(3, 3, delay_fb, rng.choice(("direct", "scale", "linear")), 0))
            edges.append(GraphEdgeV1(3, 1, 1, "linear", 0))
            edges.append(GraphEdgeV1(3, 4, 0, "linear", 0))

        last_h = 4
        if extra_post:
            op_c = rng.choice(("tanh", "silu", "cos", "abs", "rmsnorm"))
            nodes.append(GraphNodeV1(dim=dim, op=op_c, bound="rmsnorm", init_mode="zeros"))
            edges.append(GraphEdgeV1(4, 5, 0, rng.choice(("direct", "linear")), 0))
            if rng.random() < 0.5:
                edges.append(GraphEdgeV1(2, 5, 0, "linear", 0))
            last_h = 5

        out_idx = len(nodes)
        nodes.append(GraphNodeV1(dim=dim, op="output", bound="rmsnorm", init_mode="zeros"))
        edges.append(GraphEdgeV1(last_h, out_idx, 0, "direct", 0))
        if rng.random() < 0.4:
            edges.append(GraphEdgeV1(2, out_idx, 0, "linear", 0))

        g = EverEvoGraph(
            nodes=tuple(nodes),
            edges=tuple(edges),
            name=f"prim_{op_pre}_{op_a}_{op_b}_d{delay_fb}",
            root_founders=(f"prim_{op_a}_{op_b}_{bnd_a}_{delay_fb}",),
            metadata={"strategy": "primitive_scratch", "core_op": op_a, "markov_guided": bool(op_w)},
        )
        if verify_graph_v1(g, pol)["valid"]:
            return g

    # Safe fallback (always valid!)
    return make_internal_register_recurrent_host("gru_internal_reg", dim=dim)


# ---------------------------------------------------------------------------
# Rich Compositional & Structural Mutation Operators (8+ Arity-Safe Mutations!)
# ---------------------------------------------------------------------------
def _incoming_count(edges: list[GraphEdgeV1], dst: int) -> int:
    return sum(1 for e in edges if e.dst == dst)


def mutate_graph_v1(
    parent: EverEvoGraph,
    rng: random.Random,
    *,
    policy: CampaignPolicy | None = None,
    eligible_blueprints: list[BlueprintSpec] | None = None,
    dim: int = 64,
    markov_prior: dict[str, Any] | None = None,
) -> tuple[EverEvoGraph, str]:
    """Apply a genuine, arity-safe structural/parametric mutation to `parent`, returning `(child, op_label)`."""
    pol = policy or CampaignPolicy()
    op_w = (markov_prior or {}).get("op_weights") if (markov_prior or {}).get("active") else None

    mut_choices = [
        "mutate_op",
        "mutate_delay",
        "mutate_bound_init",
        "insert_primitive_node",
        "add_edge",
        "rewire_edge",
        "duplicate_node",
        "expand_and_mutate",
        "insert_library_bp",
        "bypass_node",
    ]
    rng.shuffle(mut_choices)

    for mkind in mut_choices:
        for _try in range(4):
            try:
                cand: EverEvoGraph | None = None
                nodes = list(parent.nodes)
                edges = list(parent.edges)
                N = len(nodes)
                internal_idxs = [i for i in range(1, N - 1)]
                prim_idxs = [i for i in internal_idxs if nodes[i].op not in ("component", "reg_read", "vreg_read")]
                comp_idxs = [i for i in internal_idxs if nodes[i].op == "component"]

                if mkind == "mutate_op" and prim_idxs:
                    idx = rng.choice(prim_idxs)
                    n_in = _incoming_count(edges, idx)
                    # Choose an op whose max arity >= n_in so ZERO edges are silently dropped!
                    valid_ops = [
                        op for op in ALL_MUTABLE_OPS
                        if op != nodes[idx].op and (EXECUTABLE_MAX_ARITY_V1.get(op, 99) >= n_in)
                    ]
                    if not valid_ops:
                        continue
                    new_op = _weighted_choice(rng, tuple(valid_ops), op_w, blend_uniform=0.5)
                    mp = max_port_for_op_v1(new_op)
                    new_edges = []
                    port_c = 0
                    for e in edges:
                        if e.dst == idx:
                            p = min(mp, port_c) if mp > 0 else 0
                            port_c += 1
                            new_edges.append(GraphEdgeV1(e.src, e.dst, e.delay, e.etype, p))
                        else:
                            new_edges.append(e)
                    nodes[idx] = GraphNodeV1(
                        dim=nodes[idx].dim, op=new_op, bound=nodes[idx].bound,
                        init_mode=nodes[idx].init_mode,
                    )
                    cand = EverEvoGraph(
                        nodes=tuple(nodes), edges=tuple(new_edges),
                        name=f"{parent.name}_mop{idx}_{new_op}",
                        parent_ids=(parent.canonical_hash,),
                        root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                        metadata={**parent.metadata, "mutation": f"mutate_op:{new_op}"},
                    )

                elif mkind == "mutate_delay":
                    del_e = [ei for ei, e in enumerate(edges) if e.delay >= 1]
                    if not del_e:
                        continue
                    ei = rng.choice(del_e)
                    old_e = edges[ei]
                    new_d = rng.choice([d for d in (1, 2, 3, 4) if d != old_e.delay])
                    edges[ei] = GraphEdgeV1(old_e.src, old_e.dst, new_d, old_e.etype, old_e.port)
                    cand = EverEvoGraph(
                        nodes=tuple(nodes), edges=tuple(edges),
                        name=f"{parent.name}_mdel{ei}_d{new_d}",
                        parent_ids=(parent.canonical_hash,),
                        root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                        metadata={**parent.metadata, "mutation": f"mutate_delay:d{new_d}"},
                    )

                elif mkind == "mutate_bound_init" and prim_idxs:
                    idx = rng.choice(prim_idxs)
                    nd = nodes[idx]
                    new_b = rng.choice(BOUNDS_POOL)
                    new_im = rng.choice(INIT_POOL)
                    if new_b == nd.bound and new_im == nd.init_mode:
                        new_b = "tanh_clamp" if nd.bound != "tanh_clamp" else "rmsnorm"
                    nodes[idx] = GraphNodeV1(dim=nd.dim, op=nd.op, bound=new_b, init_mode=new_im)
                    cand = EverEvoGraph(
                        nodes=tuple(nodes), edges=tuple(edges),
                        name=f"{parent.name}_mbi{idx}_{new_b}_{new_im}",
                        parent_ids=(parent.canonical_hash,),
                        root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                        metadata={**parent.metadata, "mutation": f"mutate_bound_init:{new_b}:{new_im}"},
                    )

                elif mkind == "insert_primitive_node" and len(edges) >= 2:
                    # Split a zero-delay edge u -> v into u -> new_node -> v (strictly arity-preserving on v!)
                    z_edges = [ei for ei, e in enumerate(edges) if e.delay == 0 and e.src != e.dst]
                    if not z_edges:
                        continue
                    ei = rng.choice(z_edges)
                    oe = edges[ei]
                    new_op = _weighted_choice(rng, VARIADIC_OPS + ("gated_add", "convex_lerp"), op_w, blend_uniform=0.5)
                    new_idx = N - 1  # insert right before output node
                    new_nd = GraphNodeV1(dim=nodes[oe.dst].dim, op=new_op, bound=rng.choice(BOUNDS_POOL), init_mode=rng.choice(("zeros", "rand_small")))
                    out_nd = nodes[-1]
                    nodes = nodes[:-1] + [new_nd, out_nd]
                    remapped: list[GraphEdgeV1] = []
                    for j, e in enumerate(edges):
                        s = (e.src + 1) if e.src == N - 1 else e.src
                        t = (e.dst + 1) if e.dst == N - 1 else e.dst
                        if j == ei:
                            remapped.append(GraphEdgeV1(s, new_idx, 0, e.etype, 0))
                            remapped.append(GraphEdgeV1(new_idx, t, 0, rng.choice(("direct", "linear")), e.port))
                        else:
                            remapped.append(GraphEdgeV1(s, t, e.delay, e.etype, e.port))
                    # Optional delayed self-loop on the newly inserted node!
                    if rng.random() < 0.5:
                        p_self = 1 if new_op in TERNARY_EXACT_OPS else 0
                        remapped.append(GraphEdgeV1(new_idx, new_idx, rng.choice((1, 2)), rng.choice(("direct", "scale")), p_self))
                    cand = EverEvoGraph(
                        nodes=tuple(nodes), edges=tuple(remapped),
                        name=f"{parent.name}_ins_{new_op}",
                        parent_ids=(parent.canonical_hash,),
                        root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                        metadata={**parent.metadata, "mutation": f"insert_primitive:{new_op}"},
                    )

                elif mkind == "add_edge" and internal_idxs:
                    src = rng.choice(internal_idxs)
                    # Only target variadic or under-arity nodes (NEVER overflow binary/ternary arity!)
                    valid_dsts = [
                        d for d in range(1, N)
                        if nodes[d].op != "component"
                        and (_incoming_count(edges, d) < EXECUTABLE_MAX_ARITY_V1.get(nodes[d].op, 99))
                    ]
                    if not valid_dsts:
                        continue
                    dst = rng.choice(valid_dsts)
                    delay = rng.choice((1, 2)) if src >= dst else rng.choice((0, 1, 2))
                    if delay == 0 and src == dst:
                        delay = 1
                    et = rng.choice(ETYPES_POOL)
                    mp = max_port_for_op_v1(nodes[dst].op)
                    pt = min(mp, _incoming_count(edges, dst)) if mp > 0 else 0
                    if any(e.src == src and e.dst == dst and e.delay == delay and e.port == pt for e in edges):
                        continue
                    edges.append(GraphEdgeV1(src, dst, delay, et, pt))
                    cand = EverEvoGraph(
                        nodes=tuple(nodes), edges=tuple(edges),
                        name=f"{parent.name}_ae_{src}_{dst}_d{delay}",
                        parent_ids=(parent.canonical_hash,),
                        root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                        metadata={**parent.metadata, "mutation": f"add_edge:{src}->{dst}:d{delay}"},
                    )

                elif mkind == "rewire_edge" and edges:
                    ei = rng.randrange(len(edges))
                    oe = edges[ei]
                    new_et = rng.choice([et for et in ETYPES_POOL if et != oe.etype])
                    cand = rewire_edge(parent, ei, new_etype=new_et)

                elif mkind == "duplicate_node" and internal_idxs:
                    # Pick among internal non-register nodes (avoid fixed node 1!)
                    dup_cands = [i for i in internal_idxs if nodes[i].op != "reg_read"]
                    if not dup_cands:
                        continue
                    idx = rng.choice(dup_cands)
                    # Ensure target outputs of idx are variadic so duplicating doesn't exceed binary arity!
                    if any(EXECUTABLE_MAX_ARITY_V1.get(nodes[e.dst].op, 99) <= _incoming_count(edges, e.dst) for e in edges if e.src == idx):
                        continue
                    cand = duplicate_component(parent, idx)

                elif mkind == "expand_and_mutate" and comp_idxs:
                    cidx = rng.choice(comp_idxs)
                    exp_g, _ = expand_component(parent, cidx)
                    # Now mutate one inner primitive inside the expanded graph!
                    cand, sub_lbl = mutate_graph_v1(
                        exp_g, rng, policy=pol, eligible_blueprints=None, dim=dim, markov_prior=markov_prior
                    )
                    if cand.canonical_hash != parent.canonical_hash:
                        return cand, f"expand_and_{sub_lbl}"
                    continue

                elif mkind == "insert_library_bp" and eligible_blueprints and len(internal_idxs) >= 2:
                    bp = rng.choice(eligible_blueprints)
                    # Attach between a valid internal source and a variadic target node!
                    var_dsts = [
                        d for d in range(2, N)
                        if nodes[d].op not in ("component", "reg_read")
                        and (_incoming_count(edges, d) < EXECUTABLE_MAX_ARITY_V1.get(nodes[d].op, 99))
                    ]
                    if not var_dsts:
                        continue
                    a_dst = rng.choice(var_dsts)
                    a_src = rng.choice([s for s in range(0, a_dst) if nodes[s].op != "output"])
                    cand = insert_component(parent, bp, attach_src=a_src, attach_dst=a_dst, as_composite=True)

                elif mkind == "bypass_node" and len(prim_idxs) >= 3:
                    idx = rng.choice(prim_idxs)
                    cand = bypass_component(parent, idx)

                if cand is not None and cand.canonical_hash != parent.canonical_hash:
                    if verify_graph_v1(cand, pol)["valid"]:
                        return cand, mkind
            except Exception:
                continue

    # Guaranteed valid fallback perturbation (vary delay or etype cleanly)
    return sample_primitive_scratch_graph(rng, dim=dim, policy=pol, markov_prior=markov_prior), "fallback_primitive"


# ---------------------------------------------------------------------------
# Unrelated-Parent Subgraph Crossover (Grafts Connected Subgraph from B -> A!)
# ---------------------------------------------------------------------------
def crossover_unrelated_parents(
    parent_a: EverEvoGraph,
    parent_b: EverEvoGraph,
    rng: random.Random,
    *,
    policy: CampaignPolicy | None = None,
    dim: int = 64,
) -> EverEvoGraph | None:
    """Extract a connected 1–3 node internal subgraph (or component) from `parent_b` and graft into `parent_a`."""
    pol = policy or CampaignPolicy()
    exp_b = expand_all_components(parent_b)
    b_internal = [
        i for i in range(1, len(exp_b.nodes) - 1)
        if exp_b.nodes[i].op not in ("reg_read", "vreg_read", "input", "output")
    ]
    if not b_internal:
        return None

    # Build undirected adjacency of B's internal non-register nodes to extract a connected 1..3-node motif!
    undir: dict[int, set[int]] = defaultdict(set)
    for e in exp_b.edges:
        if e.src in b_internal and e.dst in b_internal and e.src != e.dst:
            undir[e.src].add(e.dst)
            undir[e.dst].add(e.src)

    for _ in range(12):
        seed_u = rng.choice(b_internal)
        subset = [seed_u]
        target_sz = rng.choice((1, 2, 3))
        while len(subset) < target_sz:
            frontier = [w for u in subset for w in sorted(undir.get(u, ())) if w not in subset]
            if not frontier:
                break
            subset.append(rng.choice(frontier))
        subset = sorted(subset)
        idx_map = {old: new for new, old in enumerate(subset)}
        sub_nodes = [
            {
                "dim": int(dim),
                "op": exp_b.nodes[u].op,
                "bound": exp_b.nodes[u].bound,
                "init_mode": exp_b.nodes[u].init_mode,
            }
            for u in subset
        ]
        sub_edges = [
            {
                "src": idx_map[e.src],
                "dst": idx_map[e.dst],
                "delay": int(e.delay),
                "etype": str(e.etype),
                "port": int(e.port),
            }
            for e in exp_b.edges
            if e.src in idx_map and e.dst in idx_map
        ]
        # Ensure clean entry (0) -> exit (last) path inside grafted subgraph
        if len(sub_nodes) >= 2 and not any(e["src"] == 0 and e["dst"] == len(sub_nodes) - 1 for e in sub_edges):
            ex_op = sub_nodes[-1]["op"]
            if sum(1 for e in sub_edges if e["dst"] == len(sub_nodes) - 1) < EXECUTABLE_MAX_ARITY_V1.get(ex_op, 99):
                sub_edges.append({"src": 0, "dst": len(sub_nodes) - 1, "delay": 0, "etype": "linear", "port": 0})
        # Check entry node arity can accept 1 external incoming edge!
        entry_op = sub_nodes[0]["op"]
        if sum(1 for e in sub_edges if e["dst"] == 0) + 1 > EXECUTABLE_MAX_ARITY_V1.get(entry_op, 99):
            continue

        donor_bp = BlueprintSpec(
            blueprint_id=f"bp_xover_{parent_b.canonical_hash[:8]}_{'_'.join(str(x) for x in subset)}",
            version=1,
            name=f"Crossover Subgraph ({parent_b.canonical_hash[:8]})",
            kind="subgraph",
            input_ports=[PortSpec("x_in", dim, "activation")],
            output_ports=[PortSpec("h_out", dim, "activation")],
            shape_rules={"conversion": "linear_proj"},
            delay_semantics={"max_internal_delay": max([e["delay"] for e in sub_edges], default=0)},
            init_policy="zeros",
            permitted_mutations=[],
            constituent_graph={
                "entry_nodes": [0],
                "exit_node": len(sub_nodes) - 1,
                "nodes": sub_nodes,
                "edges": sub_edges,
            },
            parentage={"source_arch_ids": [parent_b.canonical_hash], "parent_blueprints": [], "weights_inherited": False},
            evidence_ids=[],
            cost={},
            validation_status="experimental",
            approximation_note="crossover_subgraph_graft",
        )

        # Graft into a variadic destination in parent_a!
        a_nodes = list(parent_a.nodes)
        a_edges = list(parent_a.edges)
        var_dsts = [
            d for d in range(2, len(a_nodes))
            if a_nodes[d].op not in ("component", "reg_read")
            and (_incoming_count(a_edges, d) < EXECUTABLE_MAX_ARITY_V1.get(a_nodes[d].op, 99))
        ]
        if not var_dsts:
            continue
        a_dst = rng.choice(var_dsts)
        a_src = rng.choice([s for s in range(0, a_dst) if a_nodes[s].op != "output"])
        try:
            grafted = insert_component(parent_a, donor_bp, attach_src=a_src, attach_dst=a_dst, as_composite=True)
            child = EverEvoGraph(
                nodes=grafted.nodes,
                edges=grafted.edges,
                name=f"xover_{parent_a.canonical_hash[:6]}x{parent_b.canonical_hash[:6]}",
                parent_ids=(parent_a.canonical_hash, parent_b.canonical_hash),
                root_founders=tuple(sorted(set(parent_a.root_founders or (parent_a.canonical_hash[:12],)) | set(parent_b.root_founders or (parent_b.canonical_hash[:12],)))),
                metadata={"strategy": "unrelated_crossover", "donor_a": parent_a.canonical_hash, "donor_b": parent_b.canonical_hash},
            )
            if child.canonical_hash != parent_a.canonical_hash and child.canonical_hash != parent_b.canonical_hash:
                if verify_graph_v1(child, pol)["valid"]:
                    return child
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Main Population Proposal Generator (Genuine Evolution + Independent Exploration!)
# ---------------------------------------------------------------------------
def build_evolution_proposals(
    store: EverEvoStore,
    rng: random.Random,
    *,
    dim: int = 64,
    n_proposals: int = 4,
    policy: CampaignPolicy | None = None,
    avoid_hashes: set[str] | None = None,
    host_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate a genuinely evolving, deduplicated mix of proposals for one round.

    Mixes:
      1. `primitive_scratch`: independent open exploration (always protected, independent of researcher!).
      2. `measured_parent_mutation` / `structural_mutation`: mutating performance-selected measured winners
         (or diverse hosts when the archive is cold), using 8+ arity-safe structural operators!
      3. `unrelated_crossover`: grafting subgraphs across distinct founder families when >= 2 parents exist!
      4. `component_composition`: composing ONLY eligible library blueprints (`established`, `validated`,
         `observed` — NEVER unvalidated `experimental`!) into measured winners or diverse hosts!
    """
    pol = policy or CampaignPolicy()
    archive = build_measured_population_archive(store, policy=pol)
    markov_prior = fit_markov_op_prior(archive) if pol.enable_markov_prior else {"active": False}
    parents = select_parents_with_ancestry_cap(
        archive, rng, k=max(4, n_proposals * 2), max_founder_share=pol.max_founder_share
    )

    # Eligible reusable blueprints: established + validated + observed (strictly excludes unvalidated experimental!)
    lib_rows = store.list_blueprints(statuses=ELIGIBLE_LIBRARY_STATUSES, include_fixtures=False)
    eligible_bps = [
        BlueprintSpec.from_dict(b["spec"])
        for b in lib_rows
        if b["kind"] in ("subgraph", "cell")
    ]
    if not eligible_bps:
        eligible_bps = [
            b for b in build_seed_blueprint_library(dim=dim)
            if b.kind in ("subgraph", "cell") and b.validation_status in ELIGIBLE_LIBRARY_STATUSES
        ]

    seen_hashes: set[str] = set(avoid_hashes or ())
    proposals: list[dict[str, Any]] = []

    def _try_add(prop: dict[str, Any]) -> bool:
        g: EverEvoGraph = prop["graph"]
        if g.canonical_hash in seen_hashes:
            return False
        if not verify_graph_v1(g, pol)["valid"]:
            return False
        seen_hashes.add(g.canonical_hash)
        proposals.append(prop)
        return True

    # Slot 0: ALWAYS keep at least one pure independent primitive-scratch exploration route!
    for _ in range(8):
        pg = sample_primitive_scratch_graph(rng, dim=dim, policy=pol, markov_prior=markov_prior)
        if _try_add({
            "strategy": "primitive_scratch",
            "bucket": "exploration",
            "host_id": "primitive_scratch",
            "parent_hashes": [],
            "graph": pg,
        }):
            break

    # Remaining slots: measured-parent evolution, unrelated crossover, component composition, & structural mutations!
    slot_i = 0
    guard = 0
    while len(proposals) < n_proposals and guard < n_proposals * 12:
        guard += 1
        slot_i += 1
        # Choose strategy dynamically based on archive state
        if parents and (slot_i % 3 == 1):
            # Performance-selected measured parent mutation!
            par_entry = parents[(slot_i - 1) % len(parents)]
            par_g = par_entry["graph"]
            child_g, mut_op = mutate_graph_v1(
                par_g, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
            )
            _try_add({
                "strategy": "structural_mutation",
                "bucket": "evolution",
                "host_id": par_entry["host_id"],
                "parent_hashes": [par_entry["canonical_hash"]],
                "mutation_op": mut_op,
                "graph": child_g,
            })
        elif len(parents) >= 2 and (slot_i % 3 == 2):
            # Unrelated-parent crossover across distinct founder lineages!
            par_a = parents[0]
            rf_a = set(par_a["root_founders"])
            unrel = [p for p in parents[1:] if not (set(p["root_founders"]) & rf_a)]
            par_b = rng.choice(unrel) if unrel else parents[min(1, len(parents) - 1)]
            xg = crossover_unrelated_parents(par_a["graph"], par_b["graph"], rng, policy=pol, dim=dim)
            if xg is not None:
                _try_add({
                    "strategy": "unrelated_crossover",
                    "bucket": "evolution",
                    "host_id": par_a["host_id"],
                    "parent_hashes": [par_a["canonical_hash"], par_b["canonical_hash"]],
                    "graph": xg,
                })
                continue
            # Fallback to measured parent mutation
            child_g, mut_op = mutate_graph_v1(
                par_a["graph"], rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
            )
            _try_add({
                "strategy": "structural_mutation",
                "bucket": "evolution",
                "host_id": par_a["host_id"],
                "parent_hashes": [par_a["canonical_hash"]],
                "mutation_op": mut_op,
                "graph": child_g,
            })
        else:
            # Cold-start or diversity slot: vary host (seeded by RNG + host_offset!), compose eligible blueprint OR mutate structurally!
            h_id = AVAILABLE_INTERNAL_HOSTS_V1[(host_offset + rng.randrange(len(AVAILABLE_INTERNAL_HOSTS_V1))) % len(AVAILABLE_INTERNAL_HOSTS_V1)]
            base_g = parents[rng.randrange(len(parents))]["graph"] if (parents and rng.random() < 0.6) else make_internal_register_recurrent_host(h_id, dim=dim)
            if rng.random() < 0.5 and eligible_bps:
                bp = rng.choice(eligible_bps)
                # Pick a valid internal variadic target site!
                a_dst = 4 if len(base_g.nodes) > 4 and base_g.nodes[4].op not in ("component", "reg_read") else (len(base_g.nodes) - 1)
                a_src = rng.choice([0, 1])
                cand = insert_component(base_g, bp, attach_src=a_src, attach_dst=a_dst, as_composite=True)
                # Optionally chain one lightweight structural mutation so repeated calls stay diverse!
                if cand.canonical_hash in seen_hashes:
                    cand, _ = mutate_graph_v1(cand, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior)
                _try_add({
                    "strategy": "component_composition",
                    "bucket": "evolution" if parents else "exploration",
                    "host_id": h_id,
                    "parent_hashes": [base_g.canonical_hash],
                    "blueprint_id": bp.blueprint_id,
                    "graph": cand,
                })
            else:
                child_g, mut_op = mutate_graph_v1(
                    base_g, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
                )
                _try_add({
                    "strategy": "structural_mutation",
                    "bucket": "evolution" if parents else "exploration",
                    "host_id": h_id,
                    "parent_hashes": [base_g.canonical_hash],
                    "mutation_op": mut_op,
                    "graph": child_g,
                })

    return proposals[:n_proposals]
