"""Deterministic connected subgraph / motif miner, ancestry tracer, and confounder auditor.

Operates strictly on actual saved graph structures (`genome.nodes`, `genome.edges` — NEVER abbreviated
display diagrams) in `EverEvoStore`, strictly excluding sealed holdouts and synthetic fixtures.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import itertools
import math
import statistics
from typing import Any

from ever_evo.config import LEGACY_QUARANTINED_PROTOCOL_VERSION, canonical_sha256, protocol_fingerprint_from_dict
from ever_evo.db import EverEvoStore
from ever_evo.graph_ir import EverEvoGraph, expand_all_components


def _canonical_subgraph_signature(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    subset: tuple[int, ...],
) -> tuple[str, dict[str, Any]]:
    """Compute a vertex-relabeling-invariant canonical signature for a connected induced subgraph."""
    k = len(subset)
    sub_set = set(subset)
    sub_edges = [e for e in edges if int(e["src"]) in sub_set and int(e["dst"]) in sub_set]

    best_key: tuple | None = None
    best_perm: tuple[int, ...] = subset
    for perm in itertools.permutations(subset):
        idx_map = {orig: i for i, orig in enumerate(perm)}
        nd_sig = tuple(
            (str(nodes[orig].get("op", "?")), str(nodes[orig].get("bound", "none")))
            for orig in perm
        )
        ed_sig = tuple(sorted(
            (
                idx_map[int(e["src"])],
                idx_map[int(e["dst"])],
                int(e.get("delay", 0)),
                str(e.get("etype", "direct")),
                int(e.get("port", 0)),
            )
            for e in sub_edges
        ))
        cand_key = (nd_sig, ed_sig)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_perm = perm

    assert best_key is not None
    nd_sig, ed_sig = best_key
    has_delay = any(ed[2] >= 1 for ed in ed_sig)
    has_self_loop = any(ed[0] == ed[1] and ed[2] >= 1 for ed in ed_sig)
    # Check 2-node/3-node directed cycle within motif
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v, d, _, _ in ed_sig:
        adj[u].add(v)
    has_cycle = has_self_loop
    if not has_cycle:
        for start in range(k):
            seen: set[int] = set()
            stk = list(adj.get(start, ()))
            while stk:
                cur = stk.pop()
                if cur == start:
                    has_cycle = True
                    break
                if cur not in seen:
                    seen.add(cur)
                    stk.extend(adj.get(cur, ()))
            if has_cycle:
                break

    motif_nodes = [{"idx": i, "op": op, "bound": bnd} for i, (op, bnd) in enumerate(nd_sig)]
    motif_edges = [
        {"src": u, "dst": v, "delay": d, "etype": et, "port": pt}
        for u, v, d, et, pt in ed_sig
    ]
    label_parts = [f"n{i}:{op}" + (f"[{bnd}]" if bnd != "none" else "") for i, (op, bnd) in enumerate(nd_sig)]
    edge_parts = [f"n{u}->n{v}(d={d},p={pt},{et})" for u, v, d, et, pt in ed_sig]
    readable = " | ".join(label_parts) + " :: " + ", ".join(edge_parts)
    sig_hash = canonical_sha256({"nodes": motif_nodes, "edges": motif_edges})[:12]
    motif_id = f"MOTIF_{k}N_{sig_hash}"
    meta = {
        "motif_id": motif_id,
        "size": k,
        "nodes": motif_nodes,
        "edges": motif_edges,
        "has_delay": has_delay,
        "has_self_loop": has_self_loop,
        "has_cycle": has_cycle,
        "readable": readable,
        "ops": sorted({op for op, _ in nd_sig}),
        "orig_node_indices": list(best_perm),
    }
    return motif_id, meta


def extract_connected_motifs(
    genome: dict[str, Any],
    sizes: tuple[int, ...] = (2,),
    exclude_io: bool = True,
) -> dict[str, dict[str, Any]]:
    """Extract all connected induced subgraphs of given node sizes from a saved graph genome.

    If the genome contains composite `component` nodes (Ever_Evo graphs), expands them deterministically
    first so motifs inside composite cells and newly composed architectures are mined accurately.
    """
    nodes = genome.get("nodes") or []
    edges = genome.get("edges") or []
    if not nodes or not edges:
        return {}
    if any(str(nd.get("op", "")) == "component" for nd in nodes):
        try:
            exp_g = expand_all_components(EverEvoGraph.from_dict(genome))
            nodes = [n.to_dict() for n in exp_g.nodes]
            edges = [e.to_dict() for e in exp_g.edges]
        except Exception:
            pass
    n = len(nodes)
    valid_idxs = [
        i for i in range(n)
        if (not exclude_io) or (str(nodes[i].get("op")) not in ("input", "output"))
    ]
    undir: dict[int, set[int]] = defaultdict(set)
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        if u in valid_idxs and v in valid_idxs and u != v:
            undir[u].add(v)
            undir[v].add(u)

    found: dict[str, dict[str, Any]] = {}
    if 2 in sizes:
        seen_pairs: set[tuple[int, int]] = set()
        for u in valid_idxs:
            for v in undir.get(u, ()):
                pair = (u, v) if u < v else (v, u)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                mid, meta = _canonical_subgraph_signature(nodes, edges, pair)
                if mid not in found:
                    found[mid] = meta

    if 3 in sizes:
        seen_triples: set[tuple[int, int, int]] = set()
        for u in valid_idxs:
            nbrs = sorted(undir.get(u, ()))
            # Triangles & wedges centered on u
            for i in range(len(nbrs)):
                for j in range(i + 1, len(nbrs)):
                    tri = tuple(sorted((u, nbrs[i], nbrs[j])))
                    if tri not in seen_triples:
                        seen_triples.add(tri)
                        mid, meta = _canonical_subgraph_signature(nodes, edges, tri)
                        if mid not in found:
                            found[mid] = meta
            # 3-paths u - v - w
            for v in nbrs:
                for w in undir.get(v, ()):
                    if w != u:
                        tri = tuple(sorted((u, v, w)))
                        if tri not in seen_triples:
                            seen_triples.add(tri)
                            mid, meta = _canonical_subgraph_signature(nodes, edges, tri)
                            if mid not in found:
                                found[mid] = meta
    return found


def _mean_stderr(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = float(statistics.mean(vals))
    if len(vals) < 2:
        return m, 0.0
    sd = float(statistics.stdev(vals))
    return m, sd / math.sqrt(len(vals))


def aggregate_dev_architectures(
    store: EverEvoStore,
    *,
    source_version: str = "evo8",
    rung: int = 2,
    req_seeds: tuple[int, ...] | None = None,
    min_seeds_ever_evo: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate complete-seed dev architectures strictly within one source_version & rung.

    Supports both historical `evo8` (default seeds `(2201, 2202)`) AND newly generated `ever_evo`
    measured results (using `quality_q` and excluding quarantined `v1_compact` rows).
    Returns `(confirmed_archs, incomplete_or_failed_archs)`. Never reads sealed holdouts or fixtures.
    """
    rows = store.query_experiments(
        source_version=source_version,
        rung=rung,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        proto = r.get("protocol") or {}
        if source_version == "ever_evo" and proto.get("eval_protocol_version") == LEGACY_QUARANTINED_PROTOCOL_VERSION:
            continue
        pf = protocol_fingerprint_from_dict(proto) if source_version == "ever_evo" else "historical"
        by_group[(str(r["arch_id"]), pf)].append(r)

    if req_seeds is None:
        eff_req_seeds: tuple[int, ...] = (2201, 2202) if source_version == "evo8" else ()
    else:
        eff_req_seeds = tuple(int(s) for s in req_seeds)
    req_set = set(eff_req_seeds)

    # For Ever_Evo: prefer multi-seed confirmed when >= 3 multi-seed archs exist within comparable protocols!
    if source_version == "ever_evo" and not req_set:
        if min_seeds_ever_evo is not None:
            eff_min_seeds = max(1, int(min_seeds_ever_evo))
        else:
            n_multi = sum(
                1 for grp in by_group.values()
                if len({int(r["seed"]) for r in grp if r["stable"]}) >= 2
                and not any(not r["stable"] for r in grp)
            )
            eff_min_seeds = 2 if n_multi >= 3 else 1
    else:
        eff_min_seeds = max(1, len(req_set))

    confirmed: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []

    for (arch_id, pf), grp in sorted(by_group.items()):
        by_seed = {int(r["seed"]): r for r in grp if (not req_set or int(r["seed"]) in req_set)}
        st = [by_seed[s] for s in sorted(by_seed) if by_seed[s]["stable"]]
        fl = [by_seed[s] for s in sorted(by_seed) if not by_seed[s]["stable"]]
        rep = st[0] if st else (fl[0] if fl else grp[0])

        def _metric_mean(key: str) -> float:
            vals = [float(r["metrics"][key]) for r in st if r["metrics"].get(key) is not None]
            return float(statistics.mean(vals)) if vals else 0.0

        def _axis_mean(ax: str) -> float:
            vals = []
            for r in st:
                m = r["metrics"]
                if isinstance(m.get("axes"), dict) and m["axes"].get(ax) is not None:
                    vals.append(float(m["axes"][ax]))
                elif m.get(ax) is not None:
                    vals.append(float(m[ax]))
            return float(statistics.mean(vals)) if vals else 0.0

        def _cost_mean(key: str) -> float:
            vals = [float(r["cost"].get(key, 0.0)) for r in st]
            return float(statistics.mean(vals)) if vals else float(rep["cost"].get(key, 0.0))

        primary = _metric_mean("raw_overall") if source_version == "evo8" else _metric_mean("quality_q")
        rec = {
            "arch_id": arch_id,
            "canonical_hash": rep["canonical_hash"],
            "protocol_fingerprint": pf,
            "source_version": source_version,
            "rung": rung,
            "exp_ids": [r["exp_id"] for r in st],
            "all_exp_ids": [r["exp_id"] for r in grp],
            "seeds_stable": [int(r["seed"]) for r in st],
            "seeds_failed": [int(r["seed"]) for r in fl],
            "abort_reasons": sorted({r["abort_reason"] for r in fl if r["abort_reason"]}),
            "origin": rep["origin"],
            "stage": rep["stage"],
            "gen": int(rep["gen"]),
            "anatomy_class": rep["anatomy_class"],
            "parent_ids": list(rep["parent_ids"]),
            "root_founders": list(rep["root_founders"]),
            "genome": rep["genome"],
            "protocol": rep["protocol"],
            "primary_score": round(primary, 6),
            "reasoning": round(_axis_mean("reasoning"), 6),
            "memory": round(_axis_mean("memory"), 6),
            "adaptability": round(_axis_mean("adaptability"), 6),
            "val_bpt": round(_metric_mean("val_bpt"), 6),
            "parameters": int(round(_cost_mean("parameters"))),
            "total_state_floats": int(round(_cost_mean("total_state_floats"))),
            "tokens_per_second": round(_cost_mean("tokens_per_second"), 2),
        }
        is_complete = (
            len(fl) == 0
            and len(rec["seeds_stable"]) >= eff_min_seeds
            and (not req_set or req_set.issubset(set(rec["seeds_stable"])))
        )
        if is_complete:
            confirmed.append(rec)
        else:
            incomplete.append(rec)

    confirmed.sort(key=lambda x: (-x["primary_score"], x["arch_id"]))
    return confirmed, incomplete


def trace_ancestry(store: EverEvoStore, arch_id: str, *, source_version: str = "evo8", max_depth: int = 64) -> dict[str, Any]:
    """Reconstruct complete ancestry DAG resolving BOTH `arch_id` AND full `canonical_hash` parent links!"""
    all_rows = store.query_experiments(source_version=source_version, include_fixtures=False, include_sealed_holdouts=False)
    by_arch: dict[str, dict[str, Any]] = {}
    by_hash: dict[str, dict[str, Any]] = {}
    for r in all_rows:
        aid = str(r["arch_id"])
        ch = str(r.get("canonical_hash") or "")
        prev = by_arch.get(aid)
        if prev is None or int(r["rung"]) > int(prev["rung"]):
            by_arch[aid] = r
        if ch:
            prev_h = by_hash.get(ch)
            if prev_h is None or int(r["rung"]) > int(prev_h["rung"]):
                by_hash[ch] = r

    root_rec = by_arch.get(arch_id) or by_hash.get(arch_id)
    if root_rec is None:
        return {"arch_id": arch_id, "found": False, "ancestors": [], "root_founders": [], "edges": []}

    root_aid = str(root_rec["arch_id"])
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(root_aid, 0)]
    ancestors: list[dict[str, Any]] = []
    lineage_edges: list[tuple[str, str]] = []
    inferred_roots: set[str] = set()

    while queue:
        cur_ref, depth = queue.pop(0)
        r = by_arch.get(cur_ref) or by_hash.get(cur_ref)
        canonical_node_id = str(r["arch_id"]) if r is not None else str(cur_ref)
        if canonical_node_id in visited or depth > max_depth:
            continue
        visited.add(canonical_node_id)
        if r is None:
            inferred_roots.add(canonical_node_id)
            ancestors.append({"arch_id": canonical_node_id, "depth": depth, "found_in_db": False})
            continue
        pids = list(r["parent_ids"])
        rf = list(r["root_founders"])
        if not pids:
            inferred_roots.add(canonical_node_id)
        for rf_id in rf:
            inferred_roots.add(rf_id)
        p_score = r["metrics"].get("raw_overall") if source_version == "evo8" else r["metrics"].get("quality_q")
        resolved_pids: list[str] = []
        for p in pids:
            p_rec = by_arch.get(str(p)) or by_hash.get(str(p))
            p_node_id = str(p_rec["arch_id"]) if p_rec is not None else str(p)
            resolved_pids.append(p_node_id)
            lineage_edges.append((p_node_id, canonical_node_id))
            if p_node_id not in visited:
                queue.append((p_node_id, depth + 1))
        ancestors.append({
            "arch_id": canonical_node_id,
            "canonical_hash": str(r.get("canonical_hash") or ""),
            "depth": depth,
            "found_in_db": True,
            "stage": r["stage"],
            "gen": int(r["gen"]),
            "origin": r["origin"],
            "rung_max": int(r["rung"]),
            "parent_ids": pids,
            "resolved_parent_arch_ids": resolved_pids,
            "root_founders": rf,
            "primary_score": p_score,
        })

    return {
        "arch_id": root_aid,
        "found": True,
        "depth_reached": max((a["depth"] for a in ancestors), default=0),
        "n_ancestors": len(ancestors),
        "root_founders": sorted(inferred_roots),
        "declared_root_founders": list(root_rec["root_founders"]),
        "edges": [{"parent": u, "child": v} for u, v in lineage_edges],
        "ancestors": ancestors,
    }


def audit_top_k_ancestry(
    store: EverEvoStore,
    *,
    source_version: str = "evo8",
    rung: int = 2,
    req_seeds: tuple[int, ...] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Audit lineage concentration among the top-K confirmed dev architectures!

    Specifically detects shared crossovers / bottleneck ancestors (e.g., Evo8's top 10 dev leaders
    all sharing gen-4 crossover `293867eb` -> gen-6 descendant `252a4327`, counting as 1 effective family).
    """
    confirmed, _ = aggregate_dev_architectures(store, source_version=source_version, rung=rung, req_seeds=req_seeds)
    top = confirmed[:top_k]
    if not top:
        return {"top_k": top_k, "count": 0, "effective_independent_lineages": 0}

    ancestor_sets: list[set[str]] = []
    root_sets: list[frozenset[str]] = []
    ancestor_counts: Counter[str] = Counter()
    for item in top:
        tr = trace_ancestry(store, item["arch_id"], source_version=source_version)
        aset = {a["arch_id"] for a in tr["ancestors"]}
        ancestor_sets.append(aset)
        for aid in aset:
            ancestor_counts[aid] += 1
        rf = frozenset(item["root_founders"] or [item["arch_id"]])
        root_sets.append(rf)

    # Union-find connected components of overlapping founder sets = effective independent lineages!
    parent_uf = list(range(len(top)))
    def _find(i: int) -> int:
        while parent_uf[i] != i:
            parent_uf[i] = parent_uf[parent_uf[i]]
            i = parent_uf[i]
        return i
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            if root_sets[i] & root_sets[j]:
                parent_uf[_find(i)] = _find(j)
    n_lineages = len({_find(i) for i in range(len(top))})

    shared_by_all = sorted(aid for aid, cnt in ancestor_counts.items() if cnt == len(top))
    return {
        "top_k": len(top),
        "top_arch_ids": [x["arch_id"] for x in top],
        "top_scores": [x["primary_score"] for x in top],
        "effective_independent_lineages": n_lineages,
        "shared_by_all_top_k": shared_by_all,
        "most_common_ancestors": ancestor_counts.most_common(8),
        "lineage_inflation_flagged": n_lineages < max(2, len(top) // 2),
    }


def mine_recurring_subgraphs(
    store: EverEvoStore,
    *,
    source_version: str = "evo8",
    rung: int = 2,
    req_seeds: tuple[int, ...] | None = None,
    sizes: tuple[int, ...] = (2,),
    min_unique_archs: int = 3,
    top_k: int = 12,
    include_exposure: bool = True,
) -> dict[str, Any]:
    """Mine recurring connected motifs with matched controls, synergy, ancestry, and confounder flags."""
    confirmed, incomplete = aggregate_dev_architectures(store, source_version=source_version, rung=rung, req_seeds=req_seeds)
    if not confirmed:
        return {"source_version": source_version, "n_confirmed": 0, "motifs": []}
    eff_min_archs = min(int(min_unique_archs), 2) if (source_version == "ever_evo" and len(confirmed) < 12) else int(min_unique_archs)

    # Optional R0/R1 exposure census for promotion-bias checks!
    r0_motif_archs: dict[str, set[str]] = defaultdict(set)
    r1_motif_archs: dict[str, set[str]] = defaultdict(set)
    total_r0_archs = 0
    total_r1_archs = 0
    if include_exposure:
        for rg, bucket in ((0, r0_motif_archs), (1, r1_motif_archs)):
            rows_rg = store.query_experiments(source_version=source_version, rung=rg, include_fixtures=False, include_sealed_holdouts=False)
            seen_g: set[str] = set()
            for r in rows_rg:
                aid = r["arch_id"]
                if aid in seen_g:
                    continue
                seen_g.add(aid)
                for mid in extract_connected_motifs(r["genome"], sizes=sizes):
                    bucket[mid].add(aid)
            if rg == 0:
                total_r0_archs = len(seen_g)
            else:
                total_r1_archs = len(seen_g)

    # Extract motifs for confirmed & failed R2 architectures + single-op baseline deltas (for synergy detection!)
    arch_motifs: dict[str, dict[str, dict[str, Any]]] = {}
    motif_meta: dict[str, dict[str, Any]] = {}
    motif_confirmed_carriers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    motif_failed_carriers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    op_carriers: dict[str, list[float]] = defaultdict(list)
    op_noncarriers: dict[str, list[float]] = defaultdict(list)

    all_ops_seen: set[str] = set()
    arch_ops: dict[str, set[str]] = {}
    for a in confirmed:
        ops = {str(nd.get("op", "")) for nd in (a["genome"].get("nodes") or []) if str(nd.get("op", "")) not in ("input", "output")}
        arch_ops[a["arch_id"]] = ops
        all_ops_seen.update(ops)
        m_map = extract_connected_motifs(a["genome"], sizes=sizes)
        arch_motifs[a["arch_id"]] = m_map
        for mid, meta in m_map.items():
            motif_meta.setdefault(mid, meta)
            motif_confirmed_carriers[mid].append(a)

    for a in incomplete:
        for mid in extract_connected_motifs(a["genome"], sizes=sizes):
            motif_failed_carriers[mid].append(a)

    # Single-op average deltas across confirmed R2 cohort (to flag combinations whose parts look ordinary!)
    singleton_op_delta: dict[str, float] = {}
    for op in all_ops_seen:
        c_vals = [a["primary_score"] for a in confirmed if op in arch_ops[a["arch_id"]]]
        nc_vals = [a["primary_score"] for a in confirmed if op not in arch_ops[a["arch_id"]]]
        if c_vals and nc_vals:
            singleton_op_delta[op] = float(statistics.mean(c_vals) - statistics.mean(nc_vals))
        else:
            singleton_op_delta[op] = 0.0

    bg_r2_rate = len(confirmed) / max(1, total_r0_archs) if total_r0_archs > 0 else 0.0
    all_confirmed_ids = {a["arch_id"] for a in confirmed}

    scored_motifs: list[dict[str, Any]] = []
    for mid, carriers in motif_confirmed_carriers.items():
        if len(carriers) < eff_min_archs:
            continue
        meta = motif_meta[mid]
        carrier_ids = {a["arch_id"] for a in carriers}
        carrier_anatomies = {a["anatomy_class"] for a in carriers}

        # Matched same-cohort, same-budget, same-anatomy non-carrier controls!
        matched_controls = [
            a for a in confirmed
            if a["arch_id"] not in carrier_ids and a["anatomy_class"] in carrier_anatomies
        ]
        if len(matched_controls) < 2:
            matched_controls = [a for a in confirmed if a["arch_id"] not in carrier_ids]
        if not matched_controls:
            continue

        c_mean, c_se = _mean_stderr([a["primary_score"] for a in carriers])
        nc_mean, nc_se = _mean_stderr([a["primary_score"] for a in matched_controls])
        delta_ovr = c_mean - nc_mean
        delta_se = math.sqrt(c_se * c_se + nc_se * nc_se)

        c_mem, _ = _mean_stderr([a["memory"] for a in carriers])
        nc_mem, _ = _mean_stderr([a["memory"] for a in matched_controls])
        c_rea, _ = _mean_stderr([a["reasoning"] for a in carriers])
        nc_rea, _ = _mean_stderr([a["reasoning"] for a in matched_controls])
        c_adp, _ = _mean_stderr([a["adaptability"] for a in carriers])
        nc_adp, _ = _mean_stderr([a["adaptability"] for a in matched_controls])

        # Founder-family accounting (connected components over overlapping root_founders!)
        family_keys = [tuple(sorted(a["root_founders"] or [a["arch_id"]])) for a in carriers]
        fam_counts = Counter(family_keys)
        distinct_founders = set()
        for fk in family_keys:
            distinct_founders.update(fk)
        # Union-find over carriers sharing ANY root founder -> true independent family count!
        uf = list(range(len(carriers)))
        def _uf_find(i: int) -> int:
            while uf[i] != i:
                uf[i] = uf[uf[i]]
                i = uf[i]
            return i
        for i in range(len(carriers)):
            s_i = set(family_keys[i])
            for j in range(i + 1, len(carriers)):
                if s_i & set(family_keys[j]):
                    uf[_uf_find(i)] = _uf_find(j)
        comp_counts = Counter(_uf_find(i) for i in range(len(carriers)))
        n_independent_families = len(comp_counts)
        largest_family_share = max(comp_counts.values()) / max(1, len(carriers))

        # Size/compute confound checks
        c_med_params = float(statistics.median([a["parameters"] for a in carriers]))
        nc_med_params = max(1.0, float(statistics.median([a["parameters"] for a in matched_controls])))
        c_med_state = float(statistics.median([a["total_state_floats"] for a in carriers]))
        nc_med_state = max(1.0, float(statistics.median([a["total_state_floats"] for a in matched_controls])))
        c_med_tps = float(statistics.median([a["tokens_per_second"] for a in carriers]))
        nc_med_tps = max(1.0, float(statistics.median([a["tokens_per_second"] for a in matched_controls])))
        param_ratio = c_med_params / nc_med_params
        state_ratio = c_med_state / nc_med_state
        tps_ratio = c_med_tps / nc_med_tps

        # Synergy: combined delta vs best individual component op delta
        comp_deltas = {op: round(singleton_op_delta.get(op, 0.0), 4) for op in meta["ops"]}
        best_single_op_delta = max(comp_deltas.values()) if comp_deltas else 0.0
        synergy_over_parts = delta_ovr - best_single_op_delta

        # Exposure & reliability
        exp_r0 = len(r0_motif_archs.get(mid, set()))
        exp_r1 = len(r1_motif_archs.get(mid, set()))
        n_failed_r2 = len(motif_failed_carriers.get(mid, []))
        r2_fail_rate = n_failed_r2 / max(1, len(carriers) + n_failed_r2)
        motif_r2_rate = len(carriers) / max(1, exp_r0) if exp_r0 > 0 else 0.0
        promo_ratio = (motif_r2_rate / bg_r2_rate) if bg_r2_rate > 1e-9 else 1.0

        # Confounder flags & explicit alternative explanations!
        flags: list[str] = []
        alt_explanations: list[str] = []
        if n_independent_families <= 1 or largest_family_share >= 0.65:
            flags.append("shared_ancestry_inflation")
            alt_explanations.append(
                f"Shared ancestry: {largest_family_share:.0%} of carriers ({len(carriers)} archs) trace to "
                f"{n_independent_families} independent founder family(s); a single-family discovery warrants a "
                f"transplant experiment into an unrelated host."
            )
        if len(carriers) < 5 or n_independent_families < 2:
            flags.append("sparse_support")
        if total_r0_archs > 0 and promo_ratio > 2.0:
            flags.append("promotion_bias")
            alt_explanations.append(
                f"Promotion bias: R0->R2 selection rate is {promo_ratio:.1f}x background ({len(carriers)}/{exp_r0} vs {len(confirmed)}/{total_r0_archs})."
            )
        if param_ratio > 1.35 or state_ratio > 1.35 or tps_ratio < 0.70:
            flags.append("size_or_compute_confound")
            alt_explanations.append(
                f"Capacity/compute confound: carriers have {param_ratio:.2f}x median params, {state_ratio:.2f}x median state floats, "
                f"and {tps_ratio:.2f}x median tok/s vs matched non-carriers."
            )
        if not alt_explanations:
            alt_explanations.append(
                "Observational correlation within historical dev cohort; requires a fresh matched transplant + control to establish causality."
            )

        carriers_sorted = sorted(carriers, key=lambda x: (-x["primary_score"], x["arch_id"]))
        succ_ex = [
            {
                "arch_id": x["arch_id"],
                "exp_ids": x["exp_ids"],
                "primary_score": x["primary_score"],
                "root_founders": x["root_founders"],
                "parameters": x["parameters"],
                "total_state_floats": x["total_state_floats"],
                "tokens_per_second": x["tokens_per_second"],
            }
            for x in carriers_sorted[:3]
        ]
        fail_pool = list(carriers_sorted[-2:])
        for fx in motif_failed_carriers.get(mid, [])[:2]:
            fail_pool.append(fx)
        unsucc_ex = [
            {
                "arch_id": x["arch_id"],
                "exp_ids": x["all_exp_ids"][:2],
                "primary_score": x["primary_score"],
                "seeds_failed": x["seeds_failed"],
                "abort_reasons": x["abort_reasons"],
                "root_founders": x["root_founders"],
            }
            for x in fail_pool[:3]
        ]

        scored_motifs.append({
            "motif_id": mid,
            "readable": meta["readable"],
            "size": meta["size"],
            "nodes": meta["nodes"],
            "edges": meta["edges"],
            "has_delay": meta["has_delay"],
            "has_cycle": meta["has_cycle"],
            "ops": meta["ops"],
            "unique_confirmed_archs": len(carriers),
            "n_failed_r2_archs": n_failed_r2,
            "r2_failure_rate": round(r2_fail_rate, 4),
            "n_independent_families": n_independent_families,
            "largest_family_share": round(largest_family_share, 4),
            "distinct_root_founders": sorted(distinct_founders)[:12],
            "exposure": {"r0_unique_archs": exp_r0, "r1_unique_archs": exp_r1, "r2_confirmed_archs": len(carriers)},
            "carrier_mean": round(c_mean, 4),
            "noncarrier_mean": round(nc_mean, 4),
            "delta_overall": round(delta_ovr, 4),
            "delta_stderr": round(delta_se, 4),
            "delta_reasoning": round(c_rea - nc_rea, 4),
            "delta_memory": round(c_mem - nc_mem, 4),
            "delta_adaptability": round(c_adp - nc_adp, 4),
            "component_op_deltas": comp_deltas,
            "synergy_over_parts": round(synergy_over_parts, 4),
            "capacity_ratios": {
                "param_ratio": round(param_ratio, 3),
                "state_ratio": round(state_ratio, 3),
                "tps_ratio": round(tps_ratio, 3),
            },
            "confounder_flags": flags,
            "alternative_explanations": alt_explanations,
            "transplant_recommended": bool(delta_ovr > 0.01 and "shared_ancestry_inflation" in flags),
            "successful_examples": succ_ex,
            "unsuccessful_examples": unsucc_ex,
        })

    # Rank motifs prioritizing positive matched delta, delayed/cyclic structure, and independent support
    scored_motifs.sort(
        key=lambda m: (
            -round(m["delta_overall"], 4),
            -int(m["has_delay"]),
            -m["n_independent_families"],
            m["motif_id"],
        )
    )

    top_ancestry = audit_top_k_ancestry(store, source_version=source_version, rung=rung, req_seeds=req_seeds, top_k=10)
    return {
        "source_version": source_version,
        "rung": rung,
        "req_seeds": list(req_seeds) if req_seeds is not None else ([2201, 2202] if source_version == "evo8" else []),
        "n_confirmed_archs": len(confirmed),
        "n_incomplete_or_failed_archs": len(incomplete),
        "exposure_totals": {"r0_unique_archs": total_r0_archs, "r1_unique_archs": total_r1_archs},
        "top10_ancestry_audit": top_ancestry,
        "n_motifs_found": len(scored_motifs),
        "motifs": scored_motifs[:top_k],
    }
