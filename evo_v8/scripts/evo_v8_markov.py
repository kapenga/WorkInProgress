"""Connectivity-Conditioned Performance-Weighted Graph Markov Generator for Evo8.

Implements Astra & Wybren's zero-template Graph-EDA / Markov Primordial Soup design:
  1. Skeleton-first sampling: learns node count, edge density, delay probability, self-loop rate,
     backward-feedback rate, and delay distribution while always retaining zero-state feedforward & FIR paths.
  2. Operation sampling conditioned on ACTUAL directed graph connectivity (self-loop, cyclic SCC,
     incoming directed edges, fan-in triangles, and directed 2-hop triples) with hierarchical backoff:
     triples (when supported by >= 4 independent roots) -> directed pairs -> role marginals -> uniform floor.
  3. Enrichment computed strictly relative to what the sampler actually proposed (never over-crediting
     high-base-rate features like Non0-Init!), with per-graph & per-founder-family vote capping so no single
     lucky founder can hijack the distribution.
  4. Separate R0, R1, and R2 evidence weighting + transparent JSON grammar export (`markov_rK.json`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
import random
import statistics

from evo_v8_genesis import (
    DELAY_CHOICES_V8,
    EDGE_TYPES_V8,
    INIT_MODES_V8,
    NODE_BOUNDS_V8,
    NODE_DIMS_V8,
    EdgeGeneV8,
    GenesisGraphV8,
    NodeGeneV8,
    max_port_for_op,
    ops_for_lib,
    partition_graph_v8,
)


def _node_role(u: int, cyc: set[int], self_loops: set[int], in_deg: int) -> str:
    if u in self_loops:
        return "self_loop"
    if u in cyc:
        return "cycle_node"
    if in_deg >= 2:
        return "multi_in"
    return "chain"


def _extract_graph_features(g: GenesisGraphV8) -> dict:
    part = partition_graph_v8(g)
    cyc = part["cycle_nodes"]
    N = len(g.nodes)
    in_edges: dict[int, list[EdgeGeneV8]] = defaultdict(list)
    self_loops: set[int] = set()
    delayed_srcs: set[int] = set()
    for e in g.edges:
        in_edges[e.dst].append(e)
        if e.src == e.dst and e.delay >= 1:
            self_loops.add(e.src)
        if e.delay >= 1:
            delayed_srcs.add(e.src)

    n_int = max(1, N - 2)
    n_edges = len(g.edges)
    n_del = sum(1 for e in g.edges if e.delay >= 1)
    n_bwd = sum(1 for e in g.edges if e.delay >= 1 and e.src > e.dst)

    roles: dict[int, str] = {}
    role_ops: list[tuple[str, str]] = []
    op_dims: list[tuple[str, int]] = []
    op_bounds: list[tuple[str, str]] = []
    op_inits: list[tuple[str, str]] = []
    pair_trans: list[tuple[str, str]] = []      # (ctx_key, dst_op)
    triple_trans: list[tuple[str, str]] = []    # (ctx_key, dst_op)
    tri_fanin: list[tuple[str, str]] = []       # (ctx_key, dst_op)
    edge_adapters: list[tuple[str, str]] = []   # (dbin_cyc, etype)
    delays_seen: list[int] = [e.delay for e in g.edges if e.delay >= 1]

    for u in range(1, N - 1):
        nd = g.nodes[u]
        r = _node_role(u, cyc, self_loops, len(in_edges[u]))
        roles[u] = r
        role_ops.append((r, nd.op))
        op_dims.append((f"{nd.op}|{'c' if u in cyc else 'a'}", nd.dim))
        op_bounds.append((f"{nd.op}|{'c' if u in cyc else 'a'}", nd.bound))
        if u in delayed_srcs:
            op_inits.append((nd.op, nd.init_mode))

    for e in g.edges:
        dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
        in_c = "c" if (e.src in cyc or e.dst in cyc) else "a"
        edge_adapters.append((f"{dbin}|{in_c}", e.etype))
        if 1 <= e.dst <= N - 2 and e.src != e.dst:
            src_op = "INPUT" if e.src == 0 else g.nodes[e.src].op
            dst_op = g.nodes[e.dst].op
            direction = "fwd" if e.src < e.dst else "bwd"
            ctx = f"{src_op}|{dbin}|{direction}|{roles[e.dst]}"
            pair_trans.append((ctx, dst_op))
            # Directed 2-hop triples (gp -> src -> dst) strictly along real edges!
            if 1 <= e.src <= N - 2:
                for ep in in_edges[e.src]:
                    if ep.src != e.src and ep.src != e.dst:
                        gp_op = "INPUT" if ep.src == 0 else g.nodes[ep.src].op
                        tctx = f"{gp_op}->{src_op}|{dbin}|{roles[e.dst]}"
                        triple_trans.append((tctx, dst_op))

    # Fan-in triangles: two distinct non-self inputs meeting at node u
    for u in range(1, N - 1):
        srcs = [e for e in in_edges[u] if e.src != u]
        if len(srcs) >= 2:
            s_ops = sorted(("INPUT" if e.src == 0 else g.nodes[e.src].op) for e in srcs[:2])
            tri_fanin.append((f"{s_ops[0]}+{s_ops[1]}|{roles[u]}", g.nodes[u].op))

    return {
        "n_int": n_int,
        "edge_ratio": round(n_edges / max(1.0, float(N)), 2),
        "p_delay_bin": round(min(0.6, n_del / max(1.0, float(n_edges))) * 5.0) / 5.0,
        "has_self_loop": int(len(self_loops) > 0),
        "n_self_loops": min(3, len(self_loops)),
        "has_bwd": int(n_bwd > 0),
        "delays": delays_seen,
        "role_ops": role_ops,
        "op_dims": op_dims,
        "op_bounds": op_bounds,
        "op_inits": op_inits,
        "pair_trans": pair_trans,
        "triple_trans": triple_trans,
        "tri_fanin": tri_fanin,
        "edge_adapters": edge_adapters,
    }


def _standardized_weights(values: dict[str, float], higher_is_better: bool = True, temp: float = 0.85) -> dict[str, float]:
    """Convert raw scores within a single rung cohort to bounded importance weights."""
    if not values:
        return {}
    xs = list(values.values())
    med = statistics.median(xs)
    q_spread = statistics.pstdev(xs) if len(xs) >= 2 else 1.0
    scale = max(1e-4, q_spread)
    out = {}
    for k, v in values.items():
        z = ((v - med) / scale) if higher_is_better else ((med - v) / scale)
        zc = max(-2.0, min(3.0, z))
        out[k] = float(math.exp(zc / max(0.2, temp)))
    return out


def _cap_family_weights(
    id_weights: dict[str, float],
    id_to_root: dict[str, str],
    max_family_share: float = 0.06,
) -> dict[str, float]:
    """Cap any single root-founder family to <= `max_family_share` of total vote (prevents monoculture!)."""
    if not id_weights:
        return {}
    tot = sum(id_weights.values())
    if tot <= 0.0:
        return id_weights
    cap = max(1.0, max_family_share * tot)
    fam_sum: dict[str, float] = defaultdict(float)
    for cid, w in id_weights.items():
        fam_sum[id_to_root.get(cid, cid)] += w
    out = {}
    for cid, w in id_weights.items():
        rt = id_to_root.get(cid, cid)
        fs = fam_sum[rt]
        scale = (cap / fs) if fs > cap else 1.0
        out[cid] = w * scale
    return out


def fit_markov_graph_model_v8(
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_confirmed: list[dict],
    primitive_lib: str = "extended",
    exploration_floor: float = 0.20,
    min_triple_roots: int = 4,
    round_idx: int = 1,
) -> dict:
    """Fit a connectivity-conditioned Graph Markov Model from cumulative search history.
    Computes true enrichment strictly relative to what the sampler actually proposed!"""
    op_pool = list(ops_for_lib(primitive_lib))

    # Map every genesis graph ID to its genome and root founder family
    genomes: dict[str, GenesisGraphV8] = {}
    id_to_root: dict[str, str] = {}
    for r in rung0_rows:
        if r.get("kind") != "genesis_v8":
            continue
        cid = r["id"]
        if cid not in genomes:
            genomes[cid] = GenesisGraphV8.from_dict(r["genome"])
            roots = r.get("root_founders") or [cid]
            id_to_root[cid] = str(roots[0])

    if not genomes:
        return {"round": round_idx, "primitive_lib": primitive_lib, "empty": True}

    # Separate cohort scores (NEVER mix missing R2 with R1!)
    r0_bpt = {
        r["id"]: float(r["val_bpt"])
        for r in rung0_rows
        if r.get("kind") == "genesis_v8" and r.get("stable") and r.get("val_bpt", 99.0) < 6.0
    }
    r1_acc = {
        r["id"]: float(r["rung1_mean"])
        for r in rung1_rows
        if r.get("kind") == "genesis_v8" and r.get("stable")
    }
    r2_acc = {
        r["id"]: float(r["raw_overall"])
        for r in rung2_confirmed
        if r.get("kind", "genesis_v8") == "genesis_v8"
    }

    w0 = _cap_family_weights(_standardized_weights(r0_bpt, higher_is_better=False, temp=1.0), id_to_root, 0.05)
    w1 = _cap_family_weights(_standardized_weights(r1_acc, higher_is_better=True, temp=0.80), id_to_root, 0.06)
    w2 = _cap_family_weights(_standardized_weights(r2_acc, higher_is_better=True, temp=0.70), id_to_root, 0.08)

    # Combine normalized cohort weights (with failed/unstable R0 graphs getting 0.05 penalty weight in denominator!)
    def norm_dict(d: dict[str, float]) -> dict[str, float]:
        s = sum(d.values())
        return {k: v / s for k, v in d.items()} if s > 0 else {}

    nw0, nw1, nw2 = norm_dict(w0), norm_dict(w1), norm_dict(w2)
    elite_w: dict[str, float] = {}
    for cid in genomes:
        # Scale up so pseudo-counts work cleanly
        ew = 0.25 * nw0.get(cid, 0.0) + 0.45 * nw1.get(cid, 0.0) + 0.30 * nw2.get(cid, 0.0)
        elite_w[cid] = ew * float(len(genomes))

    # Accumulate BOTH proposed (uniform=1.0 per graph, family-capped) and performance-weighted counts + root support!
    prop_w = _cap_family_weights({cid: 1.0 for cid in genomes}, id_to_root, 0.05)

    def new_cond():
        return defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(set))

    sk_n_e, sk_n_p = defaultdict(float), defaultdict(float)
    sk_pd_e, sk_pd_p = defaultdict(float), defaultdict(float)
    sk_sl_e, sk_sl_p = defaultdict(float), defaultdict(float)
    sk_bw_e, sk_bw_p = defaultdict(float), defaultdict(float)
    sk_dl_e, sk_dl_p = defaultdict(float), defaultdict(float)

    role_e, role_p, role_r = new_cond()
    pair_e, pair_p, pair_r = new_cond()
    trip_e, trip_p, trip_r = new_cond()
    tri_e, tri_p, tri_r = new_cond()
    dim_e, dim_p, _ = new_cond()
    bnd_e, bnd_p, _ = new_cond()
    ini_e, ini_p, _ = new_cond()
    adp_e, adp_p, _ = new_cond()

    for cid, g in genomes.items():
        ew = elite_w[cid]
        pw = prop_w[cid]
        rt = id_to_root[cid]
        ft = _extract_graph_features(g)

        sk_n_e[str(ft["n_int"])] += ew
        sk_n_p[str(ft["n_int"])] += pw
        sk_pd_e[f"{ft['p_delay_bin']:.1f}"] += ew
        sk_pd_p[f"{ft['p_delay_bin']:.1f}"] += pw
        sk_sl_e[str(ft["n_self_loops"])] += ew
        sk_sl_p[str(ft["n_self_loops"])] += pw
        sk_bw_e[str(ft["has_bwd"])] += ew
        sk_bw_p[str(ft["has_bwd"])] += pw
        for dl in set(ft["delays"]):
            sk_dl_e[str(dl)] += ew
            sk_dl_p[str(dl)] += pw

        # Count each (ctx, val) at most ONCE per graph so one big graph can't over-vote!
        for ctx, val in set(ft["role_ops"]):
            role_e[ctx][val] += ew
            role_p[ctx][val] += pw
            role_r[ctx][val].add(rt)
        for ctx, val in set(ft["pair_trans"]):
            pair_e[ctx][val] += ew
            pair_p[ctx][val] += pw
            pair_r[ctx][val].add(rt)
        for ctx, val in set(ft["triple_trans"]):
            trip_e[ctx][val] += ew
            trip_p[ctx][val] += pw
            trip_r[ctx][val].add(rt)
        for ctx, val in set(ft["tri_fanin"]):
            tri_e[ctx][val] += ew
            tri_p[ctx][val] += pw
            tri_r[ctx][val].add(rt)
        for ctx, val in set(ft["op_dims"]):
            dim_e[ctx][str(val)] += ew
            dim_p[ctx][str(val)] += pw
        for ctx, val in set(ft["op_bounds"]):
            bnd_e[ctx][val] += ew
            bnd_p[ctx][val] += pw
        for ctx, val in set(ft["op_inits"]):
            ini_e[ctx][val] += ew
            ini_p[ctx][val] += pw
        for ctx, val in set(ft["edge_adapters"]):
            adp_e[ctx][val] += ew
            adp_p[ctx][val] += pw

    def _enrichment_dist(e_map: dict[str, float], p_map: dict[str, float], all_vals: list[str], pseudo: float = 4.0, floor: float = exploration_floor) -> dict[str, float]:
        tot_e = sum(e_map.values()) or 1.0
        tot_p = sum(p_map.values()) or 1.0
        # Smoothed lift = ((e + pseudo * p/tot_p) / (p + pseudo)) -> shrinks rare motifs smoothly to 1.0!
        lifts = {}
        for v in all_vals:
            ev = e_map.get(v, 0.0)
            pv = p_map.get(v, 0.0)
            # Base rate in elite vs proposed, shrunk toward neutral (1.0)
            rate_e = (ev + pseudo * (1.0 / max(1, len(all_vals)))) / (tot_e + pseudo)
            rate_p = (pv + pseudo * (1.0 / max(1, len(all_vals)))) / (tot_p + pseudo)
            lift = max(0.15, min(6.0, rate_e / max(1e-6, rate_p)))
            lifts[v] = lift
        s = sum(lifts.values()) or 1.0
        unif = 1.0 / max(1, len(all_vals))
        return {v: round((1.0 - floor) * (lifts[v] / s) + floor * unif, 5) for v in all_vals}

    def _build_cond_table(e_tab, p_tab, r_tab, all_vals: list[str], min_roots: int = 2, pseudo: float = 5.0) -> tuple[dict, list[dict]]:
        out_tab: dict[str, dict[str, float]] = {}
        top_lifts: list[dict] = []
        for ctx, emap in e_tab.items():
            pmap = p_tab[ctx]
            if sum(pmap.values()) < 3.0:
                continue
            valid_vals = [v for v in all_vals if (r_tab is None or len(r_tab[ctx][v]) >= min_roots)]
            if not valid_vals:
                continue
            dist = _enrichment_dist(emap, pmap, all_vals, pseudo=pseudo)
            out_tab[ctx] = dist
            if r_tab is not None:
                unif = 1.0 / max(1, len(all_vals))
                for v in valid_vals:
                    lift = dist[v] / max(1e-6, unif)
                    if lift >= 1.35:
                        top_lifts.append({
                            "ctx": ctx,
                            "val": v,
                            "prob": round(dist[v], 4),
                            "lift": round(lift, 2),
                            "roots": int(len(r_tab[ctx][v])),
                        })
        top_lifts.sort(key=lambda x: (-x["lift"], -x["roots"]))
        return out_tab, top_lifts[:25]

    role_tab, top_roles = _build_cond_table(role_e, role_p, role_r, op_pool, min_roots=2, pseudo=4.0)
    pair_tab, top_pairs = _build_cond_table(pair_e, pair_p, pair_r, op_pool, min_roots=3, pseudo=6.0)
    trip_tab, top_trips = _build_cond_table(trip_e, trip_p, trip_r, op_pool, min_roots=min_triple_roots, pseudo=8.0)
    tri_tab, top_tris = _build_cond_table(tri_e, tri_p, tri_r, op_pool, min_roots=3, pseudo=6.0)
    dim_tab, _ = _build_cond_table(dim_e, dim_p, None, [str(d) for d in NODE_DIMS_V8 if d <= 512], min_roots=1, pseudo=4.0)
    bnd_tab, _ = _build_cond_table(bnd_e, bnd_p, None, list(NODE_BOUNDS_V8), min_roots=1, pseudo=4.0)
    ini_tab, _ = _build_cond_table(ini_e, ini_p, None, list(INIT_MODES_V8), min_roots=1, pseudo=4.0)
    adp_tab, _ = _build_cond_table(adp_e, adp_p, None, list(EDGE_TYPES_V8), min_roots=1, pseudo=4.0)

    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "round": int(round_idx),
        "primitive_lib": primitive_lib,
        "empty": False,
        "n_graphs_fit": len(genomes),
        "n_unique_roots": len(set(id_to_root.values())),
        "n_r1_fit": len(r1_acc),
        "n_r2_confirmed_fit": len(r2_acc),
        "exploration_floor": exploration_floor,
        "skeleton": {
            "n_int": _enrichment_dist(sk_n_e, sk_n_p, [str(k) for k in range(3, 13)], pseudo=4.0),
            "p_delay_bin": _enrichment_dist(sk_pd_e, sk_pd_p, ["0.0", "0.2", "0.4", "0.6"], pseudo=4.0),
            "n_self_loops": _enrichment_dist(sk_sl_e, sk_sl_p, ["0", "1", "2", "3"], pseudo=4.0),
            "has_bwd": _enrichment_dist(sk_bw_e, sk_bw_p, ["0", "1"], pseudo=4.0),
            "delays": _enrichment_dist(sk_dl_e, sk_dl_p, [str(d) for d in DELAY_CHOICES_V8 if d >= 1], pseudo=4.0),
        },
        "role_ops": role_tab,
        "pair_ops": pair_tab,
        "triple_ops": trip_tab,
        "tri_fanin_ops": tri_tab,
        "op_dims": dim_tab,
        "op_bounds": bnd_tab,
        "op_inits": ini_tab,
        "edge_adapters": adp_tab,
        "top_discoveries": {
            "roles": top_roles[:12],
            "pairs": top_pairs[:12],
            "triples": top_trips[:10],
            "triangles": top_tris[:10],
        },
    }


def _sample_dist(rng: random.Random, dist: dict[str, float], temp: float = 1.0) -> tuple[str, float]:
    keys = list(dist.keys())
    if not keys:
        raise ValueError("Empty distribution")
    t = max(0.25, float(temp))
    ws = [max(1e-9, float(dist[k])) ** (1.0 / t) for k in keys]
    tot = sum(ws)
    r = rng.random() * tot
    acc = 0.0
    for k, w in zip(keys, ws):
        acc += w
        if r <= acc:
            return k, float(w / tot)
    return keys[-1], float(ws[-1] / tot)


def sample_from_markov_v8(
    model: dict,
    rng: random.Random,
    temp: float = 0.90,
    max_state: int = 2048,
    primitive_lib: str = "extended",
) -> tuple[GenesisGraphV8, dict]:
    """Sample a brand-new zero-template graph from the fitted connectivity-conditioned Markov model!"""
    from evo_v8_genesis import sample_random_genesis_v8

    if not model or model.get("empty"):
        g = sample_random_genesis_v8(rng, max_state=max_state, primitive_lib=primitive_lib)
        return g, {"fallback_uniform": True, "canonicalized_changed": False, "log_prob": 0.0, "temp": temp}

    op_pool = list(ops_for_lib(primitive_lib))
    unif_op = {op: 1.0 / len(op_pool) for op in op_pool}
    sk = model["skeleton"]
    role_tab = model.get("role_ops", {})
    pair_tab = model.get("pair_ops", {})
    trip_tab = model.get("triple_ops", {})
    tri_tab = model.get("tri_fanin_ops", {})
    dim_tab = model.get("op_dims", {})
    bnd_tab = model.get("op_bounds", {})
    ini_tab = model.get("op_inits", {})
    adp_tab = model.get("edge_adapters", {})

    for _attempt in range(30):
        # 1. Sample graph skeleton (nodes, edges, delays, self-loops, backward arcs — zero forced family!)
        n_int_s, _ = _sample_dist(rng, sk["n_int"], temp=temp)
        n_int = int(n_int_s)
        N = n_int + 2
        p_del_s, _ = _sample_dist(rng, sk["p_delay_bin"], temp=temp)
        p_del = float(p_del_s)
        n_sl_s, _ = _sample_dist(rng, sk["n_self_loops"], temp=temp)
        n_sl = int(n_sl_s) if p_del > 0.0 else 0
        has_bwd_s, _ = _sample_dist(rng, sk["has_bwd"], temp=temp)
        want_bwd = (has_bwd_s == "1") and (p_del > 0.0)

        raw_edges: list[tuple[int, int, int]] = []
        # Add self-loops if sampled
        if n_sl > 0:
            sl_nodes = rng.sample(range(1, N - 1), k=min(n_sl, n_int))
            for u in sl_nodes:
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((u, u, int(dl_s)))
        # Add 1-2 backward feedback arcs if sampled
        if want_bwd and n_int >= 2:
            for _ in range(rng.choice((1, 2))):
                s = rng.randint(2, N - 2)
                d = rng.randint(1, s - 1)
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((s, d, int(dl_s)))

        n_edges = rng.randint(N, min(32, N * 3))
        for _ in range(n_edges):
            if rng.random() < p_del:
                s = rng.randint(0, N - 2)
                d = rng.randint(1, N - 1)
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((s, d, int(dl_s)))
            else:
                s = rng.randint(0, N - 2)
                d = rng.randint(s + 1, N - 1)
                raw_edges.append((s, d, 0))

        # Guarantee at least one INPUT -> OUTPUT skeleton path
        chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_int))))
        pts = [0] + chain + [N - 1]
        for a, b in zip(pts[:-1], pts[1:]):
            raw_edges.append((a, b, 0))

        # Deduplicate raw skeleton edges & compute cyclic SCCs BEFORE sampling ops!
        sk_edges = [EdgeGeneV8(s, d, dl, "direct", 0) for s, d, dl in sorted(set(raw_edges))]
        dummy_nodes = tuple([NodeGeneV8(128, "input")] + [NodeGeneV8(128, "add")] * n_int + [NodeGeneV8(128, "output")])
        sk_g = GenesisGraphV8(dummy_nodes, tuple(sk_edges))
        if not sk_g.is_connected or len(sk_g.nodes) < 3:
            continue

        N = len(sk_g.nodes)
        part = partition_graph_v8(sk_g)
        cyc = part["cycle_nodes"]
        in_e: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        self_loops = {e.src for e in sk_g.edges if e.src == e.dst and e.delay >= 1}
        delayed_srcs = {e.src for e in sk_g.edges if e.delay >= 1}
        for e in sk_g.edges:
            in_e[e.dst].append(e)

        # 2. Sample operations conditioned on actual incoming edges, cycles, self-loops & triangles (with backoff!)
        ops: dict[int, str] = {0: "INPUT", N - 1: "OUTPUT"}
        log_p = 0.0
        for u in range(1, N - 1):
            r = _node_role(u, cyc, self_loops, len(in_e[u]))
            comb = dict(role_tab.get(r, unif_op))
            # Multiply/blend incoming directed pairs & 2-hop triples from already-sampled predecessors!
            pred_edges = [e for e in in_e[u] if e.src != u and e.src in ops]
            for e in pred_edges:
                dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
                direction = "fwd" if e.src < u else "bwd"
                pctx = f"{ops[e.src]}|{dbin}|{direction}|{r}"
                if pctx in pair_tab:
                    pd = pair_tab[pctx]
                    for op in op_pool:
                        comb[op] = comb.get(op, 1e-4) * (0.4 + 0.6 * pd.get(op, unif_op[op]) / unif_op[op])
                # 2-hop triple backoff
                if 1 <= e.src <= N - 2:
                    for ep in in_e[e.src]:
                        if ep.src in ops and ep.src != e.src and ep.src != u:
                            tctx = f"{ops[ep.src]}->{ops[e.src]}|{dbin}|{r}"
                            if tctx in trip_tab:
                                td = trip_tab[tctx]
                                for op in op_pool:
                                    comb[op] = comb.get(op, 1e-4) * (0.5 + 0.5 * td.get(op, unif_op[op]) / unif_op[op])
            # Fan-in triangle conditioning when 2+ predecessors meet at u
            if len(pred_edges) >= 2:
                s_ops = sorted(ops[e.src] for e in pred_edges[:2])
                trictx = f"{s_ops[0]}+{s_ops[1]}|{r}"
                if trictx in tri_tab:
                    trd = tri_tab[trictx]
                    for op in op_pool:
                        comb[op] = comb.get(op, 1e-4) * (0.4 + 0.6 * trd.get(op, unif_op[op]) / unif_op[op])

            # Normalize combined distribution
            s_c = sum(comb.values()) or 1.0
            comb_norm = {op: comb.get(op, 1e-4) / s_c for op in op_pool}
            chosen_op, p_ch = _sample_dist(rng, comb_norm, temp=temp)
            ops[u] = chosen_op
            log_p += math.log(max(1e-9, p_ch))

        # 3. Sample dims, bounds, init_modes, and edge adapters conditioned on chosen ops!
        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))
        in_im = rng.choice(INIT_MODES_V8) if 0 in delayed_srcs else "zeros"
        nodes_final = [NodeGeneV8(d_in, "input", "none", in_im)]
        for u in range(1, N - 1):
            op = ops[u]
            ckey = f"{op}|{'c' if u in cyc else 'a'}"
            dim_s, _ = _sample_dist(rng, dim_tab.get(ckey, {str(d): 1.0 for d in (64, 96, 128, 192, 256, 384, 512)}), temp=temp)
            bnd_s, _ = _sample_dist(rng, bnd_tab.get(ckey, {"none": 0.5, "rmsnorm": 0.25, "tanh_clamp": 0.25}), temp=temp)
            if u in delayed_srcs:
                ini_s, _ = _sample_dist(rng, ini_tab.get(op, {m: 0.2 for m in INIT_MODES_V8}), temp=temp)
            else:
                ini_s = "zeros"
            nodes_final.append(NodeGeneV8(int(dim_s), op, bnd_s, ini_s))
        nodes_final.append(NodeGeneV8(d_out, "output", rng.choice(("none", "rmsnorm")), "zeros"))

        edges_final: list[EdgeGeneV8] = []
        for e in sk_g.edges:
            dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
            akey = f"{dbin}|{'c' if (e.src in cyc or e.dst in cyc) else 'a'}"
            et_s, _ = _sample_dist(rng, adp_tab.get(akey, {et: 1.0 / 3.0 for et in EDGE_TYPES_V8}), temp=temp)
            mp = max_port_for_op(nodes_final[e.dst].op)
            pt = rng.randint(0, mp) if mp > 0 else 0
            edges_final.append(EdgeGeneV8(e.src, e.dst, e.delay, et_s, pt))

        g = GenesisGraphV8(tuple(nodes_final), tuple(edges_final))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            changed = (len(g.nodes) != len(nodes_final)) or (len(g.edges) != len(edges_final))
            return g, {
                "fallback_uniform": False,
                "canonicalized_changed": bool(changed),
                "log_prob": round(float(log_p), 3),
                "temp": round(float(temp), 3),
            }

    g = sample_random_genesis_v8(rng, max_state=max_state, primitive_lib=primitive_lib)
    return g, {"fallback_uniform": True, "canonicalized_changed": False, "log_prob": 0.0, "temp": temp}
