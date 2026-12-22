"""Multi-Tier Connectivity-Conditioned Graph Markov Engine for Evo9 (NM Labs).

Inherits ALL Evo8 v2.1 audited safeguards:
  - Strictly within-cohort log-lift (ZERO promotion-policy bias: flat scores yield 0.000 lift!)
  - Exact iterative mixed-ancestry family vote cap (`_cap_family_weights` from `evo_v8_markov`)
  - Per-continuation independent root support (`roots < min_roots -> neutral log-lift 0.0`)
  - Operative forward + backward 2-sweep shuffled Gibbs sampling + learned `edge_ratio_bin`

New in Evo9 (solving Evo8's bulk-dilution issue):
  - Fits THREE separate quality-focused distributions from completed comparable cohorts:
      1. `broad_top25`:  broad competence (top 25% emphasized inside each cohort, floor=0.18)
      2. `elite_top5`:   high quality (top 5% sharply emphasized inside each cohort, floor=0.10)
      3. `specialist`:   union of specialist top performers (Reasoning, Internal Memory, Knowledge, Zero-Reg)
  - Learns optional Evo9 structural feature rates (`uses_register`, `has_2pass_feedback`, `has_switchboard`)
    strictly via within-cohort enrichment!
  - Matched shuffled-score control (`fit_shuffled_multitier_markov_v9`) for causal audit testing!
"""
from __future__ import annotations

from collections import defaultdict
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
    TERNARY_OPS_V8,
    EdgeGeneV8,
    NodeGeneV8,
)
from evo_v8_markov import (
    EDGE_RATIO_BINS_V8,
    _cap_family_weights,
    _node_role,
    _sample_dist,
    _snap_edge_ratio,
)
from evo_v9_genesis import (
    BRANCH_OPS_V9,
    REGISTER_OPS_V9,
    FeedbackGeneV9,
    GenesisGraphV9,
    SwitchboardGeneV9,
    max_port_for_op_v9,
    ops_for_lib_v9,
    partition_graph_v9,
    sample_random_genesis_v9,
)


def _extract_graph_features_v9(g: GenesisGraphV9) -> dict:
    part = partition_graph_v9(g)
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
    role_ops, op_dims, op_bounds, op_inits = [], [], [], []
    pair_trans, triple_trans, tri_fanin, edge_adapters = [], [], [], []
    delays_seen = [e.delay for e in g.edges if e.delay >= 1]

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
            pair_trans.append((f"{src_op}|{dbin}|{direction}|{roles[e.dst]}", dst_op))
            if 1 <= e.src <= N - 2:
                for ep in in_edges[e.src]:
                    if ep.src != e.src and ep.src != e.dst:
                        gp_op = "INPUT" if ep.src == 0 else g.nodes[ep.src].op
                        triple_trans.append((f"{gp_op}->{src_op}|{dbin}|{roles[e.dst]}", dst_op))

    for u in range(1, N - 1):
        srcs = [e for e in in_edges[u] if e.src != u]
        if len(srcs) >= 2:
            s_ops = sorted(("INPUT" if e.src == 0 else g.nodes[e.src].op) for e in srcs[:2])
            tri_fanin.append((f"{s_ops[0]}+{s_ops[1]}|{roles[u]}", g.nodes[u].op))

    return {
        "n_int": n_int,
        "edge_ratio_bin": _snap_edge_ratio(n_edges / max(1.0, float(N))),
        "p_delay_bin": f"{round(min(0.6, n_del / max(1.0, float(n_edges))) * 5.0) / 5.0:.1f}",
        "n_self_loops": min(3, len(self_loops)),
        "has_bwd": int(n_bwd > 0),
        "uses_register": int(g.uses_register),
        "has_2pass_feedback": int(g.has_2pass_feedback),
        "has_switchboard": int(g.has_switchboard),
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


def _tier_weights(values: dict[str, float], higher_is_better: bool, tier: str) -> dict[str, float]:
    """Within-cohort performance weights for a given tier (`broad_top25`, `elite_top5`, `specialist`).
    CRITICAL INVARIANT: Flat scores (zero spread) ALWAYS return identical weights `{k: 1.0}` -> ZERO bias!"""
    if not values:
        return {}
    xs = list(values.values())
    spread = statistics.pstdev(xs) if len(xs) >= 2 else 0.0
    if spread < 1e-9:
        return {k: 1.0 for k in values}

    ordered = sorted(values.items(), key=lambda kv: (-kv[1] if higher_is_better else kv[1], kv[0]))
    n = len(ordered)
    denom = max(1.0, float(n - 1))
    # Exact tie-invariant midranks: equal scores ALWAYS receive identical rank regardless of ID order!
    ranks: dict[str, float] = {}
    i = 0
    while i < n:
        j = i + 1
        vi = ordered[i][1]
        while j < n and abs(ordered[j][1] - vi) <= 1e-12:
            j += 1
        mid_rank = 0.5 * float(i + (j - 1)) / denom
        for k in range(i, j):
            ranks[ordered[k][0]] = mid_rank
        i = j

    out: dict[str, float] = {}
    if tier == "elite_top5":
        # Sharp focus on Top-5% (rank <= 0.05 -> weight ~12x, decays smoothly; flat scores already returned 1.0!)
        for cid, rk in ranks.items():
            out[cid] = float(math.exp(-rk / 0.055)) + 0.02
    elif tier == "broad_top25":
        for cid, rk in ranks.items():
            out[cid] = float(math.exp(-rk / 0.25)) + 0.05
    else:  # specialist
        for cid, rk in ranks.items():
            out[cid] = float(math.exp(-rk / 0.10)) + 0.03
    return out


def _cohort_log_lifts_v9(
    cohort_ids: list[str],
    perf_weights: dict[str, float],
    unif_weights: dict[str, float],
    feats_by_id: dict[str, dict],
    id_to_roots: dict[str, list[str]],
    feat_key: str,
    is_cond: bool,
    all_vals: list[str],
    pseudo: float = 4.0,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, set[str]]], dict[str, float]]:
    e_tab: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    p_tab: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    r_tab: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for cid in cohort_ids:
        ew = perf_weights.get(cid, 0.0)
        pw = unif_weights.get(cid, 0.0)
        if pw <= 0.0 and ew <= 0.0:
            continue
        roots = id_to_roots[cid]
        ft = feats_by_id[cid][feat_key]
        if is_cond:
            for ctx, val in set(ft):
                vs = str(val)
                e_tab[ctx][vs] += ew
                p_tab[ctx][vs] += pw
                for rt in roots:
                    r_tab[ctx][vs].add(rt)
        else:
            vals = ft if isinstance(ft, (list, tuple, set)) else [ft]
            for val in set(vals):
                vs = str(val)
                e_tab["_"][vs] += ew
                p_tab["_"][vs] += pw
                for rt in roots:
                    r_tab["_"][vs].add(rt)

    log_lifts: dict[str, dict[str, float]] = {}
    ctx_support: dict[str, float] = {}
    k_vals = max(1, len(all_vals))
    for ctx in p_tab:
        emap, pmap = e_tab[ctx], p_tab[ctx]
        tot_e, tot_p = sum(emap.values()), sum(pmap.values())
        ctx_support[ctx] = tot_p
        if tot_p <= 1e-9 or tot_e <= 1e-9:
            continue
        ll_map: dict[str, float] = {}
        for v in all_vals:
            ev, pv = emap.get(v, 0.0), pmap.get(v, 0.0)
            prior_rate = (pv + 1.0) / (tot_p + k_vals)
            rate_e = (ev + pseudo * prior_rate) / (tot_e + pseudo)
            rate_p = (pv + pseudo * prior_rate) / (tot_p + pseudo)
            ll_map[v] = math.log(max(0.10, min(10.0, rate_e / max(1e-9, rate_p))))
        log_lifts[ctx] = ll_map
    return log_lifts, r_tab, ctx_support


def _fit_single_tier_v9(
    tier: str,
    genomes: dict[str, GenesisGraphV9],
    feats_by_id: dict[str, dict],
    id_to_roots: dict[str, list[str]],
    cohorts: list[tuple[str, float, list[str], dict[str, float], dict[str, float]]],
    primitive_lib: str,
    exploration_floor: float,
    min_triple_roots: int,
    ll_clamp: float,
    round_idx: int,
    shuffled_control: bool,
) -> dict:
    op_pool = list(ops_for_lib_v9(primitive_lib))

    def _fit_table(feat_key: str, is_cond: bool, all_vals: list[str], min_roots: int = 2, pseudo: float = 4.0, track_top: bool = False):
        comb_ll: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        comb_w: dict[str, float] = defaultdict(float)
        all_roots_cv: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        tot_sup: dict[str, float] = defaultdict(float)

        for _cn, cw, cids, pw, uw in cohorts:
            lls, rtab, csup = _cohort_log_lifts_v9(
                cids, pw, uw, feats_by_id, id_to_roots, feat_key, is_cond, all_vals, pseudo=pseudo
            )
            for ctx, ll_map in lls.items():
                comb_w[ctx] += cw
                tot_sup[ctx] += csup.get(ctx, 0.0)
                for v, lv in ll_map.items():
                    comb_ll[ctx][v] += cw * lv
                for v, rset in rtab[ctx].items():
                    all_roots_cv[ctx][v].update(rset)

        unif = 1.0 / max(1, len(all_vals))
        out_tab: dict[str, dict[str, float]] = {}
        top_lifts: list[dict] = []

        ctxs = ["_"] if not is_cond else sorted(comb_ll.keys())
        for ctx in ctxs:
            if is_cond and tot_sup.get(ctx, 0.0) < 3.0:
                continue
            cw = comb_w.get(ctx, 0.0) or 1.0
            raw_sc: dict[str, float] = {}
            sup_vals: list[str] = []
            for v in all_vals:
                if len(all_roots_cv[ctx][v]) >= min_roots:
                    sup_vals.append(v)
                    ll_v = max(-ll_clamp, min(ll_clamp, comb_ll[ctx].get(v, 0.0) / cw))
                    raw_sc[v] = math.exp(ll_v)
                else:
                    raw_sc[v] = 1.0
            if is_cond and not sup_vals:
                continue
            st = sum(raw_sc.values()) or 1.0
            dist = {v: round((1.0 - exploration_floor) * (raw_sc[v] / st) + exploration_floor * unif, 5) for v in all_vals}
            out_tab[ctx] = dist
            if track_top:
                for v in sup_vals:
                    lift = dist[v] / max(1e-6, unif)
                    if lift >= 1.35:
                        top_lifts.append({"ctx": ctx, "val": v, "prob": round(dist[v], 4), "lift": round(lift, 2), "roots": len(all_roots_cv[ctx][v])})
        top_lifts.sort(key=lambda x: (-x["lift"], -x["roots"]))
        return out_tab, top_lifts[:20]

    def _u(vals: list[str]) -> dict[str, float]:
        u = round(1.0 / max(1, len(vals)), 5)
        return {v: u for v in vals}

    sk_n, _ = _fit_table("n_int", False, [str(k) for k in range(2, 13)], min_roots=1, pseudo=4.0)
    sk_er, _ = _fit_table("edge_ratio_bin", False, list(EDGE_RATIO_BINS_V8), min_roots=1, pseudo=4.0)
    sk_pd, _ = _fit_table("p_delay_bin", False, ["0.0", "0.2", "0.4", "0.6"], min_roots=1, pseudo=4.0)
    sk_sl, _ = _fit_table("n_self_loops", False, ["0", "1", "2", "3"], min_roots=1, pseudo=4.0)
    sk_bw, _ = _fit_table("has_bwd", False, ["0", "1"], min_roots=1, pseudo=4.0)
    sk_reg, _ = _fit_table("uses_register", False, ["0", "1"], min_roots=1, pseudo=4.0)
    sk_fb, _ = _fit_table("has_2pass_feedback", False, ["0", "1"], min_roots=1, pseudo=4.0)
    sk_sw, _ = _fit_table("has_switchboard", False, ["0", "1"], min_roots=1, pseudo=4.0)
    sk_dl, _ = _fit_table("delays", False, [str(d) for d in DELAY_CHOICES_V8 if d >= 1], min_roots=1, pseudo=4.0)

    role_tab, top_roles = _fit_table("role_ops", True, op_pool, min_roots=2, pseudo=3.5, track_top=True)
    pair_tab, top_pairs = _fit_table("pair_trans", True, op_pool, min_roots=3, pseudo=5.0, track_top=True)
    trip_tab, top_trips = _fit_table("triple_trans", True, op_pool, min_roots=min_triple_roots, pseudo=6.5, track_top=True)
    tri_tab, top_tris = _fit_table("tri_fanin", True, op_pool, min_roots=3, pseudo=5.0, track_top=True)
    dim_tab, _ = _fit_table("op_dims", True, [str(d) for d in NODE_DIMS_V8 if d <= 512], min_roots=1, pseudo=4.0)
    bnd_tab, _ = _fit_table("op_bounds", True, list(NODE_BOUNDS_V8), min_roots=1, pseudo=4.0)
    ini_tab, _ = _fit_table("op_inits", True, list(INIT_MODES_V8), min_roots=1, pseudo=4.0)
    adp_tab, _ = _fit_table("edge_adapters", True, list(EDGE_TYPES_V8), min_roots=1, pseudo=4.0)

    all_roots = {rt for rts in id_to_roots.values() for rt in rts}
    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "tier": tier,
        "round": int(round_idx),
        "primitive_lib": primitive_lib,
        "shuffled_control": bool(shuffled_control),
        "empty": False,
        "n_graphs_fit": len(genomes),
        "n_unique_roots": len(all_roots),
        "exploration_floor": exploration_floor,
        "skeleton": {
            "n_int": sk_n.get("_", _u([str(k) for k in range(2, 13)])),
            "edge_ratio_bin": sk_er.get("_", _u(list(EDGE_RATIO_BINS_V8))),
            "p_delay_bin": sk_pd.get("_", _u(["0.0", "0.2", "0.4", "0.6"])),
            "n_self_loops": sk_sl.get("_", _u(["0", "1", "2", "3"])),
            "has_bwd": sk_bw.get("_", _u(["0", "1"])),
            "uses_register": sk_reg.get("_", _u(["0", "1"])),
            "has_2pass_feedback": sk_fb.get("_", _u(["0", "1"])),
            "has_switchboard": sk_sw.get("_", _u(["0", "1"])),
            "delays": sk_dl.get("_", _u([str(d) for d in DELAY_CHOICES_V8 if d >= 1])),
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
            "roles": top_roles[:10],
            "pairs": top_pairs[:10],
            "triples": top_trips[:8],
            "triangles": top_tris[:8],
        },
    }


def fit_multitier_markov_v9(
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_confirmed: list[dict],
    primitive_lib: str = "evo9",
    min_triple_roots: int = 4,
    round_idx: int = 1,
    shuffle_scores_seed: int | None = None,
) -> dict:
    """Fit NM Labs Evo9 3-Tier Quality-Focused Graph Markov Bundle (`broad_top25`, `elite_top5`, `specialist`)."""
    shuf_rng = random.Random(shuffle_scores_seed) if shuffle_scores_seed is not None else None

    genomes: dict[str, GenesisGraphV9] = {}
    id_to_roots: dict[str, list[str]] = {}
    for r in rung0_rows:
        if r.get("kind") != "genesis_v9":
            continue
        cid = r["id"]
        if cid not in genomes:
            genomes[cid] = GenesisGraphV9.from_dict(r["genome"])
            roots = r.get("root_founders") or [cid]
            id_to_roots[cid] = sorted({str(x) for x in roots})

    if not genomes:
        return {"round": round_idx, "primitive_lib": primitive_lib, "empty": True, "tiers": {}}

    feats_by_id = {cid: _extract_graph_features_v9(g) for cid, g in genomes.items()}

    # Completed comparable cohorts — favor QUALITY Q over speed!
    r0_bpt = {r["id"]: float(r["val_bpt"]) for r in rung0_rows if r.get("kind") == "genesis_v9" and r["id"] in genomes and r.get("stable") and r.get("val_bpt", 99.0) < 6.0}
    r1_q = {r["id"]: float(r["rung1_mean"]) for r in rung1_rows if r.get("kind") == "genesis_v9" and r["id"] in genomes and r.get("stable")}
    r2_q = {r["id"]: float(r.get("quality_q", r.get("raw_overall", 0.0))) for r in rung2_confirmed if r.get("kind", "genesis_v9") == "genesis_v9" and r["id"] in genomes}

    # Specialist cohort score maps (from R2 confirmed & R1 stable)
    r2_reason = {r["id"]: float(r.get("axes", {}).get("reasoning", 0.0)) for r in rung2_confirmed if r["id"] in genomes}
    r2_mem = {r["id"]: float(r.get("axes", {}).get("memory", 0.0)) for r in rung2_confirmed if r["id"] in genomes}
    r2_know = {r["id"]: float(r.get("axes", {}).get("knowledge_weighted", 0.0)) for r in rung2_confirmed if r["id"] in genomes}
    r2_noreg = {r["id"]: float(r.get("quality_q", r.get("raw_overall", 0.0))) for r in rung2_confirmed if r["id"] in genomes and not genomes[r["id"]].uses_register}

    if shuf_rng is not None:
        for d in (r0_bpt, r1_q, r2_q, r2_reason, r2_mem, r2_know, r2_noreg):
            if len(d) >= 2:
                ks = sorted(d.keys())
                vs = [d[k] for k in ks]
                shuf_rng.shuffle(vs)
                for k, v in zip(ks, vs):
                    d[k] = v

    def _build_cohorts_for_tier(tier: str) -> list[tuple[str, float, list[str], dict[str, float], dict[str, float]]]:
        out = []

        def _add(name: str, cw: float, smap: dict[str, float], higher: bool, cap: float):
            if len(smap) < 2:
                return
            ids = sorted(smap.keys())
            pw = _cap_family_weights(_tier_weights(smap, higher_is_better=higher, tier=tier), id_to_roots, cap)
            uw = _cap_family_weights({cid: 1.0 for cid in ids}, id_to_roots, cap)
            out.append((name, cw, ids, pw, uw))

        if tier == "specialist":
            _add("r2_reason", 0.30, r2_reason, True, 0.08)
            _add("r2_mem", 0.25, r2_mem, True, 0.08)
            _add("r2_know", 0.25, r2_know, True, 0.08)
            _add("r2_noreg", 0.20, r2_noreg, True, 0.08)
            if not out:
                _add("r1_q", 0.65, r1_q, True, 0.06)
                _add("r0_bpt", 0.35, r0_bpt, False, 0.05)
        else:
            _add("r0_bpt", 0.15 if tier == "elite_top5" else 0.25, r0_bpt, False, 0.05)
            _add("r1_q", 0.40 if tier == "elite_top5" else 0.45, r1_q, True, 0.06)
            _add("r2_q", 0.45 if tier == "elite_top5" else 0.30, r2_q, True, 0.08)
        return out

    tier_cfg = {
        "broad_top25": (0.18, 1.9),
        "elite_top5": (0.10, 2.5),
        "specialist": (0.14, 2.2),
    }
    tiers = {}
    for tname, (flr, clmp) in tier_cfg.items():
        cohs = _build_cohorts_for_tier(tname)
        tiers[tname] = _fit_single_tier_v9(
            tname, genomes, feats_by_id, id_to_roots, cohs,
            primitive_lib=primitive_lib, exploration_floor=flr,
            min_triple_roots=min_triple_roots, ll_clamp=clmp,
            round_idx=round_idx, shuffled_control=(shuffle_scores_seed is not None),
        )

    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "round": int(round_idx),
        "primitive_lib": primitive_lib,
        "shuffled_control": shuffle_scores_seed is not None,
        "empty": False,
        "n_graphs_fit": len(genomes),
        "n_unique_roots": len({rt for rts in id_to_roots.values() for rt in rts}),
        "n_r1_fit": len(r1_q),
        "n_r2_confirmed_fit": len(r2_q),
        "tiers": tiers,
    }


def sample_from_markov_tier_v9(
    tier_model: dict,
    rng: random.Random,
    temp: float = 0.85,
    max_state: int = 2048,
    primitive_lib: str = "evo9",
    allow_register: bool = True,
    allow_feedback: bool = True,
    allow_switchboard: bool = True,
) -> tuple[GenesisGraphV9, dict]:
    """Sample a brand-new Evo9 graph from one fitted tier using learned skeleton + 2-sweep Gibbs factor sampling."""
    if not tier_model or tier_model.get("empty"):
        g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib,
                                     allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard)
        return g, {"fallback_uniform": True, "tier": "uniform", "used_bwd_contexts": 0, "used_fwd_contexts": 0}

    op_pool = [op for op in ops_for_lib_v9(primitive_lib) if (allow_register or op not in REGISTER_OPS_V9)]
    unif_p = 1.0 / max(1, len(op_pool))
    unif_op = {op: unif_p for op in op_pool}
    sk = tier_model["skeleton"]
    role_tab = tier_model.get("role_ops", {})
    pair_tab = tier_model.get("pair_ops", {})
    trip_tab = tier_model.get("triple_ops", {})
    tri_tab = tier_model.get("tri_fanin_ops", {})
    dim_tab = tier_model.get("op_dims", {})
    bnd_tab = tier_model.get("op_bounds", {})
    ini_tab = tier_model.get("op_inits", {})
    adp_tab = tier_model.get("edge_adapters", {})

    for _attempt in range(30):
        n_int = int(_sample_dist(rng, sk["n_int"], temp=temp)[0])
        N = n_int + 2
        er_val = float(_sample_dist(rng, sk.get("edge_ratio_bin", {"2.0": 1.0}), temp=temp)[0])
        target_edges = max(N, min(32, int(round(er_val * N))))
        p_del = float(_sample_dist(rng, sk["p_delay_bin"], temp=temp)[0])
        n_sl = int(_sample_dist(rng, sk["n_self_loops"], temp=temp)[0]) if p_del > 0.0 else 0
        want_bwd = (_sample_dist(rng, sk["has_bwd"], temp=temp)[0] == "1") and (p_del > 0.0)
        want_reg = allow_register and (primitive_lib == "evo9") and (_sample_dist(rng, sk.get("uses_register", {"0": 0.4, "1": 0.6}), temp=temp)[0] == "1")
        want_fb = allow_feedback and (_sample_dist(rng, sk.get("has_2pass_feedback", {"0": 0.85, "1": 0.15}), temp=temp)[0] == "1")
        want_sw = allow_switchboard and (_sample_dist(rng, sk.get("has_switchboard", {"0": 0.85, "1": 0.15}), temp=temp)[0] == "1")

        raw_edges: list[tuple[int, int, int]] = []
        if n_sl > 0:
            for u in rng.sample(range(1, N - 1), k=min(n_sl, n_int)):
                raw_edges.append((u, u, int(_sample_dist(rng, sk["delays"], temp=temp)[0])))
        if want_bwd and n_int >= 2:
            for _ in range(rng.choice((1, 2))):
                s = rng.randint(2, N - 2)
                d = rng.randint(1, s - 1)
                raw_edges.append((s, d, int(_sample_dist(rng, sk["delays"], temp=temp)[0])))

        for _ in range(max(1, target_edges - len(raw_edges))):
            if rng.random() < p_del:
                raw_edges.append((rng.randint(0, N - 2), rng.randint(1, N - 1), int(_sample_dist(rng, sk["delays"], temp=temp)[0])))
            else:
                s = rng.randint(0, N - 2)
                raw_edges.append((s, rng.randint(s + 1, N - 1), 0))

        sk_edges_try = [EdgeGeneV8(s, d, dl, "direct", 0) for s, d, dl in sorted(set(raw_edges))]
        dummy_nodes = tuple([NodeGeneV8(128, "input")] + [NodeGeneV8(128, "add")] * n_int + [NodeGeneV8(128, "output")])
        sk_g = GenesisGraphV9(dummy_nodes, tuple(sk_edges_try))
        if not sk_g.is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_int))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                raw_edges.append((a, b, 0))
            sk_g = GenesisGraphV9(dummy_nodes, tuple(EdgeGeneV8(s, d, dl, "direct", 0) for s, d, dl in sorted(set(raw_edges))))
        if not sk_g.is_connected or len(sk_g.nodes) < 3:
            continue

        N = len(sk_g.nodes)
        part = partition_graph_v9(sk_g)
        cyc = part["cycle_nodes"]
        in_e: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        out_e: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        self_loops = {e.src for e in sk_g.edges if e.src == e.dst and e.delay >= 1}
        delayed_srcs = {e.src for e in sk_g.edges if e.delay >= 1}
        for e in sk_g.edges:
            in_e[e.dst].append(e)
            out_e[e.src].append(e)
        roles = {u: _node_role(u, cyc, self_loops, len(in_e[u])) for u in range(1, N - 1)}

        eff_pool = op_pool if want_reg else [op for op in op_pool if op not in REGISTER_OPS_V9]
        eff_unif = 1.0 / max(1, len(eff_pool))
        ops: dict[int, str] = {0: "INPUT", N - 1: "OUTPUT"}
        for u in range(1, N - 1):
            rd = {op: role_tab.get(roles[u], unif_op).get(op, eff_unif) for op in eff_pool}
            ops[u] = _sample_dist(rng, rd, temp=temp)[0]

        used_bwd, used_fwd = 0, 0

        def _score(u: int):
            r_u = roles[u]
            rd = role_tab.get(r_u, unif_op)
            log_sc = {op: math.log(max(1e-6, rd.get(op, eff_unif))) for op in eff_pool}
            nb, nf = 0, 0
            seen_f: set[tuple] = set()
            preds = [e for e in in_e[u] if e.src != u and e.src in ops]
            for e in preds:
                dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
                direction = "fwd" if e.src < u else "bwd"
                pctx = f"{ops[e.src]}|{dbin}|{direction}|{r_u}"
                fk = ("in", e.src, u, dbin)
                if pctx in pair_tab and fk not in seen_f:
                    seen_f.add(fk)
                    pd = pair_tab[pctx]
                    nb += int(direction == "bwd")
                    nf += int(direction == "fwd")
                    for op in eff_pool:
                        log_sc[op] += 0.85 * math.log(0.15 + 0.85 * max(1e-4, pd.get(op, eff_unif) / eff_unif))
                if 1 <= e.src <= N - 2:
                    for ep in in_e[e.src]:
                        if ep.src in ops and ep.src != e.src and ep.src != u:
                            tctx = f"{ops[ep.src]}->{ops[e.src]}|{dbin}|{r_u}"
                            tfk = ("trp", ep.src, e.src, u, dbin)
                            if tctx in trip_tab and tfk not in seen_f:
                                seen_f.add(tfk)
                                td = trip_tab[tctx]
                                for op in eff_pool:
                                    log_sc[op] += 0.65 * math.log(0.20 + 0.80 * max(1e-4, td.get(op, eff_unif) / eff_unif))
            for eo in out_e[u]:
                dst = eo.dst
                if dst == u or not (1 <= dst <= N - 2) or dst not in ops:
                    continue
                dbin = "d0" if eo.delay == 0 else ("d1" if eo.delay == 1 else "dk")
                direction = "fwd" if u < dst else "bwd"
                ofk = ("out", u, dst, dbin)
                if ofk in seen_f:
                    continue
                if any(f"{op}|{dbin}|{direction}|{roles[dst]}" in pair_tab for op in eff_pool):
                    seen_f.add(ofk)
                    nb += int(direction == "bwd")
                    nf += int(direction == "fwd")
                    dst_op = ops[dst]
                    for op in eff_pool:
                        pd = pair_tab.get(f"{op}|{dbin}|{direction}|{roles[dst]}")
                        pv = pd.get(dst_op, eff_unif) if pd is not None else eff_unif
                        log_sc[op] += 0.55 * math.log(0.15 + 0.85 * max(1e-4, pv / eff_unif))
            if len(preds) >= 2:
                s_ops = sorted(ops[e.src] for e in preds[:2])
                trictx = f"{s_ops[0]}+{s_ops[1]}|{r_u}"
                if trictx in tri_tab:
                    trd = tri_tab[trictx]
                    for op in eff_pool:
                        log_sc[op] += 0.70 * math.log(0.20 + 0.80 * max(1e-4, trd.get(op, eff_unif) / eff_unif))
            ml = max(log_sc.values())
            exps = {op: math.exp(log_sc[op] - ml) for op in eff_pool}
            se = sum(exps.values()) or 1.0
            return {op: exps[op] / se for op in eff_pool}, nb, nf

        for sweep in range(2):
            order = list(range(1, N - 1))
            if sweep == 1:
                rng.shuffle(order)
            sb, sf = 0, 0
            for u in order:
                du, nb, nf = _score(u)
                ops[u] = _sample_dist(rng, du, temp=temp)[0]
                sb += nb
                sf += nf
            if sweep == 1:
                used_bwd, used_fwd = sb, sf

        d_in = rng.choice((64, 96, 128, 192, 256))
        d_out = rng.choice((64, 96, 128, 192, 256))
        nodes_final = [NodeGeneV8(d_in, "input", "none", rng.choice(INIT_MODES_V8) if 0 in delayed_srcs else "zeros")]
        for u in range(1, N - 1):
            op = ops[u]
            ck = f"{op}|{'c' if u in cyc else 'a'}"
            dm = int(_sample_dist(rng, dim_tab.get(ck, {str(d): 1.0 for d in (64, 96, 128, 192, 256, 384, 512)}), temp=temp)[0])
            bn = _sample_dist(rng, bnd_tab.get(ck, {"none": 0.5, "rmsnorm": 0.25, "tanh_clamp": 0.25}), temp=temp)[0]
            im = _sample_dist(rng, ini_tab.get(op, {m: 0.2 for m in INIT_MODES_V8}), temp=temp)[0] if u in delayed_srcs else "zeros"
            nodes_final.append(NodeGeneV8(dm, op, bn, im))
        nodes_final.append(NodeGeneV8(d_out, "output", rng.choice(("none", "rmsnorm")), "zeros"))

        edges_final = []
        for e in sk_g.edges:
            dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
            ak = f"{dbin}|{'c' if (e.src in cyc or e.dst in cyc) else 'a'}"
            et = _sample_dist(rng, adp_tab.get(ak, {x: 1.0 / 3.0 for x in EDGE_TYPES_V8}), temp=temp)[0]
            mp = max_port_for_op_v9(nodes_final[e.dst].op)
            edges_final.append(EdgeGeneV8(e.src, e.dst, e.delay, et, rng.randint(0, mp) if mp > 0 else 0))

        # Fair 3-input wiring for ternary & reg_write
        for u in range(1, N - 1):
            if (nodes_final[u].op in TERNARY_OPS_V8 or nodes_final[u].op == "reg_write") and rng.random() < 0.65:
                cur_in = [e for e in edges_final if e.dst == u]
                used_p = {e.port for e in cur_in}
                used_sig = {(e.src, e.delay) for e in cur_in}
                for p_slot in range(3):
                    if p_slot in used_p:
                        continue
                    cands = [(s, 0) for s in range(0, u) if (s, 0) not in used_sig]
                    if p_del > 0.0:
                        for s in range(0, N - 1):
                            dl = int(_sample_dist(rng, sk["delays"], temp=temp)[0])
                            if (s, dl) not in used_sig:
                                cands.append((s, dl))
                    if cands:
                        sp, dp = rng.choice(cands)
                        edges_final.append(EdgeGeneV8(sp, u, dp, rng.choice(EDGE_TYPES_V8), p_slot))
                        used_p.add(p_slot)
                        used_sig.add((sp, dp))

        fb = None
        if want_fb and N >= 4:
            st = rng.randint(1, N - 2)
            en = min(N - 2, st + rng.randint(0, min(2, N - 2 - st)))
            fb = FeedbackGeneV9(True, st, en, en, st, gated=True, disable_fb_control=False)

        sbs = []
        if want_sw and N >= 3:
            ni = rng.randint(1, N - 2)
            n_br = rng.choice((2, 4))
            br_pool = [op for op in BRANCH_OPS_V9 if (want_reg or op != "reg_read")]
            bops = ["identity"] if rng.random() < 0.70 else []
            while len(bops) < n_br:
                bops.append(rng.choice([op for op in br_pool if op != "identity"]))
            sbs.append(SwitchboardGeneV9(ni, tuple(bops), rng.choice((64, 96, 128, 192))))

        g = GenesisGraphV9(tuple(nodes_final), tuple(edges_final), feedback=fb, switchboards=tuple(sbs))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            return g, {
                "fallback_uniform": False,
                "tier": tier_model.get("tier", "unknown"),
                "temp": round(float(temp), 3),
                "used_bwd_contexts": int(used_bwd),
                "used_fwd_contexts": int(used_fwd),
            }

    g = sample_random_genesis_v9(rng, max_state=max_state, primitive_lib=primitive_lib,
                                 allow_register=allow_register, allow_feedback=allow_feedback, allow_switchboard=allow_switchboard)
    return g, {"fallback_uniform": True, "tier": "uniform", "used_bwd_contexts": 0, "used_fwd_contexts": 0}
