"""Connectivity-Conditioned Performance-Weighted Graph Markov Generator for Evo8 (v2 Audited).

Incorporates all scientific fixes from Astra's Evo8 review:
  1. ZERO promotion-policy leakage: estimates performance log-lift strictly WITHIN each evaluated cohort
     (R0_stable, R1_stable, R2_confirmed) against that SAME cohort's unweighted (family-capped) counts,
     then combines cohort log-lifts. Flat scores yield EXACTLY neutral lift regardless of admission policy!
  2. Exact iterative water-filling family vote cap: guarantees no root-founder family exceeds
     `max(max_family_share, 1 / n_roots)` AFTER normalization, crediting ALL root founders on crossovers.
  3. Per-continuation support threshold: under-supported continuations (`roots < min_roots`) are clamped to
     neutral log-lift `0.0` (never boosted by 1-root singletons!).
  4. Operative backward-feedback sampling: uses 2 shuffled-order Gibbs resampling sweeps scoring BOTH
     incoming AND outgoing forward/backward directed pairs, 2-hop triples, and fan-in triangles!
  5. Learned skeleton edge-density (`edge_ratio_bin`) + matched shuffled-score control (`fit_shuffled_markov_model_v8`).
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
    GenesisGraphV8,
    NodeGeneV8,
    max_port_for_op,
    ops_for_lib,
    partition_graph_v8,
)

EDGE_RATIO_BINS_V8: tuple[str, ...] = ("1.0", "1.5", "2.0", "2.5", "3.0")


def _node_role(u: int, cyc: set[int], self_loops: set[int], in_deg: int) -> str:
    if u in self_loops:
        return "self_loop"
    if u in cyc:
        return "cycle_node"
    if in_deg >= 2:
        return "multi_in"
    return "chain"


def _snap_edge_ratio(r: float) -> str:
    bins = [float(b) for b in EDGE_RATIO_BINS_V8]
    best = min(bins, key=lambda b: abs(b - r))
    return f"{best:.1f}"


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
    pair_trans: list[tuple[str, str]] = []
    triple_trans: list[tuple[str, str]] = []
    tri_fanin: list[tuple[str, str]] = []
    edge_adapters: list[tuple[str, str]] = []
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
            if 1 <= e.src <= N - 2:
                for ep in in_edges[e.src]:
                    if ep.src != e.src and ep.src != e.dst:
                        gp_op = "INPUT" if ep.src == 0 else g.nodes[ep.src].op
                        tctx = f"{gp_op}->{src_op}|{dbin}|{roles[e.dst]}"
                        triple_trans.append((tctx, dst_op))

    for u in range(1, N - 1):
        srcs = [e for e in in_edges[u] if e.src != u]
        if len(srcs) >= 2:
            s_ops = sorted(("INPUT" if e.src == 0 else g.nodes[e.src].op) for e in srcs[:2])
            tri_fanin.append((f"{s_ops[0]}+{s_ops[1]}|{roles[u]}", g.nodes[u].op))

    return {
        "n_int": n_int,
        "edge_ratio_bin": _snap_edge_ratio(n_edges / max(1.0, float(N))),
        "p_delay_bin": f"{round(min(0.6, n_del / max(1.0, float(n_edges))) * 5.0) / 5.0:.1f}",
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
    """Convert raw scores within a single cohort to bounded importance weights.
    Flat scores (zero variance) return IDENTICAL weights (1.0) so lift is strictly neutral!"""
    if not values:
        return {}
    xs = list(values.values())
    q_spread = statistics.pstdev(xs) if len(xs) >= 2 else 0.0
    if q_spread < 1e-9:
        return {k: 1.0 for k in values}
    med = statistics.median(xs)
    out = {}
    for k, v in values.items():
        z = ((v - med) / q_spread) if higher_is_better else ((med - v) / q_spread)
        zc = max(-2.0, min(3.0, z))
        out[k] = float(math.exp(zc / max(0.2, temp)))
    return out


def _cap_family_weights(
    id_weights: dict[str, float],
    id_to_roots: dict[str, str | list[str]],
    max_family_share: float = 0.06,
) -> dict[str, float]:
    """Exact iterative graph-weight projection onto the capped root-share simplex!
    Works identically for single-root AND mixed-ancestry crossover graphs: guarantees every
    root founder's exact split share <= max(max_family_share, 1 / n_roots) AFTER normalization."""
    if not id_weights:
        return {}
    clean_w = {cid: max(0.0, float(w)) for cid, w in id_weights.items()}
    orig_tot = sum(clean_w.values())
    if orig_tot <= 0.0:
        return {cid: 0.0 for cid in clean_w}

    norm_roots: dict[str, list[str]] = {}
    all_roots: set[str] = set()
    for cid in clean_w:
        raw_r = id_to_roots.get(cid, cid)
        rlist = [str(raw_r)] if isinstance(raw_r, str) else [str(x) for x in (raw_r or [cid])]
        rlist = sorted(set(rlist))
        norm_roots[cid] = rlist
        all_roots.update(rlist)

    n_fams = len(all_roots)
    eff_cap = max(float(max_family_share), 1.0 / max(1, n_fams))

    # Iterative multiplicative projection directly on graph weights (exact even with arbitrary crossover overlaps!)
    cur = {cid: w / orig_tot for cid, w in clean_w.items()}
    for _ in range(60):
        split: dict[str, float] = defaultdict(float)
        for cid, w in cur.items():
            rlist = norm_roots[cid]
            sh = w / float(len(rlist))
            for rt in rlist:
                split[rt] += sh
        over = {rt: sh for rt, sh in split.items() if sh > eff_cap + 1e-11}
        if not over:
            break
        # Scale down every graph touching any over-cap root, and preserve uncapped mass smoothly
        for cid, w in list(cur.items()):
            r_over = [rt for rt in norm_roots[cid] if rt in over]
            if r_over:
                cur[cid] = w * min(eff_cap / over[rt] for rt in r_over)
        s_now = sum(cur.values())
        if s_now <= 0.0:
            break
        # Redistribute freed mass ONLY to graphs with ZERO roots at/above cap so capped roots stay pinned!
        at_cap = set(over.keys()) | {rt for rt, sh in split.items() if sh >= eff_cap - 1e-11}
        free_ids = [cid for cid in cur if not any(rt in at_cap for rt in norm_roots[cid])]
        free_sum = sum(cur[cid] for cid in free_ids)
        rem = 1.0 - s_now
        if free_ids and free_sum > 0.0 and rem > 0.0:
            mult_f = (free_sum + rem) / free_sum
            for cid in free_ids:
                cur[cid] *= mult_f
        else:
            inv = 1.0 / s_now
            for cid in cur:
                cur[cid] *= inv

    return {cid: w * orig_tot for cid, w in cur.items()}


def _cohort_log_lifts(
    cohort_ids: list[str],
    perf_weights: dict[str, float],
    unif_weights: dict[str, float],
    feats_by_id: dict[str, dict],
    id_to_roots: dict[str, list[str]],
    feat_key: str,
    is_cond: bool,
    all_vals: list[str],
    pseudo: float = 5.0,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, set[str]]], dict[str, float]]:
    """Compute strictly WITHIN-COHORT smoothed log-lift comparing `perf_weights` vs `unif_weights`
    on the EXACT SAME cohort of organisms! When scores are flat, `perf_weights == unif_weights` -> log_lift == 0.0!"""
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
                v_s = str(val)
                e_tab[ctx][v_s] += ew
                p_tab[ctx][v_s] += pw
                for rt in roots:
                    r_tab[ctx][v_s].add(rt)
        else:
            vals = ft if isinstance(ft, (list, tuple, set)) else [ft]
            for val in set(vals):
                v_s = str(val)
                e_tab["_"][v_s] += ew
                p_tab["_"][v_s] += pw
                for rt in roots:
                    r_tab["_"][v_s].add(rt)

    log_lifts: dict[str, dict[str, float]] = {}
    ctx_support: dict[str, float] = {}
    k_vals = max(1, len(all_vals))

    for ctx in p_tab:
        emap = e_tab[ctx]
        pmap = p_tab[ctx]
        tot_e = sum(emap.values())
        tot_p = sum(pmap.values())
        ctx_support[ctx] = tot_p
        if tot_p <= 1e-9 or tot_e <= 1e-9:
            continue
        ll_map: dict[str, float] = {}
        for v in all_vals:
            ev = emap.get(v, 0.0)
            pv = pmap.get(v, 0.0)
            # Empirical prior rate inside THIS cohort (shrinks low-count values to log_lift == 0.0!)
            prior_rate = (pv + 1.0) / (tot_p + k_vals)
            rate_e = (ev + pseudo * prior_rate) / (tot_e + pseudo)
            rate_p = (pv + pseudo * prior_rate) / (tot_p + pseudo)
            ratio = max(0.15, min(6.0, rate_e / max(1e-9, rate_p)))
            ll_map[v] = math.log(ratio)
        log_lifts[ctx] = ll_map

    return log_lifts, r_tab, ctx_support


def fit_markov_graph_model_v8(
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_confirmed: list[dict],
    primitive_lib: str = "extended",
    exploration_floor: float = 0.20,
    min_triple_roots: int = 4,
    round_idx: int = 1,
    shuffle_scores_seed: int | None = None,
) -> dict:
    """Fit a zero-leakage connectivity-conditioned Graph Markov Model using strictly within-cohort lifts!

    If `shuffle_scores_seed` is provided, randomly permutes scores WITHIN each cohort to construct
    Astra's matched shuffled-score structural control (same skeleton prior, zero learned signal!).
    """
    op_pool = list(ops_for_lib(primitive_lib))
    shuf_rng = random.Random(shuffle_scores_seed) if shuffle_scores_seed is not None else None

    genomes: dict[str, GenesisGraphV8] = {}
    id_to_roots: dict[str, list[str]] = {}
    for r in rung0_rows:
        if r.get("kind") != "genesis_v8":
            continue
        cid = r["id"]
        if cid not in genomes:
            genomes[cid] = GenesisGraphV8.from_dict(r["genome"])
            roots = r.get("root_founders") or [cid]
            id_to_roots[cid] = sorted({str(x) for x in roots})

    if not genomes:
        return {"round": round_idx, "primitive_lib": primitive_lib, "empty": True}

    feats_by_id = {cid: _extract_graph_features(g) for cid, g in genomes.items()}

    # Build strictly separate cohorts (each evaluated ONLY against its own unweighted members!)
    r0_bpt = {
        r["id"]: float(r["val_bpt"])
        for r in rung0_rows
        if r.get("kind") == "genesis_v8" and r["id"] in genomes and r.get("stable") and r.get("val_bpt", 99.0) < 6.0
    }
    r1_acc = {
        r["id"]: float(r["rung1_mean"])
        for r in rung1_rows
        if r.get("kind") == "genesis_v8" and r["id"] in genomes and r.get("stable")
    }
    r2_acc = {
        r["id"]: float(r["raw_overall"])
        for r in rung2_confirmed
        if r.get("kind", "genesis_v8") == "genesis_v8" and r["id"] in genomes
    }
    r0_surv = {
        r["id"]: (1.0 if (r.get("stable") and r.get("val_bpt", 99.0) < 6.0) else 0.0)
        for r in rung0_rows
        if r.get("kind") == "genesis_v8" and r["id"] in genomes
    }

    if shuf_rng is not None:
        for d in (r0_bpt, r1_acc, r2_acc, r0_surv):
            if len(d) >= 2:
                ks = sorted(d.keys())
                vs = [d[k] for k in ks]
                shuf_rng.shuffle(vs)
                for k, v in zip(ks, vs):
                    d[k] = v

    cohorts: list[tuple[str, float, list[str], dict[str, float], dict[str, float]]] = []

    def _add_cohort(name: str, weight: float, score_map: dict[str, float], higher: bool, temp: float, fam_cap: float) -> None:
        if len(score_map) < 2:
            return
        ids = sorted(score_map.keys())
        raw_p = _standardized_weights(score_map, higher_is_better=higher, temp=temp)
        pw = _cap_family_weights(raw_p, id_to_roots, fam_cap)
        uw = _cap_family_weights({cid: 1.0 for cid in ids}, id_to_roots, fam_cap)
        cohorts.append((name, weight, ids, pw, uw))

    _add_cohort("r0_bpt", 0.25, r0_bpt, higher=False, temp=1.0, fam_cap=0.05)
    _add_cohort("r1_acc", 0.45, r1_acc, higher=True, temp=0.80, fam_cap=0.06)
    _add_cohort("r2_acc", 0.30, r2_acc, higher=True, temp=0.70, fam_cap=0.08)
    # Separate R0 stability survival signal (strictly neutral if 100% are stable!)
    if len(set(r0_surv.values())) >= 2:
        _add_cohort("r0_surv", 0.15, r0_surv, higher=True, temp=1.2, fam_cap=0.05)

    def _fit_feature_table(
        feat_key: str,
        is_cond: bool,
        all_vals: list[str],
        min_roots: int = 2,
        pseudo: float = 5.0,
        track_top: bool = False,
    ) -> tuple[dict[str, dict[str, float]], list[dict]]:
        # Aggregate within-cohort log-lifts + union of independent supporting roots per (ctx, val)!
        combined_ll: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        combined_w: dict[str, float] = defaultdict(float)
        all_roots_cv: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        tot_support: dict[str, float] = defaultdict(float)

        for _cname, cweight, cids, pw, uw in cohorts:
            lls, rtab, csup = _cohort_log_lifts(
                cids, pw, uw, feats_by_id, id_to_roots, feat_key, is_cond, all_vals, pseudo=pseudo
            )
            for ctx, ll_map in lls.items():
                combined_w[ctx] += cweight
                tot_support[ctx] += csup.get(ctx, 0.0)
                for v, lv in ll_map.items():
                    combined_ll[ctx][v] += cweight * lv
                for v, rset in rtab[ctx].items():
                    all_roots_cv[ctx][v].update(rset)

        unif = 1.0 / max(1, len(all_vals))
        out_tab: dict[str, dict[str, float]] = {}
        top_lifts: list[dict] = []

        ctxs = ["_"] if not is_cond else sorted(combined_ll.keys())
        for ctx in ctxs:
            if is_cond and tot_support.get(ctx, 0.0) < 3.0:
                continue
            cw = combined_w.get(ctx, 0.0) or 1.0
            # Per-continuation support guard (Astra Bug #6b): any value with < min_roots gets log_lift = 0.0!
            raw_scores: dict[str, float] = {}
            supported_vals: list[str] = []
            for v in all_vals:
                n_rt = len(all_roots_cv[ctx][v])
                if n_rt >= min_roots:
                    supported_vals.append(v)
                    ll_v = max(-1.8, min(1.8, combined_ll[ctx].get(v, 0.0) / cw))
                    raw_scores[v] = math.exp(ll_v)
                else:
                    raw_scores[v] = 1.0  # strictly neutral (backs off cleanly, never boosted by a singleton!)

            if is_cond and not supported_vals:
                continue

            s_tot = sum(raw_scores.values()) or 1.0
            dist = {
                v: round((1.0 - exploration_floor) * (raw_scores[v] / s_tot) + exploration_floor * unif, 5)
                for v in all_vals
            }
            out_tab[ctx] = dist

            if track_top:
                for v in supported_vals:
                    lift = dist[v] / max(1e-6, unif)
                    if lift >= 1.30:
                        top_lifts.append({
                            "ctx": ctx,
                            "val": v,
                            "prob": round(dist[v], 4),
                            "lift": round(lift, 2),
                            "roots": int(len(all_roots_cv[ctx][v])),
                        })

        top_lifts.sort(key=lambda x: (-x["lift"], -x["roots"]))
        return out_tab, top_lifts[:25]

    sk_n, _ = _fit_feature_table("n_int", False, [str(k) for k in range(3, 13)], min_roots=1, pseudo=4.0)
    sk_er, _ = _fit_feature_table("edge_ratio_bin", False, list(EDGE_RATIO_BINS_V8), min_roots=1, pseudo=4.0)
    sk_pd, _ = _fit_feature_table("p_delay_bin", False, ["0.0", "0.2", "0.4", "0.6"], min_roots=1, pseudo=4.0)
    sk_sl, _ = _fit_feature_table("n_self_loops", False, ["0", "1", "2", "3"], min_roots=1, pseudo=4.0)
    sk_bw, _ = _fit_feature_table("has_bwd", False, ["0", "1"], min_roots=1, pseudo=4.0)
    sk_dl, _ = _fit_feature_table("delays", False, [str(d) for d in DELAY_CHOICES_V8 if d >= 1], min_roots=1, pseudo=4.0)

    def _unif_dict(vals: list[str]) -> dict[str, float]:
        u = round(1.0 / max(1, len(vals)), 5)
        return {v: u for v in vals}

    role_tab, top_roles = _fit_feature_table("role_ops", True, op_pool, min_roots=2, pseudo=4.0, track_top=True)
    pair_tab, top_pairs = _fit_feature_table("pair_trans", True, op_pool, min_roots=3, pseudo=6.0, track_top=True)
    trip_tab, top_trips = _fit_feature_table("triple_trans", True, op_pool, min_roots=min_triple_roots, pseudo=8.0, track_top=True)
    tri_tab, top_tris = _fit_feature_table("tri_fanin", True, op_pool, min_roots=3, pseudo=6.0, track_top=True)
    dim_tab, _ = _fit_feature_table("op_dims", True, [str(d) for d in NODE_DIMS_V8 if d <= 512], min_roots=1, pseudo=4.0)
    bnd_tab, _ = _fit_feature_table("op_bounds", True, list(NODE_BOUNDS_V8), min_roots=1, pseudo=4.0)
    ini_tab, _ = _fit_feature_table("op_inits", True, list(INIT_MODES_V8), min_roots=1, pseudo=4.0)
    adp_tab, _ = _fit_feature_table("edge_adapters", True, list(EDGE_TYPES_V8), min_roots=1, pseudo=4.0)

    all_unique_roots = {rt for rts in id_to_roots.values() for rt in rts}
    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "round": int(round_idx),
        "primitive_lib": primitive_lib,
        "shuffled_control": shuffle_scores_seed is not None,
        "empty": False,
        "n_graphs_fit": len(genomes),
        "n_unique_roots": len(all_unique_roots),
        "n_r1_fit": len(r1_acc),
        "n_r2_confirmed_fit": len(r2_acc),
        "exploration_floor": exploration_floor,
        "skeleton": {
            "n_int": sk_n.get("_", _unif_dict([str(k) for k in range(3, 13)])),
            "edge_ratio_bin": sk_er.get("_", _unif_dict(list(EDGE_RATIO_BINS_V8))),
            "p_delay_bin": sk_pd.get("_", _unif_dict(["0.0", "0.2", "0.4", "0.6"])),
            "n_self_loops": sk_sl.get("_", _unif_dict(["0", "1", "2", "3"])),
            "has_bwd": sk_bw.get("_", _unif_dict(["0", "1"])),
            "delays": sk_dl.get("_", _unif_dict([str(d) for d in DELAY_CHOICES_V8 if d >= 1])),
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


def fit_shuffled_markov_model_v8(
    rung0_rows: list[dict],
    rung1_rows: list[dict],
    rung2_confirmed: list[dict],
    primitive_lib: str = "extended",
    exploration_floor: float = 0.20,
    min_triple_roots: int = 4,
    round_idx: int = 1,
    seed: int = 99991,
) -> dict:
    """Fit Astra's matched shuffled-score control: identical skeleton prior & constraints, zero learned signal."""
    return fit_markov_graph_model_v8(
        rung0_rows, rung1_rows, rung2_confirmed,
        primitive_lib=primitive_lib,
        exploration_floor=exploration_floor,
        min_triple_roots=min_triple_roots,
        round_idx=round_idx,
        shuffle_scores_seed=seed,
    )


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
    """Sample a brand-new zero-template graph using learned skeleton + 2-sweep Gibbs factor sampling
    so BOTH forward AND backward feedback contexts actively shape recurrent mechanisms!"""
    from evo_v8_genesis import sample_random_genesis_v8

    if not model or model.get("empty"):
        g = sample_random_genesis_v8(rng, max_state=max_state, primitive_lib=primitive_lib)
        return g, {
            "fallback_uniform": True, "canonicalized_changed": False, "op_log_prob": 0.0,
            "temp": temp, "used_bwd_contexts": 0, "used_fwd_contexts": 0,
        }

    op_pool = list(ops_for_lib(primitive_lib))
    unif_p = 1.0 / max(1, len(op_pool))
    unif_op = {op: unif_p for op in op_pool}
    sk = model["skeleton"]
    role_tab = model.get("role_ops", {})
    pair_tab = model.get("pair_ops", {})
    trip_tab = model.get("triple_ops", {})
    tri_tab = model.get("tri_fanin_ops", {})
    dim_tab = model.get("op_dims", {})
    bnd_tab = model.get("op_bounds", {})
    ini_tab = model.get("op_inits", {})
    adp_tab = model.get("edge_adapters", {})
    er_dist = sk.get("edge_ratio_bin", {b: 0.2 for b in EDGE_RATIO_BINS_V8})

    for _attempt in range(30):
        # 1. Sample graph skeleton (including learned edge density!)
        n_int_s, _ = _sample_dist(rng, sk["n_int"], temp=temp)
        n_int = int(n_int_s)
        N = n_int + 2
        er_s, _ = _sample_dist(rng, er_dist, temp=temp)
        target_edges = max(N, min(32, int(round(float(er_s) * N))))
        p_del_s, _ = _sample_dist(rng, sk["p_delay_bin"], temp=temp)
        p_del = float(p_del_s)
        n_sl_s, _ = _sample_dist(rng, sk["n_self_loops"], temp=temp)
        n_sl = int(n_sl_s) if p_del > 0.0 else 0
        has_bwd_s, _ = _sample_dist(rng, sk["has_bwd"], temp=temp)
        want_bwd = (has_bwd_s == "1") and (p_del > 0.0)

        raw_edges: list[tuple[int, int, int]] = []
        if n_sl > 0:
            sl_nodes = rng.sample(range(1, N - 1), k=min(n_sl, n_int))
            for u in sl_nodes:
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((u, u, int(dl_s)))
        if want_bwd and n_int >= 2:
            for _ in range(rng.choice((1, 2))):
                s = rng.randint(2, N - 2)
                d = rng.randint(1, s - 1)
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((s, d, int(dl_s)))

        rem_edges = max(1, target_edges - len(raw_edges))
        for _ in range(rem_edges):
            if rng.random() < p_del:
                s = rng.randint(0, N - 2)
                d = rng.randint(1, N - 1)
                dl_s, _ = _sample_dist(rng, sk["delays"], temp=temp)
                raw_edges.append((s, d, int(dl_s)))
            else:
                s = rng.randint(0, N - 2)
                d = rng.randint(s + 1, N - 1)
                raw_edges.append((s, d, 0))

        # Repair disconnected skeletons ONLY when disconnected (matches random sampler's minimal repair!)
        sk_edges_try = [EdgeGeneV8(s, d, dl, "direct", 0) for s, d, dl in sorted(set(raw_edges))]
        dummy_nodes = tuple([NodeGeneV8(128, "input")] + [NodeGeneV8(128, "add")] * n_int + [NodeGeneV8(128, "output")])
        sk_g = GenesisGraphV8(dummy_nodes, tuple(sk_edges_try))
        if not sk_g.is_connected:
            chain = sorted(rng.sample(range(1, N - 1), k=rng.randint(1, min(4, n_int))))
            pts = [0] + chain + [N - 1]
            for a, b in zip(pts[:-1], pts[1:]):
                raw_edges.append((a, b, 0))
            sk_edges_try = [EdgeGeneV8(s, d, dl, "direct", 0) for s, d, dl in sorted(set(raw_edges))]
            sk_g = GenesisGraphV8(dummy_nodes, tuple(sk_edges_try))
        if not sk_g.is_connected or len(sk_g.nodes) < 3:
            continue

        N = len(sk_g.nodes)
        part = partition_graph_v8(sk_g)
        cyc = part["cycle_nodes"]
        in_e: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        out_e: dict[int, list[EdgeGeneV8]] = defaultdict(list)
        self_loops = {e.src for e in sk_g.edges if e.src == e.dst and e.delay >= 1}
        delayed_srcs = {e.src for e in sk_g.edges if e.delay >= 1}
        for e in sk_g.edges:
            in_e[e.dst].append(e)
            out_e[e.src].append(e)

        roles = {u: _node_role(u, cyc, self_loops, len(in_e[u])) for u in range(1, N - 1)}

        # 2. Initial forward-pass op assignment + 2 shuffled-order Gibbs sweeps (makes BOTH fwd & bwd feedback operative!)
        ops: dict[int, str] = {0: "INPUT", N - 1: "OUTPUT"}
        for u in range(1, N - 1):
            op_init, _ = _sample_dist(rng, role_tab.get(roles[u], unif_op), temp=temp)
            ops[u] = op_init

        used_bwd_ctx = 0
        used_fwd_ctx = 0
        used_trip_ctx = 0
        used_tri_ctx = 0
        log_p = 0.0

        def _score_node_ops(u: int) -> tuple[dict[str, float], int, int, int, int]:
            r_u = roles[u]
            log_sc = {op: math.log(max(1e-6, role_tab.get(r_u, unif_op).get(op, unif_p))) for op in op_pool}
            n_bwd, n_fwd, n_trp, n_tri = 0, 0, 0, 0
            seen_factors: set[tuple] = set()

            # A. Incoming directed pairs (BOTH forward src < u AND backward src > u!) & 2-hop triples
            pred_edges = [e for e in in_e[u] if e.src != u and e.src in ops]
            for e in pred_edges:
                dbin = "d0" if e.delay == 0 else ("d1" if e.delay == 1 else "dk")
                direction = "fwd" if e.src < u else "bwd"
                pctx = f"{ops[e.src]}|{dbin}|{direction}|{r_u}"
                fk = ("in_pair", e.src, u, dbin)
                if pctx in pair_tab and fk not in seen_factors:
                    seen_factors.add(fk)
                    pd = pair_tab[pctx]
                    if direction == "bwd":
                        n_bwd += 1
                    else:
                        n_fwd += 1
                    for op in op_pool:
                        ratio = max(1e-4, pd.get(op, unif_p) / unif_p)
                        log_sc[op] += 0.85 * math.log(0.15 + 0.85 * ratio)

                # 2-hop triple along real directed edges (gp -> src -> u)
                if 1 <= e.src <= N - 2:
                    for ep in in_e[e.src]:
                        if ep.src in ops and ep.src != e.src and ep.src != u:
                            tctx = f"{ops[ep.src]}->{ops[e.src]}|{dbin}|{r_u}"
                            tfk = ("in_trip", ep.src, e.src, u, dbin)
                            if tctx in trip_tab and tfk not in seen_factors:
                                seen_factors.add(tfk)
                                n_trp += 1
                                td = trip_tab[tctx]
                                for op in op_pool:
                                    ratio = max(1e-4, td.get(op, unif_p) / unif_p)
                                    log_sc[op] += 0.65 * math.log(0.20 + 0.80 * ratio)

            # B. Outgoing directed pairs (u -> dst): Bayes factor for candidate op of u given dst's current op!
            for eo in out_e[u]:
                dst = eo.dst
                if dst == u or not (1 <= dst <= N - 2) or dst not in ops:
                    continue
                dbin = "d0" if eo.delay == 0 else ("d1" if eo.delay == 1 else "dk")
                direction = "fwd" if u < dst else "bwd"
                r_dst = roles[dst]
                dst_op = ops[dst]
                ofk = ("out_pair", u, dst, dbin)
                if ofk in seen_factors:
                    continue
                # Check if at least one op in op_pool has a learned outgoing pair table for this arc
                any_hit = False
                for op in op_pool:
                    octx = f"{op}|{dbin}|{direction}|{r_dst}"
                    if octx in pair_tab:
                        any_hit = True
                        break
                if any_hit:
                    seen_factors.add(ofk)
                    if direction == "bwd":
                        n_bwd += 1
                    else:
                        n_fwd += 1
                    for op in op_pool:
                        octx = f"{op}|{dbin}|{direction}|{r_dst}"
                        pd = pair_tab.get(octx)
                        p_val = pd.get(dst_op, unif_p) if pd is not None else unif_p
                        ratio = max(1e-4, p_val / unif_p)
                        log_sc[op] += 0.55 * math.log(0.15 + 0.85 * ratio)

            # C. Incoming fan-in triangle (two distinct predecessors meeting at u)
            if len(pred_edges) >= 2:
                s_ops = sorted(ops[e.src] for e in pred_edges[:2])
                trictx = f"{s_ops[0]}+{s_ops[1]}|{r_u}"
                if trictx in tri_tab:
                    n_tri += 1
                    trd = tri_tab[trictx]
                    for op in op_pool:
                        ratio = max(1e-4, trd.get(op, unif_p) / unif_p)
                        log_sc[op] += 0.70 * math.log(0.20 + 0.80 * ratio)

            max_l = max(log_sc.values())
            exps = {op: math.exp(log_sc[op] - max_l) for op in op_pool}
            s_e = sum(exps.values()) or 1.0
            return {op: exps[op] / s_e for op in op_pool}, n_bwd, n_fwd, n_trp, n_tri

        internal_ids = list(range(1, N - 1))
        for sweep in range(2):
            order = list(internal_ids)
            if sweep == 1:
                rng.shuffle(order)
            sweep_lp = 0.0
            sb, sf, stp, stri = 0, 0, 0, 0
            for u in order:
                dist_u, nb, nf, ntp, ntri = _score_node_ops(u)
                chosen_op, p_ch = _sample_dist(rng, dist_u, temp=temp)
                ops[u] = chosen_op
                sweep_lp += math.log(max(1e-9, p_ch))
                sb += nb
                sf += nf
                stp += ntp
                stri += ntri
            if sweep == 1:
                log_p = sweep_lp
                used_bwd_ctx, used_fwd_ctx, used_trip_ctx, used_tri_ctx = sb, sf, stp, stri

        # 3. Sample dims, bounds, init_modes, and edge adapters conditioned on chosen ops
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

        # Fair 3-input trial for sampled ternary ops (matches sample_random_genesis_v8!)
        for u in range(1, N - 1):
            if nodes_final[u].op in TERNARY_OPS_V8 and rng.random() < 0.65:
                cur_in = [e for e in edges_final if e.dst == u]
                used_ports = {e.port for e in cur_in}
                used_sig = {(e.src, e.delay) for e in cur_in}
                for p_slot in range(3):
                    if p_slot in used_ports:
                        continue
                    cands_src = []
                    for s in range(0, N - 1):
                        if s < u and (s, 0) not in used_sig:
                            cands_src.append((s, 0))
                        if p_del > 0.0:
                            dl = int(_sample_dist(rng, sk["delays"], temp=temp)[0])
                            if (s, dl) not in used_sig:
                                cands_src.append((s, dl))
                    if cands_src:
                        s_pick, dl_pick = rng.choice(cands_src)
                        edges_final.append(EdgeGeneV8(s_pick, u, dl_pick, rng.choice(EDGE_TYPES_V8), p_slot))
                        used_ports.add(p_slot)
                        used_sig.add((s_pick, dl_pick))

        g = GenesisGraphV8(tuple(nodes_final), tuple(edges_final))
        if g.is_connected and g.total_state_floats <= max_state and len(g.nodes) >= 3:
            changed = (len(g.nodes) != len(nodes_final)) or (len(g.edges) != len(edges_final))
            return g, {
                "fallback_uniform": False,
                "canonicalized_changed": bool(changed),
                "op_log_prob": round(float(log_p), 3),
                "temp": round(float(temp), 3),
                "used_bwd_contexts": int(used_bwd_ctx),
                "used_fwd_contexts": int(used_fwd_ctx),
                "used_triple_contexts": int(used_trip_ctx),
                "used_triangle_contexts": int(used_tri_ctx),
            }

    g = sample_random_genesis_v8(rng, max_state=max_state, primitive_lib=primitive_lib)
    return g, {
        "fallback_uniform": True, "canonicalized_changed": False, "op_log_prob": 0.0,
        "temp": temp, "used_bwd_contexts": 0, "used_fwd_contexts": 0,
        "used_triple_contexts": 0, "used_triangle_contexts": 0,
    }
