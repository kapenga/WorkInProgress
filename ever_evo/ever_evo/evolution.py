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
import math
import random
import statistics
from typing import Any

from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    LEGACY_QUARANTINED_PROTOCOL_VERSION,
    CampaignPolicy,
    canonical_sha256,
    extract_hop2_cf_scores,
    protocol_fingerprint_from_dict,
)
from ever_evo.db import EverEvoStore
from ever_evo.graph_ir import (
    AVAILABLE_INTERNAL_HOSTS_V1,
    EXECUTABLE_MAX_ARITY_V1,
    STATE_QUERY_GATE_BIAS_POOL_V1,
    STATE_QUERY_GATE_MODES_V1,
    STATE_QUERY_GATE_SOURCES_V1,
    BlueprintSpec,
    EverEvoGraph,
    GraphEdgeV1,
    GraphNodeV1,
    PortSpec,
    blueprint_contains_reg_read,
    blueprint_contains_vreg_read,
    build_seed_blueprint_library,
    bypass_component,
    duplicate_component,
    expand_all_components,
    expand_component,
    has_delayed_query_dependency,
    insert_component,
    make_internal_register_recurrent_host,
    max_port_for_op_v1,
    replace_register_adapter,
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

# Rows belonging to research-cycle trials, matched controls, ablations, or solo retimes remain
# searchable as scientific evidence, but are EXCLUDED from ordinary breeding, priors & confirmation!
NON_BREEDING_STAGES: frozenset[str] = frozenset({"ai_trial", "ablation", "retime_solo", "control"})
NON_BREEDING_MODES: frozenset[str] = frozenset({"candidate", "matched_control", "control", "ablation", "retime_solo"})


def is_eligible_discovery_row(row: dict[str, Any]) -> bool:
    """True iff an experiment row comes from ordinary discovery/confirmation (NOT AI trials/controls/ablations)."""
    if str(row.get("stage", "")).strip() in NON_BREEDING_STAGES:
        return False
    if str(row.get("mode", "")).strip() in NON_BREEDING_MODES:
        return False
    if str(row.get("origin", "")).startswith("neural_mechanic:"):
        return False
    if str(row.get("cycle_id", "")).strip():
        return False
    return True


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
    eligible_for_breeding_only: bool = True,
    target_protocol_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Aggregate measured, non-quarantined `ever_evo` graphs strictly within comparable protocol groups.

    Guarantees (v3):
      - Queries ALL rows (`stable_only=False`) so failed scientific seeds are preserved as terminal evidence!
        Any `(canonical_hash, protocol_fingerprint)` with ANY failed seed is quarantined out of `entries`/
        `niches` into `unstable_entries` and can NEVER qualify as a stable elite or block confirmations.
      - Groups strictly by `(canonical_hash, protocol_fingerprint)` so incompatible runs (e.g. 4-step smoke
        vs 1800-step dev) NEVER merge into a multi-seed confirmation.
      - When `eligible_for_breeding_only=True` (default), strictly excludes research-cycle trials, matched
        controls, ablations, and failed/dormant AI proposals from parent selection, priors, and confirmation.
    """
    pol = policy or CampaignPolicy()
    rows = store.query_experiments(
        source_version="ever_evo",
        rung=2,
        stable_only=False,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        proto = r.get("protocol") or {}
        if proto.get("eval_protocol_version") == LEGACY_QUARANTINED_PROTOCOL_VERSION:
            continue
        if not (r.get("genome") or {}).get("nodes"):
            continue
        if eligible_for_breeding_only and not is_eligible_discovery_row(r):
            continue
        pf = protocol_fingerprint_from_dict(proto)
        if target_protocol_fingerprint is not None and pf != str(target_protocol_fingerprint):
            continue
        by_key[(str(r["canonical_hash"]), pf)].append(r)

    entries: list[dict[str, Any]] = []
    unstable_entries: list[dict[str, Any]] = []
    for (ch, pf), grp in sorted(by_key.items()):
        stable_by_seed: dict[int, dict[str, Any]] = {}
        failed_by_seed: dict[int, dict[str, Any]] = {}
        for r in grp:
            sd = int(r["seed"])
            if bool(r.get("stable")):
                if sd not in failed_by_seed:
                    stable_by_seed[sd] = r
            else:
                failed_by_seed[sd] = r
                stable_by_seed.pop(sd, None)

        st = [stable_by_seed[s] for s in sorted(stable_by_seed)]
        fl = [failed_by_seed[s] for s in sorted(failed_by_seed)]
        rep = st[0] if st else fl[0]
        try:
            g_obj = EverEvoGraph.from_dict(rep["genome"])
            if not verify_graph_v1(g_obj, pol)["valid"]:
                continue
        except Exception:
            continue

        q_vals = [float(r["metrics"].get("quality_q", 0.0)) for r in st]
        leg_vals = [float(r["metrics"].get("evo8_legacy_overall", 0.0)) for r in st]
        swap_vals = [float((r["metrics"].get("world_swap_probe") or {}).get("both_correct_frac", 0.0)) for r in st]
        hop1_valid: list[float] = []
        hop2_valid: list[float] = []
        hop_statuses: set[str] = set()
        for r in st:
            ex_h = extract_hop2_cf_scores((r.get("metrics") or {}).get("hop2_cf_probe"))
            hop_statuses.add(ex_h["status"])
            if ex_h["valid"] and ex_h["hop1_cf_both"] is not None and ex_h["hop2_cf_both"] is not None:
                hop1_valid.append(float(ex_h["hop1_cf_both"]))
                hop2_valid.append(float(ex_h["hop2_cf_both"]))
        know_vals = [float(r["metrics"].get("knowledge_mean", 0.0)) for r in st]
        know_min_vals = [
            min((float(v) for v in (r["metrics"].get("knowledge_task_scores") or {}).values()), default=float(r["metrics"].get("knowledge_mean", 0.0)))
            for r in st
        ]
        bytes_vals = [float((r["metrics"].get("reg_telemetry") or {}).get("bytes_read_per_tok", 0.0)) for r in st]
        read_freq_vals = [float((r["metrics"].get("reg_telemetry") or {}).get("reads_per_eval_pos", 0.0)) for r in st]
        b1_ms_vals = [float(r["cost"].get("batch1_decode_ms_per_tok", 0.0)) for r in st]
        tps_vals = [float(r["cost"].get("tokens_per_second", 0.0)) for r in st]
        st_vals = [float(r["cost"].get("total_state_floats", 0.0)) for r in st]
        p_vals = [float(r["cost"].get("parameters", 0.0)) for r in st]

        swap_m = float(statistics.mean(swap_vals)) if swap_vals else 0.0
        if hop1_valid and len(hop1_valid) == len(st):
            h1_m: float | None = float(statistics.mean(hop1_valid))
            h2_m: float | None = float(statistics.mean(hop2_valid))
            hm_mh = (2.0 * h1_m * h2_m / (h1_m + h2_m)) if (h1_m + h2_m) > 1e-9 else 0.0
            mh_bal = 0.7 * hm_mh + 0.3 * (0.5 * (h1_m + h2_m))
            hop2_cf_status = "measured"
        elif any(s in ("invalid", "conflict") for s in hop_statuses):
            h1_m, h2_m, mh_bal, hop2_cf_status = None, None, 0.0, "invalid_or_conflict"
        elif hop1_valid:
            h1_m = float(statistics.mean(hop1_valid))
            h2_m = float(statistics.mean(hop2_valid))
            hm_mh = (2.0 * h1_m * h2_m / (h1_m + h2_m)) if (h1_m + h2_m) > 1e-9 else 0.0
            mh_bal = 0.7 * hm_mh + 0.3 * (0.5 * (h1_m + h2_m))
            hop2_cf_status = "partial"
        else:
            h1_m, h2_m, mh_bal, hop2_cf_status = None, None, 0.0, "missing"

        know_m = float(statistics.mean(know_vals)) if know_vals else 0.0
        know_min_m = float(statistics.mean(know_min_vals)) if know_min_vals else 0.0
        know_gen = (0.7 * know_m + 0.3 * know_min_m) if know_m > 0.0 else 0.0
        bpt_reg = float(statistics.mean(bytes_vals)) if bytes_vals else 0.0
        rfreq_m = float(statistics.mean(read_freq_vals)) if read_freq_vals else 0.0
        b1_ms_m = float(statistics.mean(b1_ms_vals)) if b1_ms_vals else 0.0
        # Memory efficiency STRICTLY requires BOTH positive measured register traffic/reads AND
        # meaningful world-dependent external retrieval (direct swap BOTH or multi-hop CF BOTH)!
        # Keeps general knowledge (`knowledge_generalist`) separate and prevents 0-read models from gaming this niche.
        mem_eff_qualified = bool(
            (bpt_reg > 0.0)
            and (rfreq_m > 0.0)
            and ((swap_m >= 0.20) or (mh_bal >= 0.10))
        )
        if mem_eff_qualified:
            k_qual = max(know_m, 0.5 * swap_m + 0.5 * mh_bal)
            traffic_pen = math.log2(1.0 + bpt_reg / 1024.0)
            lat_pen = 1.0 + max(b1_ms_m, 0.1) / 5.0
            mem_eff = float(k_qual / max(1e-6, traffic_pen * lat_pen))
        else:
            mem_eff = 0.0

        has_failed_seed = len(fl) > 0
        entry = {
            "canonical_hash": ch,
            "protocol_fingerprint": pf,
            "protocol": dict(rep.get("protocol") or {}),
            "arch_id": rep["arch_id"],
            "host_id": rep.get("host_id") or rep.get("anatomy_class") or "ever_evo",
            "origin": rep.get("origin", ""),
            "seeds": sorted(stable_by_seed.keys()),
            "failed_seeds": sorted(failed_by_seed.keys()),
            "has_failed_seed": has_failed_seed,
            "abort_reasons": sorted({str(r.get("abort_reason", "")) for r in fl if r.get("abort_reason")}),
            "n_seeds": len(stable_by_seed),
            "confirmed": (not has_failed_seed) and (len(stable_by_seed) >= int(min_seeds_confirmed)),
            "quality_q": float(statistics.mean(q_vals)) if q_vals else 0.0,
            "legacy_overall": float(statistics.mean(leg_vals)) if leg_vals else 0.0,
            "swap_both": swap_m,
            "hop1_cf_both": round(h1_m, 6) if h1_m is not None else None,
            "hop2_cf_both": round(h2_m, 6) if h2_m is not None else None,
            "hop2_cf_status": hop2_cf_status,
            "multihop_balanced": round(mh_bal, 6),
            "knowledge_mean": know_m,
            "knowledge_generalist_score": round(know_gen, 6),
            "bytes_read_per_tok": round(bpt_reg, 2),
            "reads_per_eval_pos": round(rfreq_m, 4),
            "batch1_decode_ms": round(b1_ms_m, 4),
            "memory_efficiency_qualified": mem_eff_qualified,
            "memory_efficiency": round(mem_eff, 6),
            "tokens_per_second": float(statistics.mean(tps_vals)) if tps_vals else 0.0,
            "state_floats": int(round(statistics.mean(st_vals))) if st_vals else 0,
            "parameters": int(round(statistics.mean(p_vals))) if p_vals else 0,
            "root_founders": list(rep.get("root_founders") or [ch[:12]]),
            "parent_ids": list(rep.get("parent_ids") or []),
            "exp_ids": [r["exp_id"] for r in st],
            "all_exp_ids": [r["exp_id"] for r in (st + fl)],
            "graph": g_obj,
        }
        if has_failed_seed or not st:
            unstable_entries.append(entry)
        else:
            entries.append(entry)

    # Rank overall (multi-seed confirmed gets slight tie-preference over unconfirmed single-seed)
    entries.sort(key=lambda e: (-e["quality_q"], -int(e["confirmed"]), e["canonical_hash"], e["protocol_fingerprint"]))
    unstable_entries.sort(key=lambda e: (-e["quality_q"], e["canonical_hash"], e["protocol_fingerprint"]))

    niches: dict[str, list[dict[str, Any]]] = {
        "overall": entries[:8],
        "fast": [],
        "compact_state": [],
        "retrieval": [],
        "direct_retrieval": [],
        "multihop_retrieval": [],
        "knowledge_generalist": [],
        "memory_efficiency": [],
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

        direct_ranked = sorted(entries, key=lambda e: (-e["swap_both"], -e["quality_q"], e["canonical_hash"]))[:4]
        niches["retrieval"] = list(direct_ranked)
        niches["direct_retrieval"] = list(direct_ranked)

        # Dedicated Evo10-inspired specialist niches (active as soon as any architecture shows signal!)
        mh_cands = [e for e in entries if float(e.get("multihop_balanced", 0.0)) > 0.0]
        niches["multihop_retrieval"] = sorted(
            mh_cands,
            key=lambda e: (-float(e["multihop_balanced"]), -float(e.get("knowledge_mean", 0.0)), -e["quality_q"], e["canonical_hash"]),
        )[:4]

        kg_cands = [e for e in entries if float(e.get("knowledge_generalist_score", 0.0)) > 0.0]
        niches["knowledge_generalist"] = sorted(
            kg_cands,
            key=lambda e: (-float(e["knowledge_generalist_score"]), -float(e.get("knowledge_mean", 0.0)), -e["quality_q"], e["canonical_hash"]),
        )[:4]

        me_cands = [e for e in entries if bool(e.get("memory_efficiency_qualified")) and float(e.get("memory_efficiency", 0.0)) > 0.0]
        niches["memory_efficiency"] = sorted(
            me_cands,
            key=lambda e: (-float(e["memory_efficiency"]), -float(e.get("knowledge_mean", 0.0)), -e["quality_q"], e["canonical_hash"]),
        )[:4]

        # Per-host specialist niches
        by_host: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in entries:
            by_host[e["host_id"]].append(e)
        for hid, hlist in sorted(by_host.items()):
            niches[f"specialist:{hid}"] = sorted(hlist, key=lambda e: (-e["quality_q"], e["canonical_hash"]))[:2]

    return {
        "n_measured_archs": len(entries),
        "n_confirmed_archs": sum(1 for e in entries if e["confirmed"]),
        "n_unstable_archs": len(unstable_entries),
        "entries": entries,
        "unstable_entries": unstable_entries,
        "niches": niches,
    }


def select_parents_with_ancestry_cap(
    archive: dict[str, Any],
    rng: random.Random,
    *,
    k: int = 4,
    max_founder_share: float = 0.50,
) -> list[dict[str, Any]]:
    """Performance-selected parent sampling with guaranteed niche slots & strict EVERY-founder caps!

    Fixes v2 issues:
      - Counts EVERY contributing founder in `root_founders` (not just `sorted(rfs)[0]`)!
      - NEVER drops the cap when the pool empties (returns `< k` so callers backfill with independent scratch).
      - Reserves explicit per-niche slots (`overall`, `fast`, `compact_state`, `retrieval`) before tournament fill.
    """
    entries: list[dict[str, Any]] = [e for e in (archive.get("entries") or []) if not e.get("has_failed_seed")]
    if not entries:
        return []

    niches = archive.get("niches") or {}
    pool: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for nname in sorted(niches.keys()):
        for e in niches[nname]:
            if not e.get("has_failed_seed") and e["canonical_hash"] not in seen_h:
                seen_h.add(e["canonical_hash"])
                pool.append(e)
    for e in entries:
        if e["canonical_hash"] not in seen_h:
            seen_h.add(e["canonical_hash"])
            pool.append(e)

    pool.sort(key=lambda e: (-(e["quality_q"] + (0.005 if e.get("confirmed") else 0.0)), e["canonical_hash"]))

    selected: list[dict[str, Any]] = []
    selected_hashes: set[str] = set()
    founder_counts: Counter[str] = Counter()
    max_per_founder = max(1, int(max(1, k) * max_founder_share))

    def _founders_of(e: dict[str, Any]) -> tuple[str, ...]:
        rfs = [str(x) for x in (e.get("root_founders") or []) if str(x)]
        if not rfs:
            return (str(e["canonical_hash"])[:12],)
        return tuple(sorted(set(rfs)))

    def _fits_cap(e: dict[str, Any]) -> bool:
        return all(founder_counts[f] < max_per_founder for f in _founders_of(e))

    def _admit(e: dict[str, Any]) -> None:
        selected.append(e)
        selected_hashes.add(e["canonical_hash"])
        for f in _founders_of(e):
            founder_counts[f] += 1

    # 1) Guaranteed non-lexicographic niche representation: overall leader first, then top active leaders
    #    across multi-hop retrieval, direct retrieval, knowledge generalist, memory efficiency, fast, and compact_state!
    #    Empty niches (when metrics are 0/absent) are skipped automatically so specialists NEVER starve or lose to direct-only bias.
    if niches:
        niche_priority = (
            "overall",
            "multihop_retrieval",
            "direct_retrieval",
            "knowledge_generalist",
            "memory_efficiency",
            "fast",
            "compact_state",
            "retrieval",
        )
        for nname in niche_priority:
            if len(selected) >= k:
                break
            for cand in niches.get(nname, ()):
                if cand.get("has_failed_seed"):
                    continue
                if cand["canonical_hash"] in selected_hashes:
                    continue
                if _fits_cap(cand):
                    _admit(cand)
                    break
    if not selected:
        for cand in pool:
            if _fits_cap(cand):
                _admit(cand)
                break

    # 2) Tournament fill strictly respecting EVERY founder's cap (NEVER drops cap!)
    attempts = 0
    while len(selected) < k and attempts < k * 12:
        attempts += 1
        elig = [e for e in pool if _fits_cap(e)]
        if not elig:
            break
        # Prefer distinct parents while distinct eligible parents exist
        distinct_elig = [e for e in elig if e["canonical_hash"] not in selected_hashes]
        cand_pool = distinct_elig if distinct_elig else elig
        t_sz = min(3, len(cand_pool))
        cands = [cand_pool[rng.randrange(len(cand_pool))] for _ in range(t_sz)]
        winner = max(cands, key=lambda e: (e["quality_q"], int(bool(e.get("confirmed"))), float(e.get("swap_both", 0.0)), -pool.index(e)))
        _admit(winner)

    return selected


CONFIRMATION_NICHE_RING: tuple[str, ...] = (
    "overall",
    "multihop_retrieval",
    "direct_retrieval",
    "knowledge_generalist",
    "memory_efficiency",
    "fast",
    "compact_state",
)


def select_multiseed_confirmation_candidates(
    archive: dict[str, Any],
    *,
    target_seeds: tuple[int, ...],
    max_promote: int = 2,
    store: EverEvoStore | None = None,
    arena_mix: str = "v5_reasoning",
    default_seed_offset: int = 0,
    start_cursor: int = 0,
) -> list[dict[str, Any]]:
    """Select promising stable partial-seed niche leaders needing unattempted seeds via a persistent niche ring.

    Guarantees (v6):
      - Rotates across `CONFIRMATION_NICHE_RING` (7 distinct niches, NO duplicate `retrieval` alias!)
        starting from `start_cursor`, so even a 1-slot confirmation budget NEVER starves `multihop_retrieval`
        or other specialists under continuous `overall` Q improvement!
      - Skips empty, ineligible, failed-seed, or already-covered niches seamlessly and returns `next_cursor`
        for atomic persistence with the funded confirmation job.
      - Strictly filters attempted contracts (`include_failed=True`) BEFORE applying `max_promote`.
      - Binds each confirmation strictly to the candidate's OWN discovery protocol dict.
    """
    req = [int(s) for s in target_seeds]
    if len(req) < 2:
        return []
    ring_len = len(CONFIRMATION_NICHE_RING)
    cur_pos = int(start_cursor) % ring_len
    rotated_ring = [
        ( (cur_pos + offset) % ring_len, CONFIRMATION_NICHE_RING[(cur_pos + offset) % ring_len] )
        for offset in range(ring_len)
    ]

    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    ordered_candidates: list[tuple[int, str, dict[str, Any]]] = []
    n_dict = archive.get("niches") or {}
    max_depth = max((len(n_dict.get(nm, ())) for _, nm in rotated_ring), default=0)
    for rank_i in range(max_depth):
        for ridx, nname in rotated_ring:
            nlist = n_dict.get(nname, ())
            if rank_i < len(nlist):
                ordered_candidates.append((ridx, nname, nlist[rank_i]))
    for e in (archive.get("entries") or []):
        ordered_candidates.append((0, "overall", e))

    for ridx, nname, e in ordered_candidates:
        if e.get("has_failed_seed"):
            continue
        ck = (str(e["canonical_hash"]), str(e.get("protocol_fingerprint", "")))
        if ck in seen_keys:
            continue
        tried_seeds = set(e.get("seeds") or []) | set(e.get("failed_seeds") or [])
        missing = [s for s in req if s not in tried_seeds]
        if not missing:
            continue
        proto = dict(e.get("protocol") or {})
        schedulable_missing: list[int] = []
        for msd in missing:
            if store is not None and proto.get("steps") and proto.get("batch_size") and proto.get("eval_n") and proto.get("split"):
                ev_sig = compute_eval_contract_sha256(
                    str(e["canonical_hash"]),
                    seed=int(msd),
                    steps=int(proto["steps"]),
                    batch_size=int(proto["batch_size"]),
                    eval_n=int(proto["eval_n"]),
                    split=str(proto["split"]),
                    seed_offset=int(proto.get("seed_offset", default_seed_offset)),
                    arena_mix=str(proto.get("arena_mix", arena_mix)),
                    eval_protocol=str(proto.get("eval_protocol_version", EVER_EVO_EVAL_PROTOCOL_VERSION)),
                )
                if store.has_eval_signature(ev_sig, include_failed=True):
                    continue
            schedulable_missing.append(msd)
        if schedulable_missing:
            seen_keys.add(ck)
            out.append({
                "entry": e,
                "missing_seeds": schedulable_missing,
                "niche": nname,
                "ring_index": ridx,
                "next_cursor": (ridx + 1) % ring_len,
                "protocol": proto,
            })
            if len(out) >= max_promote:
                return out
    return out


def select_scout_confirmation_candidate(
    store: EverEvoStore,
    archive: dict[str, Any],
    *,
    target_seeds: tuple[int, ...],
    arena_mix: str = "v5_reasoning",
    default_seed_offset: int = 0,
    exclude_hashes: set[str] | None = None,
) -> dict[str, Any] | None:
    """Select at most ONE non-conventional vaulted alien organism needing a missing confirmation seed!

    Anti-conventional-gravity rule: strictly requires `is_conventional_family == False` (conventional GRU
    variants cannot claim this Scout slot!). Prioritizes `recommended_action == 'confirm_seed2'`, then
    newest unconfirmed alien bookmark. Returns `None` if no eligible vaulted alien needs confirmation.
    """
    req = [int(s) for s in target_seeds]
    if len(req) < 2:
        return None
    excl = set(exclude_hashes or ())
    vault_entries = store.list_vault_entries(status="bookmarked", non_conventional_only=True, limit=40)
    if not vault_entries:
        return None
    # Prioritize explicit `confirm_seed2` recommendations first, then newest round
    vault_entries.sort(
        key=lambda v: (0 if v.get("recommended_action") == "confirm_seed2" else 1, -int(v.get("round_num", 0)), v["vault_id"])
    )
    by_h = {str(e["canonical_hash"]): e for e in (archive.get("entries") or []) if not e.get("has_failed_seed")}
    for v in vault_entries:
        ch = str(v["canonical_hash"])
        if ch in excl or ch not in by_h:
            continue
        e = by_h[ch]
        tried = set(e.get("seeds") or []) | set(e.get("failed_seeds") or [])
        missing = [s for s in req if s not in tried]
        if not missing:
            continue
        proto = dict(e.get("protocol") or {})
        schedulable_missing: list[int] = []
        for msd in missing:
            if proto.get("steps") and proto.get("batch_size") and proto.get("eval_n") and proto.get("split"):
                ev_sig = compute_eval_contract_sha256(
                    ch,
                    seed=int(msd),
                    steps=int(proto["steps"]),
                    batch_size=int(proto["batch_size"]),
                    eval_n=int(proto["eval_n"]),
                    split=str(proto["split"]),
                    seed_offset=int(proto.get("seed_offset", default_seed_offset)),
                    arena_mix=str(proto.get("arena_mix", arena_mix)),
                    eval_protocol=str(proto.get("eval_protocol_version", EVER_EVO_EVAL_PROTOCOL_VERSION)),
                )
                if store.has_eval_signature(ev_sig, include_failed=True):
                    continue
            schedulable_missing.append(msd)
        if schedulable_missing:
            return {
                "entry": e,
                "missing_seeds": schedulable_missing,
                "niche": f"scout:{v.get('novelty_category', 'alien')}",
                "vault_id": v["vault_id"],
                "protocol": proto,
            }
    return None


def build_scout_stepping_stone_proposal(
    store: EverEvoStore,
    archive: dict[str, Any],
    rng: random.Random,
    *,
    dim: int = 128,
    policy: CampaignPolicy | None = None,
    avoid_hashes: set[str] | None = None,
    host_offset: int = 0,
) -> dict[str, Any] | None:
    """Build at most ONE explicitly tagged `scout_stepping_stone` proposal from a non-conventional vaulted alien!

    Alternates cleanly between:
      - Mutating a vaulted alien organism (protecting its non-conventional lineage from GRU extinction), and
      - Crossing a vaulted alien organism with an unrelated high-Q parent (testing alien mechanism transfer).
    Strictly rejects conventional GRU vault items and never touches `primitive_scratch` / `markov_guided` / `shuffled_prior_ctrl`!
    """
    pol = policy or CampaignPolicy()
    seen_hashes = set(avoid_hashes or ())
    vault_entries = [
        v for v in store.list_vault_entries(non_conventional_only=True, limit=40)
        if v.get("status") in ("bookmarked", "confirmed")
    ]
    if not vault_entries:
        return None
    by_h = {str(e["canonical_hash"]): e for e in (archive.get("entries") or []) if not e.get("has_failed_seed")}
    elig_vault = [
        (v, by_h[str(v["canonical_hash"])])
        for v in vault_entries
        if str(v["canonical_hash"]) in by_h
    ]
    if not elig_vault:
        return None

    v_pick, ent_pick = elig_vault[int(host_offset) % len(elig_vault)]
    lib_rows = store.list_blueprints(statuses=ELIGIBLE_LIBRARY_STATUSES, include_fixtures=False)
    eligible_bps = [
        BlueprintSpec.from_dict(b["spec"])
        for b in lib_rows
        if b["kind"] in ("subgraph", "cell", "adapter") and not blueprint_contains_vreg_read(b["spec"])
    ]
    markov_prior = fit_markov_op_prior(archive)

    # Alternate between unrelated crossover into a strong parent (even rounds) and protecting via mutation (odd rounds)
    if (int(host_offset) % 2 == 0) and len(archive.get("entries") or []) >= 2:
        rf_v = set(ent_pick.get("root_founders") or [str(ent_pick["canonical_hash"])[:12]])
        partners = [
            e for e in (archive.get("entries") or [])
            if (not e.get("has_failed_seed"))
            and str(e["canonical_hash"]) != str(ent_pick["canonical_hash"])
            and not (set(e.get("root_founders") or [str(e["canonical_hash"])[:12]]) & rf_v)
        ]
        if partners:
            partner = partners[0]  # highest-Q unrelated partner!
            xg = crossover_unrelated_parents(partner["graph"], ent_pick["graph"], rng, policy=pol, dim=dim)
            if xg is not None and xg.canonical_hash not in seen_hashes:
                vr = verify_graph_v1(xg, policy=pol)
                if vr["valid"]:
                    xg_m = EverEvoGraph(
                        nodes=xg.nodes,
                        edges=xg.edges,
                        name=f"{xg.name}_ss",
                        parent_ids=xg.parent_ids,
                        root_founders=xg.root_founders,
                        metadata={
                            **xg.metadata,
                            "scout_vault_id": v_pick["vault_id"],
                            "scout_mode": "vault_crossover",
                            "recipient_host": str(partner["host_id"]),
                            "donor_host": str(ent_pick["host_id"]),
                        },
                    )
                    return {
                        "strategy": "scout_stepping_stone",
                        "bucket": "evolution",
                        "host_id": str(partner["host_id"]),
                        "parent_hashes": [str(partner["canonical_hash"]), str(ent_pick["canonical_hash"])],
                        "vault_id": v_pick["vault_id"],
                        "graph": xg_m,
                    }

    # Protected mutation of the vaulted alien organism itself!
    for _ in range(6):
        child_g, mut_op = mutate_graph_v1(
            ent_pick["graph"], rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
        )
        if child_g.canonical_hash not in seen_hashes and verify_graph_v1(child_g, policy=pol)["valid"]:
            cg_m = EverEvoGraph(
                nodes=child_g.nodes,
                edges=child_g.edges,
                name=f"{child_g.name}_ss",
                parent_ids=child_g.parent_ids,
                root_founders=child_g.root_founders,
                metadata={**child_g.metadata, "scout_vault_id": v_pick["vault_id"], "scout_mode": "vault_mutation", "mutation": mut_op},
            )
            return {
                "strategy": "scout_stepping_stone",
                "bucket": "evolution",
                "host_id": str(ent_pick["host_id"]),
                "parent_hashes": [str(ent_pick["canonical_hash"])],
                "vault_id": v_pick["vault_id"],
                "mutation_op": mut_op,
                "graph": cg_m,
            }
    return None


# ---------------------------------------------------------------------------
# True Conditional Pair-Transition Markov Prior (+ Matched Shuffled-Score Ctrl!)
# ---------------------------------------------------------------------------
def fit_markov_op_prior(
    archive: dict[str, Any],
    *,
    shuffle_scores_rng: random.Random | None = None,
) -> dict[str, Any]:
    """Fit marginal op weights AND conditional pair-transition tables `P(op_v | op_u)` from measured winners.

    When `shuffle_scores_rng` is provided, randomly permutes quality scores across archive entries BEFORE
    ranking & weighting transitions, yielding a matched-cost shuffled-score control prior!
    """
    entries = [e for e in (archive.get("entries") or []) if not e.get("has_failed_seed")]
    if len(entries) < 4:
        return {"active": False, "op_weights": {}, "cond_transitions": {}, "pair_weights": {}, "shuffled": bool(shuffle_scores_rng)}

    scored: list[tuple[float, dict[str, Any]]]
    if shuffle_scores_rng is not None:
        qs = [float(e["quality_q"]) for e in entries]
        shuffle_scores_rng.shuffle(qs)
        scored = sorted(zip(qs, entries), key=lambda x: (-x[0], x[1]["canonical_hash"]))
    else:
        scored = [(float(e["quality_q"]), e) for e in entries]

    top_n = max(3, len(scored) // 2)
    top = scored[:top_n]
    op_cnt: Counter[str] = Counter()
    pair_cnt: Counter[tuple[str, str]] = Counter()
    cond_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    for q_val, e in top:
        g = expand_all_components(e["graph"])
        w = max(0.05, float(q_val) + 0.1)
        for nd in g.nodes:
            if nd.op in ALL_MUTABLE_OPS:
                op_cnt[nd.op] += w
        for ed in g.edges:
            op_u = g.nodes[ed.src].op
            op_v = g.nodes[ed.dst].op
            if op_u in ALL_MUTABLE_OPS and op_v in ALL_MUTABLE_OPS:
                pair_cnt[(op_u, op_v)] += w
                cond_cnt[op_u][op_v] += w
    return {
        "active": bool(op_cnt),
        "shuffled": bool(shuffle_scores_rng is not None),
        "n_top": top_n,
        "op_weights": dict(op_cnt),
        "cond_transitions": {u: dict(vc) for u, vc in cond_cnt.items()},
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
# Open Primitive Scratch Generator (Unweighted Pure Exploration OR Conditional Markov!)
# ---------------------------------------------------------------------------
def sample_primitive_scratch_graph(
    rng: random.Random,
    *,
    dim: int = 64,
    policy: CampaignPolicy | None = None,
    markov_prior: dict[str, Any] | None = None,
    arm_label: str = "primitive_scratch",
) -> EverEvoGraph:
    """Build a fresh, valid, arity-safe primitive graph with delayed recurrence and live internal `reg_read`.

    When `markov_prior` is None (pure `primitive_scratch`), sampling is 100% UNWEIGHTED/UNIFORM.
    When `markov_prior` is active (`markov_guided` or `shuffled_prior_ctrl`), samples sequentially using
    TRUE conditional pair transitions `P(op_a | op_pre)` and `P(op_b | op_a)` blended with uniform!
    """
    pol = policy or CampaignPolicy()
    use_prior = bool((markov_prior or {}).get("active"))
    op_w = (markov_prior or {}).get("op_weights") if use_prior else None
    cond_t = (markov_prior or {}).get("cond_transitions") if use_prior else None
    pre_ops = ("silu", "tanh", "add", "linear", "rmsnorm")
    all_ops = ("gated_add", "convex_lerp", "tanh", "silu", "bilinear", "einstein", "mul", "complex_mul", "min", "max", "cos", "dot_proj", "safe_div", "sub")

    for _ in range(24):
        op_pre = _weighted_choice(rng, pre_ops, op_w, blend_uniform=0.4) if use_prior else rng.choice(pre_ops)
        w_a = (cond_t.get(op_pre) or op_w) if (use_prior and isinstance(cond_t, dict)) else None
        op_a = _weighted_choice(rng, all_ops, w_a, blend_uniform=0.35) if use_prior else rng.choice(all_ops)
        w_b = (cond_t.get(op_a) or op_w) if (use_prior and isinstance(cond_t, dict)) else None
        op_b = _weighted_choice(rng, VARIADIC_OPS, w_b, blend_uniform=0.35) if use_prior else rng.choice(VARIADIC_OPS)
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
            name=f"{arm_label}_{op_pre}_{op_a}_{op_b}_d{delay_fb}",
            root_founders=(f"{arm_label}_{op_a}_{op_b}_{bnd_a}_{delay_fb}",),
            metadata={
                "strategy": arm_label,
                "core_op": op_a,
                "markov_guided": bool(use_prior and not (markov_prior or {}).get("shuffled")),
                "shuffled_prior_ctrl": bool(use_prior and (markov_prior or {}).get("shuffled")),
            },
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
        "mutate_state_query_gate",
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

                elif mkind == "mutate_state_query_gate":
                    # Optional experimental state-to-query gate evolution:
                    # - If graph already has a `state_query_gate`, evolve its gate_mode (scalar/vector),
                    #   gate_source (both/token/state/external), gate_bias_init, OR toggle back to ungated `add`!
                    # - Otherwise, optionally splice a `state_query_gate` before an internal `reg_read` fed by
                    #   a token/context stem (port 0) + delayed recurrent state (port 1). Never forced!
                    sqg_idxs = [i for i in internal_idxs if nodes[i].op == "state_query_gate"]
                    if sqg_idxs:
                        idx = rng.choice(sqg_idxs)
                        nd = nodes[idx]
                        act = rng.choice(("mode", "source", "bias", "ungate"))
                        if act == "ungate":
                            nodes[idx] = GraphNodeV1(dim=nd.dim, op="add", bound=nd.bound, init_mode=nd.init_mode)
                            new_edges = [
                                GraphEdgeV1(e.src, e.dst, e.delay, e.etype, 0) if e.dst == idx else e
                                for e in edges
                            ]
                            cand = EverEvoGraph(
                                nodes=tuple(nodes), edges=tuple(new_edges),
                                name=f"{parent.name}_ungate{idx}",
                                parent_ids=(parent.canonical_hash,),
                                root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                                metadata={**parent.metadata, "mutation": "mutate_state_query_gate:ungate"},
                            )
                        else:
                            gm = rng.choice([m for m in STATE_QUERY_GATE_MODES_V1 if m != nd.gate_mode]) if act == "mode" else nd.gate_mode
                            gs = rng.choice([s for s in STATE_QUERY_GATE_SOURCES_V1 if s != nd.gate_source]) if act == "source" else nd.gate_source
                            gb = rng.choice([b for b in STATE_QUERY_GATE_BIAS_POOL_V1 if abs(b - nd.gate_bias_init) > 1e-6]) if act == "bias" else nd.gate_bias_init
                            nodes[idx] = GraphNodeV1(
                                dim=nd.dim, op="state_query_gate", bound=nd.bound, init_mode=nd.init_mode,
                                gate_mode=gm, gate_source=gs, gate_bias_init=gb,
                            )
                            cand = EverEvoGraph(
                                nodes=tuple(nodes), edges=tuple(edges),
                                name=f"{parent.name}_sqg{idx}_{gm}_{gs}",
                                parent_ids=(parent.canonical_hash,),
                                root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                                metadata={**parent.metadata, "mutation": f"mutate_state_query_gate:{act}:{gm}:{gs}:{gb}"},
                            )
                    else:
                        reg_idxs = [i for i in internal_idxs if nodes[i].op == "reg_read"]
                        if not reg_idxs:
                            continue
                        r_idx = rng.choice(reg_idxs)
                        in_reg = [ei for ei, e in enumerate(edges) if e.dst == r_idx and e.delay == 0]
                        state_srcs = [i for i in internal_idxs if i != r_idx]
                        if not in_reg or not state_srcs:
                            continue
                        e_pick = in_reg[0]
                        oe = edges[e_pick]
                        st_src = rng.choice(state_srcs)
                        gm = rng.choice(STATE_QUERY_GATE_MODES_V1)
                        gs = rng.choice(("both", "token", "state"))
                        gb = rng.choice(STATE_QUERY_GATE_BIAS_POOL_V1)
                        new_idx = N - 1
                        new_nd = GraphNodeV1(
                            dim=nodes[r_idx].dim, op="state_query_gate", bound="rmsnorm", init_mode="zeros",
                            gate_mode=gm, gate_source=gs, gate_bias_init=gb,
                        )
                        out_nd = nodes[-1]
                        nodes2 = nodes[:-1] + [new_nd, out_nd]
                        remapped: list[GraphEdgeV1] = []
                        for j, e in enumerate(edges):
                            s = (e.src + 1) if e.src == N - 1 else e.src
                            t = (e.dst + 1) if e.dst == N - 1 else e.dst
                            if j == e_pick:
                                remapped.append(GraphEdgeV1(s, new_idx, 0, "linear", 0))
                                remapped.append(GraphEdgeV1(st_src, new_idx, 1, "linear", 1))
                                remapped.append(GraphEdgeV1(new_idx, t, 0, "linear", 0))
                            else:
                                remapped.append(GraphEdgeV1(s, t, e.delay, e.etype, e.port))
                        cand = EverEvoGraph(
                            nodes=tuple(nodes2), edges=tuple(remapped),
                            name=f"{parent.name}_ins_sqg_{gm}_{gs}",
                            parent_ids=(parent.canonical_hash,),
                            root_founders=parent.root_founders or (parent.canonical_hash[:12],),
                            metadata={**parent.metadata, "mutation": f"mutate_state_query_gate:insert:{gm}:{gs}:{gb}"},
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
                    if bp.kind == "adapter" and blueprint_contains_reg_read(bp):
                        # Compatible 1-reader adapter replacement (controls reader count & preserves direct-mode purity!)
                        cand = replace_register_adapter(parent, bp, as_composite=True)
                    else:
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
                        # Recheck direct_token_only_query truthfulness after ANY mutation so a mutated graph
                        # that gained delayed query feedback NEVER falsely advertises direct_token_only_query=True!
                        if "direct_token_only_query" in cand.metadata:
                            has_del = has_delayed_query_dependency(cand)["has_delayed_dependency"]
                            if bool(cand.metadata["direct_token_only_query"]) != (not has_del):
                                cand = EverEvoGraph(
                                    nodes=cand.nodes,
                                    edges=cand.edges,
                                    schema_version=cand.schema_version,
                                    name=cand.name,
                                    parent_ids=cand.parent_ids,
                                    root_founders=cand.root_founders,
                                    is_access_disabled_control=cand.is_access_disabled_control,
                                    is_historical_control=cand.is_historical_control,
                                    metadata={**cand.metadata, "direct_token_only_query": (not has_del)},
                                )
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
    target_protocol_fingerprint: str | None = None,
) -> list[dict[str, Any]]:
    """Generate a genuinely evolving, deduplicated mix of proposals for one round.

    Mixes:
      1. `primitive_scratch`: 100% UNWEIGHTED independent open exploration (always protected, zero prior!).
      2. `markov_guided` & `shuffled_prior_ctrl`: equal-cost conditional pair-transition arms once archive
         has >= 4 measured entries (score-shuffled control isolates genuine learned-prior gain!).
      3. `structural_mutation`: mutating performance-selected measured winners carrying actual base `host_id`.
      4. `unrelated_crossover`: grafting subgraphs across distinct founder families recording donor & recipient hosts.
      5. `component_composition`: composing ONLY eligible library blueprints (`established`, `validated`,
         `observed` -- NEVER unvalidated `experimental`!).
    """
    pol = policy or CampaignPolicy()
    archive = build_measured_population_archive(
        store, policy=pol, eligible_for_breeding_only=True, target_protocol_fingerprint=target_protocol_fingerprint
    )
    markov_prior = fit_markov_op_prior(archive) if pol.enable_markov_prior else {"active": False}
    shuffled_prior = (
        fit_markov_op_prior(archive, shuffle_scores_rng=random.Random(rng.randrange(1_000_000_000)))
        if (pol.enable_markov_prior and markov_prior.get("active"))
        else {"active": False}
    )
    parents = select_parents_with_ancestry_cap(
        archive, rng, k=max(4, n_proposals * 2), max_founder_share=pol.max_founder_share
    )

    # Eligible reusable blueprints: established + validated + observed (strictly excludes unvalidated experimental
    # and unwired `vreg_read` backends; includes validated register `adapter` blueprints via 1-reader replacement!)
    lib_rows = store.list_blueprints(statuses=ELIGIBLE_LIBRARY_STATUSES, include_fixtures=False)
    eligible_bps = [
        BlueprintSpec.from_dict(b["spec"])
        for b in lib_rows
        if b["kind"] in ("subgraph", "cell", "adapter") and not blueprint_contains_vreg_read(b["spec"])
    ]
    if not eligible_bps:
        eligible_bps = [
            b for b in build_seed_blueprint_library(dim=dim)
            if b.kind in ("subgraph", "cell", "adapter")
            and b.validation_status in ELIGIBLE_LIBRARY_STATUSES
            and not blueprint_contains_vreg_read(b)
        ]

    seen_hashes: set[str] = set(avoid_hashes or ())
    proposals: list[dict[str, Any]] = []
    # Enforce founder & parent contribution caps on ACTUAL OFFSPRING (not just shortlist size)!
    max_offspring_per_founder = max(1, int(max(1, n_proposals) * pol.max_founder_share))
    offspring_founder_counts: Counter[str] = Counter()
    offspring_parent_counts: Counter[str] = Counter()

    def _entry_founders(e: dict[str, Any]) -> tuple[str, ...]:
        rfs = [str(x) for x in (e.get("root_founders") or []) if str(x)]
        return tuple(sorted(set(rfs))) if rfs else (str(e["canonical_hash"])[:12],)

    def _can_use_parents(par_entries: list[dict[str, Any]]) -> bool:
        f_union: set[str] = set()
        h_union: set[str] = set()
        for pe in par_entries:
            f_union.update(_entry_founders(pe))
            h_union.add(str(pe["canonical_hash"]))
        if any(offspring_founder_counts[f] >= max_offspring_per_founder for f in f_union):
            return False
        if any(offspring_parent_counts[h] >= max_offspring_per_founder for h in h_union):
            return False
        return True

    def _try_add(prop: dict[str, Any], *, par_entries: list[dict[str, Any]] | None = None) -> bool:
        g: EverEvoGraph = prop["graph"]
        if g.canonical_hash in seen_hashes:
            return False
        if par_entries and not _can_use_parents(par_entries):
            return False
        if not verify_graph_v1(g, pol)["valid"]:
            return False
        seen_hashes.add(g.canonical_hash)
        proposals.append(prop)
        if par_entries:
            f_union: set[str] = set()
            h_union: set[str] = set()
            for pe in par_entries:
                f_union.update(_entry_founders(pe))
                h_union.add(str(pe["canonical_hash"]))
            for f in f_union:
                offspring_founder_counts[f] += 1
            for h in h_union:
                offspring_parent_counts[h] += 1
        return True

    # Deduplicate shortlist entries by canonical_hash for clean donor selection!
    unique_parents: list[dict[str, Any]] = []
    seen_p_h: set[str] = set()
    for p in parents:
        if p["canonical_hash"] not in seen_p_h:
            seen_p_h.add(p["canonical_hash"])
            unique_parents.append(p)

    # Slot 0: ALWAYS keep at least one 100% UNWEIGHTED independent primitive-scratch exploration route!
    for _ in range(8):
        pg = sample_primitive_scratch_graph(rng, dim=dim, policy=pol, markov_prior=None, arm_label="primitive_scratch")
        if _try_add({
            "strategy": "primitive_scratch",
            "bucket": "exploration",
            "host_id": "primitive_scratch",
            "parent_hashes": [],
            "graph": pg,
        }):
            break

    # Matched-cost conditional Markov vs Shuffled-Score Control arms (when archive >= 4 and budget has >= 5 slots,
    # or alternating cleanly by host_offset on smaller rounds so both arms receive equal trials!)
    if markov_prior.get("active") and shuffled_prior.get("active") and n_proposals >= 4:
        arms_this_round = (
            [("markov_guided", markov_prior), ("shuffled_prior_ctrl", shuffled_prior)]
            if n_proposals >= 6
            else ([("markov_guided", markov_prior)] if (host_offset % 2 == 0) else [("shuffled_prior_ctrl", shuffled_prior)])
        )
        for arm_name, prior_obj in arms_this_round:
            if len(proposals) >= n_proposals:
                break
            for _ in range(6):
                mg = sample_primitive_scratch_graph(rng, dim=dim, policy=pol, markov_prior=prior_obj, arm_label=arm_name)
                if _try_add({
                    "strategy": arm_name,
                    "bucket": "evolution",
                    "host_id": arm_name,
                    "parent_hashes": [],
                    "graph": mg,
                }):
                    break

    # Remaining slots: measured-parent evolution, TRUE unrelated crossover, component composition, & structural mutations!
    slot_i = 0
    guard = 0
    while len(proposals) < n_proposals and guard < n_proposals * 12:
        guard += 1
        slot_i += 1
        avail_parents = [p for p in parents if _can_use_parents([p])]
        avail_unique = [p for p in unique_parents if _can_use_parents([p])]

        if avail_parents and (slot_i % 3 == 1):
            par_entry = avail_parents[(slot_i - 1) % len(avail_parents)]
            par_g = par_entry["graph"]
            child_g, mut_op = mutate_graph_v1(
                par_g, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
            )
            _try_add({
                "strategy": "structural_mutation",
                "bucket": "evolution",
                "host_id": str(par_entry["host_id"]),
                "parent_hashes": [par_entry["canonical_hash"]],
                "mutation_op": mut_op,
                "graph": child_g,
            }, par_entries=[par_entry])
        elif len(avail_unique) >= 2 and (slot_i % 3 == 2):
            # Strict unrelated crossover: REQUIRE distinct canonical_hash AND disjoint known root_founders!
            par_a = avail_unique[0]
            rf_a = set(_entry_founders(par_a))
            unrel = [
                p for p in avail_unique[1:]
                if p["canonical_hash"] != par_a["canonical_hash"]
                and not (set(_entry_founders(p)) & rf_a)
            ]
            if unrel:
                par_b = rng.choice(unrel)
                xg = crossover_unrelated_parents(par_a["graph"], par_b["graph"], rng, policy=pol, dim=dim)
                if xg is not None:
                    xg_meta = EverEvoGraph(
                        nodes=xg.nodes,
                        edges=xg.edges,
                        name=xg.name,
                        parent_ids=xg.parent_ids,
                        root_founders=xg.root_founders,
                        metadata={
                            **xg.metadata,
                            "recipient_host": str(par_a["host_id"]),
                            "donor_host": str(par_b["host_id"]),
                        },
                    )
                    if _try_add({
                        "strategy": "unrelated_crossover",
                        "bucket": "evolution",
                        "host_id": str(par_a["host_id"]),
                        "recipient_host": str(par_a["host_id"]),
                        "donor_host": str(par_b["host_id"]),
                        "parent_hashes": [par_a["canonical_hash"], par_b["canonical_hash"]],
                        "graph": xg_meta,
                    }, par_entries=[par_a, par_b]):
                        continue
            # No qualifying unrelated donor -> fall back accurately to structural_mutation (NEVER mislabel self-cross!)
            child_g, mut_op = mutate_graph_v1(
                par_a["graph"], rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
            )
            _try_add({
                "strategy": "structural_mutation",
                "bucket": "evolution",
                "host_id": str(par_a["host_id"]),
                "parent_hashes": [par_a["canonical_hash"]],
                "mutation_op": mut_op,
                "graph": child_g,
            }, par_entries=[par_a])
        else:
            # Carry the ACTUAL base host through mutations; respect offspring founder cap!
            par_used: list[dict[str, Any]] | None = None
            if avail_parents and rng.random() < 0.6:
                par_pick = avail_parents[rng.randrange(len(avail_parents))]
                base_g = par_pick["graph"]
                actual_host_id = str(par_pick["host_id"])
                from_measured = True
                par_used = [par_pick]
            else:
                actual_host_id = AVAILABLE_INTERNAL_HOSTS_V1[(host_offset + rng.randrange(len(AVAILABLE_INTERNAL_HOSTS_V1))) % len(AVAILABLE_INTERNAL_HOSTS_V1)]
                base_g = make_internal_register_recurrent_host(actual_host_id, dim=dim)
                from_measured = False

            if rng.random() < 0.5 and eligible_bps:
                bp = rng.choice(eligible_bps)
                if bp.kind == "adapter" and blueprint_contains_reg_read(bp):
                    cand = replace_register_adapter(base_g, bp, as_composite=True)
                else:
                    a_dst = 4 if len(base_g.nodes) > 4 and base_g.nodes[4].op not in ("component", "reg_read") else (len(base_g.nodes) - 1)
                    a_src = rng.choice([0, 1])
                    cand = insert_component(base_g, bp, attach_src=a_src, attach_dst=a_dst, as_composite=True)
                if cand.canonical_hash in seen_hashes:
                    cand, _ = mutate_graph_v1(cand, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior)
                _try_add({
                    "strategy": "component_composition",
                    "bucket": "evolution" if from_measured else "exploration",
                    "host_id": actual_host_id,
                    "parent_hashes": [base_g.canonical_hash],
                    "blueprint_id": bp.blueprint_id,
                    "graph": cand,
                }, par_entries=par_used)
            else:
                child_g, mut_op = mutate_graph_v1(
                    base_g, rng, policy=pol, eligible_blueprints=eligible_bps, dim=dim, markov_prior=markov_prior
                )
                _try_add({
                    "strategy": "structural_mutation",
                    "bucket": "evolution" if from_measured else "exploration",
                    "host_id": actual_host_id,
                    "parent_hashes": [base_g.canonical_hash],
                    "mutation_op": mut_op,
                    "graph": child_g,
                }, par_entries=par_used)

    # If ancestry cap or dedup left remaining slots unfilled, backfill strictly with independent unweighted scratch!
    bf_guard = 0
    while len(proposals) < n_proposals and bf_guard < n_proposals * 6:
        bf_guard += 1
        pg = sample_primitive_scratch_graph(rng, dim=dim, policy=pol, markov_prior=None, arm_label="primitive_scratch")
        _try_add({
            "strategy": "primitive_scratch",
            "bucket": "exploration",
            "host_id": "primitive_scratch",
            "parent_hashes": [],
            "graph": pg,
        })

    return proposals[:n_proposals]
