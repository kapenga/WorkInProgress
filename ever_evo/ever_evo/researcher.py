"""Local Neural Mechanic: Bounded Research Tools, DeepSeek Local Client, Scripted Double & Strict Validator.

Key safety & epistemic guarantees (v2):
  - Bounded read-only queries (`search_experiments`, `trace_ancestry`, `compare_architectures`,
    `find_recurring_subgraphs`, `inspect_equations`, `review_previous_hypotheses`) NEVER read sealed
    TEST holdouts, raw logs, shell, or production controls.
  - Automatically mines NEW `ever_evo` measured results once available (`source_version="auto"`), rather
    than remaining stuck on historical Evo8 packets!
  - Supplies explicit bounded JSON schemas, allowed executable primitive operations, bounds, edge types,
    and host targets to live local models so DeepSeek V4.1 Flash 1214 receives exact structural contracts.
  - Strictly local-only endpoint parsed via `urllib.parse.urlparse` (rejecting non-loopback lookalikes
    such as `localhost.invalid`), preserved across HTTP redirects via a custom `HTTPRedirectHandler`, and
    properly distinguishing HTTP 4xx `HTTPError` (triggers JSON-mode fallback) from network outages.
  - Deterministic validator rejects fabricated/sealed IDs in BOTH `cited_exp_ids` AND `blueprint.evidence_ids`,
    validates BOTH outer AND expanded graphs (unknown inner ops, `dim > 2048`, arity overflow, unwired
    `vreg_read`, `max_nodes`, `max_state_floats`, exact compiled `max_params`), rejects duplicate/aliased
    proposals, enforces token & rolling AI/exploration budgets, and supports only scheduler-honored actions.
"""
from __future__ import annotations

import json
import random
import time
from typing import Any
import urllib.error
import urllib.request

import torch
import torch.nn.functional as F

from ever_evo.config import (
    BudgetPolicy,
    CampaignPolicy,
    ResearcherConfig,
    validate_local_endpoint_url,
)
from ever_evo.db import EverEvoStore
from ever_evo.graph_ir import (
    AVAILABLE_INTERNAL_HOSTS_V1,
    EDGE_TYPES_V8,
    EXECUTABLE_MAX_ARITY_V1,
    EXECUTABLE_PRIMITIVE_OPS_V1,
    INIT_MODES_V8,
    NODE_BOUNDS_V8,
    BlueprintSpec,
    CompiledEverEvoModel,
    EverEvoGraph,
    GraphEdgeV1,
    GraphNodeV1,
    PortSpec,
    apply_query_state_ablation,
    blueprint_contains_reg_read,
    bypass_component,
    insert_component,
    make_internal_register_recurrent_host,
    replace_register_adapter,
    verify_graph_v1,
)
from ever_evo.miner import (
    aggregate_dev_architectures,
    mine_recurring_subgraphs,
    trace_ancestry,
)

NEURAL_MECHANIC_PROMPT_VERSION = "neural_mechanic_v2"

SUPPORTED_PROPOSAL_ACTIONS: tuple[str, ...] = (
    "propose_blueprint",
    "request_experiment",
    "request_ablation",
    "abstain",
)
SUPPORTED_ABLATION_KINDS: tuple[str, ...] = (
    "disable_reads",
    "bypass_node",
    "zero_query_state",
    "shuffle_query_state",
)

SCHEDULER_EXECUTION_CONTRACT_V2: dict[str, Any] = {
    "trial_format": "2-arm paired matched-capacity transplant on ONE unrelated target_host across planned_seeds (fresh weights, identical balanced masked stream).",
    "ablation_format": (
        "For action='request_ablation', candidate runs ablation_kind (disable_reads | bypass_node | zero_query_state | "
        "shuffle_query_state) on target_host against intact target_host matched_control across planned_seeds; "
        "zero_query_state and shuffle_query_state also record frozen-weight causal interventions (intact vs zero vs shuffle) "
        "on the trained intact control."
    ),
    "arm_candidate": "insert_component(target_host, blueprint) at attach_src=1 -> attach_dst=4 (or replace_register_adapter for kind='adapter' with reg_read).",
    "arm_control": "build_matched_capacity_control_graph(target_host, neutral silu->linear block matching node count & dim) at identical attach site.",
    "automatically_reported": ["paired_delta_q_mean", "paired_delta_q_stderr", "paired_delta_legacy_mean", "cand_swap_both_mean", "cand_unchanged_flip_mean", "capacity_diff(delta_params, delta_state_floats, delta_tps)"],
    "promotion_path": "Passing host 1 earns specialist validation; a subsequent cycle may reuse the blueprint on a second unrelated host family for general validation.",
}

PROPOSAL_SCHEMA_V2: dict[str, Any] = {
    "required_keys": [
        "action",
        "proposal_name",
        "cited_exp_ids",
        "hypothesis_statement",
        "strongest_competing_explanation",
        "what_would_change_mind",
        "target_host",
        "failure_criterion",
    ],
    "actions": list(SUPPORTED_PROPOSAL_ACTIONS),
    "ablation_kinds": list(SUPPORTED_ABLATION_KINDS),
    "action_specific_requirements": {
        "propose_blueprint": {
            "required_extra_keys": ["blueprint"],
            "notes": "Provide a new executable blueprint dict with unique blueprint_id.",
        },
        "request_experiment": {
            "required_extra_keys": ["reuse_blueprint_id (with reuse_blueprint_version=1) OR blueprint"],
            "notes": "Reuse an existing library blueprint on an unrelated target_host.",
        },
        "request_ablation": {
            "required_extra_keys": ["ablation_kind"],
            "allowed_ablation_kinds": list(SUPPORTED_ABLATION_KINDS),
            "conditional_keys": {"bypass_node": ["bypass_node_idx (int in 1..N-2)"]},
            "notes": "MUST set ablation_kind to one of disable_reads, bypass_node, zero_query_state, or shuffle_query_state.",
        },
        "abstain": {
            "required_extra_keys": ["abstain_reason"],
        },
    },
    "scheduler_execution_contract": SCHEDULER_EXECUTION_CONTRACT_V2,
    "blueprint_fields": {
        "blueprint_id": "str (unique snake_case id, e.g. 'bp_mined_custom_v1', NOT colliding with existing available_blueprints)",
        "version": 1,
        "name": "str",
        "kind": "'subgraph' | 'cell' | 'adapter'",
        "input_ports": [{"name": "x_in", "dim": "target_dim", "role": "activation"}],
        "output_ports": [{"name": "h_out", "dim": "target_dim", "role": "activation"}],
        "evidence_ids": "list[str] subset of evidence_packet.resolvable_exp_ids (NEVER invent IDs!)",
        "constituent_graph": {
            "entry_nodes": [0],
            "exit_node": "last node index (int)",
            "nodes": "[{'dim': target_dim, 'op': allowed_op, 'bound': allowed_bound, 'init_mode': allowed_init}]",
            "edges": "[{'src': int, 'dst': int, 'delay': int(0..4), 'etype': allowed_etype, 'port': int(0..2)}]",
        },
    },
    "constraints": [
        "cited_exp_ids AND blueprint.evidence_ids MUST ONLY contain exact strings from evidence_packet.resolvable_exp_ids.",
        "Every edge src/dst must be valid 0-based indices into constituent_graph.nodes; zero-delay edges must be acyclic; node 0 must have arity headroom for 1 incoming external edge.",
        "Use port=0 on unary/symmetric ops; only 3-port ops (gated_add, convex_lerp, state_query_gate) accept ports 0..2, and binary ops (sub, mul, div_safe, bilinear) accept ports 0..1.",
        "For action='request_experiment', you may reuse an existing library blueprint via reuse_blueprint_id and reuse_blueprint_version=1 (e.g. bp_adapter_gated_register_reader_v1, bp_adapter_direct_register_reader_v1, bp_adapter_recurrent_register_reader_v1) without repeating the blueprint dict.",
        "For action='request_ablation', you MUST explicitly set ablation_kind to one of ('disable_reads', 'bypass_node', 'zero_query_state', 'shuffle_query_state'), plus integer bypass_node_idx when ablation_kind='bypass_node'.",
        "Never use 'vreg_read', 'input', or 'output' inside constituent_graph.nodes; obey op_max_arity strictly.",
        "Design strictly for scheduler_execution_contract (do NOT invent unexecuted multi-arm/parameter-deletion protocols); keep prose concise (<500 tokens total).",
    ],
    "allowed_ops": sorted(EXECUTABLE_PRIMITIVE_OPS_V1 - {"input", "output"}),
    "op_max_arity": dict(EXECUTABLE_MAX_ARITY_V1),
    "allowed_bounds": list(NODE_BOUNDS_V8),
    "allowed_init_modes": list(INIT_MODES_V8),
    "allowed_etypes": list(EDGE_TYPES_V8),
    "allowed_hosts": list(AVAILABLE_INTERNAL_HOSTS_V1),
}

CRITIC_SCHEMA_V2: dict[str, Any] = {
    "required_keys": ["verdict", "identified_confounders", "cheaper_falsification_test"],
    "verdicts": ["approve", "revise", "reject", "abstain"],
    "scheduler_execution_contract": SCHEDULER_EXECUTION_CONTRACT_V2,
    "decision_rubric": (
        "Return verdict='approve' when: (a) for propose_blueprint/request_experiment, the blueprint is structurally valid/minimal, "
        "cites ONLY real resolvable_exp_ids, acknowledges ancestry/capacity confounders honestly, targets an unrelated host, and "
        "defines a clear falsification criterion testable by scheduler_execution_contract; OR (b) for request_ablation, "
        "ablation_kind is in ('disable_reads', 'bypass_node', 'zero_query_state', 'shuffle_query_state') (no blueprint dict needed), "
        "cites ONLY real resolvable_exp_ids, targets a valid allowed_host, and defines a clear causal falsification criterion. "
        "(Note: observational confounders in historical data are expected and are the REASON to run a matched transplant or causal "
        "ablation, not a reason to block a valid test!) Return 'revise' ONLY on revision_index==0 for fixable wiring/citation/protocol "
        "mismatches; on revision_index>=1, commit decisively to 'approve' or 'reject' rather than returning 'revise' again. Keep concise."
    ),
}

NEURAL_MECHANIC_SYSTEM_PROMPT = (
    "You are the Neural Mechanic at NM Labs. Find one testable, reusable computational mechanism in the "
    "supplied evidence_packet (including recurring subgraphs, direct vs multi-hop counterfactual retrieval "
    "trade-offs, query-state zeroing/shuffling causal probes, register traffic/read frequency, specialist niches, "
    "and mechanisms overlooked by generalist ranking). Look actively for complementary specialists and mechanisms "
    "capable of combining their strengths (such as evolvable state_query_gate addressing). Cite ONLY exact exp_ids "
    "present in evidence_packet. Explain the strongest competing explanation and what would change your mind. "
    "Propose the smallest executable graph conforming strictly to proposal_schema (only allowed_ops, valid "
    "op_max_arity, dims <= 2048, valid allowed_hosts). State expected_effect, cost, failure_criterion, and what to "
    "measure on unrelated architectures. Review previous_hypotheses before proposing a duplicate. Return a single "
    "schema-valid JSON object (or action='abstain' when evidence is insufficient). Never invent measurements or claim validation."
)

CRITIC_SYSTEM_PROMPT = (
    "You are an independent Fresh-Context Critic auditing a proposed neural mechanism at NM Labs. "
    "You have no commitment to the proposer's hypothesis. Check for shared-ancestry lineage inflation, "
    "capacity/parameter/state confounds, promotion bias, direct-vs-multihop trade-off regressions, missing "
    "causal controls (such as ungated/token-only baselines or query-state interventions), arity/wiring errors, "
    "and ungrounded citations. Propose a cheaper falsification test and return a JSON object conforming strictly "
    "to critic_schema with verdict in ('approve', 'revise', 'reject', 'abstain'). Never invent measurements."
)


class EndpointUnavailableError(RuntimeError):
    """Raised cleanly when the configured local DeepSeek endpoint is unreachable or offline."""


class MalformedResearcherResponseError(ValueError):
    """Raised when a live model response lacks valid JSON, while preserving real usage/model/finish_reason telemetry."""

    def __init__(
        self,
        message: str,
        *,
        usage: dict[str, Any] | None = None,
        model_id: str = "",
        finish_reason: str | None = None,
    ):
        super().__init__(message)
        self.usage: dict[str, Any] = dict(usage or {})
        self.model_id: str = str(model_id or "")
        self.finish_reason: str | None = finish_reason


# ---------------------------------------------------------------------------
# Bounded Read-Only Research Toolbox (NEVER Exposes Sealed Holdouts!)
# ---------------------------------------------------------------------------
class ResearchToolbox:
    """Read-only bounded query interface exposed to the Neural Mechanic."""

    def __init__(self, store: EverEvoStore):
        self.store = store

    def _resolve_source_version(self, source_version: str) -> str:
        """Select `ever_evo` automatically once measured Ever_Evo results exist, else `evo8`."""
        sv = str(source_version or "auto")
        if sv != "auto":
            return sv
        counts = self.store.count_experiments(include_fixtures=False, include_sealed=False)
        n_ee = sum(v for k, v in counts.items() if k.startswith("ever_evo_"))
        n_e8 = sum(v for k, v in counts.items() if k.startswith("evo8_"))
        if n_ee >= 3:
            mined_ee = mine_recurring_subgraphs(
                self.store, source_version="ever_evo", sizes=(2,), min_unique_archs=2, top_k=2, include_exposure=False
            )
            if mined_ee.get("motifs") or n_e8 == 0:
                return "ever_evo"
        if n_e8 > 0:
            return "evo8"
        return "ever_evo" if n_ee > 0 else "evo8"

    def search_experiments(
        self,
        *,
        source_version: str | None = "auto",
        rung: int = 2,
        stable_only: bool = True,
        min_score: float | None = None,
        anatomy_class: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        eff_sv = self._resolve_source_version(source_version) if source_version is not None else None
        rows = self.store.query_experiments(
            source_version=eff_sv,
            rung=rung,
            stable_only=stable_only,
            include_fixtures=False,
            include_sealed_holdouts=False,
            include_quarantined=False,
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            if anatomy_class and r["anatomy_class"] != anatomy_class:
                continue
            sc = r["metrics"].get("raw_overall") if r["source_version"] == "evo8" else r["metrics"].get("quality_q")
            if min_score is not None and (sc is None or float(sc) < float(min_score)):
                continue
            out.append({
                "exp_id": r["exp_id"],
                "arch_id": r["arch_id"],
                "source_version": r["source_version"],
                "rung": r["rung"],
                "seed": r["seed"],
                "stable": r["stable"],
                "abort_reason": r["abort_reason"],
                "anatomy_class": r["anatomy_class"],
                "primary_score": sc,
                "parameters": r["cost"].get("parameters"),
                "state_floats": r["cost"].get("total_state_floats", r["cost"].get("native_state_floats")),
                "tokens_per_second": r["cost"].get("tokens_per_second"),
                "root_founders": r["root_founders"],
                "protocol": r["protocol"],
            })
        out.sort(key=lambda x: (-(float(x["primary_score"]) if x["primary_score"] is not None else -1.0), x["exp_id"]))
        return out[: max(1, min(50, int(limit)))]

    def trace_ancestry(self, arch_id: str, *, source_version: str = "auto") -> dict[str, Any]:
        return trace_ancestry(self.store, arch_id, source_version=self._resolve_source_version(source_version))

    def compare_architectures(self, arch_ids: list[str], *, source_version: str = "auto") -> list[dict[str, Any]]:
        eff_sv = self._resolve_source_version(source_version)
        confirmed, incomplete = aggregate_dev_architectures(self.store, source_version=eff_sv, rung=2)
        by_id = {x["arch_id"]: x for x in (confirmed + incomplete)}
        res = []
        for aid in arch_ids[:10]:
            item = by_id.get(aid)
            if item is None:
                res.append({"arch_id": aid, "found": False})
            else:
                res.append({
                    "arch_id": aid,
                    "found": True,
                    "exp_ids": item["exp_ids"],
                    "seeds_stable": item["seeds_stable"],
                    "seeds_failed": item["seeds_failed"],
                    "primary_score": item["primary_score"],
                    "reasoning": item["reasoning"],
                    "memory": item["memory"],
                    "adaptability": item["adaptability"],
                    "val_bpt": item["val_bpt"],
                    "parameters": item["parameters"],
                    "total_state_floats": item["total_state_floats"],
                    "tokens_per_second": item["tokens_per_second"],
                    "root_founders": item["root_founders"],
                    "protocol": item["protocol"],
                })
        return res

    def find_recurring_subgraphs(
        self,
        *,
        source_version: str = "auto",
        sizes: tuple[int, ...] = (2,),
        min_unique_archs: int = 3,
        top_k: int = 8,
        include_exposure: bool = True,
    ) -> dict[str, Any]:
        eff_sv = self._resolve_source_version(source_version)
        return mine_recurring_subgraphs(
            self.store,
            source_version=eff_sv,
            sizes=sizes,
            min_unique_archs=min_unique_archs,
            top_k=top_k,
            include_exposure=include_exposure if eff_sv == "evo8" else False,
        )

    def inspect_equations(self, arch_id: str, *, source_version: str = "auto") -> dict[str, Any]:
        eff_sv = self._resolve_source_version(source_version)
        rows = self.store.query_experiments(
            source_version=eff_sv,
            arch_id=arch_id,
            include_fixtures=False,
            include_sealed_holdouts=False,
            limit=1,
        )
        if not rows:
            return {"arch_id": arch_id, "found": False, "equations": []}
        g = rows[0]["genome"]
        nodes = g.get("nodes") or []
        edges = g.get("edges") or []
        by_dst: dict[int, list[dict[str, Any]]] = {}
        for e in edges:
            by_dst.setdefault(int(e["dst"]), []).append(e)
        eqs: list[str] = []
        for idx, nd in enumerate(nodes):
            inc = sorted(by_dst.get(idx, []), key=lambda x: (int(x.get("port", 0)), int(x.get("delay", 0)), int(x["src"])))
            args = [
                f"p{e.get('port',0)}:{e.get('etype','direct')}(h_{e['src']}[t-{e.get('delay',0)}])"
                for e in inc
            ]
            bnd = f" -> {nd.get('bound')}" if nd.get("bound", "none") != "none" else ""
            eqs.append(f"h_{idx}(dim={nd.get('dim')}, init={nd.get('init_mode','zeros')}) = {nd.get('op')}({', '.join(args)}){bnd}")
        return {
            "arch_id": arch_id,
            "found": True,
            "exp_id": rows[0]["exp_id"],
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "equations": eqs,
        }

    def review_previous_hypotheses(self) -> list[dict[str, Any]]:
        return self.store.list_hypotheses(include_fixtures=False)

    def build_compact_evidence_packet(
        self,
        *,
        source_version: str = "auto",
        top_motifs: int = 4,
        include_exposure: bool = True,
    ) -> dict[str, Any]:
        """Build a truly compact (~2k-3k token), deterministic, auditable evidence packet for one Neural Mechanic cycle.

        Defaults to `source_version="auto"` so newly generated Ever_Evo results automatically become
        the active motif corpus once available!
        """
        eff_sv = self._resolve_source_version(source_version)
        mined = self.find_recurring_subgraphs(
            source_version=eff_sv,
            sizes=(2,),
            min_unique_archs=3,
            top_k=top_motifs,
            include_exposure=include_exposure,
        )
        prev_hyps = self.review_previous_hypotheses()
        blueprints = self.store.list_blueprints(include_fixtures=False)
        exp_counts = self.store.count_experiments(include_fixtures=False, include_sealed=False)
        recent_ee = self.search_experiments(source_version="ever_evo", rung=2, stable_only=True, limit=6)
        resolvable_ids: list[str] = []
        compact_motifs: list[dict[str, Any]] = []
        for m in (mined.get("motifs") or [])[:top_motifs]:
            succ = [
                {
                    "arch_id": ex["arch_id"],
                    "exp_ids": list(ex.get("exp_ids", []))[:2],
                    "primary_score": ex.get("primary_score"),
                }
                for ex in (m.get("successful_examples") or [])[:2]
            ]
            unsucc = [
                {
                    "arch_id": ux["arch_id"],
                    "exp_ids": list(ux.get("exp_ids", []))[:1],
                    "primary_score": ux.get("primary_score"),
                    "abort_reasons": ux.get("abort_reasons", []),
                }
                for ux in (m.get("unsuccessful_examples") or [])[:1]
            ]
            for ex in succ + unsucc:
                for eid in ex.get("exp_ids", []):
                    if eid not in resolvable_ids:
                        resolvable_ids.append(eid)
            compact_motifs.append({
                "motif_id": m["motif_id"],
                "readable": m["readable"],
                "ops": m["ops"],
                "nodes": m["nodes"],
                "edges": m["edges"],
                "has_delay": m["has_delay"],
                "has_cycle": m["has_cycle"],
                "unique_confirmed_archs": m["unique_confirmed_archs"],
                "n_failed_r2_archs": m["n_failed_r2_archs"],
                "n_independent_families": m["n_independent_families"],
                "largest_family_share": m["largest_family_share"],
                "delta_overall": m["delta_overall"],
                "delta_stderr": m["delta_stderr"],
                "delta_reasoning": m["delta_reasoning"],
                "delta_memory": m["delta_memory"],
                "delta_adaptability": m["delta_adaptability"],
                "synergy_over_parts": m["synergy_over_parts"],
                "capacity_ratios": m["capacity_ratios"],
                "confounder_flags": m["confounder_flags"],
                "alternative_explanations": list(m.get("alternative_explanations") or [])[:1],
                "successful_examples": succ,
                "unsuccessful_examples": unsucc,
            })
        for r in recent_ee:
            if r["exp_id"] not in resolvable_ids:
                resolvable_ids.append(r["exp_id"])

        # Extended retrieval, multi-hop counterfactual, causal intervention, traffic & specialist evidence!
        # Builds strictly from non-sealed dev measurements (`ever_evo` + optional imported `evo10` dev records).
        from ever_evo.evolution import build_measured_population_archive

        ee_arch = build_measured_population_archive(self.store, eligible_for_breeding_only=False)
        ee_niches = ee_arch.get("niches") or {}
        top3_overall_h = {e["canonical_hash"] for e in ee_niches.get("overall", ())[:3]}
        top3_direct_h = {e["canonical_hash"] for e in ee_niches.get("direct_retrieval", ())[:3]}

        def _compact_niche_entry(e: dict[str, Any]) -> dict[str, Any]:
            eids = list(e.get("exp_ids") or [])[:2]
            for eid in eids:
                if eid not in resolvable_ids:
                    resolvable_ids.append(eid)
            return {
                "arch_id": e["arch_id"],
                "host_id": e["host_id"],
                "exp_ids": eids,
                "quality_q": round(float(e.get("quality_q", 0.0)), 4),
                "knowledge_mean": round(float(e.get("knowledge_mean", 0.0)), 4),
                "direct_swap_both": round(float(e.get("swap_both", 0.0)), 4),
                "hop1_cf_both": round(float(e["hop1_cf_both"]), 4) if e.get("hop1_cf_both") is not None else None,
                "hop2_cf_both": round(float(e["hop2_cf_both"]), 4) if e.get("hop2_cf_both") is not None else None,
                "hop2_cf_status": str(e.get("hop2_cf_status", "missing")),
                "multihop_balanced": round(float(e.get("multihop_balanced", 0.0)), 4),
                "bytes_read_per_tok": round(float(e.get("bytes_read_per_tok", 0.0)), 1),
                "reads_per_eval_pos": round(float(e.get("reads_per_eval_pos", 0.0)), 3),
                "memory_efficiency": round(float(e.get("memory_efficiency", 0.0)), 4),
                "tokens_per_second": round(float(e.get("tokens_per_second", 0.0)), 1),
            }

        specialist_niches_summary: dict[str, list[dict[str, Any]]] = {}
        overlooked_by_generalist: list[dict[str, Any]] = []
        seen_ov: set[str] = set()
        niche_arch_ids: set[str] = set()
        for nm in ("direct_retrieval", "multihop_retrieval", "knowledge_generalist", "memory_efficiency"):
            n_entries = ee_niches.get(nm, ())[:2]
            specialist_niches_summary[nm] = [_compact_niche_entry(e) for e in n_entries]
            for e in n_entries:
                niche_arch_ids.add(str(e["arch_id"]))
                h = e["canonical_hash"]
                if h not in seen_ov and (h not in top3_overall_h or (nm == "multihop_retrieval" and h not in top3_direct_h)):
                    seen_ov.add(h)
                    overlooked_by_generalist.append({
                        "arch_id": e["arch_id"],
                        "host_id": e["host_id"],
                        "exp_ids": list(e.get("exp_ids") or [])[:2],
                        "niche": nm,
                        "why_overlooked": (
                            "strong_multihop_behind_direct_leader"
                            if (nm == "multihop_retrieval" and h not in top3_direct_h)
                            else "specialist_outside_top3_overall_q"
                        ),
                        "quality_q": round(float(e.get("quality_q", 0.0)), 4),
                        "direct_swap_both": round(float(e.get("swap_both", 0.0)), 4),
                        "hop1_cf_both": round(float(e["hop1_cf_both"]), 4) if e.get("hop1_cf_both") is not None else None,
                        "hop2_cf_both": round(float(e["hop2_cf_both"]), 4) if e.get("hop2_cf_both") is not None else None,
                    })

        # Direct vs multi-hop trade-offs derived from the EXACT SAME protocol-separated, seed-deduplicated
        # Evo10 dev aggregator (`aggregate_evo10_dev_records`) used during archive import!
        from ever_evo.importers import aggregate_evo10_dev_records

        def _compact_evo10_item(it: dict[str, Any] | None) -> dict[str, Any] | None:
            if not isinstance(it, dict):
                return None
            if "issue" in it and "arch_id" not in it:
                return dict(it)
            ig = it.get("interface_genes") or {}
            if isinstance(ig, dict) and ig:
                qsrc = "tok+st" if ig.get("query_source") == "tokens_plus_state" else str(ig.get("query_source", "?"))[:6]
                rpath = "rec_upd" if ig.get("return_path") == "recurrent_update" else str(ig.get("return_path", "?"))[:7]
                iface_str = (
                    f"{qsrc}/{rpath}/R{ig.get('max_reads', '?')}/W{ig.get('token_window', '?')}/"
                    f"D{ig.get('adapter_dim', '?')}/T{ig.get('read_threshold', '?')}"
                )
            else:
                iface_str = str(it.get("interface", ""))
            out_it: dict[str, Any] = {
                "host_id": it.get("host_id"),
                "arch_id": it.get("arch_id"),
                "exp_ids": list(it.get("exp_ids") or [])[:2],
                "seeds": list(it.get("seeds") or []),
                "n_seeds": it.get("n_seeds"),
                "complete_seeds": it.get("complete_seeds"),
                "steps": it.get("steps"),
                "quality_q": it.get("quality_q"),
                "knowledge_mean": it.get("knowledge_mean"),
                "direct_swap_both": it.get("direct_swap_both"),
                "hop1_cf_both": it.get("hop1_cf_both"),
                "hop2_cf_both": it.get("hop2_cf_both"),
                "hop2_cf_status": it.get("hop2_cf_status"),
                "multihop_balanced": it.get("multihop_balanced"),
                "bytes_read_per_tok": it.get("bytes_read_per_tok"),
                "reads_per_eval_pos": it.get("reads_per_eval_pos"),
            }
            if iface_str:
                out_it["interface"] = iface_str
            if it.get("unexpected_seeds"):
                out_it["unexpected_seeds"] = list(it["unexpected_seeds"])
            if it.get("conflicted_seeds"):
                out_it["conflicted_seeds"] = list(it["conflicted_seeds"])
            if it.get("conflicting_duplicate_seeds"):
                out_it["conflicting_duplicate_seeds"] = True
            return out_it

        evo10_rows = self.store.query_experiments(
            source_version="evo10",
            stable_only=True,
            include_fixtures=False,
            include_sealed_holdouts=False,
            include_quarantined=False,
        )
        evo10_conflicts = self.store.get_kv("evo10_import_conflicts", {}) or {}
        evo10_agg = aggregate_evo10_dev_records(evo10_rows, import_conflicts=evo10_conflicts)
        evo10_by_host_raw = evo10_agg["by_host"]
        evo10_by_host = {
            hid: {
                "best_direct": _compact_evo10_item(hb.get("best_direct")),
                "best_multihop": _compact_evo10_item(hb.get("best_multihop")),
            }
            for hid, hb in sorted(evo10_by_host_raw.items())
        }
        causal_interventions_summary: list[dict[str, Any]] = []
        for r in evo10_rows:
            if r.get("mode") != "learned_access":
                continue
            m = r.get("metrics") or {}
            q_iv = (m.get("query_state_interventions") or (m.get("memory_probe") or {}).get("query_state_interventions"))
            if isinstance(q_iv, dict) and q_iv:
                causal_interventions_summary.append({"exp_id": r["exp_id"], "host_id": str(r.get("host_id") or ""), "interventions": q_iv})

        for hb in evo10_by_host_raw.values():
            for slot_k in ("best_direct", "best_multihop"):
                it = hb.get(slot_k)
                if it:
                    for eid in (it.get("exp_ids") or [])[:2]:
                        if eid not in resolvable_ids:
                            resolvable_ids.append(eid)

        # Also surface any explicitly attached query-state zeroing/shuffling causal probes (only valid non-empty measurements!)
        def _probe_has_valid_scores(sp_obj: dict[str, Any]) -> bool:
            if isinstance(sp_obj.get("per_seed_summary"), list) and sp_obj["per_seed_summary"]:
                for pss in sp_obj["per_seed_summary"]:
                    ivs_d = (pss or {}).get("interventions") or {}
                    for m_d in ivs_d.values():
                        if isinstance(m_d, dict) and any(
                            isinstance(m_d.get(k), (int, float)) and not isinstance(m_d.get(k), bool)
                            for k in ("direct_both", "hop1_cf_both", "hop2_cf_both")
                        ):
                            return True
                return False
            return isinstance(sp_obj.get("interventions"), dict) and bool(sp_obj["interventions"])

        stored_probes = self.store.get_kv("causal_feedback_probes", None)
        if isinstance(stored_probes, list):
            for sp in stored_probes[-4:]:
                if isinstance(sp, dict) and _probe_has_valid_scores(sp):
                    causal_interventions_summary.append(sp)
        for r in self.store.query_experiments(source_version="ever_evo", stable_only=True, include_fixtures=False, include_sealed_holdouts=False):
            q_iv = (r.get("metrics") or {}).get("query_state_interventions")
            if isinstance(q_iv, dict) and q_iv:
                causal_interventions_summary.append({"exp_id": r["exp_id"], "host_id": r.get("host_id"), "split": r.get("split", "dev"), "interventions": q_iv})
                if r["exp_id"] not in resolvable_ids:
                    resolvable_ids.append(r["exp_id"])

        q_iv_status = "measured" if causal_interventions_summary else "unmeasured"
        has_dev_causal = any(str(x.get("split", "")).lower() == "dev" for x in causal_interventions_summary)

        rec_if_pkt: dict[str, Any] | None = None
        if (
            evo10_agg["primary_aggregates"]
            or evo10_agg["long_retrain_observations"]
            or evo10_agg["unexpected_observations"]
            or evo10_agg["conflicted_observations"]
            or evo10_agg["seed_integrity_issues"]
        ):
            rec_if_pkt = {
                "top_direct_specialists": [_compact_evo10_item(x) for x in evo10_agg["top_direct_specialists"][:2]],
                "top_multihop_specialists": [_compact_evo10_item(x) for x in evo10_agg["top_multihop_specialists"][:2]],
            }
            if evo10_agg["unexpected_observations"]:
                rec_if_pkt["unexpected_observations"] = [_compact_evo10_item(x) for x in evo10_agg["unexpected_observations"][:4]]
            if evo10_agg["conflicted_observations"]:
                rec_if_pkt["conflicted_observations"] = [_compact_evo10_item(x) for x in evo10_agg["conflicted_observations"][:4]]
        else:
            rec_if_pkt = self.store.get_kv("evo10_dev_recovered_interfaces", None)

        best_dir_ee = specialist_niches_summary.get("direct_retrieval", [])
        best_mh_ee = specialist_niches_summary.get("multihop_retrieval", [])
        retrieval_and_specialist_evidence = {
            "specialist_niches": specialist_niches_summary,
            "direct_vs_multihop_tradeoffs": {
                "ever_evo_best_direct_arch_id": best_dir_ee[0]["arch_id"] if best_dir_ee else None,
                "ever_evo_best_multihop_arch_id": best_mh_ee[0]["arch_id"] if best_mh_ee else None,
                "evo10_dev_by_host": evo10_by_host,
                "evo10_long_retrain_observations": [_compact_evo10_item(x) for x in evo10_agg["long_retrain_observations"][:3]],
            },
            "query_state_causal_interventions_status": q_iv_status,
            "query_state_causal_interventions_dev_measured": bool(has_dev_causal),
            "query_state_causal_interventions": causal_interventions_summary[:4],
            "query_state_causal_interventions_note": (
                (
                    "Verified dev-split query-only causal intervention probes attached."
                    if has_dev_causal
                    else "Smoke-split query-only causal intervention artifact(s) attached (keep distinct from dev claims)."
                )
                if q_iv_status == "measured"
                else "Unmeasured in current workspace; request_ablation with ablation_kind='zero_query_state' or 'shuffle_query_state' (or attach probe-feedback) to collect dev causal measurements."
            ),
            "evo10_dev_recovered_interfaces": rec_if_pkt,
            "hop2_cf_schema_issues": evo10_agg["hop2_cf_schema_issues"][:6],
            "seed_integrity_issues": evo10_agg["seed_integrity_issues"][:6],
        }

        raw_anc = mined.get("top10_ancestry_audit") or {}
        compact_anc = {
            "top_k": raw_anc.get("top_k", 0),
            "effective_independent_lineages": raw_anc.get("effective_independent_lineages", 0),
            "lineage_inflation_flagged": raw_anc.get("lineage_inflation_flagged", False),
            "shared_by_all_top_k": list(raw_anc.get("shared_by_all_top_k") or [])[:3],
        }
        # Surface compact Alien Mechanism Vault & Post-Mortem Lessons ONLY when non-empty (zero bloat on fresh DBs!)
        vault_rows = self.store.list_vault_entries(limit=6)
        lesson_rows = self.store.list_research_lessons(limit=6)
        for vr in vault_rows:
            if vr["exp_id"] and vr["exp_id"] not in resolvable_ids:
                resolvable_ids.append(vr["exp_id"])

        pkt_out: dict[str, Any] = {
            "evidence_schema": "ever_evo_packet_v3",
            "source_version": eff_sv,
            "experiment_counts": exp_counts,
            "top10_ancestry_audit": compact_anc,
            "recurring_motifs": compact_motifs,
            "recent_ever_evo_experiments": [
                {"exp_id": r["exp_id"], "arch_id": r["arch_id"], "primary_score": round(float(r["primary_score"]), 4) if r.get("primary_score") is not None else None}
                for r in recent_ee
                if str(r.get("arch_id", "")) not in niche_arch_ids
            ][:4],
            "retrieval_and_specialist_evidence": retrieval_and_specialist_evidence,
            "overlooked_by_generalist": overlooked_by_generalist[:4],
            "resolvable_exp_ids": resolvable_ids[:48],
            "previous_hypotheses": [
                {
                    "hypothesis_id": h["hypothesis_id"],
                    "title": h["title"],
                    "status": h["status"],
                    "canonical_blueprint_hash": h["canonical_blueprint_hash"],
                    "cycle_id": h["cycle_id"],
                    "target_host": (h.get("prediction") or {}).get("target_host"),
                    "host_verdict": (h.get("outcome") or {}).get("verdict"),
                    "host_qualified": bool(
                        (((h.get("outcome") or {}).get("per_host") or {}).get(
                            str((h.get("prediction") or {}).get("target_host") or "")
                        ) or {}).get("passed_host_threshold", False)
                    ),
                    "paired_delta_q_mean": (
                        (((h.get("outcome") or {}).get("per_host") or {}).get(
                            str((h.get("prediction") or {}).get("target_host") or "")
                        ) or {}).get("paired_delta_q_mean")
                    ),
                    "cand_swap_both_mean": (
                        (((h.get("outcome") or {}).get("per_host") or {}).get(
                            str((h.get("prediction") or {}).get("target_host") or "")
                        ) or {}).get("cand_swap_both_mean")
                    ),
                }
                for h in prev_hyps[-8:]
            ],
            "available_blueprints": [
                {
                    "blueprint_id": b["blueprint_id"],
                    "version": b["version"],
                    "name": b["name"],
                    "kind": b["kind"],
                    "status": b["status"],
                    "canonical_hash": b["canonical_hash"],
                }
                for b in blueprints
            ],
            "available_unrelated_hosts": list(AVAILABLE_INTERNAL_HOSTS_V1),
        }
        if vault_rows:
            pkt_out["alien_mechanism_vault"] = [
                {
                    "vault_id": v["vault_id"],
                    "exp_id": v["exp_id"],
                    "arch_id": v["arch_id"],
                    "status": v["status"],
                    "novelty_category": v["novelty_category"],
                    "alien_property": v["alien_property"],
                    "recommended_action": v["recommended_action"],
                    "is_conventional_family": v["is_conventional_family"],
                    "has_extracted_subgraph": bool(v.get("extracted_subgraph")),
                }
                for v in vault_rows
            ]
        if lesson_rows:
            pkt_out["research_lessons"] = [
                {
                    "lesson_id": ls["lesson_id"],
                    "source_id": ls["source_id"],
                    "verdict": ls["verdict"],
                    "mechanism_takeaway": ls["mechanism_takeaway"],
                    "next_experimental_clue": ls["next_experimental_clue"],
                }
                for ls in lesson_rows
            ]
        # Soft ablation-alternation guidance: encourage constructive blueprint/transplant proposals
        # after 2 consecutive ablations (preserves full freedom to ablate if genuinely needed).
        recent_done_cycs = [c for c in self.store.list_cycles() if c["status"] == "completed"][-2:]
        if len(recent_done_cycs) >= 2 and all(
            str((c.get("proposal") or {}).get("action", "")) == "request_ablation"
            for c in recent_done_cycs
        ):
            pkt_out["research_cadence_guidance"] = (
                "The last 2 completed research cycles were both request_ablation probes. "
                "Unless an urgent unprobed causal ambiguity blocks progress, prioritize a constructive "
                "propose_blueprint or cross-host request_experiment (e.g. transplanting a Vaulted alien "
                "mechanism such as cos/min/einstein/hilbert_delta or reusing a validated blueprint on an "
                "unrelated host family)!"
            )
        return pkt_out


# ---------------------------------------------------------------------------
# Local DeepSeek OpenAI-Compatible Client (Redirect-Safe, Zero Cloud Fallback!)
# ---------------------------------------------------------------------------
class _LocalOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforces local-only loopback policy across EVERY HTTP redirect target!"""

    def __init__(self, allow_remote_hosts: bool = False):
        super().__init__()
        self._allow_remote = bool(allow_remote_hosts)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_local_endpoint_url(newurl, allow_remote_hosts=self._allow_remote)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class LiveDeepSeekClient:
    """Strictly local OpenAI-compatible client for DeepSeek V4.1 Flash 1214 (default http://localhost:8001/v1)."""

    def __init__(self, cfg: ResearcherConfig):
        cfg.validate_local_only()
        self.cfg = cfg
        self.base_url = str(cfg.base_url).rstrip("/")
        self._discovered_model_id: str | None = cfg.model_id
        self._opener = urllib.request.build_opener(_LocalOnlyRedirectHandler(allow_remote_hosts=cfg.allow_remote_hosts))

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        validate_local_endpoint_url(url, allow_remote_hosts=self.cfg.allow_remote_hosts)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"}
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=float(timeout or self.cfg.timeout_seconds)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError:
            # Propagate HTTP status errors (e.g. 400/422 unsupported response_format) separately from outages!
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EndpointUnavailableError(f"Local endpoint '{url}' unreachable: {exc}") from exc

    def discover_model_id(self) -> str:
        """Discover actual served model ID via `GET {base_url}/models`."""
        try:
            payload = self._http_json("GET", "/models", timeout=min(10.0, self.cfg.timeout_seconds))
        except urllib.error.HTTPError as exc:
            raise EndpointUnavailableError(f"Local endpoint '/models' HTTP {exc.code}: {exc}") from exc
        models = payload.get("data") or []
        if not models:
            raise EndpointUnavailableError(f"Local endpoint '{self.base_url}/models' returned empty model list")
        mid = str(models[0].get("id") or "")
        if not mid:
            raise EndpointUnavailableError("Local endpoint returned model entry without id")
        self._discovered_model_id = mid
        return mid

    def probe_endpoint(self) -> dict[str, Any]:
        """Self-test local DeepSeek endpoint: GET /v1/models + tiny structured JSON generation probe."""
        t0 = time.monotonic()
        try:
            mid = self.discover_model_id()
            body: dict[str, Any] = {
                "model": mid,
                "temperature": 0.0,
                "max_tokens": 512,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": 'Return ONLY a JSON object with keys {"ok": true, "role": "neural_mechanic"}.'},
                    {"role": "user", "content": "Respond with the readiness JSON object."},
                ],
            }
            used_fallback = False
            try:
                resp = self._http_json("POST", "/chat/completions", body=body, timeout=min(20.0, self.cfg.timeout_seconds))
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 422):
                    body.pop("response_format", None)
                    used_fallback = True
                    resp = self._http_json("POST", "/chat/completions", body=body, timeout=min(20.0, self.cfg.timeout_seconds))
                else:
                    raise
            content = resp["choices"][0]["message"]["content"]
            parsed = _extract_json_object(content)
            return {
                "reachable": True,
                "base_url": self.base_url,
                "model_id": mid,
                "json_mode_ok": isinstance(parsed, dict),
                "used_json_fallback": used_fallback,
                "probe_response": parsed,
                "usage": resp.get("usage", {}),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
        except Exception as exc:
            return {
                "reachable": False,
                "base_url": self.base_url,
                "model_id": self._discovered_model_id,
                "json_mode_ok": False,
                "error": str(exc),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

    def chat_json(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        mid = self._discovered_model_id or self.discover_model_id()
        # Inject explicit bounded schemas & allowed ops automatically on Proposer/Critic calls,
        # without clobbering specialized Scout/Post-Mortem/Tournament schemas!
        enriched = dict(user_payload)
        has_custom_schema = any(
            k in enriched for k in ("scout_schema", "postmortem_schema", "tournament_critic_schema", "r0_promoter_schema")
        )
        if not has_custom_schema:
            if "proposal_to_critique" in enriched:
                enriched.setdefault("critic_schema", CRITIC_SCHEMA_V2)
            else:
                enriched.setdefault("proposal_schema", PROPOSAL_SCHEMA_V2)

        user_json_str = json.dumps(enriched, sort_keys=True)
        cur_max_tokens = int(max_tokens or self.cfg.max_tokens)
        eff_timeout = float(timeout) if timeout is not None else float(self.cfg.timeout_seconds)
        cum_prompt_tokens = 0
        cum_completion_tokens = 0
        cum_total_tokens = 0
        last_usage: dict[str, Any] = {}
        last_finish_reason: str | None = None

        for _trunc_try in range(2):
            body: dict[str, Any] = {
                "model": mid,
                "temperature": float(self.cfg.temperature),
                "max_tokens": cur_max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_json_str},
                ],
            }
            try:
                resp = self._http_json("POST", "/chat/completions", body=body, timeout=eff_timeout)
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 422):
                    # Local server rejected response_format; retry once cleanly without response_format!
                    body.pop("response_format", None)
                    try:
                        resp = self._http_json("POST", "/chat/completions", body=body, timeout=eff_timeout)
                    except urllib.error.HTTPError as exc2:
                        raise EndpointUnavailableError(f"Local endpoint HTTP {exc2.code} after JSON fallback: {exc2}") from exc2
                elif exc.code >= 500:
                    raise EndpointUnavailableError(f"Local endpoint server HTTP {exc.code}: {exc}") from exc
                else:
                    raise ValueError(f"Local endpoint rejected request with HTTP {exc.code}: {exc}") from exc

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish_reason = choice.get("finish_reason")
            raw_content = msg.get("content")
            raw_reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            raw_txt = "" if raw_content is None else str(raw_content)

            u_step = dict(resp.get("usage") or {})
            if "total_tokens" not in u_step:
                u_step["total_tokens"] = max(1, (len(user_json_str) + len(raw_txt) + len(str(raw_reasoning))) // 4)
            cum_prompt_tokens += int(u_step.get("prompt_tokens", 0) or 0)
            cum_completion_tokens += int(u_step.get("completion_tokens", 0) or 0)
            cum_total_tokens += int(u_step.get("total_tokens", 0) or 0)
            last_finish_reason = finish_reason
            last_usage = dict(u_step)
            last_usage["model_id"] = str(resp.get("model") or mid)
            last_usage["finish_reason"] = finish_reason
            last_usage["max_tokens_requested"] = cur_max_tokens
            if raw_reasoning:
                last_usage["reasoning_chars"] = len(str(raw_reasoning))
            if _trunc_try > 0:
                last_usage["prompt_tokens"] = cum_prompt_tokens
                last_usage["completion_tokens"] = cum_completion_tokens
                last_usage["total_tokens"] = cum_total_tokens
                last_usage["length_retries"] = _trunc_try

            # If reasoning trace consumed the full max_tokens budget leaving content=None, retry ONCE with expanded cap!
            if (not raw_txt.strip()) and finish_reason == "length" and _trunc_try == 0 and cur_max_tokens < 12288:
                cur_max_tokens = min(12288, max(8192, cur_max_tokens * 2))
                continue

            try:
                parsed = _extract_json_object(raw_txt)
            except ValueError as exc:
                detail = (
                    f"{exc} (finish_reason={finish_reason!r}, max_tokens={cur_max_tokens}, "
                    f"reasoning_chars={len(str(raw_reasoning))})"
                )
                raise MalformedResearcherResponseError(
                    detail,
                    usage=last_usage,
                    model_id=str(last_usage["model_id"]),
                    finish_reason=finish_reason,
                ) from exc
            return parsed, last_usage

        raise MalformedResearcherResponseError(
            f"Model response exhausted max_tokens={cur_max_tokens} (finish_reason={last_finish_reason!r})",
            usage=last_usage,
            model_id=str(last_usage.get("model_id") or mid),
            finish_reason=last_finish_reason,
        )


def _extract_json_object(txt: str) -> dict[str, Any]:
    s = txt.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    lo = s.find("{")
    hi = s.rfind("}")
    if lo < 0 or hi <= lo:
        raise ValueError(f"Model response did not contain a JSON object: {txt[:200]}")
    obj = json.loads(s[lo : hi + 1])
    if not isinstance(obj, dict):
        raise ValueError("Extracted JSON root is not an object")
    return obj


# ---------------------------------------------------------------------------
# Scripted Deterministic Test Double (Uses IDENTICAL Schema & Validator!)
# ---------------------------------------------------------------------------
class ScriptedResearcherClient:
    """Deterministic offline Neural Mechanic test double tied directly to the supplied evidence packet.

    Uses the exact same two-pass (Proposer -> Fresh-Context Critic) schema and deterministic validator
    as `LiveDeepSeekClient`. Never permitted in `journal_mode='live'`.
    """

    def __init__(self, *, model_id: str = "scripted_neural_mechanic_v2", force_fail_endpoint: bool = False):
        self.model_id = str(model_id)
        self.force_fail_endpoint = bool(force_fail_endpoint)

    def probe_endpoint(self) -> dict[str, Any]:
        if self.force_fail_endpoint:
            return {"reachable": False, "model_id": self.model_id, "error": "simulated_endpoint_offline"}
        return {"reachable": True, "model_id": self.model_id, "json_mode_ok": True, "mode": "scripted_offline"}

    def _blueprint_from_motif(self, motif: dict[str, Any], dim: int, bp_id: str, name: str, cited_exps: list[str]) -> dict[str, Any]:
        m_nodes = motif.get("nodes") or []
        m_edges = motif.get("edges") or []
        cg_nodes = [
            {
                "dim": int(dim),
                "op": str(nd["op"]) if str(nd["op"]) in EXECUTABLE_PRIMITIVE_OPS_V1 else "silu",
                "bound": str(nd.get("bound", "rmsnorm")),
                "init_mode": "zeros",
            }
            for nd in m_nodes
        ]
        cg_edges = [
            {
                "src": int(e["src"]),
                "dst": int(e["dst"]),
                "delay": int(e.get("delay", 0)),
                "etype": str(e.get("etype", "linear")),
                "port": int(e.get("port", 0)),
            }
            for e in m_edges
        ]
        # Respect executable arity on entry/exit nodes!
        if len(cg_nodes) >= 2 and not any(e["src"] == 0 and e["dst"] == len(cg_nodes) - 1 for e in cg_edges):
            ex_op = cg_nodes[-1]["op"]
            if sum(1 for e in cg_edges if e["dst"] == len(cg_nodes) - 1) < EXECUTABLE_MAX_ARITY_V1.get(ex_op, 99):
                cg_edges.append({"src": 0, "dst": len(cg_nodes) - 1, "delay": 0, "etype": "linear", "port": 0})
        # Ensure entry node 0 has arity headroom for 1 external incoming edge!
        if cg_nodes:
            en_op = cg_nodes[0]["op"]
            max_en = EXECUTABLE_MAX_ARITY_V1.get(en_op, 99)
            in0 = [e for e in cg_edges if e["dst"] == 0]
            if len(in0) + 1 > max_en:
                cg_edges = [e for e in cg_edges if e["dst"] != 0] + in0[: max(0, max_en - 1)]

        max_d = max([int(e["delay"]) for e in cg_edges], default=0)
        bp = BlueprintSpec(
            blueprint_id=bp_id,
            version=1,
            name=name,
            kind="subgraph",
            input_ports=[PortSpec("x_in", dim, "activation")],
            output_ports=[PortSpec("h_out", dim, "activation")],
            shape_rules={"conversion": "linear_proj", "supported_dims": [64, 96, 128, 192, 256]},
            delay_semantics={"max_internal_delay": max_d, "has_internal_feedback_cycle": bool(motif.get("has_cycle", False)), "state_floats": dim * max_d},
            init_policy="zeros",
            permitted_mutations=["scale_dim", "change_delay", "change_bound", "expand_internals"],
            constituent_graph={
                "entry_nodes": [0],
                "exit_node": len(cg_nodes) - 1,
                "nodes": cg_nodes,
                "edges": cg_edges,
            },
            parentage={
                "source_arch_ids": [ex["arch_id"] for ex in motif.get("successful_examples", [])[:2]],
                "parent_blueprints": [],
                "weights_inherited": False,
            },
            evidence_ids=list(cited_exps),
            cost={"state_floats": dim * max_d, "register_backend": "none", "bytes_per_read": 0},
            validation_status="proposed",
            approximation_note=f"mined_connected_motif:{motif['motif_id']}",
        )
        return bp.to_dict()

    def chat_json(self, system_prompt: str, user_payload: dict[str, Any], *, max_tokens: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.force_fail_endpoint:
            raise EndpointUnavailableError("Simulated local endpoint outage")

        # Pass 2: Fresh-Context Critic
        if "proposal_to_critique" in user_payload:
            prop = user_payload["proposal_to_critique"]
            pkt = user_payload.get("evidence_packet", {})
            motifs = pkt.get("recurring_motifs") or []
            confounders = list(motifs[0].get("confounder_flags", [])) if motifs else ["observational_only"]
            verdict = "approve" if prop.get("action") != "abstain" else "abstain"
            critique = {
                "verdict": verdict,
                "identified_confounders": confounders,
                "lineage_check": (
                    f"Top-10 ancestry audit reports {pkt.get('top10_ancestry_audit', {}).get('effective_independent_lineages', '?')} "
                    f"effective independent lineage(s); transplanting into an unrelated recurrent host is required to rule out lineage hitchhiking."
                ),
                "cheaper_falsification_test": (
                    f"Insert '{prop.get('proposal_name')}' into unrelated host '{prop.get('target_host')}' and compare directly "
                    f"against a matched-capacity linear/silu control on the exact same balanced masked training stream and seeds."
                ),
                "recommended_adjustments": ["Keep fresh random weights for both candidate and matched control; report paired delta and unchanged-fact flip rate."],
            }
            return critique, {"prompt_tokens": 420, "completion_tokens": 180, "total_tokens": 600, "model_id": self.model_id}

        # Pass 1: Proposer (also supports revision_feedback cleanly!)
        pkt = user_payload.get("evidence_packet", {})
        motifs = pkt.get("recurring_motifs") or []
        prev_hyps = pkt.get("previous_hypotheses") or []
        prev_hashes = {h["canonical_blueprint_hash"] for h in prev_hyps}
        dim = int(user_payload.get("target_dim", 64))

        # Check if a validated/specialist blueprint from an earlier cycle can be tested on a second unrelated host!
        validated_bps = [
            b for b in (pkt.get("available_blueprints") or [])
            if b.get("status") in ("validated", "established") and b.get("blueprint_id", "").startswith("bp_mined_")
        ]
        if prev_hyps and validated_bps:
            vbp = validated_bps[-1]
            cited = list((pkt.get("resolvable_exp_ids") or [])[:2])
            if not cited:
                for m in motifs[:1]:
                    for ex in m.get("successful_examples", [])[:1]:
                        cited.extend(ex.get("exp_ids", [])[:1])
            used_hosts = {
                (h.get("target_host") or (h.get("prediction") or {}).get("target_host"))
                for h in prev_hyps
                if h.get("canonical_blueprint_hash") == vbp["canonical_hash"]
            }
            next_host = next((h for h in AVAILABLE_INTERNAL_HOSTS_V1 if h not in used_hosts), None)
            if next_host is not None:
                proposal = {
                    "action": "request_experiment",
                    "proposal_name": f"Cross-Host Reuse of {vbp['name']} on {next_host}",
                    "reuse_blueprint_id": vbp["blueprint_id"],
                    "reuse_blueprint_version": int(vbp["version"]),
                    "cited_exp_ids": cited or [prev_hyps[-1]["cycle_id"]],
                    "hypothesis_statement": (
                        f"Validated blueprint '{vbp['blueprint_id']}' improved performance on its first host; "
                        f"reusing it in unrelated host '{next_host}' tests cross-family generalization."
                    ),
                    "strongest_competing_explanation": "Gain may be host-specific rather than general across recurrent families.",
                    "what_would_change_mind": f"Zero or negative paired gain vs matched control on {next_host}.",
                    "target_host": next_host,
                    "matched_control_spec": {"kind": "matched_capacity_baseline", "host": next_host},
                    "expected_effect": {"metric": "quality_q", "min_delta": 0.015},
                    "failure_criterion": "Paired quality_q delta <= 0.0 or legacy regression > 0.02.",
                    "metrics_to_measure": ["quality_q", "evo8_legacy_overall", "world_swap_both", "hop2_cf_both", "tokens_per_second"],
                }
                return proposal, {"prompt_tokens": 580, "completion_tokens": 240, "total_tokens": 820, "model_id": self.model_id}

        chosen_motif = None
        chosen_bp_dict = None
        chosen_cited: list[str] = []
        for m in motifs:
            cited: list[str] = []
            for ex in m.get("successful_examples", [])[:2]:
                cited.extend(ex.get("exp_ids", [])[:2])
            for ux in m.get("unsuccessful_examples", [])[:1]:
                cited.extend(ux.get("exp_ids", [])[:1])
            cited = list(dict.fromkeys(cited))
            if not cited:
                continue
            bp_id = f"bp_mined_{m['motif_id'].lower()}"
            bp_name = f"Mined {'+'.join(m['ops'])} Motif ({m['motif_id'][-6:]})"
            bp_d = self._blueprint_from_motif(m, dim=dim, bp_id=bp_id, name=bp_name, cited_exps=cited)
            if bp_d["canonical_hash"] in prev_hashes:
                continue
            chosen_motif = m
            chosen_bp_dict = bp_d
            chosen_cited = cited
            break

        if chosen_motif is None or chosen_bp_dict is None:
            return {
                "action": "abstain",
                "abstain_reason": "No untested recurring motifs with verifiable dev evidence remain in packet.",
                "cited_exp_ids": [],
            }, {"prompt_tokens": 300, "completion_tokens": 60, "total_tokens": 360, "model_id": self.model_id}

        prior_failed = [h for h in prev_hyps if h.get("status") in ("dormant", "rejected")]
        target_host = "hilbert_internal_reg" if prior_failed else "gru_internal_reg"
        follow_up_note = (
            f" Following up after prior hypothesis '{prior_failed[-1]['title']}' ended {prior_failed[-1]['status']}; "
            f"testing an independent motif on unrelated host '{target_host}'."
            if prior_failed else ""
        )
        alt_exp = "; ".join(chosen_motif.get("alternative_explanations") or ["Lineage hitchhiking or added parameter capacity."])
        proposal = {
            "action": "propose_blueprint",
            "proposal_name": chosen_bp_dict["name"],
            "blueprint": chosen_bp_dict,
            "cited_exp_ids": chosen_cited,
            "hypothesis_statement": (
                f"Recurring connected motif {chosen_motif['motif_id']} ({chosen_motif['readable']}) shows "
                f"dOvr={chosen_motif['delta_overall']:+.4f}+/-{chosen_motif['delta_stderr']:.4f} across "
                f"{chosen_motif['unique_confirmed_archs']} confirmed dev archs ({chosen_motif['n_independent_families']} "
                f"independent founder families).{follow_up_note}"
            ),
            "strongest_competing_explanation": alt_exp,
            "what_would_change_mind": (
                f"If transplanting {chosen_bp_dict['blueprint_id']} into unrelated host '{target_host}' fails to beat "
                f"a matched-capacity control trained on the exact same stream and seeds, reject/mark dormant."
            ),
            "target_host": target_host,
            "matched_control_spec": {"kind": "matched_capacity_baseline", "host": target_host},
            "expected_effect": {"metric": "quality_q", "min_delta": 0.015},
            "failure_criterion": "Paired quality_q delta < +0.015 or legacy regression > 0.020 or unstable state.",
            "metrics_to_measure": ["quality_q", "evo8_legacy_overall", "knowledge_mean", "world_swap_both", "hop2_cf_both", "tokens_per_second"],
        }
        return proposal, {"prompt_tokens": 620, "completion_tokens": 310, "total_tokens": 930, "model_id": self.model_id}


# ---------------------------------------------------------------------------
# Strict Deterministic Proposal Validator (Outer + Expanded + Citations + Budget!)
# ---------------------------------------------------------------------------
def _verify_cited_ids_resolvable(store: EverEvoStore, ids: list[str]) -> list[str]:
    """Return list of IDs that are NOT present in non-sealed, non-fixture dev evidence or completed cycles."""
    clean = [str(x) for x in ids if str(x).strip()]
    if not clean:
        return []
    found_rows = store.query_experiments(exp_ids=clean, include_fixtures=False, include_sealed_holdouts=False)
    found_set = {r["exp_id"] for r in found_rows}
    known_cycles = {c["cycle_id"] for c in store.list_cycles() if c["status"] in ("decided", "completed")}
    return [cid for cid in clean if (cid not in found_set and cid not in known_cycles)]


def validate_research_proposal(
    store: EverEvoStore,
    proposal: dict[str, Any],
    *,
    campaign_policy: CampaignPolicy,
    budget_policy: BudgetPolicy,
    estimated_trial_gpu_s: float,
    token_usage_total: int = 0,
    target_dim: int = 64,
    allow_reopen_dormant: bool = True,
    evidence_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically validate EVERY ID, field type/range, outer & expanded graph op, parameter budget, duplicate, and GPU cap.

    Never raises uncaught exceptions on malformed researcher JSON fields (returns `valid=False` with durable errors).
    """
    errors: list[str] = []
    if not isinstance(proposal, dict):
        return {"valid": False, "errors": ["proposal is not a JSON object"]}

    action = str(proposal.get("action", ""))
    if action not in SUPPORTED_PROPOSAL_ACTIONS:
        return {"valid": False, "errors": [f"invalid or unsupported action '{action}'"]}

    if action == "abstain":
        return {"valid": True, "abstained": True, "errors": [], "reason": str(proposal.get("abstain_reason", ""))}

    # 1) Token budget check (across ALL passes/retries/revisions!)
    try:
        tok_int = int(token_usage_total)
    except (TypeError, ValueError):
        tok_int = int(budget_policy.max_ai_tokens_per_review) + 1
    if tok_int > int(budget_policy.max_ai_tokens_per_review):
        errors.append(f"token budget exceeded: {tok_int} > {budget_policy.max_ai_tokens_per_review}")

    # 2) Required epistemic fields (strict string check before any downstream parsing)
    for req_k in ("proposal_name", "hypothesis_statement", "strongest_competing_explanation", "what_would_change_mind", "failure_criterion", "target_host"):
        val_req = proposal.get(req_k)
        if not isinstance(val_req, str) or not val_req.strip():
            errors.append(f"missing or non-string required field '{req_k}'")

    # 3) Verify EVERY top-level cited_exp_id exists in NON-SEALED, NON-FIXTURE dev evidence AND frozen packet!
    raw_cited = proposal.get("cited_exp_ids")
    if not isinstance(raw_cited, list) or not raw_cited:
        cited_ids: list[str] = []
        errors.append("proposal must cite at least one verified dev experiment ID (list of strings)")
    else:
        if any(not isinstance(x, str) or not x.strip() for x in raw_cited):
            errors.append("cited_exp_ids must contain only non-empty strings")
        cited_ids = [str(x).strip() for x in raw_cited if isinstance(x, str) and x.strip()]
        if cited_ids:
            missing_top = _verify_cited_ids_resolvable(store, cited_ids)
            if missing_top:
                errors.append(f"fabricated or sealed cited_exp_ids rejected: {missing_top}")
            if (
                isinstance(evidence_snapshot, dict)
                and isinstance(evidence_snapshot.get("resolvable_exp_ids"), list)
                and len(evidence_snapshot["resolvable_exp_ids"]) > 0
            ):
                pkt_allowed = set(str(x) for x in evidence_snapshot["resolvable_exp_ids"])
                known_cycles = {c["cycle_id"] for c in store.list_cycles() if c["status"] in ("decided", "completed")}
                out_of_pkt = [cid for cid in cited_ids if cid not in pkt_allowed and cid not in known_cycles]
                if out_of_pkt:
                    errors.append(f"cited_exp_ids not present in frozen evidence packet: {out_of_pkt}")

    # 4) Validate host, action-specific spec, inner blueprint citations, AND expanded graph + param budget!
    target_host = str(proposal.get("target_host", "gru_internal_reg"))
    if target_host not in AVAILABLE_INTERNAL_HOSTS_V1:
        errors.append(f"unknown target_host '{target_host}' (allowed: {list(AVAILABLE_INTERNAL_HOSTS_V1)})")

    bp_spec: BlueprintSpec | None = None
    reused_from_library = False
    compiled_candidate_graph: EverEvoGraph | None = None
    compiled_control_graph: EverEvoGraph | None = None
    reopening_dormant = False

    if action == "request_ablation":
        ab_kind = str(proposal.get("ablation_kind", ""))
        if ab_kind not in SUPPORTED_ABLATION_KINDS:
            errors.append(f"unsupported ablation_kind '{ab_kind}' (allowed: {list(SUPPORTED_ABLATION_KINDS)})")
        if not errors:
            try:
                host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
                compiled_control_graph = host_g
                if ab_kind == "disable_reads":
                    compiled_candidate_graph = make_internal_register_recurrent_host(target_host, dim=target_dim, access_disabled=True)
                elif ab_kind in ("zero_query_state", "shuffle_query_state"):
                    compiled_control_graph = EverEvoGraph(
                        nodes=host_g.nodes,
                        edges=host_g.edges,
                        schema_version=host_g.schema_version,
                        name=host_g.name,
                        parent_ids=host_g.parent_ids,
                        root_founders=host_g.root_founders,
                        is_access_disabled_control=host_g.is_access_disabled_control,
                        is_historical_control=host_g.is_historical_control,
                        metadata={**host_g.metadata, "run_query_state_causal_eval": True},
                    )
                    compiled_candidate_graph = apply_query_state_ablation(host_g, ab_kind)
                else:
                    raw_bidx = proposal.get("bypass_node_idx", 4)
                    if isinstance(raw_bidx, bool) or not isinstance(raw_bidx, int):
                        errors.append(f"invalid bypass_node_idx {raw_bidx!r}: expected integer node index")
                    elif raw_bidx <= 0 or raw_bidx >= len(host_g.nodes) - 1:
                        errors.append(
                            f"bypass_node_idx={raw_bidx} out of valid internal range 1..{len(host_g.nodes) - 2}"
                        )
                    else:
                        compiled_candidate_graph = bypass_component(host_g, raw_bidx)
                if not errors and compiled_candidate_graph is not None:
                    v_rep = verify_graph_v1(compiled_candidate_graph, policy=campaign_policy)
                    if not v_rep["valid"]:
                        errors.append(f"defective ablation graph rejected: {v_rep['errors']}")
            except Exception as exc:
                errors.append(f"ablation construction failed: {type(exc).__name__}: {exc}")
    else:
        if action == "request_experiment" and proposal.get("reuse_blueprint_id"):
            raw_ver = proposal.get("reuse_blueprint_version", 1)
            if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver < 1:
                errors.append(f"invalid reuse_blueprint_version {raw_ver!r}: expected positive integer")
            else:
                bp_row = store.get_blueprint(str(proposal["reuse_blueprint_id"]), raw_ver)
                if bp_row is None or bp_row["is_fixture"]:
                    errors.append(f"requested reuse blueprint '{proposal.get('reuse_blueprint_id')}' not found in measured library")
                else:
                    bp_spec = BlueprintSpec.from_dict(bp_row["spec"])
                    reused_from_library = True
        else:
            bp_raw = proposal.get("blueprint")
            if not isinstance(bp_raw, dict):
                errors.append("missing blueprint specification dict")
            else:
                try:
                    bp_spec = BlueprintSpec.from_dict(bp_raw)
                except Exception as exc:
                    errors.append(f"malformed blueprint spec: {exc}")

        if bp_spec is not None:
            # Verify EVERY inner `blueprint.evidence_ids` entry against non-sealed dev evidence!
            if bp_spec.evidence_ids:
                missing_inner = _verify_cited_ids_resolvable(store, list(bp_spec.evidence_ids))
                if missing_inner:
                    errors.append(f"fabricated or sealed blueprint.evidence_ids rejected: {missing_inner}")
                # Packet-membership check applies to NEWLY proposed blueprints (existing library blueprints
                # carry accumulated historical trial provenance verified against SQLite above!).
                if (
                    not reused_from_library
                    and isinstance(evidence_snapshot, dict)
                    and isinstance(evidence_snapshot.get("resolvable_exp_ids"), list)
                    and len(evidence_snapshot["resolvable_exp_ids"]) > 0
                ):
                    pkt_allowed = set(str(x) for x in evidence_snapshot["resolvable_exp_ids"])
                    known_cycles = {c["cycle_id"] for c in store.list_cycles() if c["status"] in ("decided", "completed")}
                    out_inner = [cid for cid in bp_spec.evidence_ids if str(cid) not in pkt_allowed and str(cid) not in known_cycles]
                    if out_inner:
                        errors.append(f"blueprint.evidence_ids not present in frozen evidence packet: {out_inner}")

            # Verify no conflicting identity under an existing (blueprint_id, version)!
            existing_id_row = store.get_blueprint(bp_spec.blueprint_id, bp_spec.version)
            if existing_id_row is not None and existing_id_row["canonical_hash"] != bp_spec.canonical_hash:
                errors.append(
                    f"blueprint identity conflict: ({bp_spec.blueprint_id}, v{bp_spec.version}) already exists with hash "
                    f"{existing_id_row['canonical_hash'][:12]} != {bp_spec.canonical_hash[:12]}"
                )

            # Check duplicate proposal against previous hypotheses!
            prev_hyps = store.list_hypotheses(include_fixtures=False)
            matching = [h for h in prev_hyps if h["canonical_blueprint_hash"] == bp_spec.canonical_hash]
            if matching and action == "propose_blueprint":
                if allow_reopen_dormant and all(h["status"] == "dormant" for h in matching):
                    prev_eids = set()
                    for h in matching:
                        prev_eids.update(h.get("prediction", {}).get("cited_exp_ids", []))
                    if set(cited_ids) - prev_eids:
                        reopening_dormant = True
                    else:
                        errors.append(f"duplicate proposal rejected: canonical_hash={bp_spec.canonical_hash[:12]} already tested without new evidence")
                else:
                    errors.append(f"duplicate proposal rejected: canonical_hash={bp_spec.canonical_hash[:12]} already exists in hypotheses")

            # Verify attaching blueprint into target host compiles, passes FULL expanded verification, AND fits max_params!
            # Register-reader `adapter` blueprints replace the host's single `reg_read` in-place (controlling exact
            # 1-vs-1 reader count & enforcing zero recurrent query input on DirectRegisterReader!).
            if not errors:
                try:
                    host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
                    if bp_spec.kind == "adapter" and blueprint_contains_reg_read(bp_spec):
                        compiled_candidate_graph = replace_register_adapter(host_g, bp_spec, as_composite=True)
                    else:
                        compiled_candidate_graph = insert_component(host_g, bp_spec, attach_src=1, attach_dst=4, as_composite=True)
                    v_rep = verify_graph_v1(compiled_candidate_graph, policy=campaign_policy)
                    if not v_rep["valid"]:
                        errors.append(f"defective candidate graph rejected: {v_rep['errors']}")
                    else:
                        # Compile actual PyTorch module to check exact parameter count <= max_params!
                        m_chk = CompiledEverEvoModel(compiled_candidate_graph, seed=0)
                        exact_p = int(sum(p.numel() for p in m_chk.parameters()))
                        if exact_p > int(campaign_policy.max_params):
                            errors.append(f"compiled candidate parameters {exact_p} exceed max_params={campaign_policy.max_params}")
                except Exception as exc:
                    errors.append(f"graph compilation/insertion failed: {exc}")

    # 5) Rolling Budget Cap Checks (AI 10% cap + aggregate search cap + protected >=15% exploration floor!)
    if not budget_policy.allow_unbounded_budget:
        b_sum = store.budget_summary(window_seconds=budget_policy.budget_window_seconds)
        used_ai = float(b_sum.get("ai_trial", {}).get("committed_gpu_s", 0.0))
        used_all = sum(float(v.get("committed_gpu_s", 0.0)) for v in b_sum.values())
        used_exp = float(b_sum.get("exploration", {}).get("committed_gpu_s", 0.0))
        used_non_exp = used_all - used_exp

        cap_ai = budget_policy.ai_trial_cap_gpu_seconds
        if used_ai + float(estimated_trial_gpu_s) > cap_ai + 1e-9:
            errors.append(
                f"AI trial budget cap exceeded: used={used_ai:.2f}s + est={estimated_trial_gpu_s:.2f}s > cap={cap_ai:.2f}s"
            )
        if used_all + float(estimated_trial_gpu_s) > float(budget_policy.total_search_gpu_seconds) + 1e-9:
            errors.append(
                f"aggregate search budget exceeded: used={used_all:.2f}s + est={estimated_trial_gpu_s:.2f}s > total={budget_policy.total_search_gpu_seconds:.2f}s"
            )
        if used_non_exp + float(estimated_trial_gpu_s) > budget_policy.non_exploration_cap_gpu_seconds + 1e-9:
            errors.append(
                f"independent exploration floor (>={budget_policy.min_exploration_gpu_frac:.0%}) protected: "
                f"non-exploration used={used_non_exp:.2f}s + est={estimated_trial_gpu_s:.2f}s > {budget_policy.non_exploration_cap_gpu_seconds:.2f}s"
            )

    return {
        "valid": len(errors) == 0,
        "abstained": False,
        "errors": errors,
        "reopening_dormant": reopening_dormant,
        "blueprint_canonical_hash": bp_spec.canonical_hash if bp_spec is not None else "",
        "blueprint": bp_spec.to_dict() if bp_spec is not None else None,
        "candidate_graph": compiled_candidate_graph.to_dict() if compiled_candidate_graph is not None else None,
        "control_graph": compiled_control_graph.to_dict() if compiled_control_graph is not None else None,
    }


# ---------------------------------------------------------------------------
# v9.4: Alien Mechanism Scout, Multi-Candidate Tournament & Post-Mortem Autopsy
# (Anti-Conventional-Gravity Design for Local GPUs 0-3!)
# ---------------------------------------------------------------------------
UNCONVENTIONAL_OPS_V1: frozenset[str] = frozenset({
    "complex_mul",
    "min",
    "max",
    "cos",
    "sin",
    "abs",
    "einstein",
    "safe_div",
    "dot_proj",
    "state_query_gate",
    "bilinear",
})
ALIEN_NOVELTY_CATEGORIES_V1: tuple[str, ...] = (
    "tiny_state",
    "selective_skip",
    "unusual_op_circuit",
    "scratch_discovery",
    "multihop_mechanism",
    "other",
)
ALIEN_RECOMMENDED_ACTIONS_V1: tuple[str, ...] = (
    "confirm_seed2",
    "stepping_stone",
    "transplant_later",
    "ablate_query_state",
    "preserve_as_stepping_stone",
)

TOURNAMENT_LENSES_V1: tuple[dict[str, str], ...] = (
    {
        "lens_id": "alien_vault_mechanism",
        "instruction": (
            "ANTI-CONVENTIONALITY LENS: Propose a testable blueprint or cross-host experiment inspired by an "
            "UNCONVENTIONAL / alien mechanism (preferring alien_mechanism_vault entries, unusual ops like complex_mul, "
            "min, max, cos, einstein, convex_lerp, tiny-state circuits, or selective-skipping readers). Actively AVOID "
            "defaulting to standard GRU/SiLU/MLP residual variants!"
        ),
    },
    {
        "lens_id": "causal_ablation",
        "instruction": (
            "CAUSAL MECHANISM LENS: Propose an executable action='request_ablation' with explicit ablation_kind in "
            "('zero_query_state', 'shuffle_query_state', 'disable_reads', 'bypass_node') that cleanly tests a causal "
            "mechanistic question (especially when query_state_causal_interventions_dev_measured is False)."
        ),
    },
    {
        "lens_id": "empirical_synthesis",
        "instruction": (
            "EMPIRICAL SYNTHESIS LENS: Using research_lessons, recurring_motifs, and retrieval_and_specialist_evidence, "
            "propose the strongest falsifiable cross-host reuse or minimal novel motif that does NOT repeat prior failed hypotheses."
        ),
    },
)

ALIEN_SCOUT_SYSTEM_PROMPT = (
    "You are the Alien Mechanism Scout at NM Labs. Your ONLY job is to spot genuinely UNCONVENTIONAL, alien "
    "computational inventions in each round's completed organisms BEFORE conventional GRU/SiLU convergence can erase them. "
    "Inspect the actual node equations and metrics in round_digest. DO NOT reward textbook familiarity (standard GRU, SiLU, "
    "or MLP residuals). Hunt specifically for: (1) tiny-state or single-vector circuits (state<=256) with strong retrieval or "
    "multi-hop CF, (2) genuine pre-answer selective register skippers (low pre_btok with high swap/CF), (3) non-standard ops "
    "(complex_mul, min, max, cos, sin, abs, einstein, dot_proj, state_query_gate) doing surprising memory/reasoning work, or "
    "(4) pure primitive_scratch / shuffled_prior_ctrl discoveries. Never invent exp_ids; only cite exact exp_ids present in "
    "round_digest.candidates. Return empty bookmarks=[] if nothing genuinely unconventional appeared this round. Return ONLY JSON."
)

ALIEN_SCOUT_SCHEMA_V1: dict[str, Any] = {
    "required_keys": ["round_observation", "bookmarks"],
    "bookmark_item_keys": {
        "exp_id": "exact exp_id from round_digest.candidates (NEVER invent!)",
        "novelty_category": list(ALIEN_NOVELTY_CATEGORIES_V1),
        "alien_property": "concise (<240 chars) mechanistic description of WHAT is structurally alien in its equations",
        "conventional_bias_check": "explicit explanation of why this is NOT just a standard GRU/MLP variant",
        "recommended_action": list(ALIEN_RECOMMENDED_ACTIONS_V1),
        "extracted_subgraph": "OPTIONAL compact {entry_nodes:[0], exit_node:int, nodes:[...], edges:[...]} of 2-4 nodes using allowed_ops only, or null",
    },
    "max_bookmarks": 2,
    "allowed_ops": sorted(EXECUTABLE_PRIMITIVE_OPS_V1 - {"input", "output"}),
}

POSTMORTEM_SYSTEM_PROMPT = (
    "You are the Experimental Post-Mortem Analyst at NM Labs. Given one completed paired research cycle (its hypothesis, "
    "exact candidate/control equations, and real paired dev deltas), extract ONE concise, non-speculative mechanistic lesson "
    "explaining what the measured outcome rules in or out, and one concrete experimental clue for future cycles. Cite ONLY "
    "exact exp_ids present in cycle_outcome. Never invent numbers or claim validation on negative results. Return ONLY JSON."
)

POSTMORTEM_SCHEMA_V1: dict[str, Any] = {
    "required_keys": ["title", "mechanism_takeaway", "next_experimental_clue", "cited_exp_ids"],
    "constraints": [
        "cited_exp_ids must be a non-empty subset of cycle_outcome.trial_exp_ids.",
        "Keep mechanism_takeaway < 350 chars and next_experimental_clue < 280 chars.",
    ],
}

TOURNAMENT_CRITIC_SYSTEM_PROMPT = (
    "You are an independent Fresh-Context Tournament Critic at NM Labs. You are given 1..3 deterministically pre-validated "
    "competing proposals (each already verified for valid schema, citations, wiring, and param budget). Compare them strictly "
    "on: (1) causal clarity & falsifiability under scheduler_execution_contract, (2) anti-conventional novelty (favor genuine "
    "alien mechanisms or unmeasured causal ablations over repetitive GRU/MLP tweaks), and (3) clean evidence grounding. "
    "Pick the single best candidate via selected_candidate_index and return verdict in ('approve', 'revise', 'reject', 'abstain'). "
    "If at least one pre-validated candidate is scientifically sound and testable, prefer verdict='approve' on the strongest one. Return ONLY JSON."
)

TOURNAMENT_CRITIC_SCHEMA_V1: dict[str, Any] = {
    "required_keys": ["selected_candidate_index", "verdict", "selection_rationale", "identified_confounders", "cheaper_falsification_test"],
    "verdicts": ["approve", "revise", "reject", "abstain"],
    "scheduler_execution_contract": SCHEDULER_EXECUTION_CONTRACT_V2,
}


def is_conventional_gru_organism(
    genome: dict[str, Any],
    *,
    state_floats: int = 0,
    bytes_per_tok: float | None = None,
) -> bool:
    """Deterministic anti-conventional-gravity filter.

    Returns True iff an organism relies on a conventional `bp_cell_gru` backbone WITHOUT any
    unconventional ops (`complex_mul`, `min`, `max`, `cos`, `sin`, `abs`, `einstein`, `safe_div`,
    `dot_proj`, `state_query_gate`, `bilinear`), WITHOUT tiny-state compression (`<=256`), and
    WITHOUT selective register skipping (`<7000 B/tok`). Conventional GRU organisms are already well
    served by standard scalar-Q selection and may NEVER consume Alien Scout priority slots!
    """
    has_gru = False
    has_unconv_op = False

    def _walk(nodes_list: list[dict[str, Any]]) -> None:
        nonlocal has_gru, has_unconv_op
        for nd in nodes_list:
            op = str(nd.get("op", ""))
            if op == "component":
                cid = str(nd.get("component_id") or "")
                if "gru" in cid:
                    has_gru = True
                if "gated_bilinear" in cid or "minmax" in cid or "hilbert_delta" in cid or "d17194ce" in cid:
                    has_unconv_op = True
                cspec = nd.get("component_spec")
                if isinstance(cspec, dict) and isinstance(cspec.get("nodes"), list):
                    _walk(cspec["nodes"])
            elif op in UNCONVENTIONAL_OPS_V1:
                has_unconv_op = True

    _walk(genome.get("nodes") or [])
    if not has_gru:
        return False
    if has_unconv_op:
        return False
    if int(state_floats) > 0 and int(state_floats) <= 256:
        return False
    if bytes_per_tok is not None and 0.0 < float(bytes_per_tok) < 7000.0:
        return False
    return True


def _format_genome_equations(genome: dict[str, Any], *, max_nodes: int = 48) -> list[str]:
    nodes = genome.get("nodes") or []
    edges = genome.get("edges") or []
    acc_dis = bool(genome.get("is_access_disabled_control", False) or genome.get("access_disabled_default", False))
    by_dst: dict[int, list[dict[str, Any]]] = {}
    for e in edges:
        by_dst.setdefault(int(e["dst"]), []).append(e)
    eqs: list[str] = []
    for idx, nd in enumerate(nodes[:max_nodes]):
        inc = sorted(by_dst.get(idx, []), key=lambda x: (int(x.get("port", 0)), int(x.get("delay", 0)), int(x["src"])))
        args = [
            f"p{e.get('port', 0)}:{e.get('etype', 'direct')}(h{e['src']}[t-{e.get('delay', 0)}])"
            for e in inc
        ]
        op_lbl = str(nd.get("component_id") or "comp") if nd.get("op") == "component" else str(nd.get("op", "?"))
        op_lbl = op_lbl.replace("bp_cell_", "").replace("bp_subgraph_", "").replace("bp_adapter_", "").replace("_v1", "")
        tags: list[str] = []
        if nd.get("bound", "none") != "none":
            tags.append(str(nd.get("bound")))
        is_reg = (str(nd.get("op", "")) == "reg_read") or ("register_reader" in str(nd.get("component_id") or ""))
        if is_reg:
            if acc_dis:
                tags.append("access_disabled")
            qiv = str(nd.get("query_state_intervention", "none") or "none")
            if qiv != "none":
                tags.append(f"qiv={qiv}")
        tag_s = f"[{','.join(tags)}]" if tags else ""
        eqs.append(f"h{idx}={op_lbl}({','.join(args)}){tag_s}")
    return eqs


def build_round_scout_digest(
    store: EverEvoStore,
    *,
    round_num: int | None = None,
    max_candidates: int = 6,
) -> dict[str, Any]:
    """Build a compact (~2k-token) round digest spotlighting alien/weird/compact/skipping organisms + 1 baseline."""
    from ever_evo.config import extract_hop2_cf_scores

    rows = store.query_experiments(
        source_version="ever_evo",
        rung=2,
        stable_only=True,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    if not rows:
        return {"round_num": int(round_num or 0), "candidates": [], "already_vaulted_hashes": []}

    vaulted = store.list_vault_entries(limit=100)
    vault_hashes = {v["canonical_hash"] for v in vaulted}

    # Aggregate unique stable archs by canonical_hash
    by_h: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_h.setdefault(str(r["canonical_hash"]), []).append(r)

    scored: list[dict[str, Any]] = []
    for ch, grp in by_h.items():
        by_sd = {int(x["seed"]): x for x in grp}
        vals = list(by_sd.values())
        rep = vals[-1]
        max_gen = max(int(x.get("gen", 0) or 0) for x in vals)
        qs = [float((x.get("metrics") or {}).get("quality_q", 0.0) or 0.0) for x in vals]
        sws = [float(((x.get("metrics") or {}).get("world_swap_probe") or {}).get("both_correct_frac", 0.0) or 0.0) for x in vals]
        knows = [float((x.get("metrics") or {}).get("knowledge_mean", 0.0) or 0.0) for x in vals]
        btoks = [float(((x.get("metrics") or {}).get("reg_telemetry") or {}).get("bytes_read_per_tok", 0.0) or 0.0) for x in vals]
        pre_btoks = [
            float(((x.get("metrics") or {}).get("reg_telemetry") or {})["pre_answer_bytes_per_pos"])
            for x in vals
            if ((x.get("metrics") or {}).get("reg_telemetry") or {}).get("pre_answer_bytes_per_pos") is not None
        ]
        h1s, h2s = [], []
        for x in vals:
            ex_h = extract_hop2_cf_scores((x.get("metrics") or {}).get("hop2_cf_probe"))
            if ex_h["valid"] and ex_h["hop1_cf_both"] is not None and ex_h["hop2_cf_both"] is not None:
                h1s.append(float(ex_h["hop1_cf_both"]))
                h2s.append(float(ex_h["hop2_cf_both"]))
        q_m = sum(qs) / len(qs)
        sw_m = sum(sws) / len(sws)
        know_m = sum(knows) / len(knows)
        bt_m = sum(btoks) / len(btoks)
        pre_bt_m = (sum(pre_btoks) / len(pre_btoks)) if pre_btoks else None
        h1_m = (sum(h1s) / len(h1s)) if h1s else 0.0
        h2_m = (sum(h2s) / len(h2s)) if h2s else 0.0
        mh_m = (0.7 * (2.0 * h1_m * h2_m / (h1_m + h2_m)) + 0.3 * 0.5 * (h1_m + h2_m)) if (h1_m + h2_m) > 1e-9 else 0.0
        cost = rep.get("cost") or {}
        params = int(cost.get("parameters", 0) or 0)
        state = int(cost.get("total_state_floats", 0) or 0)
        g = rep.get("genome") or {}
        is_conv = is_conventional_gru_organism(g, state_floats=state, bytes_per_tok=bt_m)
        origin = str(rep.get("origin") or "")
        is_scratch = ("primitive_scratch" in origin) or ("shuffled_prior_ctrl" in origin) or ("markov_guided" in origin)
        is_skip = (0.0 < (pre_bt_m if pre_bt_m is not None else bt_m) < 7000.0) and (sw_m >= 0.45 or mh_m >= 0.25)
        is_tiny = (0 < state <= 256) or (0 < params <= 320_000)
        # Alienness x capability priority score (strongly boosts non-conventional weirdos!)
        signal = max(q_m, 0.45 * sw_m + 0.55 * mh_m, know_m)
        alien_bonus = (0.35 if not is_conv else 0.0) + (0.20 if is_scratch else 0.0) + (0.25 if is_skip else 0.0) + (0.20 if is_tiny else 0.0)
        recency_bonus = 0.25 if (round_num is not None and max_gen >= int(round_num)) else 0.0
        scored.append({
            "exp_id": rep["exp_id"],
            "arch_id": rep["arch_id"],
            "canonical_hash": ch,
            "host_id": str(rep.get("host_id") or ""),
            "origin": origin,
            "gen": max_gen,
            "n_seeds": len(vals),
            "quality_q": round(q_m, 4),
            "knowledge_mean": round(know_m, 4),
            "direct_swap_both": round(sw_m, 4),
            "hop1_cf_both": round(h1_m, 4),
            "hop2_cf_both": round(h2_m, 4),
            "multihop_balanced": round(mh_m, 4),
            "bytes_read_per_tok": round(bt_m, 1),
            "pre_answer_bytes_per_pos": round(pre_bt_m, 1) if pre_bt_m is not None else None,
            "parameters": params,
            "state_floats": state,
            "is_conventional_gru": is_conv,
            "already_vaulted": ch in vault_hashes,
            "alien_priority": round(signal + alien_bonus + recency_bonus, 4),
            "equations": _format_genome_equations(g),
        })

    unvaulted_alien = sorted(
        [x for x in scored if (not x["already_vaulted"]) and (not x["is_conventional_gru"])],
        key=lambda x: (-x["alien_priority"], -x["multihop_balanced"], -x["quality_q"], x["exp_id"]),
    )
    picks: list[dict[str, Any]] = []
    seen_ch: set[str] = set()
    for it in unvaulted_alien[: max(1, int(max_candidates) - 1)]:
        picks.append({**it, "spotlight_role": "alien_candidate"})
        seen_ch.add(it["canonical_hash"])

    # Always include the current overall Q champion as an explicit contrast baseline (NOT an alien target!)
    top_q = max(scored, key=lambda x: (x["quality_q"], x["direct_swap_both"], x["exp_id"]))
    if top_q["canonical_hash"] not in seen_ch:
        picks.append({**top_q, "spotlight_role": "contrast_baseline"})

    # Strip internal sorting helper keys
    clean_picks = [{k: v for k, v in p.items() if k not in ("alien_priority", "already_vaulted")} for p in picks[:max_candidates]]
    return {
        "round_num": int(round_num or 0),
        "n_unique_stable_total": len(scored),
        "already_vaulted_summary": [
            {"vault_id": v["vault_id"], "arch_id": v["arch_id"], "novelty_category": v["novelty_category"], "status": v["status"]}
            for v in vaulted[:8]
        ],
        "candidates": clean_picks,
    }


def _sync_vault_confirmation_statuses(store: EverEvoStore) -> int:
    """Update vaulted entries to `confirmed` once >=2 stable seeds exist (or `retired` on terminal failure)."""
    vaulted = store.list_vault_entries(limit=200)
    if not vaulted:
        return 0
    rows = store.query_experiments(
        source_version="ever_evo",
        rung=2,
        stable_only=False,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_h: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_h.setdefault(str(r["canonical_hash"]), []).append(r)
    updated = 0
    for v in vaulted:
        grp = by_h.get(v["canonical_hash"], [])
        if not grp:
            continue
        st_seeds = {int(r["seed"]) for r in grp if r["stable"]}
        fl_seeds = {int(r["seed"]) for r in grp if not r["stable"]}
        if fl_seeds and v["status"] != "retired":
            store.update_vault_status(v["canonical_hash"], status="retired", outcome={"failed_seeds": sorted(fl_seeds)})
            updated += 1
        elif len(st_seeds) >= 2 and v["status"] == "bookmarked":
            q_vals = [float((r.get("metrics") or {}).get("quality_q", 0.0) or 0.0) for r in grp if r["stable"]]
            store.update_vault_status(
                v["canonical_hash"],
                status="confirmed",
                outcome={"confirmed_seeds": sorted(st_seeds), "mean_q": round(sum(q_vals) / max(1, len(q_vals)), 4)},
            )
            updated += 1
    return updated


def run_alien_mechanism_scout(
    store: EverEvoStore,
    client: Any,
    *,
    round_num: int,
    max_bookmarks: int = 2,
    dim: int = 128,
    policy: CampaignPolicy | None = None,
    timeout_seconds: float | None = 90.0,
) -> dict[str, Any]:
    """Run one lightweight, non-blocking Alien Mechanism Scout pass and persist deterministically verified bookmarks."""
    _sync_vault_confirmation_statuses(store)
    digest = build_round_scout_digest(store, round_num=round_num, max_candidates=6)
    alien_cands = [c for c in digest["candidates"] if c.get("spotlight_role") == "alien_candidate"]
    if not alien_cands:
        return {"status": "skipped_no_unvaulted_aliens", "round_num": int(round_num), "bookmarks_added": 0, "tokens": 0}

    allowed_by_eid = {str(c["exp_id"]): c for c in digest["candidates"]}
    payload = {
        "scout_schema": ALIEN_SCOUT_SCHEMA_V1,
        "round_digest": digest,
        "target_dim": int(dim),
    }
    try:
        if isinstance(client, LiveDeepSeekClient):
            resp, usage = client.chat_json(ALIEN_SCOUT_SYSTEM_PROMPT, payload, max_tokens=4096, timeout=timeout_seconds)
        else:
            resp, usage = client.chat_json(ALIEN_SCOUT_SYSTEM_PROMPT, payload, max_tokens=4096)
    except (EndpointUnavailableError, MalformedResearcherResponseError, Exception) as exc:
        return {
            "status": "deferred",
            "round_num": int(round_num),
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "bookmarks_added": 0,
            "tokens": int((getattr(exc, "usage", None) or {}).get("total_tokens", 0) or 0),
        }

    raw_bms = resp.get("bookmarks") if isinstance(resp, dict) else []
    if not isinstance(raw_bms, list):
        raw_bms = []
    tot_toks = int((usage or {}).get("total_tokens", 0) or 0)
    mid = str((usage or {}).get("model_id") or getattr(client, "model_id", "") or "local_deepseek")

    added_ids: list[str] = []
    rejected_notes: list[str] = []
    for bm in raw_bms[: max(1, int(max_bookmarks))]:
        if not isinstance(bm, dict):
            continue
        eid = str(bm.get("exp_id") or "").strip()
        if eid not in allowed_by_eid:
            rejected_notes.append(f"exp_id '{eid}' not in round_digest")
            continue
        # Double-verify directly against non-sealed, non-fixture SQLite row!
        db_rows = store.query_experiments(exp_ids=[eid], include_fixtures=False, include_sealed_holdouts=False)
        if not db_rows or db_rows[0]["source_version"] != "ever_evo" or not db_rows[0]["stable"]:
            rejected_notes.append(f"exp_id '{eid}' not a valid stable ever_evo row")
            continue
        db_r = db_rows[0]
        g_dict = db_r.get("genome") or {}
        cost_d = db_r.get("cost") or {}
        rt_d = (db_r.get("metrics") or {}).get("reg_telemetry") or {}
        bt_v = float(rt_d["bytes_read_per_tok"]) if rt_d.get("bytes_read_per_tok") is not None else None
        is_conv = is_conventional_gru_organism(
            g_dict,
            state_floats=int(cost_d.get("total_state_floats", 0) or 0),
            bytes_per_tok=bt_v,
        )
        raw_cat = bm.get("novelty_category")
        if isinstance(raw_cat, list) and raw_cat:
            raw_cat = raw_cat[0]
        cat = str(raw_cat or "other").strip().lower()
        if cat not in ALIEN_NOVELTY_CATEGORIES_V1:
            if "skip" in cat or "traffic" in cat or "byte" in cat:
                cat = "selective_skip"
            elif "tiny" in cat or "state" in cat or "compact" in cat or "1-vec" in cat:
                cat = "tiny_state"
            elif "scratch" in cat:
                cat = "scratch_discovery"
            elif "hop" in cat or "multi" in cat:
                cat = "multihop_mechanism"
            elif "op" in cat or "complex" in cat or "circuit" in cat or "min" in cat:
                cat = "unusual_op_circuit"
            else:
                cat = "other"
        raw_act = bm.get("recommended_action")
        if isinstance(raw_act, list) and raw_act:
            raw_act = raw_act[0]
        act = str(raw_act or "preserve_as_stepping_stone").strip().lower()
        if act not in ALIEN_RECOMMENDED_ACTIONS_V1:
            act = "preserve_as_stepping_stone"
        prop_txt = str(bm.get("alien_property") or "").strip()
        if not prop_txt:
            rejected_notes.append(f"exp_id '{eid}' missing alien_property")
            continue
        conv_chk = str(bm.get("conventional_bias_check") or "").strip()

        # Verify optional extracted_subgraph cleanly via verify_graph_v1 before persisting!
        valid_sub: dict[str, Any] = {}
        raw_sub = bm.get("extracted_subgraph")
        if isinstance(raw_sub, dict) and isinstance(raw_sub.get("nodes"), list) and len(raw_sub["nodes"]) >= 1:
            try:
                bp_test = BlueprintSpec(
                    blueprint_id=f"bp_vault_chk_{str(db_r['canonical_hash'])[:8]}",
                    version=1,
                    name="Vault Subgraph Check",
                    kind="subgraph",
                    input_ports=[PortSpec("x_in", int(dim), "activation")],
                    output_ports=[PortSpec("h_out", int(dim), "activation")],
                    shape_rules={"conversion": "linear_proj"},
                    delay_semantics={},
                    init_policy="zeros",
                    permitted_mutations=[],
                    constituent_graph=raw_sub,
                    parentage={"source_arch_ids": [db_r["arch_id"]], "weights_inherited": False},
                    evidence_ids=[eid],
                    cost={},
                    validation_status="observed",
                )
                chk_g = insert_component(
                    make_internal_register_recurrent_host("gru_internal_reg", dim=int(dim)),
                    bp_test,
                    attach_src=1,
                    attach_dst=4,
                    as_composite=True,
                )
                if verify_graph_v1(chk_g, policy=(policy or CampaignPolicy()))["valid"]:
                    valid_sub = raw_sub
            except Exception:
                valid_sub = {}

        vid, is_new = store.upsert_vault_entry(
            exp_id=eid,
            arch_id=str(db_r["arch_id"]),
            canonical_hash=str(db_r["canonical_hash"]),
            host_id=str(db_r.get("host_id") or ""),
            round_num=int(round_num),
            novelty_category=cat,
            alien_property=prop_txt,
            conventional_bias_check=conv_chk,
            recommended_action=act,
            is_conventional_family=is_conv,
            extracted_subgraph=valid_sub,
            scout_model_id=mid,
            scout_tokens=tot_toks,
        )
        if is_new:
            added_ids.append(vid)

    return {
        "status": "completed",
        "round_num": int(round_num),
        "model_id": mid,
        "tokens": tot_toks,
        "bookmarks_added": len(added_ids),
        "vault_ids": added_ids,
        "rejected": rejected_notes,
        "round_observation": str((resp or {}).get("round_observation") or "")[:240],
    }


def run_experiment_postmortem(
    store: EverEvoStore,
    client: Any,
    cycle_id: str,
    *,
    timeout_seconds: float | None = 90.0,
) -> dict[str, Any]:
    """Run an idempotent post-mortem autopsy on a completed AI research cycle and store a lesson."""
    lesson_id = f"lesson_{cycle_id}"
    existing = [ls for ls in store.list_research_lessons(limit=200) if ls["lesson_id"] == lesson_id]
    if existing:
        return {"status": "already_recorded", "lesson_id": lesson_id}

    cyc = store.get_cycle(cycle_id)
    if cyc is None or cyc["status"] != "completed":
        return {"status": "skipped_not_completed", "cycle_id": cycle_id}
    dec = cyc.get("decision") or {}
    out = cyc.get("outcome") or {}
    tc = cyc.get("trial_contract") or {}
    prop = cyc.get("proposal") or {}
    trial_eids = list(out.get("candidate_exp_ids") or []) + list(out.get("control_exp_ids") or [])
    if not trial_eids:
        return {"status": "skipped_no_trials", "cycle_id": cycle_id}

    cycle_summary = {
        "cycle_id": cycle_id,
        "proposal_name": prop.get("proposal_name"),
        "action": prop.get("action"),
        "ablation_kind": prop.get("ablation_kind"),
        "target_host": (tc.get("target_hosts") or [prop.get("target_host")])[0],
        "hypothesis_statement": prop.get("hypothesis_statement"),
        "verdict": dec.get("verdict"),
        "per_host": (dec.get("current_host_decision") or dec).get("per_host") or {},
        "candidate_equations": _format_genome_equations(tc.get("candidate_graph") or {}),
        "control_equations": _format_genome_equations(tc.get("control_graph") or {}),
        "trial_exp_ids": trial_eids,
    }
    payload = {
        "postmortem_schema": POSTMORTEM_SCHEMA_V1,
        "cycle_outcome": cycle_summary,
    }
    try:
        if isinstance(client, LiveDeepSeekClient):
            resp, usage = client.chat_json(POSTMORTEM_SYSTEM_PROMPT, payload, max_tokens=4096, timeout=timeout_seconds)
        else:
            resp, usage = client.chat_json(POSTMORTEM_SYSTEM_PROMPT, payload, max_tokens=4096)
    except (EndpointUnavailableError, MalformedResearcherResponseError, Exception) as exc:
        return {
            "status": "deferred",
            "cycle_id": cycle_id,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
        }

    if not isinstance(resp, dict) or not str(resp.get("mechanism_takeaway") or "").strip():
        return {"status": "invalid_response", "cycle_id": cycle_id}
    raw_cited = resp.get("cited_exp_ids") if isinstance(resp.get("cited_exp_ids"), list) else []
    valid_cited = [str(e) for e in raw_cited if str(e) in set(trial_eids)] or trial_eids[:2]
    tot_toks = int((usage or {}).get("total_tokens", 0) or 0)
    mid = str((usage or {}).get("model_id") or getattr(client, "model_id", "") or "local_deepseek")
    ok = store.record_research_lesson(
        lesson_id=lesson_id,
        source_kind="cycle_postmortem",
        source_id=cycle_id,
        title=str(resp.get("title") or f"Post-mortem: {prop.get('proposal_name', cycle_id)}"),
        verdict=str(dec.get("verdict") or "completed"),
        mechanism_takeaway=str(resp.get("mechanism_takeaway") or "").strip(),
        next_experimental_clue=str(resp.get("next_experimental_clue") or "").strip(),
        cited_exp_ids=valid_cited,
        model_id=mid,
        tokens_used=tot_toks,
    )
    return {"status": "recorded" if ok else "already_recorded", "lesson_id": lesson_id, "tokens": tot_toks, "model_id": mid}


R0_PROMOTER_SYSTEM_PROMPT = (
    "You are the Rung-0 Alien Promoter at NM Labs. You inspect fast-screened Rung-0 candidate equations and "
    "early loss/slope signals to nominate up to max_promote genuinely UNCONVENTIONAL / alien organisms for "
    "FULL Rung-2 evaluation (1800 steps + full multi-axis + counterfactual review). Do NOT promote standard "
    "conventional GRU/SiLU baselines (unbiased scalar selection already promotes them). Only organisms that "
    "subsequently pass FULL Rung-2 evaluation may enter the mechanism_vault. Never invent candidate_ids; "
    "return empty promote_ids=[] if nothing unusual stands out. Return ONLY JSON."
)

R0_PROMOTER_SCHEMA_V1: dict[str, Any] = {
    "required_keys": ["promote_ids", "rationale_by_id"],
    "max_promote": 2,
    "constraints": [
        "promote_ids must be a list of exact candidate_id strings from r0_candidates (NEVER invent!).",
        "Prefer compact, non-GRU, unusual-op (complex_mul, min, max, cos, einstein, state_query_gate), or steep-slope alien candidates.",
    ],
}


def run_r0_scout_promoter(
    client: Any,
    r0_candidates: list[dict[str, Any]],
    *,
    max_promote: int = 2,
    timeout_seconds: float | None = 60.0,
) -> dict[str, Any]:
    """Ask DeepSeek on free GPUs 0-3 which fast-screened R0 alien candidates deserve FULL Rung-2 review!

    Strict anti-conventionality & epistemic guards:
      - Deterministically filters out `is_conventional_gru_organism(...) == True` before AND after LLM selection.
      - NEVER writes unreviewed R0 organisms into `mechanism_vault` (Vault storage strictly requires Full R2!).
      - 100% non-blocking on endpoint outage (returns `promote_ids=[]` cleanly).
    """
    elig: dict[str, dict[str, Any]] = {}
    compact_cands: list[dict[str, Any]] = []
    for c in r0_candidates:
        cid = str(c.get("candidate_id") or c.get("exp_id") or "").strip()
        if not cid:
            continue
        g = c.get("genome") or {}
        st_f = int(c.get("state_floats", 0) or 0)
        bt = float(c["bytes_read_per_tok"]) if c.get("bytes_read_per_tok") is not None else None
        if is_conventional_gru_organism(g, state_floats=st_f, bytes_per_tok=bt):
            continue
        elig[cid] = c
        compact_cands.append({
            "candidate_id": cid,
            "canonical_hash": str(c.get("canonical_hash") or ""),
            "origin": str(c.get("origin") or ""),
            "r0_final_loss": c.get("final_loss"),
            "r0_loss_slope": c.get("loss_slope"),
            "r0_swap_est": c.get("swap_both"),
            "parameters": int(c.get("parameters", 0) or 0),
            "state_floats": st_f,
            "equations": _format_genome_equations(g),
        })
    if not compact_cands:
        return {"status": "skipped_no_alien_r0_candidates", "promote_ids": [], "tokens": 0}

    payload = {
        "r0_promoter_schema": {**R0_PROMOTER_SCHEMA_V1, "max_promote": int(max_promote)},
        "r0_candidates": compact_cands[:12],
    }
    try:
        if isinstance(client, LiveDeepSeekClient):
            resp, usage = client.chat_json(R0_PROMOTER_SYSTEM_PROMPT, payload, max_tokens=2048, timeout=timeout_seconds)
        else:
            resp, usage = client.chat_json(R0_PROMOTER_SYSTEM_PROMPT, payload, max_tokens=2048)
    except (EndpointUnavailableError, MalformedResearcherResponseError, Exception) as exc:
        return {
            "status": "deferred",
            "promote_ids": [],
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "tokens": 0,
        }

    raw_ids = resp.get("promote_ids") if isinstance(resp, dict) else []
    if not isinstance(raw_ids, list):
        raw_ids = []
    valid_ids: list[str] = []
    for rid in raw_ids:
        s = str(rid).strip()
        if s in elig and s not in valid_ids:
            valid_ids.append(s)
        if len(valid_ids) >= max(1, int(max_promote)):
            break
    rationale = resp.get("rationale_by_id") if isinstance(resp, dict) and isinstance(resp.get("rationale_by_id"), dict) else {}
    return {
        "status": "completed",
        "promote_ids": valid_ids,
        "rationale_by_id": {k: str(rationale.get(k, ""))[:240] for k in valid_ids},
        "tokens": int((usage or {}).get("total_tokens", 0) or 0),
        "model_id": str((usage or {}).get("model_id") or getattr(client, "model_id", "") or "local_deepseek"),
    }


# ---------------------------------------------------------------------------
# Masked Oddball DeepSeek Mutator / Graph Architect (v9.7 -- Free Local GPUs 0-3!)
# ---------------------------------------------------------------------------
MASKED_MUTATOR_OPS_V1: tuple[str, ...] = tuple(
    op for op in EXECUTABLE_PRIMITIVE_OPS_V1 if op not in ("vreg_read", "reg_read")
)

MASKED_MUTATOR_SCHEMA_V1: dict[str, Any] = {
    "required_keys": ["proposals"],
    "max_proposals": 2,
    "proposal_item_format": {
        "rationale": "1 concise mechanistic sentence explaining the hypothesis behind this alien mutation/graft",
        "edit_kind": "add_node_branch | swap_ops_and_rewire | insert_validated_blueprint | graft_two_parents | full_graph",
        "parent_label": "Exact masked label from masked_organisms (e.g. 'Organism_A')",
        "donor_label": "(only for graft_two_parents) second masked label (e.g. 'Organism_B')",
        "blueprint_id": "(only for insert_validated_blueprint) exact blueprint_id from validated_blueprints",
        "attach_src": "(for insert_validated_blueprint / graft_two_parents) integer node index in parent (0..N-2)",
        "attach_dst": "(for insert_validated_blueprint / graft_two_parents) integer node index in parent (1..N-1) or 'exit'",
        "new_nodes": "(for add_node_branch) list of 1..3 dicts: {'op': allowed_op, 'bound': allowed_bound, 'init_mode': allowed_init}",
        "new_edges": "(for add_node_branch / swap_ops_and_rewire) list of {'src': int|'new_0', 'dst': int|'new_0'|'exit', 'delay': 0..4, 'etype': allowed_etype, 'port': 0..2}",
        "op_swaps": "(for swap_ops_and_rewire) list of 1..2 dicts: {'node_idx': int(1..N-2, NOT reg_read), 'op': allowed_op, 'bound': allowed_bound}",
        "donor_nodes": "(for graft_two_parents) list of 1..3 hidden node indices in donor (excluding 0, exit, reg_read)",
        "nodes": "(only for full_graph) list of 5..12 dicts including node 0 (linear/input), 1 reg_read node, and final exit node",
        "edges": "(only for full_graph) list of {'src': int, 'dst': int, 'delay': 0..4, 'etype': allowed_etype, 'port': 0..2} with >=1 recurrent cycle (delay>=1) and live path to reg_read & exit",
    },
    "allowed_ops": list(MASKED_MUTATOR_OPS_V1),
    "allowed_bounds": list(NODE_BOUNDS_V8),
    "allowed_etypes": list(EDGE_TYPES_V8),
    "allowed_init_modes": list(INIT_MODES_V8),
}

MASKED_MUTATOR_SYSTEM_PROMPT = (
    "You are an exploratory Alien Neural Architect for NM Labs Ever_Evo.\n"
    "You are shown a FRESH, ANONYMIZED pantry of 3-5 diverse organisms (Organism_A..E) drawn from the "
    "Alien Mechanism Vault and under-explored non-conventional specialists, PLUS validated library blueprints.\n"
    "Parent names, origins, and leaderboard ranks are intentionally MASKED so you reason purely from equations and metrics.\n"
    "Propose 1-2 targeted, unconventional mutations or cross-organism grafts that combine complementary strengths "
    "(e.g., high 2-hop CF + high Q, tiny state + cos/min/einstein/complex_mul/hilbert_delta, or low PreB selective skipping).\n"
    "STRICT STRUCTURAL RULES:\n"
    "  1. Keep zero-delay (delay=0) edges strictly acyclic (if src >= dst on existing nodes, use delay>=1!).\n"
    "  2. NEVER replace or delete the reg_read node, node 0, or the final exit node.\n"
    "  3. Respect op arity: unary/symmetric ops use port=0; binary ops (sub, mul, div_safe, bilinear) accept ports 0..1; "
    "3-port ops (gated_add, convex_lerp, state_query_gate) accept ports 0..2.\n"
    "  4. Prefer 'add_node_branch', 'swap_ops_and_rewire', 'insert_validated_blueprint', or 'graft_two_parents' for clean "
    "high-validity surgical edits; use 'full_graph' only for compact 5-10 node fresh circuits.\n"
    "  5. Do NOT simply recreate a vanilla GRU clone; explore unusual math ops, phase/cos/min/complex_mul/einstein gates, "
    "selective skip routing, or validated blueprint transplants.\n"
    "Return ONLY valid JSON matching masked_mutator_schema."
)

_CPU_SMOKE_WS_CACHE: Any = None


def _cpu_smoke_check_graph(graph: EverEvoGraph) -> tuple[bool, str]:
    """Ultra-fast (<0.05s) CPU 1-step forward + backward finiteness gate before spending ANY GPU time!"""
    global _CPU_SMOKE_WS_CACHE
    try:
        if _CPU_SMOKE_WS_CACHE is None:
            from evo_v9_worlds import generate_synthetic_world
            from evo_v10_worlds import _pack_single_world_compact
            _CPU_SMOKE_WS_CACHE = _pack_single_world_compact(generate_synthetic_world(97), 97).to_device(torch.device("cpu"))
        net = CompiledEverEvoModel(graph, seed=101).train()
        toks = torch.randint(0, 64, (2, 4), dtype=torch.long)
        wids = torch.tensor([0, -1], dtype=torch.long)
        logits = net.forward_logits(toks, world_store=_CPU_SMOKE_WS_CACHE, world_ids=wids, force_fp32=True)
        if not bool(torch.isfinite(logits).all().item()):
            return False, "cpu_smoke_nonfinite_logits"
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), toks.reshape(-1))
        if not bool(torch.isfinite(loss).item()):
            return False, "cpu_smoke_nonfinite_loss"
        loss.backward()
        has_fin_grad = False
        for p in net.parameters():
            if p.grad is not None:
                if not bool(torch.isfinite(p.grad).all().item()):
                    return False, "cpu_smoke_nonfinite_grad"
                if float(p.grad.abs().max().item()) > 0.0:
                    has_fin_grad = True
        if not has_fin_grad:
            return False, "cpu_smoke_zero_grad"
        return True, "ok"
    except Exception as exc:
        return False, f"cpu_smoke_error:{type(exc).__name__}:{str(exc)[:120]}"


def build_masked_oddball_pantry(
    store: EverEvoStore,
    rng: random.Random,
    *,
    max_organisms: int = 5,
    dim: int | None = None,
) -> dict[str, Any]:
    """Assemble a fresh, ANONYMIZED pantry of Vault aliens + non-GRU oddballs + validated blueprints.

    Strictly hides `exp_id`, `arch_id`, `origin`, `host_id`, `strategy`, and `root_founders` from the LLM
    so DeepSeek reasons purely from mathematical equations and score vectors without leaderboard/GRU bias!
    """
    from ever_evo.config import extract_hop2_cf_scores

    rows = store.query_experiments(
        source_version="ever_evo",
        rung=2,
        stable_only=True,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_h: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        g = r.get("genome") or {}
        if not g.get("nodes"):
            continue
        if dim is not None and int(g["nodes"][0].get("dim", 0) or 0) != int(dim):
            continue
        by_h.setdefault(str(r["canonical_hash"]), []).append(r)

    agg_by_h: dict[str, dict[str, Any]] = {}
    for ch, grp in by_h.items():
        by_sd = {int(x["seed"]): x for x in grp}
        vals = list(by_sd.values())
        rep = vals[-1]
        g = rep["genome"]
        qs = [float((x.get("metrics") or {}).get("quality_q", 0.0) or 0.0) for x in vals]
        legs = [float((x.get("metrics") or {}).get("evo8_legacy_overall", 0.0) or 0.0) for x in vals]
        knows = [float((x.get("metrics") or {}).get("knowledge_mean", 0.0) or 0.0) for x in vals]
        sws = [float(((x.get("metrics") or {}).get("world_swap_probe") or {}).get("both_correct_frac", 0.0) or 0.0) for x in vals]
        pre_bs = [
            float(((x.get("metrics") or {}).get("reg_telemetry") or {})["pre_answer_bytes_per_pos"])
            for x in vals
            if ((x.get("metrics") or {}).get("reg_telemetry") or {}).get("pre_answer_bytes_per_pos") is not None
        ]
        btoks = [float(((x.get("metrics") or {}).get("reg_telemetry") or {}).get("bytes_read_per_tok", 8832.0) or 8832.0) for x in vals]
        h1s, h2s = [], []
        for x in vals:
            ex_h = extract_hop2_cf_scores((x.get("metrics") or {}).get("hop2_cf_probe"))
            if ex_h["valid"] and ex_h["hop1_cf_both"] is not None:
                h1s.append(float(ex_h["hop1_cf_both"]))
            if ex_h["valid"] and ex_h["hop2_cf_both"] is not None:
                h2s.append(float(ex_h["hop2_cf_both"]))
        c0 = rep.get("cost") or {}
        st_f = int(c0.get("total_state_floats", 0) or 0)
        bt_m = sum(btoks) / len(btoks)
        agg_by_h[ch] = {
            "canonical_hash": ch,
            "arch_id": str(rep.get("arch_id") or f"EE_{ch[:12]}"),
            "host_id": str(rep.get("host_id") or "deepseek_mutator"),
            "root_founders": list(rep.get("root_founders") or []),
            "genome": g,
            "n_seeds": len(vals),
            "q": round(sum(qs) / len(qs), 4),
            "leg": round(sum(legs) / len(legs), 4),
            "know": round(sum(knows) / len(knows), 4),
            "swap": round(sum(sws) / len(sws), 4),
            "h1cf": round(sum(h1s) / len(h1s), 4) if h1s else 0.0,
            "h2cf": round(sum(h2s) / len(h2s), 4) if h2s else 0.0,
            "pre_b": round(sum(pre_bs) / len(pre_bs), 1) if pre_bs else round(bt_m, 1),
            "bytes_per_tok": round(bt_m, 1),
            "parameters": int(c0.get("parameters", 0) or 0),
            "state_floats": st_f,
            "is_conv_gru": is_conventional_gru_organism(g, state_floats=st_f, bytes_per_tok=bt_m),
        }

    if not agg_by_h:
        return {"masked_organisms": [], "unmasked_map": {}, "validated_blueprints": []}

    chosen_hashes: list[str] = []
    seen: set[str] = set()

    def _pick_from(pool_list: list[dict[str, Any]], k: int) -> None:
        uniq: dict[str, dict[str, Any]] = {}
        for x in pool_list:
            ch_x = str(x["canonical_hash"])
            if ch_x not in seen and ch_x not in uniq:
                uniq[ch_x] = x
        cands = list(uniq.values())
        if not cands:
            return
        rng.shuffle(cands)
        for item in cands[:k]:
            chosen_hashes.append(item["canonical_hash"])
            seen.add(item["canonical_hash"])

    # 1) Up to 2 random organisms from the Alien Mechanism Vault!
    vault_rows = store.list_vault_entries(limit=60)
    vault_pool = [agg_by_h[v["canonical_hash"]] for v in vault_rows if v["canonical_hash"] in agg_by_h]
    _pick_from(vault_pool, 2)

    # 2) Up to 2 random non-GRU oddball specialists (high 2-hop, tiny state, selective skip, or top non-GRU Q)!
    non_gru_all = [x for x in agg_by_h.values() if not x["is_conv_gru"]]
    oddball_pool: list[dict[str, Any]] = []
    oddball_pool.extend(sorted(non_gru_all, key=lambda x: x["h2cf"], reverse=True)[:12])
    oddball_pool.extend(sorted([x for x in non_gru_all if 0 < x["state_floats"] <= 256], key=lambda x: x["q"], reverse=True)[:10])
    oddball_pool.extend(sorted([x for x in non_gru_all if 0 < x["pre_b"] < 6500.0 and x["swap"] >= 0.4], key=lambda x: x["q"], reverse=True)[:10])
    oddball_pool.extend(sorted(non_gru_all, key=lambda x: x["q"], reverse=True)[:10])
    _pick_from(oddball_pool, 2)

    # 3) Fill remaining slots up to max_organisms with diverse random picks from all measured organisms!
    if len(chosen_hashes) < max_organisms:
        _pick_from(list(agg_by_h.values()), max_organisms - len(chosen_hashes))

    rng.shuffle(chosen_hashes)
    labels = [f"Organism_{chr(ord('A') + i)}" for i in range(len(chosen_hashes))]
    masked_organisms: list[dict[str, Any]] = []
    unmasked_map: dict[str, dict[str, Any]] = {}
    for lbl, ch in zip(labels, chosen_hashes):
        it = agg_by_h[ch]
        g = it["genome"]
        masked_organisms.append({
            "label": lbl,
            "n_nodes": len(g.get("nodes") or []),
            "n_edges": len(g.get("edges") or []),
            "parameters": it["parameters"],
            "state_floats": it["state_floats"],
            "n_seeds": it["n_seeds"],
            "metrics": {
                "Q": it["q"],
                "Leg": it["leg"],
                "Know": it["know"],
                "Swap": it["swap"],
                "H1CF": it["h1cf"],
                "H2CF": it["h2cf"],
                "PreB": it["pre_b"],
            },
            "equations": _format_genome_equations(g, max_nodes=48),
        })
        unmasked_map[lbl] = it

    val_bps: list[dict[str, Any]] = []
    for bp in store.list_blueprints(include_fixtures=False):
        if bp["status"] in ("validated", "established"):
            sp = bp["spec"] or {}
            if bp["kind"] in ("subgraph", "cell"):
                val_bps.append({
                    "blueprint_id": bp["blueprint_id"],
                    "version": int(bp["version"]),
                    "kind": bp["kind"],
                    "status": bp["status"],
                    "name": bp["name"],
                })

    return {
        "masked_organisms": masked_organisms,
        "unmasked_map": unmasked_map,
        "validated_blueprints": val_bps[:16],
    }


def _resolve_node_ref(ref: Any, new_offset: int, n_new: int, exit_idx: int) -> int | None:
    if isinstance(ref, str):
        s = ref.strip().lower()
        if s == "exit":
            return int(exit_idx)
        if s.startswith("new_"):
            try:
                k = int(s.split("_", 1)[1])
                if 0 <= k < n_new:
                    return int(new_offset + k)
            except (ValueError, IndexError):
                return None
        try:
            ref = int(s)
        except ValueError:
            return None
    if isinstance(ref, int) and not isinstance(ref, bool):
        return int(ref)
    return None


def _sanitize_edge_port(op: str, port: int) -> int:
    p = max(0, int(port))
    if op in ("gated_add", "convex_lerp", "state_query_gate"):
        return min(2, p)
    if op in ("sub", "mul", "div_safe", "bilinear"):
        return min(1, p)
    return 0


def apply_masked_mutator_spec(
    spec: dict[str, Any],
    unmasked_map: dict[str, dict[str, Any]],
    store: EverEvoStore,
    *,
    dim: int,
    policy: CampaignPolicy,
) -> tuple[EverEvoGraph | None, str, list[str], str]:
    """Deterministically execute a masked LLM edit/graft/synthesis spec into a validated `EverEvoGraph`.

    Returns `(graph_or_none, host_id, masked_parent_labels, error_or_ok)`.
    """
    if not isinstance(spec, dict):
        return None, "", [], "spec_not_dict"
    ek = str(spec.get("edit_kind") or "").strip()
    p_lbl = str(spec.get("parent_label") or "").strip()

    if ek == "full_graph":
        raw_nodes = spec.get("nodes")
        raw_edges = spec.get("edges")
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list) or len(raw_nodes) < 4:
            return None, "", [], "full_graph_invalid_nodes_edges"
        nodes: list[GraphNodeV1] = []
        raw_slice = raw_nodes[: int(policy.max_nodes)]
        for idx, rn in enumerate(raw_slice):
            if not isinstance(rn, dict):
                return None, "", [], "full_graph_bad_node"
            op = str(rn.get("op", "tanh"))
            if idx == 0:
                op = "input"
            elif idx == len(raw_slice) - 1:
                op = "output"
            elif op not in EXECUTABLE_PRIMITIVE_OPS_V1 or op == "vreg_read":
                return None, "", [], f"full_graph_bad_op:{op}"
            bnd = str(rn.get("bound", "none"))
            if bnd not in NODE_BOUNDS_V8:
                bnd = "none"
            im = str(rn.get("init_mode", "zeros"))
            if im not in INIT_MODES_V8:
                im = "zeros"
            nodes.append(GraphNodeV1(dim=int(dim), op=op, bound=bnd, init_mode=im))
        edges: list[GraphEdgeV1] = []
        N_fg = len(nodes)
        for re_d in raw_edges:
            if not isinstance(re_d, dict):
                continue
            src = _resolve_node_ref(re_d.get("src"), 0, 0, N_fg - 1)
            dst = _resolve_node_ref(re_d.get("dst"), 0, 0, N_fg - 1)
            if src is None or dst is None or not (0 <= src < N_fg and 1 <= dst < N_fg):
                continue
            dly = max(0, min(4, int(re_d.get("delay", 0) or 0)))
            if dly == 0 and src >= dst:
                dly = 1
            et = str(re_d.get("etype", "linear"))
            if et not in EDGE_TYPES_V8:
                et = "linear"
            port = _sanitize_edge_port(nodes[dst].op, int(re_d.get("port", 0) or 0))
            edges.append(GraphEdgeV1(src=src, dst=dst, delay=dly, etype=et, port=port))
        cand_g = EverEvoGraph(
            name="ds_mut_full_graph",
            nodes=tuple(nodes),
            edges=tuple(edges),
            parent_ids=(),
            root_founders=("deepseek_mutator",),
            metadata={"origin": "deepseek_mutator", "edit_kind": ek},
        )
        vr = verify_graph_v1(cand_g, policy)
        if not vr["valid"]:
            return None, "", [], f"verify_failed:{vr['errors'][:2]}"
        return cand_g, "deepseek_mutator", [], "ok"

    if p_lbl not in unmasked_map:
        return None, "", [], f"unknown_parent_label:{p_lbl}"
    p_info = unmasked_map[p_lbl]
    parent_g = EverEvoGraph.from_dict(p_info["genome"])
    p_nodes = list(parent_g.nodes)
    p_edges = list(parent_g.edges)
    old_N = len(p_nodes)
    old_exit = old_N - 1
    p_founders = tuple(p_info.get("root_founders") or (p_info["arch_id"],))
    p_host = str(p_info.get("host_id") or "deepseek_mutator")

    if ek == "insert_validated_blueprint":
        bp_id = str(spec.get("blueprint_id") or "").strip()
        bp_row = store.get_blueprint(bp_id, int(spec.get("blueprint_version", 1) or 1))
        if bp_row is None or bp_row["status"] not in ("validated", "established"):
            return None, "", [p_lbl], f"invalid_or_unvalidated_bp:{bp_id}"
        bp_spec = BlueprintSpec.from_dict(bp_row["spec"])
        a_src = _resolve_node_ref(spec.get("attach_src", 1), 0, 0, old_exit)
        a_dst = _resolve_node_ref(spec.get("attach_dst", old_exit), 0, 0, old_exit)
        if a_src is None or a_dst is None or not (0 <= a_src < old_exit and 1 <= a_dst <= old_exit):
            a_src, a_dst = min(1, old_exit - 1), old_exit
        try:
            cand_g = insert_component(parent_g, bp_spec, attach_src=a_src, attach_dst=a_dst)
            cand_g = EverEvoGraph(
                name=f"ds_mut_bp_{bp_id[:18]}",
                nodes=cand_g.nodes,
                edges=cand_g.edges,
                is_access_disabled_control=cand_g.is_access_disabled_control,
                parent_ids=(p_info["arch_id"],),
                root_founders=p_founders,
                metadata={"origin": "deepseek_mutator", "edit_kind": ek, "blueprint_id": bp_id},
            )
        except Exception as exc:
            return None, "", [p_lbl], f"insert_bp_err:{exc}"
        vr = verify_graph_v1(cand_g, policy)
        if not vr["valid"]:
            return None, "", [p_lbl], f"verify_failed:{vr['errors'][:2]}"
        return cand_g, p_host, [p_lbl], "ok"

    if ek == "swap_ops_and_rewire":
        swaps = spec.get("op_swaps") or []
        if not isinstance(swaps, list):
            swaps = []
        changed = False
        for sw in swaps[:3]:
            if not isinstance(sw, dict):
                continue
            ni = sw.get("node_idx")
            if not isinstance(ni, int) or isinstance(ni, bool) or not (1 <= ni < old_exit):
                continue
            if p_nodes[ni].op in ("reg_read", "vreg_read", "component"):
                continue
            new_op = str(sw.get("op", p_nodes[ni].op))
            if new_op not in MASKED_MUTATOR_OPS_V1:
                continue
            new_bnd = str(sw.get("bound", p_nodes[ni].bound))
            if new_bnd not in NODE_BOUNDS_V8:
                new_bnd = p_nodes[ni].bound
            p_nodes[ni] = GraphNodeV1(
                dim=p_nodes[ni].dim, op=new_op, bound=new_bnd, init_mode=p_nodes[ni].init_mode,
            )
            # Sanitize existing incoming edge ports for the swapped node
            p_edges = [
                GraphEdgeV1(e.src, e.dst, e.delay, e.etype, _sanitize_edge_port(new_op, e.port)) if e.dst == ni else e
                for e in p_edges
            ]
            changed = True
        for ne in (spec.get("new_edges") or [])[:4]:
            if not isinstance(ne, dict):
                continue
            src = _resolve_node_ref(ne.get("src"), 0, 0, old_exit)
            dst = _resolve_node_ref(ne.get("dst"), 0, 0, old_exit)
            if src is None or dst is None or not (0 <= src < old_N and 1 <= dst < old_N):
                continue
            dly = max(0, min(4, int(ne.get("delay", 0) or 0)))
            if dly == 0 and src >= dst:
                dly = 1
            et = str(ne.get("etype", "linear"))
            if et not in EDGE_TYPES_V8:
                et = "linear"
            port = _sanitize_edge_port(p_nodes[dst].op, int(ne.get("port", 0) or 0))
            p_edges.append(GraphEdgeV1(src=src, dst=dst, delay=dly, etype=et, port=port))
            changed = True
        if not changed:
            return None, "", [p_lbl], "swap_no_valid_change"
        cand_g = EverEvoGraph(
            name="ds_mut_swap_rewire",
            nodes=tuple(p_nodes),
            edges=tuple(p_edges),
            is_access_disabled_control=parent_g.is_access_disabled_control,
            parent_ids=(p_info["arch_id"],),
            root_founders=p_founders,
            metadata={"origin": "deepseek_mutator", "edit_kind": ek},
        )
        vr = verify_graph_v1(cand_g, policy)
        if not vr["valid"]:
            return None, "", [p_lbl], f"verify_failed:{vr['errors'][:2]}"
        return cand_g, p_host, [p_lbl], "ok"

    if ek == "add_node_branch":
        raw_new = spec.get("new_nodes") or []
        if not isinstance(raw_new, list) or not raw_new:
            return None, "", [p_lbl], "add_node_branch_missing_new_nodes"
        added: list[GraphNodeV1] = []
        for rn in raw_new[:3]:
            if not isinstance(rn, dict):
                continue
            op = str(rn.get("op", "tanh"))
            if op not in MASKED_MUTATOR_OPS_V1:
                return None, "", [p_lbl], f"add_node_bad_op:{op}"
            bnd = str(rn.get("bound", "none"))
            if bnd not in NODE_BOUNDS_V8:
                bnd = "none"
            im = str(rn.get("init_mode", "zeros"))
            if im not in INIT_MODES_V8:
                im = "zeros"
            added.append(GraphNodeV1(dim=int(dim), op=op, bound=bnd, init_mode=im))
        if not added:
            return None, "", [p_lbl], "add_node_empty"
        # Insert new nodes immediately BEFORE the exit node so existing indices `0..old_exit-1` are unchanged,
        # and remap `old_exit` -> `new_exit` automatically!
        new_offset = old_exit
        n_add = len(added)
        new_exit = old_exit + n_add
        out_nodes = p_nodes[:old_exit] + added + [p_nodes[old_exit]]
        def _remap_old(idx_v: int) -> int:
            return new_exit if idx_v == old_exit else idx_v
        out_edges = [
            GraphEdgeV1(_remap_old(e.src), _remap_old(e.dst), e.delay, e.etype, e.port)
            for e in p_edges
        ]
        for ne in (spec.get("new_edges") or [])[:8]:
            if not isinstance(ne, dict):
                continue
            src = _resolve_node_ref(ne.get("src"), new_offset, n_add, new_exit)
            dst = _resolve_node_ref(ne.get("dst"), new_offset, n_add, new_exit)
            if src is None or dst is None:
                continue
            if isinstance(ne.get("src"), int) and src == old_exit:
                src = new_exit
            if isinstance(ne.get("dst"), int) and dst == old_exit:
                dst = new_exit
            if not (0 <= src < len(out_nodes) and 1 <= dst < len(out_nodes)):
                continue
            dly = max(0, min(4, int(ne.get("delay", 0) or 0)))
            if dly == 0 and src >= dst:
                dly = 1
            et = str(ne.get("etype", "linear"))
            if et not in EDGE_TYPES_V8:
                et = "linear"
            port = _sanitize_edge_port(out_nodes[dst].op, int(ne.get("port", 0) or 0))
            out_edges.append(GraphEdgeV1(src=src, dst=dst, delay=dly, etype=et, port=port))
        # Ensure every added node has at least 1 incoming edge and the last added node reaches exit/target!
        for k in range(n_add):
            nid = new_offset + k
            if not any(e.dst == nid for e in out_edges):
                in_src = (nid - 1) if k > 0 else min(1, old_exit - 1)
                out_edges.append(GraphEdgeV1(src=in_src, dst=nid, delay=0, etype="linear", port=0))
            if not any(e.src == nid for e in out_edges):
                out_dst = (nid + 1) if (k + 1 < n_add) else new_exit
                out_edges.append(GraphEdgeV1(src=nid, dst=out_dst, delay=0, etype="scale", port=0))
        cand_g = EverEvoGraph(
            name="ds_mut_add_branch",
            nodes=tuple(out_nodes),
            edges=tuple(out_edges),
            is_access_disabled_control=parent_g.is_access_disabled_control,
            parent_ids=(p_info["arch_id"],),
            root_founders=p_founders,
            metadata={"origin": "deepseek_mutator", "edit_kind": ek},
        )
        vr = verify_graph_v1(cand_g, policy)
        if not vr["valid"]:
            return None, "", [p_lbl], f"verify_failed:{vr['errors'][:2]}"
        return cand_g, p_host, [p_lbl], "ok"

    if ek == "graft_two_parents":
        d_lbl = str(spec.get("donor_label") or "").strip()
        if d_lbl not in unmasked_map or d_lbl == p_lbl:
            return None, "", [p_lbl], f"invalid_donor_label:{d_lbl}"
        d_info = unmasked_map[d_lbl]
        donor_g = EverEvoGraph.from_dict(d_info["genome"])
        d_nodes_req = spec.get("donor_nodes") or []
        if not isinstance(d_nodes_req, list):
            d_nodes_req = []
        valid_d_idxs = [
            int(i) for i in d_nodes_req
            if isinstance(i, int) and not isinstance(i, bool)
            and 1 <= i < len(donor_g.nodes) - 1
            and donor_g.nodes[i].op not in ("reg_read", "vreg_read")
        ]
        # Auto-pick 1-2 interesting non-reg_read donor hidden nodes if LLM omitted valid indices
        if not valid_d_idxs:
            valid_d_idxs = [
                i for i in range(1, len(donor_g.nodes) - 1)
                if donor_g.nodes[i].op not in ("reg_read", "vreg_read")
            ][:2]
        valid_d_idxs = sorted(set(valid_d_idxs))[:3]
        if not valid_d_idxs:
            return None, "", [p_lbl, d_lbl], "graft_no_donor_nodes"
        added_d = [
            GraphNodeV1(
                dim=int(dim),
                op=donor_g.nodes[i].op,
                bound=donor_g.nodes[i].bound,
                init_mode=donor_g.nodes[i].init_mode,
                component_id=donor_g.nodes[i].component_id,
                component_version=donor_g.nodes[i].component_version,
                component_spec=donor_g.nodes[i].component_spec,
            )
            for i in valid_d_idxs
        ]
        new_offset = old_exit
        n_add = len(added_d)
        new_exit = old_exit + n_add
        out_nodes = p_nodes[:old_exit] + added_d + [p_nodes[old_exit]]
        def _rm(iv: int) -> int:
            return new_exit if iv == old_exit else iv
        out_edges = [GraphEdgeV1(_rm(e.src), _rm(e.dst), e.delay, e.etype, e.port) for e in p_edges]
        d_map = {orig_i: new_offset + k for k, orig_i in enumerate(valid_d_idxs)}
        # Preserve internal edges between grafted donor nodes
        for de in donor_g.edges:
            if de.src in d_map and de.dst in d_map:
                s_m, t_m = d_map[de.src], d_map[de.dst]
                dly = de.delay if (de.delay > 0 or s_m < t_m) else 1
                out_edges.append(GraphEdgeV1(s_m, t_m, dly, de.etype, _sanitize_edge_port(out_nodes[t_m].op, de.port)))
        a_src = _resolve_node_ref(spec.get("attach_src", 1), 0, 0, new_exit)
        a_dst = _resolve_node_ref(spec.get("attach_dst", "exit"), 0, 0, new_exit)
        if a_src is None or not (0 <= a_src < old_exit):
            a_src = min(1, old_exit - 1)
        if a_dst is None or not (1 <= a_dst <= new_exit):
            a_dst = new_exit
        if a_dst == old_exit:
            a_dst = new_exit
        # Wire graft entry from attach_src and graft exit to attach_dst
        entry_g = new_offset
        exit_g = new_offset + n_add - 1
        out_edges.append(GraphEdgeV1(a_src, entry_g, 0, "linear", 0))
        if n_add >= 2:
            for k in range(n_add):
                nid = new_offset + k
                if not any(e.dst == nid for e in out_edges):
                    out_edges.append(GraphEdgeV1(nid - 1, nid, 0, "linear", 0))
        out_dly = 0 if exit_g < a_dst else 1
        out_edges.append(GraphEdgeV1(exit_g, a_dst, out_dly, "scale", _sanitize_edge_port(out_nodes[a_dst].op, 0)))
        comb_founders = tuple(sorted(set(p_founders) | set(d_info.get("root_founders") or (d_info["arch_id"],))))
        cand_g = EverEvoGraph(
            name="ds_mut_graft",
            nodes=tuple(out_nodes),
            edges=tuple(out_edges),
            is_access_disabled_control=parent_g.is_access_disabled_control,
            parent_ids=(p_info["arch_id"], d_info["arch_id"]),
            root_founders=comb_founders,
            metadata={"origin": "deepseek_mutator", "edit_kind": ek},
        )
        vr = verify_graph_v1(cand_g, policy)
        if not vr["valid"]:
            return None, "", [p_lbl, d_lbl], f"verify_failed:{vr['errors'][:2]}"
        return cand_g, p_host, [p_lbl, d_lbl], "ok"

    return None, "", [p_lbl], f"unsupported_edit_kind:{ek}"


def run_masked_oddball_mutator(
    store: EverEvoStore,
    client: Any,
    rng: random.Random,
    *,
    policy: CampaignPolicy,
    dim: int = 128,
    max_proposals: int = 2,
    avoid_hashes: set[str] | None = None,
    timeout_seconds: float | None = 60.0,
) -> dict[str, Any]:
    """Run one fresh-context Masked Oddball DeepSeek Mutator pass on local GPUs 0-3!

    Guarantees:
      - Anonymizes all parents (`Organism_A..E`) drawn from Alien Vault + non-GRU oddballs.
      - Runs 4-stage deterministic gate BEFORE returning any proposal:
        (1) edit reconstruction -> (2) `verify_graph_v1` (incl. `max_params`, `max_nodes`, `max_state_floats`) ->
        (3) dedup + anti-conventional-GRU clone guard -> (4) <0.05s CPU forward/backward finite smoke check!
      - 100% non-blocking on endpoint outage (returns `proposals=[]` cleanly).
    """
    pantry = build_masked_oddball_pantry(store, rng, max_organisms=5, dim=dim)
    if not pantry["masked_organisms"]:
        return {"status": "skipped_empty_pantry", "proposals": [], "tokens": 0, "rejected": []}

    payload = {
        "masked_mutator_schema": {**MASKED_MUTATOR_SCHEMA_V1, "max_proposals": int(max_proposals)},
        "target_dim": int(dim),
        "limits": {
            "max_nodes": int(policy.max_nodes),
            "max_params": int(policy.max_params),
            "max_state_floats": int(policy.max_state_floats),
        },
        "masked_organisms": pantry["masked_organisms"],
        "validated_blueprints": pantry["validated_blueprints"],
    }
    try:
        if isinstance(client, LiveDeepSeekClient):
            resp, usage = client.chat_json(MASKED_MUTATOR_SYSTEM_PROMPT, payload, max_tokens=3072, timeout=timeout_seconds)
        else:
            resp, usage = client.chat_json(MASKED_MUTATOR_SYSTEM_PROMPT, payload, max_tokens=3072)
    except (EndpointUnavailableError, MalformedResearcherResponseError, Exception) as exc:
        return {
            "status": "deferred",
            "proposals": [],
            "tokens": 0,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "rejected": [],
        }

    raw_props = resp.get("proposals") if isinstance(resp, dict) else []
    if not isinstance(raw_props, list):
        raw_props = []

    seen_hashes = set(avoid_hashes or set()) | {
        str(r["canonical_hash"])
        for r in store.query_experiments(source_version="ever_evo", stable_only=False, include_fixtures=False, include_sealed_holdouts=False)
    }
    accepted: list[dict[str, Any]] = []
    rejected: list[str] = []
    for sp in raw_props[: max(4, int(max_proposals) * 2)]:
        if len(accepted) >= int(max_proposals):
            break
        cand_g, host_id, p_lbls, err = apply_masked_mutator_spec(
            sp, pantry["unmasked_map"], store, dim=dim, policy=policy,
        )
        if cand_g is None:
            rejected.append(err)
            continue
        ch = cand_g.canonical_hash
        if ch in seen_hashes:
            rejected.append(f"duplicate_hash:{ch[:10]}")
            continue
        g_dict = cand_g.to_dict()
        # Reject trivial conventional GRU-only clones unless introducing an unconventional op or validated blueprint!
        if is_conventional_gru_organism(g_dict, state_floats=0, bytes_per_tok=None) and str(sp.get("edit_kind")) != "insert_validated_blueprint":
            rejected.append("conventional_gru_clone_rejected")
            continue
        ok_cpu, cpu_msg = _cpu_smoke_check_graph(cand_g)
        if not ok_cpu:
            rejected.append(cpu_msg)
            continue
        seen_hashes.add(ch)
        accepted.append({
            "graph": cand_g,
            "host_id": host_id or "deepseek_mutator",
            "strategy": "deepseek_mutator",
            "bucket": "exploration",
            "edit_kind": str(sp.get("edit_kind") or ""),
            "rationale": str(sp.get("rationale") or "")[:240],
            "masked_parents": p_lbls,
        })

    return {
        "status": "completed",
        "proposals": accepted,
        "n_raw": len(raw_props),
        "n_valid": len(accepted),
        "rejected": rejected,
        "pantry_size": len(pantry["masked_organisms"]),
        "tokens": int((usage or {}).get("total_tokens", 0) or 0),
        "model_id": str((usage or {}).get("model_id") or getattr(client, "model_id", "") or "local_deepseek"),
    }
