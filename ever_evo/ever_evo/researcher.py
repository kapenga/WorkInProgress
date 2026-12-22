"""Local Neural Mechanic: Bounded Research Tools, DeepSeek Local Client, Scripted Double & Strict Validator.

Key safety & epistemic guarantees:
  - Bounded read-only queries (`search_experiments`, `trace_ancestry`, `compare_architectures`,
    `find_recurring_subgraphs`, `inspect_equations`, `review_previous_hypotheses`) NEVER read sealed
    TEST holdouts, raw logs, shell, or production controls.
  - Typed action requests (`propose_blueprint`, `request_ablation`, `request_experiment`, `abstain`)
    pass through a deterministic validator before ANY budget reservation or job scheduling.
  - Two-pass local model protocol (Pass 1 Proposer -> Pass 2 Fresh-Context Critic) counted as ONE
    research suggestion, persisted with evidence snapshot hash, model ID, prompt version, token costs,
    decisions, and outcomes.
  - Strictly local-only endpoint (`GET /v1/models` discovery for DeepSeek V4.1 Flash 1214 on the H200
    host; NEVER silently sends data to any cloud model!). If unreachable, cleanly queues the review
    so ordinary evolution continues uninterrupted.
"""
from __future__ import annotations

import copy
import json
import time
from typing import Any
import urllib.error
import urllib.request

from ever_evo.config import BudgetPolicy, CampaignPolicy, ResearcherConfig, canonical_sha256
from ever_evo.db import EverEvoStore
from ever_evo.graph_ir import (
    BlueprintSpec,
    EverEvoGraph,
    PortSpec,
    insert_component,
    make_internal_register_recurrent_host,
    verify_graph_v1,
)
from ever_evo.miner import (
    aggregate_dev_architectures,
    mine_recurring_subgraphs,
    trace_ancestry,
)

NEURAL_MECHANIC_PROMPT_VERSION = "neural_mechanic_v1"

NEURAL_MECHANIC_SYSTEM_PROMPT = (
    "You are the Neural Mechanic at NM Labs. Find one testable, reusable computational mechanism in the "
    "supplied evidence. Cite exact experiment IDs. Explain the strongest competing explanation and what "
    "would change your mind. Propose the smallest executable graph and a matched experiment that "
    "distinguishes the explanations. State the expected effect, cost, failure criterion and what to "
    "measure on unrelated architectures. Search previous hypotheses before proposing a duplicate. "
    "Return a schema-valid JSON proposal or abstain when evidence is insufficient. Never invent "
    "measurements or claim a proposed mechanism has been validated."
)

CRITIC_SYSTEM_PROMPT = (
    "You are an independent Fresh-Context Critic auditing a proposed neural mechanism at NM Labs. "
    "You have no commitment to the proposer's hypothesis. Check for shared-ancestry lineage inflation, "
    "capacity/parameter/state confounds, promotion bias, missing controls, and ungrounded claims. "
    "Propose a cheaper falsification test or ablation and return a schema-valid JSON verdict "
    "('approve', 'revise', 'reject', or 'abstain'). Never invent measurements."
)


class EndpointUnavailableError(RuntimeError):
    """Raised cleanly when the configured local DeepSeek endpoint is unreachable or offline."""


# ---------------------------------------------------------------------------
# Bounded Read-Only Research Toolbox (NEVER Exposes Sealed Holdouts!)
# ---------------------------------------------------------------------------
class ResearchToolbox:
    """Read-only bounded query interface exposed to the Neural Mechanic."""

    def __init__(self, store: EverEvoStore):
        self.store = store

    def search_experiments(
        self,
        *,
        source_version: str | None = "evo8",
        rung: int = 2,
        stable_only: bool = True,
        min_score: float | None = None,
        anatomy_class: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        rows = self.store.query_experiments(
            source_version=source_version,
            rung=rung,
            stable_only=stable_only,
            include_fixtures=False,
            include_sealed_holdouts=False,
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

    def trace_ancestry(self, arch_id: str, *, source_version: str = "evo8") -> dict[str, Any]:
        return trace_ancestry(self.store, arch_id, source_version=source_version)

    def compare_architectures(self, arch_ids: list[str], *, source_version: str = "evo8") -> list[dict[str, Any]]:
        confirmed, incomplete = aggregate_dev_architectures(self.store, source_version=source_version, rung=2)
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
        source_version: str = "evo8",
        sizes: tuple[int, ...] = (2,),
        min_unique_archs: int = 3,
        top_k: int = 8,
        include_exposure: bool = True,
    ) -> dict[str, Any]:
        return mine_recurring_subgraphs(
            self.store,
            source_version=source_version,
            sizes=sizes,
            min_unique_archs=min_unique_archs,
            top_k=top_k,
            include_exposure=include_exposure,
        )

    def inspect_equations(self, arch_id: str, *, source_version: str = "evo8") -> dict[str, Any]:
        """Reconstruct exact node-by-node equations from saved `genome.nodes` & `genome.edges` (never display diagrams!)."""
        rows = self.store.query_experiments(
            source_version=source_version,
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
        source_version: str = "evo8",
        top_motifs: int = 5,
        include_exposure: bool = True,
    ) -> dict[str, Any]:
        """Build a bounded, deterministic, auditable evidence packet for one Neural Mechanic cycle."""
        mined = self.find_recurring_subgraphs(
            source_version=source_version,
            sizes=(2,),
            min_unique_archs=3,
            top_k=top_motifs,
            include_exposure=include_exposure,
        )
        prev_hyps = self.review_previous_hypotheses()
        blueprints = self.store.list_blueprints(include_fixtures=False)
        exp_counts = self.store.count_experiments(include_fixtures=False, include_sealed=False)
        return {
            "evidence_schema": "ever_evo_packet_v1",
            "source_version": source_version,
            "experiment_counts": exp_counts,
            "top10_ancestry_audit": mined.get("top10_ancestry_audit", {}),
            "recurring_motifs": mined.get("motifs", []),
            "previous_hypotheses": prev_hyps[-12:],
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
            "available_unrelated_hosts": ["gru_internal_reg", "hilbert_internal_reg", "evo8_d17194ce_internal_reg"],
        }


# ---------------------------------------------------------------------------
# Local DeepSeek OpenAI-Compatible Client (Zero Cloud Fallback!)
# ---------------------------------------------------------------------------
class LiveDeepSeekClient:
    """Strictly local OpenAI-compatible client for DeepSeek V4.1 Flash 1214 (default http://localhost:8001/v1)."""

    def __init__(self, cfg: ResearcherConfig):
        cfg.validate_local_only()
        self.cfg = cfg
        self.base_url = str(cfg.base_url).rstrip("/")
        self._discovered_model_id: str | None = cfg.model_id

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"}
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=float(timeout or self.cfg.timeout_seconds)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EndpointUnavailableError(f"Local endpoint '{url}' unreachable: {exc}") from exc

    def discover_model_id(self) -> str:
        """Discover actual served model ID via `GET {base_url}/models`."""
        payload = self._http_json("GET", "/models", timeout=min(10.0, self.cfg.timeout_seconds))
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
            resp = self._http_json(
                "POST",
                "/chat/completions",
                body={
                    "model": mid,
                    "temperature": 0.0,
                    "max_tokens": 96,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": "Return ONLY a JSON object with keys {\"ok\": true, \"role\": \"neural_mechanic\"}."},
                        {"role": "user", "content": "Respond with the readiness JSON object."},
                    ],
                },
                timeout=min(20.0, self.cfg.timeout_seconds),
            )
            content = resp["choices"][0]["message"]["content"]
            parsed = _extract_json_object(content)
            return {
                "reachable": True,
                "base_url": self.base_url,
                "model_id": mid,
                "json_mode_ok": isinstance(parsed, dict),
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

    def chat_json(self, system_prompt: str, user_payload: dict[str, Any], *, max_tokens: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        mid = self._discovered_model_id or self.discover_model_id()
        body: dict[str, Any] = {
            "model": mid,
            "temperature": float(self.cfg.temperature),
            "max_tokens": int(max_tokens or self.cfg.max_tokens),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
            ],
        }
        try:
            resp = self._http_json("POST", "/chat/completions", body=body)
        except urllib.error.HTTPError:
            # Some local servers reject response_format; retry once without response_format
            body.pop("response_format", None)
            resp = self._http_json("POST", "/chat/completions", body=body)
        raw_txt = str(resp["choices"][0]["message"]["content"])
        parsed = _extract_json_object(raw_txt)
        usage = dict(resp.get("usage") or {})
        usage.setdefault("model_id", mid)
        return parsed, usage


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
    as `LiveDeepSeekClient`. Reacts genuinely to Cycle 1 outcomes when running Cycle 2!
    """

    def __init__(self, *, model_id: str = "scripted_neural_mechanic_v1", force_fail_endpoint: bool = False):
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
            {"dim": int(dim), "op": str(nd["op"]), "bound": str(nd.get("bound", "rmsnorm")), "init_mode": "zeros"}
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
        # Ensure clean single entry (node 0) and exit (last node) with causal connectivity
        if len(cg_nodes) >= 2 and not any(e["src"] == 0 and e["dst"] == len(cg_nodes) - 1 for e in cg_edges):
            cg_edges.append({"src": 0, "dst": len(cg_nodes) - 1, "delay": 0, "etype": "linear", "port": 0})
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

        # Pass 1: Proposer
        pkt = user_payload.get("evidence_packet", {})
        motifs = pkt.get("recurring_motifs") or []
        prev_hyps = pkt.get("previous_hypotheses") or []
        prev_hashes = {h["canonical_blueprint_hash"] for h in prev_hyps}
        dim = int(user_payload.get("target_dim", 64))

        # Check if a validated blueprint from Cycle 1 can be reused on a second unrelated host!
        validated_bps = [
            b for b in (pkt.get("available_blueprints") or [])
            if b.get("status") in ("validated", "established") and b.get("blueprint_id", "").startswith("bp_mined_")
        ]
        if prev_hyps and validated_bps:
            vbp = validated_bps[-1]
            # Reuse validated blueprint on a DIFFERENT unrelated host (`hilbert_internal_reg`)!
            cited = []
            for m in motifs[:1]:
                for ex in m.get("successful_examples", [])[:1]:
                    cited.extend(ex.get("exp_ids", [])[:1])
            proposal = {
                "action": "request_experiment",
                "proposal_name": f"Cross-Host Reuse of {vbp['name']}",
                "reuse_blueprint_id": vbp["blueprint_id"],
                "reuse_blueprint_version": int(vbp["version"]),
                "cited_exp_ids": cited or [prev_hyps[-1]["cycle_id"]],
                "hypothesis_statement": (
                    f"Validated blueprint '{vbp['blueprint_id']}' improved performance on its first host; "
                    f"reusing it in unrelated host 'hilbert_internal_reg' tests cross-family generalization."
                ),
                "strongest_competing_explanation": "Gain may be host-specific to GRU rather than general across recurrent families.",
                "what_would_change_mind": "Zero or negative paired gain vs matched control on hilbert_internal_reg.",
                "target_host": "hilbert_internal_reg",
                "matched_control_spec": {"kind": "matched_capacity_baseline", "host": "hilbert_internal_reg"},
                "expected_effect": {"metric": "quality_q", "min_delta": 0.015},
                "failure_criterion": "Paired quality_q delta <= 0.0 or legacy regression > 0.02.",
                "metrics_to_measure": ["quality_q", "evo8_legacy_overall", "world_swap_both", "hop2_cf_both", "tokens_per_second"],
            }
            return proposal, {"prompt_tokens": 580, "completion_tokens": 240, "total_tokens": 820, "model_id": self.model_id}

        # Otherwise pick the highest-ranked recurring motif whose canonical blueprint has NOT yet been tried!
        chosen_motif = None
        chosen_bp_dict = None
        chosen_cited: list[str] = []
        for idx_m, m in enumerate(motifs):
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

        # Target an unrelated recurrent host; if Cycle 1 failed/dormant, follow up on an alternative host & motif!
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
# Deterministic Proposal Validator (Rejects Fabricated, Defective, Duplicate, Over-Budget!)
# ---------------------------------------------------------------------------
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
) -> dict[str, Any]:
    """Deterministically validate EVERY ID, graph operation, resource limit, duplicate, and budget rule."""
    errors: list[str] = []
    if not isinstance(proposal, dict):
        return {"valid": False, "errors": ["proposal is not a JSON object"]}

    action = str(proposal.get("action", ""))
    if action not in ("propose_blueprint", "request_ablation", "request_experiment", "abstain"):
        return {"valid": False, "errors": [f"invalid action '{action}'"]}

    if action == "abstain":
        return {"valid": True, "abstained": True, "errors": [], "reason": str(proposal.get("abstain_reason", ""))}

    # 1) Token budget check
    if int(token_usage_total) > int(budget_policy.max_ai_tokens_per_review):
        errors.append(f"token budget exceeded: {token_usage_total} > {budget_policy.max_ai_tokens_per_review}")

    # 2) Required epistemic fields
    for req_k in ("proposal_name", "hypothesis_statement", "strongest_competing_explanation", "what_would_change_mind", "failure_criterion", "target_host"):
        if not str(proposal.get(req_k, "")).strip():
            errors.append(f"missing required field '{req_k}'")

    # 3) Verify EVERY cited experiment ID exists in NON-SEALED, NON-FIXTURE dev evidence!
    cited_ids = list(proposal.get("cited_exp_ids") or [])
    if not cited_ids:
        errors.append("proposal must cite at least one verified dev experiment ID")
    else:
        found_rows = store.query_experiments(exp_ids=cited_ids, include_fixtures=False, include_sealed_holdouts=False)
        found_set = {r["exp_id"] for r in found_rows}
        # Also allow citing prior Ever_Evo completed cycle IDs
        known_cycles = {c["cycle_id"] for c in store.list_cycles() if c["status"] in ("decided", "completed")}
        missing_or_sealed = [cid for cid in cited_ids if (cid not in found_set and cid not in known_cycles)]
        if missing_or_sealed:
            errors.append(f"fabricated or sealed cited_exp_ids rejected: {missing_or_sealed}")

    # 4) Validate & compile blueprint + verify insertion into target unrelated host!
    bp_spec: BlueprintSpec | None = None
    compiled_candidate_graph: EverEvoGraph | None = None
    target_host = str(proposal.get("target_host", "gru_internal_reg"))
    if target_host not in ("gru_internal_reg", "hilbert_internal_reg", "evo8_d17194ce_internal_reg"):
        errors.append(f"unknown target_host '{target_host}'")

    if action == "request_experiment" and proposal.get("reuse_blueprint_id"):
        bp_row = store.get_blueprint(str(proposal["reuse_blueprint_id"]), int(proposal.get("reuse_blueprint_version", 1)))
        if bp_row is None or bp_row["is_fixture"]:
            errors.append(f"requested reuse blueprint '{proposal.get('reuse_blueprint_id')}' not found in measured library")
        else:
            bp_spec = BlueprintSpec.from_dict(bp_row["spec"])
    else:
        bp_raw = proposal.get("blueprint")
        if not isinstance(bp_raw, dict):
            errors.append("missing blueprint specification dict")
        else:
            try:
                bp_spec = BlueprintSpec.from_dict(bp_raw)
            except Exception as exc:
                errors.append(f"malformed blueprint spec: {exc}")

    reopening_dormant = False
    if bp_spec is not None and not errors:
        # Check duplicate proposal against previous hypotheses!
        prev_hyps = store.list_hypotheses(include_fixtures=False)
        matching = [h for h in prev_hyps if h["canonical_blueprint_hash"] == bp_spec.canonical_hash]
        if matching and action == "propose_blueprint":
            # Only allow reopening a dormant hypothesis if NEW complementary evidence IDs were cited!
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

        # Verify inserting the blueprint into the target host compiles & satisfies campaign policy!
        try:
            host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
            compiled_candidate_graph = insert_component(host_g, bp_spec, attach_src=1, attach_dst=4, as_composite=True)
            v_rep = verify_graph_v1(compiled_candidate_graph, policy=campaign_policy)
            if not v_rep["valid"]:
                errors.append(f"defective candidate graph rejected: {v_rep['errors']}")
        except Exception as exc:
            errors.append(f"graph compilation/insertion failed: {exc}")

    # 5) AI Trial Budget Cap check (10% of total search GPU time, charging controls & retries!)
    if not budget_policy.allow_unbounded_budget:
        b_sum = store.budget_summary()
        used_ai = float(b_sum.get("ai_trial", {}).get("committed_gpu_s", 0.0))
        cap_ai = budget_policy.ai_trial_cap_gpu_seconds
        if used_ai + float(estimated_trial_gpu_s) > cap_ai + 1e-9:
            errors.append(
                f"AI trial budget cap exceeded: used={used_ai:.2f}s + est={estimated_trial_gpu_s:.2f}s > cap={cap_ai:.2f}s"
            )

    return {
        "valid": len(errors) == 0,
        "abstained": False,
        "errors": errors,
        "reopening_dormant": reopening_dormant,
        "blueprint_canonical_hash": bp_spec.canonical_hash if bp_spec is not None else "",
        "blueprint": bp_spec.to_dict() if bp_spec is not None else None,
        "candidate_graph": compiled_candidate_graph.to_dict() if compiled_candidate_graph is not None else None,
    }
