"""Ever_Evo Research Orchestrator (v2): Crash-Safe Cycles, Genuine Evolution, Multi-GPU Pool & Journal.

Fixes ALL launch blockers from Astra's independent review:
  1. Genuine continuous evolution (`build_evolution_proposals` + multi-seed confirmation + persistent
     niches + ancestry caps + executable-graph/contract deduplication + new-evidence mining).
  2. True asynchronous multi-GPU scheduling (`MultiDeviceWorkerPool`) used uniformly by persistent
     (`max_rounds=0`), bounded (`max_rounds=N`), and research-cycle trial execution; honors review triggers
     (`review_trigger_new_evals`, `review_trigger_hours`) cleanly in an independent review path.
  3. Disjoint immutable seed namespaces (`allocate_ever_evo_seed_offset`, verified against protected
     Evo8/Evo10 ranges BEFORE instantiating any world!).
  4. Crash-safe resume: persists exact Python `rng.getstate()` + immutable policy hash + nonterminal-first
     cycle resumption; NEVER finalizes a trial while ANY expected job is pending/leased (e.g. when paused!);
     fetches each cycle's OWN hypothesis prediction by `hypothesis_id`.
  5. Strict critic approval (`verdict == "approve"` ONLY!) with bounded revision loop (`max_ai_revisions`)
     charging tokens across ALL passes, atomic batch budget reservation priced from hardware measurements,
     multi-host evidence accumulation toward `validated_general`, and isolated live vs offline artifacts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import random
import threading
import time
from typing import Any

from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    BudgetPolicy,
    EverEvoConfig,
    PromotionPolicy,
    ResearcherConfig,
    allocate_ever_evo_seed_offset,
    build_eval_protocol_contract,
    canonical_sha256,
    protocol_fingerprint_from_dict,
    validate_derived_seeds_disjoint,
)
from ever_evo.db import EverEvoStore, utc_now
from ever_evo.evolution import (
    build_evolution_proposals,
    build_measured_population_archive,
    build_scout_stepping_stone_proposal,
    compute_eval_contract_sha256,
    select_multiseed_confirmation_candidates,
    select_scout_confirmation_candidate,
)
import ever_evo.executor as ex
from ever_evo.executor import (
    build_matched_capacity_control_graph,
    evaluate_validation_batch,
)
from ever_evo.graph_ir import (
    BlueprintSpec,
    EverEvoGraph,
    build_seed_blueprint_library,
    insert_component,
    make_internal_register_recurrent_host,
)
from ever_evo.importers import import_evo8_archive, import_evo10_dev_archive
from ever_evo.researcher import (
    CRITIC_SYSTEM_PROMPT,
    NEURAL_MECHANIC_PROMPT_VERSION,
    NEURAL_MECHANIC_SYSTEM_PROMPT,
    TOURNAMENT_CRITIC_SCHEMA_V1,
    TOURNAMENT_CRITIC_SYSTEM_PROMPT,
    TOURNAMENT_LENSES_V1,
    EndpointUnavailableError,
    LiveDeepSeekClient,
    ResearchToolbox,
    ScriptedResearcherClient,
    run_alien_mechanism_scout,
    run_experiment_postmortem,
    run_masked_oddball_mutator,
    run_r0_scout_promoter,
    validate_research_proposal,
)
from ever_evo.scheduler import MultiDeviceWorkerPool, build_device_timeline
from ever_evo.surrogate import (
    SurrogateEnsembleV2,
    featurize_graph_for_surrogate_v2,
    load_ever_evo_surrogate_dataset_v2,
    select_surrogate_batch_v2,
)


def _serialize_rng_state(rng: random.Random) -> dict[str, Any]:
    ver, internal, gauss = rng.getstate()
    return {"version": int(ver), "internal": list(internal), "gauss": gauss}


def _restore_rng_state(blob: dict[str, Any] | None, fallback_seed: int) -> random.Random:
    rng = random.Random(int(fallback_seed))
    if isinstance(blob, dict) and "internal" in blob:
        rng.setstate((int(blob["version"]), tuple(blob["internal"]), blob.get("gauss")))
    return rng


def _existing_seed_library_dim(store: EverEvoStore) -> int | None:
    """Inspect existing seed library width without mutating SQLite (checks kv_state and existing `bp_cell_gru_v1`)."""
    saved_dim = store.get_kv("seed_library_dim", None)
    if saved_dim is not None:
        try:
            return int(saved_dim)
        except (TypeError, ValueError):
            pass
    gru = store.get_blueprint("bp_cell_gru_v1", 1)
    if gru is not None and not gru.get("is_fixture"):
        spec = gru.get("spec") or {}
        in_ports = spec.get("input_ports") or []
        if in_ports and isinstance(in_ports[0], dict) and in_ports[0].get("dim"):
            return int(in_ports[0]["dim"])
        cg_nodes = (spec.get("constituent_graph") or {}).get("nodes") or []
        if cg_nodes and isinstance(cg_nodes[0], dict) and cg_nodes[0].get("dim"):
            return int(cg_nodes[0]["dim"])
    return None


def verify_seed_library_dim_compatible(store: EverEvoStore, *, dim: int) -> int | None:
    """Verify requested `dim` matches any already-seeded library width BEFORE persisting config or mutating revisions!"""
    existing_dim = _existing_seed_library_dim(store)
    if existing_dim is not None and int(existing_dim) != int(dim):
        raise ValueError(
            f"Seed library width mismatch on workspace '{store.db_path.parent.name}': "
            f"existing dim={existing_dim} != requested dim={int(dim)}. "
            f"Preserve existing library revisions and use a fresh workspace for a different --dim!"
        )
    return existing_dim


def seed_initial_library(store: EverEvoStore, *, dim: int = 64) -> list[dict[str, Any]]:
    """Idempotently register the initial NM Labs blueprint library in SQLite at an explicit compatible width."""
    verify_seed_library_dim_compatible(store, dim=int(dim))
    out: list[dict[str, Any]] = []
    for bp in build_seed_blueprint_library(dim=int(dim)):
        bp_id, ver, created = store.register_blueprint(
            blueprint_id=bp.blueprint_id,
            version=bp.version,
            canonical_hash=bp.canonical_hash,
            name=bp.name,
            kind=bp.kind,
            status=bp.validation_status,
            spec=bp.to_dict(),
            decision_key=f"seed_init:{bp.blueprint_id}:v{bp.version}",
            reason="initial_nm_labs_seed_library",
            evidence_ids=bp.evidence_ids,
            is_fixture=False,
        )
        out.append({"blueprint_id": bp_id, "version": ver, "created": created})
    store.set_kv("seed_library_dim", int(dim))
    return out


def _summarize_graph_diff(host_g: EverEvoGraph, cand_g: EverEvoGraph, ctrl_g: EverEvoGraph) -> dict[str, Any]:
    return {
        "host_name": host_g.name,
        "host_nodes": len(host_g.nodes),
        "host_edges": len(host_g.edges),
        "candidate_name": cand_g.name,
        "candidate_nodes": len(cand_g.nodes),
        "candidate_edges": len(cand_g.edges),
        "added_nodes": len(cand_g.nodes) - len(host_g.nodes),
        "added_edges": len(cand_g.edges) - len(host_g.edges),
        "control_name": ctrl_g.name,
        "control_nodes": len(ctrl_g.nodes),
        "control_edges": len(ctrl_g.edges),
        "candidate_hash": cand_g.canonical_hash[:12],
        "control_hash": ctrl_g.canonical_hash[:12],
    }


def _collect_prior_validated_host_rows(
    store: EverEvoStore,
    *,
    blueprint_hash: str,
    exclude_cycle_id: str,
    current_target_host: str,
    planned_seeds: list[int],
    current_protocol_fingerprint: str,
    current_promotion_policy_sha: str,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Gather prior completed matched trial rows on OTHER hosts ONLY when protocol & promotion policy match!

    Also returns `per_host_expected_hashes` so each prior host is validated against its OWN frozen
    candidate & control graphs. Never merges smoke rows into dev trials!
    """
    extra_hosts: list[str] = []
    extra_cand: list[dict[str, Any]] = []
    extra_ctrl: list[dict[str, Any]] = []
    per_host_hashes: dict[str, dict[str, str]] = {}
    for c in store.list_cycles():
        if c["cycle_id"] == exclude_cycle_id or c["status"] != "completed":
            continue
        tc = c.get("trial_contract") or {}
        if tc.get("blueprint_canonical_hash") != blueprint_hash:
            continue
        if [int(s) for s in (tc.get("planned_seeds") or [])] != planned_seeds:
            continue
        # Strict protocol & comparison-policy compatibility check (blocks smoke + dev cross-protocol merge!)
        prior_proto = tc.get("protocol") if isinstance(tc.get("protocol"), dict) and tc["protocol"] else tc
        prior_pf = protocol_fingerprint_from_dict(prior_proto)
        if prior_pf != str(current_protocol_fingerprint):
            continue
        prior_pol_sha = canonical_sha256(tc.get("promotion_policy") or {})
        if prior_pol_sha != str(current_promotion_policy_sha):
            continue
        c_hosts = [h for h in (tc.get("target_hosts") or []) if h != current_target_host]
        if not c_hosts:
            continue
        jobs_p = store.list_jobs(cycle_id=c["cycle_id"])
        cand_p = [j["result"] for j in jobs_p if j["status"] == "completed" and j["payload"].get("role") == "candidate"]
        ctrl_p = [j["result"] for j in jobs_p if j["status"] == "completed" and j["payload"].get("role") == "matched_control"]
        if cand_p and ctrl_p:
            c_hash = str((tc.get("candidate_graph") or {}).get("canonical_hash") or "")
            b_hash = str((tc.get("control_graph") or {}).get("canonical_hash") or "")
            for h in c_hosts:
                if h not in extra_hosts:
                    extra_hosts.append(h)
                if c_hash and b_hash:
                    per_host_hashes[h] = {"candidate": c_hash, "control": b_hash}
            extra_cand.extend(cand_p)
            extra_ctrl.extend(ctrl_p)
    return extra_hosts, extra_cand, extra_ctrl, per_host_hashes


def run_research_cycle(
    store: EverEvoStore,
    cfg: EverEvoConfig,
    client: ScriptedResearcherClient | LiveDeepSeekClient,
    *,
    cycle_index: int,
    source_version: str = "auto",
    steps: int = 12,
    batch_size: int = 32,
    eval_n: int = 16,
    seeds: tuple[int, ...] = (6101, 6102),
    target_dim: int = 64,
    split: str = "smoke",
    device_str: str = "cpu",
    estimated_job_gpu_s: float | None = None,
    include_exposure: bool = True,
    stop_after_stage: str | None = None,
    idempotency_key: str | None = None,
    allow_simulated_devices: bool = False,
) -> dict[str, Any]:
    """Execute (or cleanly resume!) one crash-safe Neural Mechanic research cycle.

    State machine stages:
      `queued` -> `critiqued` -> `validated` -> `running_trial` -> `completed` (or `rejected`).
    Guarantees:
      - Explicit `critique["verdict"] == "approve"` required (routes `"revise"` back with bounded passes!).
      - Never decides while ANY expected job is still pending or leased (e.g. when paused or draining!).
      - Allocates strictly disjoint Ever_Evo seed namespaces validated against protected Evo8/Evo10 ranges.
      - Atomic batch budget reservation priced dynamically from observed hardware speed.
    """
    cfg.validate_mode_compatibility()
    cycle_id = f"cycle_{cycle_index:03d}"
    idem_key = idempotency_key or f"{cfg.journal_mode}:{cycle_id}"
    toolbox = ResearchToolbox(store)

    existing_cycle = store.get_cycle(cycle_id)
    if existing_cycle is not None:
        cyc = existing_cycle
    else:
        pkt = toolbox.build_compact_evidence_packet(
            source_version=source_version,
            top_motifs=4,
            include_exposure=include_exposure,
        )
        model_lbl = getattr(client, "model_id", None) or getattr(cfg.researcher, "model_id", None) or "local_deepseek"
        cyc, _ = store.create_or_get_cycle(
            cycle_id=cycle_id,
            idempotency_key=idem_key,
            cycle_index=cycle_index,
            model_id=str(model_lbl),
            prompt_version=NEURAL_MECHANIC_PROMPT_VERSION,
            evidence_snapshot=pkt,
        )

    if cyc["status"] in ("completed", "rejected"):
        return cyc

    # ------------------------------------------------------------------
    # Stage 1: Two-Pass Local Neural Mechanic (+ Revision-Aware Outage Resume!)
    # ------------------------------------------------------------------
    if cyc["status"] == "queued":
        pkt = cyc["evidence_snapshot"]
        # Restore exact proposer/critic cursor, revision_index, outstanding feedback, and cumulative token ledger!
        proposal: dict[str, Any] = dict(cyc.get("proposal") or {})
        critique: dict[str, Any] = dict(cyc.get("critique") or {})
        prev_tc = dict(cyc.get("token_cost") or {})
        pass_logs: list[dict[str, Any]] = list(prev_tc.get("passes") or [])
        total_tokens = int(prev_tc.get("total_tokens", 0))
        max_rev = max(0, int(cfg.budget.max_ai_revisions))
        rev_idx = int(prev_tc.get("revision_index", 0))
        if "next_role" in prev_tc:
            next_role = str(prev_tc["next_role"])
        else:
            next_role = "critic" if (bool(proposal) and not bool(critique)) else "proposer"
        revision_feedback: dict[str, Any] | None = prev_tc.get("revision_feedback")
        last_err = ""
        model_used = str(cyc["model_id"])

        n_tourney = max(1, int(getattr(cfg.researcher, "tournament_candidates", 1) or 1))
        for _attempt in range(max(1, cfg.budget.max_ai_retries + 1)):
            try:
                # Optional v9.4 Multi-Candidate CPU-Verified Tournament on Free Local GPUs 0-3!
                # Active ONLY when `cfg.researcher.tournament_candidates > 1` on initial rev_idx==0 pass.
                if n_tourney > 1 and rev_idx == 0 and next_role == "proposer" and not proposal:
                    t_cands: list[dict[str, Any]] = []
                    t_valid: list[tuple[int, str, dict[str, Any]]] = []
                    for l_idx in range(min(n_tourney, len(TOURNAMENT_LENSES_V1))):
                        if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                            break
                        lens = TOURNAMENT_LENSES_V1[l_idx]
                        t_payload: dict[str, Any] = {
                            "evidence_packet": pkt,
                            "target_dim": int(target_dim),
                            "cycle_id": cycle_id,
                            "revision_index": 0,
                            "tournament_lens": lens,
                        }
                        try:
                            cand_p, u_c = client.chat_json(NEURAL_MECHANIC_SYSTEM_PROMPT, t_payload)
                        except EndpointUnavailableError:
                            raise
                        except Exception as exc_c:
                            exc_u = getattr(exc_c, "usage", None)
                            if isinstance(exc_u, dict) and exc_u:
                                total_tokens += int(exc_u.get("total_tokens", 0) or 0)
                            pass_logs.append({"role": f"proposer_t{l_idx}", "lens": lens["lens_id"], "rev": 0, "error": str(exc_c)[:180]})
                            continue
                        t_c = int((u_c or {}).get("total_tokens", 0))
                        total_tokens += t_c
                        model_used = str((u_c or {}).get("model_id") or model_used)
                        t_cands.append(cand_p)
                        # Deterministic CPU pre-validation BEFORE Critic tournament!
                        v_pre = validate_research_proposal(
                            store,
                            cand_p,
                            campaign_policy=cfg.campaign,
                            budget_policy=cfg.budget,
                            estimated_trial_gpu_s=0.0,
                            token_usage_total=total_tokens,
                            target_dim=target_dim,
                            evidence_snapshot=pkt,
                        )
                        pass_logs.append({
                            "role": f"proposer_t{l_idx}",
                            "lens": lens["lens_id"],
                            "rev": 0,
                            "usage": u_c,
                            "pre_valid": bool(v_pre["valid"]),
                            "pre_errors": list(v_pre.get("errors") or [])[:2],
                        })
                        if v_pre["valid"] and not v_pre.get("abstained"):
                            t_valid.append((len(t_valid), lens["lens_id"], cand_p))

                    if t_valid and total_tokens < int(cfg.budget.max_ai_tokens_per_review):
                        tc_payload = {
                            "tournament_critic_schema": TOURNAMENT_CRITIC_SCHEMA_V1,
                            "evidence_packet": pkt,
                            "cycle_id": cycle_id,
                            "revision_index": 0,
                            "tournament_candidates": [
                                {"candidate_index": ci, "lens": ln, "proposal": cp}
                                for ci, ln, cp in t_valid
                            ],
                        }
                        t_crit, u_tc = client.chat_json(TOURNAMENT_CRITIC_SYSTEM_PROMPT, tc_payload)
                        total_tokens += int((u_tc or {}).get("total_tokens", 0))
                        raw_sel = t_crit.get("selected_candidate_index", 0) if isinstance(t_crit, dict) else 0
                        try:
                            sel_i = max(0, min(len(t_valid) - 1, int(raw_sel)))
                        except (TypeError, ValueError):
                            sel_i = 0
                        proposal = t_valid[sel_i][2]
                        critique = t_crit if isinstance(t_crit, dict) else {"verdict": "reject"}
                        pass_logs.append({
                            "role": "tournament_critic",
                            "rev": 0,
                            "n_valid_candidates": len(t_valid),
                            "selected_index": sel_i,
                            "selected_lens": t_valid[sel_i][1],
                            "verdict": critique.get("verdict"),
                            "usage": u_tc,
                        })
                        if critique.get("verdict") == "revise" and rev_idx < max_rev and total_tokens < int(cfg.budget.max_ai_tokens_per_review):
                            rev_idx += 1
                            next_role = "proposer"
                            revision_feedback = critique
                        else:
                            next_role = "done"
                    elif t_cands:
                        proposal = t_cands[-1]
                        if proposal.get("action") == "abstain":
                            critique = {"verdict": "abstain", "identified_confounders": [], "cheaper_falsification_test": "none"}
                        else:
                            critique = {"verdict": "reject", "identified_confounders": ["no_prevalidated_tournament_candidate"], "cheaper_falsification_test": "fix_schema_or_wiring"}
                        next_role = "done"

                while next_role != "done" and rev_idx <= max_rev:
                    if next_role == "proposer":
                        if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                            raise ValueError(
                                f"token budget exceeded before proposer pass: {total_tokens} >= {cfg.budget.max_ai_tokens_per_review}"
                            )
                        prop_payload: dict[str, Any] = {
                            "evidence_packet": pkt,
                            "target_dim": int(target_dim),
                            "cycle_id": cycle_id,
                            "revision_index": rev_idx,
                        }
                        if revision_feedback is not None:
                            prop_payload["prior_proposal"] = proposal
                            prop_payload["critic_revision_feedback"] = revision_feedback

                        proposal, u1 = client.chat_json(NEURAL_MECHANIC_SYSTEM_PROMPT, prop_payload)
                        t1 = int((u1 or {}).get("total_tokens", 0))
                        total_tokens += t1
                        model_used = str((u1 or {}).get("model_id") or model_used)
                        pass_logs.append({"role": "proposer", "rev": rev_idx, "usage": u1})
                        # Completed revised/initial proposal -> next required step is critic at this exact rev_idx!
                        revision_feedback = None
                        next_role = "critic"

                        if proposal.get("action") == "abstain":
                            critique = {"verdict": "abstain", "identified_confounders": [], "cheaper_falsification_test": "none"}
                            break

                    if next_role == "critic":
                        if proposal.get("action") == "abstain":
                            critique = {"verdict": "abstain", "identified_confounders": [], "cheaper_falsification_test": "none"}
                            break
                        if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                            raise ValueError(
                                f"token budget exceeded before critic pass: {total_tokens} >= {cfg.budget.max_ai_tokens_per_review}"
                            )

                        # Fresh-context critic pass (zero proposer scratchpad!)
                        critique, u2 = client.chat_json(
                            CRITIC_SYSTEM_PROMPT,
                            {"evidence_packet": pkt, "proposal_to_critique": proposal, "cycle_id": cycle_id, "revision_index": rev_idx},
                        )
                        t2 = int((u2 or {}).get("total_tokens", 0))
                        total_tokens += t2
                        pass_logs.append({"role": "critic", "rev": rev_idx, "usage": u2, "verdict": critique.get("verdict")})

                        if critique.get("verdict") == "revise" and rev_idx < max_rev:
                            if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                                break
                            # Advance cursor strictly to proposer(rev_idx + 1) with persisted critic feedback!
                            rev_idx += 1
                            next_role = "proposer"
                            revision_feedback = critique
                            continue
                        break

                tok_cost = {
                    "passes": pass_logs,
                    "total_tokens": total_tokens,
                    "n_passes": len(pass_logs),
                    "revision_index": rev_idx,
                    "next_role": "done",
                    "revision_feedback": None,
                }
                store.update_cycle(
                    cycle_id,
                    status="critiqued",
                    model_id=model_used,
                    proposal=proposal,
                    critique=critique,
                    token_cost=tok_cost,
                )
                cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]
                last_err = ""
                break
            except EndpointUnavailableError as exc:
                store.update_cycle(
                    cycle_id,
                    status="queued",
                    model_id=model_used,
                    proposal=proposal,
                    critique=critique,
                    validation={"endpoint_deferred": str(exc)},
                    token_cost={
                        "passes": pass_logs,
                        "total_tokens": total_tokens,
                        "n_passes": len(pass_logs),
                        "next_role": next_role,
                        "revision_index": rev_idx,
                        "revision_feedback": revision_feedback,
                    },
                )
                return store.get_cycle(cycle_id)  # type: ignore[return-value]
            except Exception as exc:
                last_err = str(exc)
                exc_mid = getattr(exc, "model_id", None)
                if exc_mid:
                    model_used = str(exc_mid)
                exc_usage = getattr(exc, "usage", None)
                if isinstance(exc_usage, dict) and exc_usage:
                    total_tokens += int(exc_usage.get("total_tokens", 0) or 0)
                    pass_logs.append({"role": next_role, "rev": rev_idx, "usage": exc_usage, "error": last_err[:240]})
                if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                    break
        if last_err:
            store.update_cycle(
                cycle_id,
                status="rejected",
                model_id=model_used,
                proposal=proposal,
                critique=critique,
                validation={"valid": False, "errors": [f"malformed_or_failed_response:{last_err}"]},
                token_cost={
                    "passes": pass_logs,
                    "total_tokens": total_tokens,
                    "n_passes": len(pass_logs),
                    "next_role": next_role,
                    "revision_index": rev_idx,
                },
            )
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

    if stop_after_stage == "critiqued":
        return cyc

    # ------------------------------------------------------------------
    # Stage 2: Strict Approval + Safe Validation + SINGLE ATOMIC DB COMMIT!
    # ------------------------------------------------------------------
    if cyc["status"] == "critiqued":
        proposal = cyc["proposal"]
        critique = cyc["critique"]
        tok_tot = int((cyc.get("token_cost") or {}).get("total_tokens", 0))

        unique_seeds = sorted(set(int(s) for s in seeds))
        n_trial_jobs = len(unique_seeds) * 2
        prof_key = f"{str(device_str).split(':')[0]}_d{int(target_dim)}_b{int(batch_size)}"
        eff_est_per_job = (
            float(estimated_job_gpu_s)
            if estimated_job_gpu_s is not None
            else store.estimate_job_gpu_seconds(prof_key, int(steps))
        )
        est_total_gpu_s = eff_est_per_job * n_trial_jobs

        try:
            val = validate_research_proposal(
                store,
                proposal,
                campaign_policy=cfg.campaign,
                budget_policy=cfg.budget,
                estimated_trial_gpu_s=est_total_gpu_s,
                token_usage_total=tok_tot,
                target_dim=target_dim,
                evidence_snapshot=cyc.get("evidence_snapshot"),
            )
        except Exception as exc:
            val = {
                "valid": False,
                "abstained": False,
                "errors": [f"validation_exception:{type(exc).__name__}:{exc}"],
            }

        # Require EXPLICIT `verdict == "approve"` from Fresh-Context Critic!
        crit_verdict = str((critique or {}).get("verdict", "")).strip().lower()
        if not val.get("abstained") and crit_verdict != "approve":
            val["valid"] = False
            val["errors"] = list(val.get("errors", [])) + [
                f"critic_not_approved:verdict='{crit_verdict}' (explicit 'approve' required)"
            ]

        if not val["valid"] or val.get("abstained"):
            st_final = "completed" if val.get("abstained") else "rejected"
            store.update_cycle(
                cycle_id,
                status=st_final,
                validation=val,
                decision={"verdict": "abstained" if val.get("abstained") else "rejected", "errors": val.get("errors", [])},
            )
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

        # Prepare ALL contract artifacts strictly in memory (ZERO DB writes until single atomic tx below!)
        world_seed_off = allocate_ever_evo_seed_offset(split, slot_index=cycle_index)
        validate_derived_seeds_disjoint(split, world_seed_off)

        target_host = str(proposal["target_host"])
        host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
        cand_g = EverEvoGraph.from_dict(val["candidate_graph"])
        action = str(proposal["action"])

        bp_spec: BlueprintSpec | None = None
        if action == "request_ablation":
            bp_id = f"ablation_{proposal.get('ablation_kind', 'ablation')}_{cycle_id}"
            bp_ver = 1
            bp_hash = cand_g.canonical_hash
            ctrl_g = EverEvoGraph.from_dict(val["control_graph"]) if val.get("control_graph") else host_g
            req_ext_ret = str(proposal.get("ablation_kind", "")) != "disable_reads"
        else:
            bp_spec = BlueprintSpec.from_dict(val["blueprint"])
            ctrl_g = build_matched_capacity_control_graph(cand_g, target_host=target_host, dim=target_dim, blueprint=bp_spec)
            bp_id = bp_spec.blueprint_id
            bp_ver = bp_spec.version
            bp_hash = bp_spec.canonical_hash
            req_ext_ret = True

        hyp_id = f"hyp_{cycle_id}_{bp_hash[:10]}"
        expected_job_ids: list[str] = []
        batch_charges: list[dict[str, Any]] = []
        for sd in unique_seeds:
            for role in ("candidate", "matched_control"):
                jid = f"{cycle_id}_{target_host}_{role}_s{sd}"
                expected_job_ids.append(jid)
                batch_charges.append({
                    "charge_key": f"job:{jid}",
                    "bucket": "ai_trial",
                    "reserved_gpu_s": float(eff_est_per_job),
                    "cycle_id": cycle_id,
                    "job_id": jid,
                    "note": f"{cycle_id} {role} on {target_host} seed {sd}",
                })

        trial_proto = build_eval_protocol_contract(
            split=split,
            steps=int(steps),
            batch_size=int(batch_size),
            eval_n=int(eval_n),
            arena_mix=cfg.arena_mix,
            precision="bf16_amp" if str(device_str).startswith("cuda") else "fp32",
        )
        trial_contract = {
            "cycle_id": cycle_id,
            "action": action,
            "hypothesis_id": hyp_id,
            "blueprint_id": bp_id,
            "blueprint_version": bp_ver,
            "blueprint_canonical_hash": bp_hash,
            "target_hosts": [target_host],
            "planned_seeds": unique_seeds,
            "expected_job_ids": expected_job_ids,
            "requires_external_retrieval": req_ext_ret,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_n": int(eval_n),
            "split": split,
            "arena_mix": cfg.arena_mix,
            "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
            "protocol": trial_proto,
            "protocol_fingerprint": trial_proto["protocol_fingerprint"],
            "world_seed_offset": int(world_seed_off),
            "graph_diff": _summarize_graph_diff(host_g, cand_g, ctrl_g),
            "candidate_graph": cand_g.to_dict(),
            "control_graph": ctrl_g.to_dict(),
            "promotion_policy": cfg.promotion.to_dict(),
            "estimated_per_job_gpu_s": eff_est_per_job,
            "estimated_total_gpu_s": est_total_gpu_s,
            "frozen_utc": utc_now(),
        }
        trial_contract["contract_sha256"] = canonical_sha256(trial_contract)

        # SINGLE ATOMIC TRANSACTION: register_blueprint + upsert_hypothesis + reserve_budget_batch + update_cycle!
        # Any crash or SystemExit inside rolls back ALL FOUR so resume restarts cleanly from `critiqued`!
        try:
            with store.tx() as conn:
                if bp_spec is not None:
                    reg_id, reg_ver, _ = store.register_blueprint(
                        blueprint_id=bp_spec.blueprint_id,
                        version=bp_spec.version,
                        canonical_hash=bp_spec.canonical_hash,
                        name=bp_spec.name,
                        kind=bp_spec.kind,
                        status="experimental",
                        spec=bp_spec.to_dict(),
                        decision_key=f"register_exp:{cycle_id}:{bp_spec.canonical_hash[:12]}",
                        reason=f"Accepted for matched trial in {cycle_id}",
                        evidence_ids=list(proposal.get("cited_exp_ids") or []),
                        is_fixture=False,
                        _conn=conn,
                    )
                    trial_contract["blueprint_id"] = reg_id
                    trial_contract["blueprint_version"] = reg_ver
                    bp_id, bp_ver = reg_id, reg_ver

                store.upsert_hypothesis(
                    hypothesis_id=hyp_id,
                    cycle_id=cycle_id,
                    canonical_blueprint_hash=bp_hash,
                    title=str(proposal["proposal_name"]),
                    status="experimental",
                    prediction={
                        "hypothesis_statement": proposal["hypothesis_statement"],
                        "strongest_competing_explanation": proposal["strongest_competing_explanation"],
                        "what_would_change_mind": proposal["what_would_change_mind"],
                        "expected_effect": proposal.get("expected_effect", {}),
                        "failure_criterion": proposal["failure_criterion"],
                        "cited_exp_ids": list(proposal.get("cited_exp_ids") or []),
                        "blueprint_id": bp_id,
                        "blueprint_version": bp_ver,
                        "target_host": target_host,
                        "action": action,
                    },
                    reopen=bool(val.get("reopening_dormant", False)),
                    _conn=conn,
                )
                store.reserve_budget_batch(batch_charges, budget_policy=cfg.budget, _conn=conn)
                store.update_cycle(cycle_id, status="validated", validation=val, trial_contract=trial_contract, _conn=conn)
        except RuntimeError as exc:
            val["valid"] = False
            val["errors"] = list(val.get("errors", [])) + [str(exc)]
            store.update_cycle(cycle_id, status="rejected", validation=val, decision={"verdict": "rejected", "errors": val["errors"]})
            return store.get_cycle(cycle_id)  # type: ignore[return-value]
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    if stop_after_stage == "validated":
        return cyc

    # ------------------------------------------------------------------
    # Stage 3: Enqueue Matched Candidate & Control Jobs Atomically
    # ------------------------------------------------------------------
    if cyc["status"] == "validated":
        tc = cyc["trial_contract"]
        target_host = tc["target_hosts"][0]
        est_job_s = float(tc.get("estimated_per_job_gpu_s", 5.0))
        with store.tx() as conn:
            for sd in tc["planned_seeds"]:
                for role, g_key in (("candidate", "candidate_graph"), ("matched_control", "control_graph")):
                    jid = f"{cycle_id}_{target_host}_{role}_s{sd}"
                    ev_sig = compute_eval_contract_sha256(
                        tc[g_key]["canonical_hash"],
                        seed=int(sd), steps=int(tc["steps"]), batch_size=int(tc["batch_size"]),
                        eval_n=int(tc["eval_n"]), split=str(tc["split"]),
                        seed_offset=int(tc["world_seed_offset"]), arena_mix=cfg.arena_mix,
                    )
                    store.enqueue_job(
                        job_id=jid,
                        kind="train_eval",
                        bucket="ai_trial",
                        cycle_id=cycle_id,
                        batch_id=f"batch_{cycle_id}",
                        priority=10,
                        estimated_gpu_s=est_job_s,
                        eval_contract_sha256=ev_sig,
                        allow_duplicate_eval=True,  # Matched paired trials always run on exact paired contract!
                        payload={
                            "exp_id": f"ee:{jid}",
                            "host_id": target_host,
                            "role": role,
                            "origin": f"neural_mechanic:{cycle_id}",
                            "stage": "ai_trial",
                            "seed": int(sd),
                            "steps": int(tc["steps"]),
                            "batch_size": int(tc["batch_size"]),
                            "eval_n": int(tc["eval_n"]),
                            "split": str(tc["split"]),
                            "seed_offset": int(tc["world_seed_offset"]),
                            "graph": tc[g_key],
                        },
                        _conn=conn,
                    )
            store.update_cycle(cycle_id, status="running_trial", _conn=conn)
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    if stop_after_stage == "enqueued":
        return cyc

    # ------------------------------------------------------------------
    # Stage 4: Execute Pending Queue Jobs via MultiDeviceWorkerPool & Decide ONLY When All Jobs Are Terminal!
    # ------------------------------------------------------------------
    if cyc["status"] == "running_trial":
        pool = MultiDeviceWorkerPool(
            store, cfg, device_str=device_str, allow_simulated_devices=allow_simulated_devices
        )
        pool.drain_pending(kinds=("train_eval",))
        if stop_after_stage == "executed":
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

        tc = cyc["trial_contract"]
        expected_ids = set(tc.get("expected_job_ids") or [])
        jobs_c = store.list_jobs(cycle_id=cycle_id)
        by_jid = {j["job_id"]: j for j in jobs_c}

        # CRITICAL SAFETY INVARIANT: NEVER decide while ANY expected job is still pending or leased!
        if expected_ids:
            incomplete_jobs = [
                jid for jid in sorted(expected_ids)
                if (jid not in by_jid) or (by_jid[jid]["status"] in ("pending", "leased"))
            ]
        else:
            incomplete_jobs = [j["job_id"] for j in jobs_c if j["status"] in ("pending", "leased")]

        if incomplete_jobs:
            # Paused, draining, or workers still running -- leave cycle safely in `running_trial`!
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

        cand_rows = [j["result"] for j in jobs_c if j["status"] == "completed" and j["payload"].get("role") == "candidate"]
        ctrl_rows = [j["result"] for j in jobs_c if j["status"] == "completed" and j["payload"].get("role") == "matched_control"]

        # Separate CURRENT-HOST decision from CUMULATIVE cross-host library decision!
        # A losing second-host transplant MUST record its own negative hypothesis/cycle verdict while
        # preserving the blueprint's previously validated specialist status on the first host!
        cur_host = str(tc["target_hosts"][0])
        cur_host_hashes: dict[str, dict[str, str]] = {
            cur_host: {
                "candidate": str((tc.get("candidate_graph") or {}).get("canonical_hash") or ""),
                "control": str((tc.get("control_graph") or {}).get("canonical_hash") or ""),
            }
        }
        cur_pf = protocol_fingerprint_from_dict(tc.get("protocol") if isinstance(tc.get("protocol"), dict) and tc["protocol"] else tc)
        cur_pol_sha = canonical_sha256(tc.get("promotion_policy") or cfg.promotion.to_dict())

        current_host_contract = dict(tc)
        current_host_contract["per_host_expected_hashes"] = dict(cur_host_hashes)
        current_host_contract["protocol_fingerprint"] = cur_pf
        current_host_decision = evaluate_validation_batch(
            contract=current_host_contract,
            candidate_rows=cand_rows,
            control_rows=ctrl_rows,
            policy=cfg.promotion,
        )

        # Cumulative cross-host library evaluation across matching-protocol prior hosts
        library_decision = current_host_decision
        if tc.get("action") != "request_ablation":
            extra_hosts, extra_cand, extra_ctrl, extra_hashes = _collect_prior_validated_host_rows(
                store,
                blueprint_hash=str(tc["blueprint_canonical_hash"]),
                exclude_cycle_id=cycle_id,
                current_target_host=cur_host,
                planned_seeds=[int(s) for s in tc["planned_seeds"]],
                current_protocol_fingerprint=cur_pf,
                current_promotion_policy_sha=cur_pol_sha,
            )
            if extra_hosts:
                cum_contract = dict(tc)
                cum_contract["target_hosts"] = sorted(set(tc["target_hosts"]) | set(extra_hosts))
                cum_contract["per_host_expected_hashes"] = {**cur_host_hashes, **extra_hashes}
                cum_contract["protocol_fingerprint"] = cur_pf
                cum_contract.pop("candidate_graph", None)
                cum_contract.pop("control_graph", None)
                library_decision = evaluate_validation_batch(
                    contract=cum_contract,
                    candidate_rows=list(cand_rows) + extra_cand,
                    control_rows=list(ctrl_rows) + extra_ctrl,
                    policy=cfg.promotion,
                )

        # If the current host PASSED, top-level cycle decision reflects cumulative promotion (e.g. validated_general);
        # if the current host FAILED, top-level cycle decision reflects ONLY the current host's negative outcome!
        cur_host_passed = bool(current_host_decision["verdict"].startswith("validated"))
        decision = dict(library_decision if cur_host_passed else current_host_decision)
        decision["current_host_decision"] = current_host_decision
        decision["library_decision"] = library_decision
        trial_exp_ids = [r["exp_id"] for r in (cand_rows + ctrl_rows) if isinstance(r, dict) and r.get("exp_id")]

        # Idempotent library transition + hypothesis update + cycle completion inside ONE transaction!
        bp_id = str(tc["blueprint_id"])
        bp_ver = int(tc["blueprint_version"])
        new_bp_status = str(library_decision["recommended_blueprint_status"])
        own_hyp = store.get_hypothesis(str(tc["hypothesis_id"]))
        own_pred = own_hyp["prediction"] if own_hyp is not None else {}

        with store.tx() as conn:
            lib_changed = False
            if tc.get("action") != "request_ablation":
                cur_bp = store.get_blueprint(bp_id, bp_ver)
                if cur_bp is not None and not (cur_bp["status"] in ("validated", "established") and new_bp_status == "dormant"):
                    lib_changed = store.transition_blueprint_status(
                        blueprint_id=bp_id,
                        version=bp_ver,
                        to_status=new_bp_status,
                        decision_key=f"cycle_decision:{cycle_id}:{bp_id}:v{bp_ver}",
                        reason=f"{cycle_id} host={cur_host} verdict={current_host_decision['verdict']} lib={library_decision['verdict']}",
                        evidence_ids=trial_exp_ids,
                        extra_spec_updates={"last_trial_decision": library_decision, "last_host_decision": current_host_decision},
                        _conn=conn,
                    )

            # Hypothesis status strictly follows THIS host's `current_host_decision`, NEVER inheriting prior hosts!
            store.upsert_hypothesis(
                hypothesis_id=str(tc["hypothesis_id"]),
                cycle_id=cycle_id,
                canonical_blueprint_hash=str(tc["blueprint_canonical_hash"]),
                title=str(cyc["proposal"]["proposal_name"]),
                status=("validated" if cur_host_passed else "dormant"),
                prediction=own_pred,
                outcome=current_host_decision,
                _conn=conn,
            )
            decision["library_revision_applied"] = lib_changed
            outcome_summary = {
                "candidate_exp_ids": [r["exp_id"] for r in cand_rows],
                "control_exp_ids": [r["exp_id"] for r in ctrl_rows],
                "n_completed_jobs": len(cand_rows) + len(ctrl_rows),
                "per_host": current_host_decision["per_host"],
                "cumulative_per_host": library_decision["per_host"],
            }
            store.save_snapshot(f"snap_{cycle_id}", "cycle_completion", {"cycle_id": cycle_id, "decision": decision, "outcome": outcome_summary}, _conn=conn)
            store.update_cycle(cycle_id, status="completed", outcome=outcome_summary, decision=decision, _conn=conn)
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    return cyc


# ---------------------------------------------------------------------------
# Separate Deterministic Promotion Fixture (NEVER Mixed With Measured Evidence!)
# ---------------------------------------------------------------------------
def run_deterministic_promotion_fixture(db_path: Path) -> dict[str, Any]:
    """Separate deterministic fixture proving a qualifying blueprint promotes & becomes selectable in Cycle 2."""
    store = EverEvoStore(db_path, journal_mode="offline_demo")
    bp = build_seed_blueprint_library(dim=64)[2]
    fix_bp = BlueprintSpec.from_dict({
        **bp.to_dict(),
        "blueprint_id": "bp_fixture_qualifying_v1",
        "name": "Fixture Qualifying Gated-Bilinear Subgraph",
        "validation_status": "experimental",
    })
    store.register_blueprint(
        blueprint_id=fix_bp.blueprint_id,
        version=1,
        canonical_hash=fix_bp.canonical_hash,
        name=fix_bp.name,
        kind=fix_bp.kind,
        status="experimental",
        spec=fix_bp.to_dict(),
        decision_key="fixture_reg:bp_fixture_qualifying_v1",
        reason="deterministic_promotion_fixture_registration",
        is_fixture=True,
    )

    policy = PromotionPolicy(
        min_independent_hosts_general=2,
        min_independent_families_general=2,
        min_complete_seeds=2,
        min_primary_delta=0.015,
        max_legacy_regression=0.020,
        min_swap_both_if_external=0.15,
    )
    contract = {
        "blueprint_id": fix_bp.blueprint_id,
        "blueprint_version": 1,
        "target_hosts": ["gru_internal_reg", "hilbert_internal_reg"],
        "planned_seeds": [7001, 7002],
        "promotion_policy": policy.to_dict(),
        "requires_external_retrieval": True,
        "is_fixture": True,
    }
    cand_rows, ctrl_rows = [], []
    for h_idx, h_id in enumerate(contract["target_hosts"]):
        for sd in contract["planned_seeds"]:
            base_q = 0.32 + 0.03 * h_idx
            cand_rows.append({
                "exp_id": f"fixture:cand:{h_id}:s{sd}",
                "host_id": h_id,
                "role": "candidate",
                "seed": sd,
                "stable": True,
                "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "stream_hash": f"fix_sh_{sd}"},
                "metrics": {
                    "quality_q": base_q + 0.042,
                    "evo8_legacy_overall": 0.45 + 0.005,
                    "world_swap_probe": {"both_correct_frac": 0.65, "unchanged_incorrect_flip_rate": 0.08},
                },
                "cost": {"parameters": 180_000, "total_state_floats": 256, "tokens_per_second": 42_000.0},
            })
            ctrl_rows.append({
                "exp_id": f"fixture:ctrl:{h_id}:s{sd}",
                "host_id": h_id,
                "role": "matched_control",
                "seed": sd,
                "stable": True,
                "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "stream_hash": f"fix_sh_{sd}"},
                "metrics": {
                    "quality_q": base_q,
                    "evo8_legacy_overall": 0.45,
                    "world_swap_probe": {"both_correct_frac": 0.55, "unchanged_incorrect_flip_rate": 0.10},
                },
                "cost": {"parameters": 175_000, "total_state_floats": 256, "tokens_per_second": 43_000.0},
            })

    decision = evaluate_validation_batch(contract=contract, candidate_rows=cand_rows, control_rows=ctrl_rows, policy=policy)
    assert decision["verdict"] == "validated_general", f"Unexpected fixture verdict: {decision}"
    changed = store.transition_blueprint_status(
        blueprint_id=fix_bp.blueprint_id,
        version=1,
        to_status="validated",
        decision_key="fixture_promote:bp_fixture_qualifying_v1",
        reason="deterministic_fixture_multi_host_gain",
        evidence_ids=[r["exp_id"] for r in cand_rows],
    )
    changed_again = store.transition_blueprint_status(
        blueprint_id=fix_bp.blueprint_id,
        version=1,
        to_status="validated",
        decision_key="fixture_promote:bp_fixture_qualifying_v1",
        reason="duplicate_should_noop",
    )
    assert changed is True and changed_again is False

    selectable_fix = store.list_blueprints(statuses=("validated",), only_fixtures=True)
    measured_bps = store.list_blueprints(include_fixtures=False)
    measured_exps = store.query_experiments(include_fixtures=False)
    assert any(b["blueprint_id"] == fix_bp.blueprint_id for b in selectable_fix)
    assert all(b["blueprint_id"] != fix_bp.blueprint_id for b in measured_bps)
    assert len(measured_exps) == 0

    return {
        "fixture_isolated": True,
        "decision": decision,
        "selectable_in_next_cycle": [b["blueprint_id"] for b in selectable_fix],
        "measured_blueprints_untouched": len(measured_bps) == 0,
        "measured_experiments_untouched": len(measured_exps) == 0,
    }


# ---------------------------------------------------------------------------
# Readable 100% ASCII Research Journal Renderer
# ---------------------------------------------------------------------------
def render_research_journal(store: EverEvoStore, *, label: str = "") -> str:
    """Render a clean, 100% ASCII Markdown Research Journal from SQLite state."""
    j_mode = store.get_kv("journal_mode", "unknown")
    hdr_lbl = label or ("OFFLINE PLUMBING CHECK" if j_mode == "offline_demo" else "LIVE RESEARCH JOURNAL")
    src_counts = store.get_kv("proposal_source_counts", {}) or {}
    bsum = store.budget_summary()
    total_lane_s = sum(float(v.get("actual_gpu_s", 0.0)) for v in bsum.values())
    phys_s_info = store.physical_gpu_seconds_summary()
    phys_gpu_s = float(phys_s_info.get("estimated_physical_gpu_seconds", total_lane_s))
    ee_exps = store.query_experiments(source_version="ever_evo", include_fixtures=False, include_sealed_holdouts=False)
    n_uniq_ee = len({r["canonical_hash"] for r in ee_exps})
    uniq_per_phys_gpu_hr = (n_uniq_ee / (phys_gpu_s / 3600.0)) if phys_gpu_s > 1e-6 else 0.0
    solo_timings = store.get_kv("solo_timings", {}) or {}

    lines: list[str] = [
        f"# NM Labs Ever_Evo -- Research Journal ({hdr_lbl})",
        "",
        f"- **Journal Mode:** `{j_mode}` | **Updated (UTC):** `{utc_now()}` | **DB:** `{store.db_path.name}`",
        f"- **Queue Status:** `{store.queue_summary()}` | **Control Flags:** `paused={store.is_paused()}`, `drain={store.is_draining()}`",
        f"- **Experiment Counts (Measured Dev Only, Holdouts & Fixtures Excluded):** `{store.count_experiments(include_fixtures=False, include_sealed=False)}`",
        f"- **Evolutionary Throughput:** unique Ever_Evo graphs=`{n_uniq_ee}`, worker-lane-s=`{total_lane_s:.2f}`, est physical GPU-s=`{phys_gpu_s:.2f}`, unique graphs/phys-GPU-hr=`{uniq_per_phys_gpu_hr:.1f}`, solo_retimed=`{len(solo_timings)}`, proposal sources=`{src_counts}`",
        "",
    ]

    recons = store.get_import_reconciliations()
    if recons:
        lines.append("## 1. Archive Imports & Identity Reconciliation")
        for rc in recons:
            s = rc["summary"]
            lines.append(f"- `{rc['source_version']}` (`{rc['batch_id']}`): {s.get('reconciliation_note', json.dumps(s))}")
        lines.append("")

    bps = store.list_blueprints(include_fixtures=False)
    lines.append("## 2. Executable Neural Blueprint Library (Measured)")
    lines.append("| Blueprint ID | Ver | Kind | Status | Canon Hash | Name | Approximation |")
    lines.append("|---|---:|---|---|---|---|---|")
    for b in bps:
        approx = str(b["spec"].get("approximation_note", "exact"))[:64]
        lines.append(
            f"| `{b['blueprint_id']}` | v{b['version']} | `{b['kind']}` | **{b['status']}** | "
            f"`{b['canonical_hash'][:10]}` | {b['name']} | {approx} |"
        )
    lines.append("")

    revs = store.list_library_revisions(include_fixtures=False)
    if revs:
        lines.append("## 3. Immutable Library Revisions")
        for rv in revs:
            lines.append(
                f"- rev #{rv['rev_id']}: `{rv['blueprint_id']}` v{rv['version']} `{rv['from_status']} -> {rv['to_status']}` "
                f"(key=`{rv['decision_key']}`, sha=`{rv['snapshot_sha256'][:10]}`, reason={rv['reason']})"
            )
        lines.append("")

    if bsum:
        lines.append("## 4. Budget Ledger (Per-Attempt GPU-Seconds, Controls & Retries Charged)")
        lines.append("| Bucket | Charges | Reserved (s) | Actual (s) | Committed (s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for bk, bv in sorted(bsum.items()):
            lines.append(
                f"| `{bk}` | {bv['n_charges']} | {bv['reserved_gpu_s']:.2f} | {bv['actual_gpu_s']:.2f} | {bv['committed_gpu_s']:.2f} |"
            )
        lines.append("")

    cycles = store.list_cycles()
    if cycles:
        lines.append("## 5. Complete Research Cycles & Evidence Trails")
        for c in cycles:
            prop = c.get("proposal") or {}
            crit = c.get("critique") or {}
            tc = c.get("trial_contract") or {}
            dec = c.get("decision") or {}
            lines.append(f"### `{c['cycle_id']}` (`status={c['status']}`, model=`{c['model_id']}`, prompt=`{c['prompt_version']}`)")
            lines.append(f"- **Evidence Snapshot SHA-256:** `{c['evidence_snapshot_sha256'][:16]}`")
            lines.append(f"- **Proposal:** `{prop.get('proposal_name', prop.get('action', 'none'))}` (action=`{prop.get('action')}`)")
            lines.append(f"- **Cited Source IDs:** `{prop.get('cited_exp_ids', [])}`")
            lines.append(f"- **Hypothesis:** {prop.get('hypothesis_statement', '')}")
            lines.append(f"- **Competing Explanation:** {prop.get('strongest_competing_explanation', '')}")
            lines.append(f"- **Fresh-Context Critic Verdict:** `{crit.get('verdict', 'n/a')}` | Confounders: `{crit.get('identified_confounders', [])}`")
            if tc.get("graph_diff"):
                gd = tc["graph_diff"]
                lines.append(
                    f"- **Graph Diff:** host=`{gd['host_name']}` ({gd['host_nodes']}N/{gd['host_edges']}E) -> "
                    f"cand=`{gd['candidate_name']}` (+{gd['added_nodes']}N/+{gd['added_edges']}E, hash=`{gd['candidate_hash']}`) "
                    f"vs matched ctrl=`{gd['control_name']}` ({gd['control_nodes']}N/{gd['control_edges']}E)"
                )
            if dec:
                lines.append(f"- **Outcome & Decision:** verdict=`{dec.get('verdict')}`, blueprint_status=`{dec.get('recommended_blueprint_status')}`, lib_rev_applied=`{dec.get('library_revision_applied')}`")
                for h_id, ph in (dec.get("per_host") or {}).items():
                    cd = ph.get("capacity_diff") or {}
                    lines.append(
                        f"  - Host `{h_id}` ({ph.get('host_family', h_id)}): paired dQ=`{100*ph['paired_delta_q_mean']:+.2f}% +/- {100*ph['paired_delta_q_stderr']:.2f}%`, "
                        f"dLegacy=`{100*ph['paired_delta_legacy_mean']:+.2f}%`, SwapBOTH=`{100*ph.get('cand_swap_both_mean', 0.0):.1f}%` "
                        f"(d=`{100*ph['paired_delta_swap_both_mean']:+.2f}%`), flip=`{100*ph['cand_unchanged_flip_mean']:.1f}%`, "
                        f"dParams=`{cd.get('delta_params_mean', 0):+.0f}`, dState=`{cd.get('delta_state_floats_mean', 0):+.0f}`"
                    )
            lines.append("")

    txt = "\n".join(lines) + "\n"
    return txt.encode("ascii", errors="replace").decode("ascii")


# ---------------------------------------------------------------------------
# Single-Command Offline CPU Plumbing-Check Demo
# ---------------------------------------------------------------------------
def run_offline_plumbing_demo(
    *,
    evo8_dir: Path,
    workspace_dir: Path,
    evo10_dir: Path | None = None,
    steps: int = 4,
    batch_size: int = 32,
    eval_n: int = 8,
    seeds: tuple[int, ...] = (6101, 6102),
    target_dim: int = 64,
    max_r0_sample: int = 500,
    max_r1_sample: int = 200,
) -> dict[str, Any]:
    """Run the complete offline CPU plumbing check end-to-end with isolated demo filenames & crash-resume checks."""
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    cfg = EverEvoConfig(
        workspace_dir=str(ws),
        journal_mode="offline_demo",
        budget=BudgetPolicy(total_search_gpu_seconds=3600.0, max_ai_trial_gpu_frac=0.25),
        researcher=ResearcherConfig(mode="scripted"),
        default_steps=steps,
        default_batch_size=batch_size,
        default_seeds=seeds,
    )
    cfg.save()
    db_path = cfg.db_path()

    store = EverEvoStore(db_path, journal_mode="offline_demo")
    store.verify_or_bind_config_hash(cfg.immutable_policy_sha256())
    seed_initial_library(store, dim=target_dim)

    imp8 = import_evo8_archive(
        store,
        evo8_dir,
        rungs=(0, 1, 2),
        max_rows_per_rung={0: max_r0_sample, 1: max_r1_sample},
    )
    imp10 = import_evo10_dev_archive(store, evo10_dir)
    client = ScriptedResearcherClient()

    c1_a = run_research_cycle(
        store, cfg, client, cycle_index=1, source_version="evo8", steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu", stop_after_stage="validated",
    )
    assert c1_a["status"] == "validated"
    charges_after_val = store.budget_summary()["ai_trial"]["n_charges"]

    store_r1 = EverEvoStore(db_path, journal_mode="offline_demo")
    c1_b = run_research_cycle(
        store_r1, cfg, client, cycle_index=1, source_version="evo8", steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu", stop_after_stage="enqueued",
    )
    assert c1_b["status"] == "running_trial"
    assert store_r1.budget_summary()["ai_trial"]["n_charges"] == charges_after_val

    store_r2 = EverEvoStore(db_path, journal_mode="offline_demo")
    c1_done = run_research_cycle(
        store_r2, cfg, client, cycle_index=1, source_version="evo8", steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert c1_done["status"] == "completed"
    assert int((c1_done.get("outcome") or {}).get("n_completed_jobs", 0)) == len(seeds) * 2

    rev_count_before = len(store_r2.list_library_revisions(include_fixtures=False))
    run_research_cycle(
        store_r2, cfg, client, cycle_index=1, source_version="evo8", steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert len(store_r2.list_library_revisions(include_fixtures=False)) == rev_count_before
    assert store_r2.budget_summary()["ai_trial"]["n_charges"] == charges_after_val

    c2_done = run_research_cycle(
        store_r2, cfg, client, cycle_index=2, source_version="evo8", steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert c2_done["status"] == "completed"
    assert int((c2_done.get("outcome") or {}).get("n_completed_jobs", 0)) == len(seeds) * 2

    fix_res = run_deterministic_promotion_fixture(ws / "ever_evo_promotion_fixture.sqlite")

    journal_txt = render_research_journal(store_r2, label="OFFLINE PLUMBING CHECK (CPU BOUNDED DEMO)")
    journal_path = cfg.journal_path()
    journal_path.write_text(journal_txt, encoding="utf-8")

    summary = {
        "demo_kind": "offline_plumbing_check_cpu_v2",
        "workspace_dir": str(ws),
        "journal_path": str(journal_path),
        "import_evo8": imp8,
        "import_evo10": imp10,
        "cycle_1": {
            "cycle_id": c1_done["cycle_id"],
            "status": c1_done["status"],
            "proposal_name": c1_done["proposal"].get("proposal_name"),
            "cited_exp_ids": c1_done["proposal"].get("cited_exp_ids"),
            "target_host": c1_done["proposal"].get("target_host"),
            "decision": c1_done["decision"],
            "resume_idempotency_verified": True,
        },
        "cycle_2": {
            "cycle_id": c2_done["cycle_id"],
            "status": c2_done["status"],
            "proposal_name": c2_done["proposal"].get("proposal_name"),
            "target_host": c2_done["proposal"].get("target_host"),
            "decision": c2_done["decision"],
        },
        "budget_ledger": store_r2.budget_summary(),
        "promotion_fixture": fix_res,
    }
    (ws / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Continuous / Bounded Asynchronous Multi-GPU Campaign Runner
# ---------------------------------------------------------------------------
def _should_trigger_review(store: EverEvoStore, cfg: EverEvoConfig, *, force: bool = False) -> bool:
    if force:
        return True
    rs = dict(store.get_kv("review_state", {}) or {})
    last_evals = int(rs.get("last_review_eval_count", 0))
    last_epoch = float(rs.get("last_review_epoch", 0.0))
    last_budget_s = float(rs.get("last_review_committed_s", 0.0))
    counts_cur = store.count_experiments(include_fixtures=False, include_sealed=False)
    cur_evals = max(0, int(counts_cur.get("total", 0)) - int(counts_cur.get("ever_evo_r0", 0)))
    new_evals = max(0, cur_evals - last_evals)
    if new_evals == 0:
        return False
    elapsed_hr = (time.time() - last_epoch) / 3600.0 if last_epoch > 0.0 else 0.0
    if new_evals >= int(cfg.budget.review_trigger_new_evals):
        return True
    if last_epoch > 0.0 and elapsed_hr >= float(cfg.budget.review_trigger_hours):
        return True
    if not cfg.budget.allow_unbounded_budget and cfg.budget.total_search_gpu_seconds > 0.0:
        bsum = store.budget_summary(window_seconds=cfg.budget.budget_window_seconds)
        cur_committed = sum(float(v.get("committed_gpu_s", 0.0)) for v in bsum.values())
        delta_frac = max(0.0, cur_committed - last_budget_s) / float(cfg.budget.total_search_gpu_seconds)
        if delta_frac >= float(cfg.budget.review_trigger_budget_frac) and new_evals >= 4:
            return True
    return False


def _fit_affordable_round_batch(
    store: EverEvoStore,
    budget_policy: BudgetPolicy,
    batch_charges: list[dict[str, Any]],
    batch_jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select the maximal prefix of round jobs that fits cleanly within rolling caps (falling back to protected exploration!)."""
    if not batch_jobs:
        return [], []
    if budget_policy.allow_unbounded_budget:
        return batch_charges, batch_jobs

    bsum = store.budget_summary(window_seconds=budget_policy.budget_window_seconds)
    used_all = sum(float(v["committed_gpu_s"]) for v in bsum.values())
    used_ai = float(bsum.get("ai_trial", {}).get("committed_gpu_s", 0.0))
    used_exp = float(bsum.get("exploration", {}).get("committed_gpu_s", 0.0))
    used_non_ai = used_all - used_ai
    used_non_exp = used_all - used_exp
    used_other = used_all - used_exp - used_ai
    other_cap = float(
        budget_policy.total_search_gpu_seconds
        * max(0.0, 1.0 - budget_policy.min_exploration_gpu_frac - (budget_policy.max_ai_trial_gpu_frac if budget_policy.reserve_ai_review_room else 0.0))
    )

    sel_c: list[dict[str, Any]] = []
    sel_j: list[dict[str, Any]] = []
    for ch, bj in zip(batch_charges, batch_jobs):
        cost = float(ch["reserved_gpu_s"])
        bk = str(ch["bucket"])
        if used_all + cost > float(budget_policy.total_search_gpu_seconds) + 1e-9:
            continue
        if bk != "ai_trial" and budget_policy.reserve_ai_review_room:
            if used_non_ai + cost > budget_policy.non_ai_search_cap_gpu_seconds + 1e-9:
                continue
        if bk != "exploration":
            if used_non_exp + cost > budget_policy.non_exploration_cap_gpu_seconds + 1e-9:
                continue
        if budget_policy.reserve_ai_review_room and bk not in ("exploration", "ai_trial"):
            if used_other + cost > other_cap + 1e-9:
                continue
        sel_c.append(ch)
        sel_j.append(bj)
        used_all += cost
        if bk == "exploration":
            used_exp += cost
        else:
            used_non_exp += cost
        if bk == "ai_trial":
            used_ai += cost
        else:
            used_non_ai += cost
        if bk not in ("exploration", "ai_trial"):
            used_other += cost
    return sel_c, sel_j


def seed_workspace_from_prior(
    src_store: EverEvoStore,
    dst_store: EverEvoStore,
    *,
    dim: int = 128,
    top_k_per_family: int = 6,
    policy: CampaignPolicy | None = None,
) -> dict[str, Any]:
    """Cleanly seed a new Ever_Evo workspace (e.g. `prod_v2` with raised `max_nodes`/`max_params`)
    from a prior workspace (`prod_v1`) without mutating `src_store`!

    Transfers:
      1. All `validated` and `established` blueprints (including DeepSeek-promoted blueprints!).
      2. All `confirmed` Alien Mechanism Vault entries.
      3. Diverse confirmed (`Sd>=2`) R2 elites across ALL recurrent families + Vault archs (strictly
         non-fixture, non-sealed, matching `dim`, and valid under `policy`).
    """
    from ever_evo.graph_ir import verify_graph_v1

    pol = policy or CampaignPolicy(max_nodes=48, max_params=2_000_000)
    seed_initial_library(dst_store, dim=int(dim))

    # 1) Copy validated & established blueprints (skipping already-seeded identical canonical hashes)
    bps_imported = 0
    bp_names: list[str] = []
    for bp in src_store.list_blueprints(include_fixtures=False):
        if bp["status"] not in ("validated", "established"):
            continue
        if dst_store.get_blueprint(bp["blueprint_id"], int(bp["version"])) is not None:
            continue
        _, _, created = dst_store.register_blueprint(
            blueprint_id=bp["blueprint_id"],
            version=int(bp["version"]),
            canonical_hash=bp["canonical_hash"],
            name=bp["name"],
            kind=bp["kind"],
            status=bp["status"],
            spec=bp["spec"],
            decision_key=f"seed_from_prior:{bp['blueprint_id']}:v{bp['version']}",
            reason=f"Seeded {bp['status']} blueprint from prior workspace",
            evidence_ids=list((bp.get("spec") or {}).get("evidence_ids") or []),
            is_fixture=False,
        )
        if created:
            bps_imported += 1
            bp_names.append(f"{bp['blueprint_id']}:v{bp['version']}({bp['status']})")

    # 2) Gather confirmed (Sd>=2) stable non-fixture, non-sealed R2 rows from src_store
    src_rows = src_store.query_experiments(
        source_version="ever_evo",
        rung=2,
        stable_only=True,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for r in src_rows:
        g_d = r.get("genome") or {}
        if not g_d.get("nodes"):
            continue
        if int(g_d["nodes"][0].get("dim", 0) or 0) != int(dim):
            continue
        by_hash.setdefault(str(r["canonical_hash"]), []).append(r)

    def _classify_fam(g_d: dict[str, Any]) -> str:
        ops = set()
        for nd in g_d.get("nodes") or []:
            if nd.get("op") == "component":
                ops.add(str(nd.get("component_id") or ""))
            else:
                ops.add(str(nd.get("op") or ""))
        txt = " ".join(ops)
        if "gru" in txt:
            return "gru"
        if "hilbert_delta" in txt:
            return "hilbert_delta"
        if "gated_bilinear" in txt:
            return "evo8_gated_bilinear"
        if "d17194ce" in txt:
            return "evo8_d17194ce"
        return "alien_scratch"

    # Build confirmed candidate pool grouped by family + vault hashes
    vault_rows = [v for v in src_store.list_vault_entries(limit=200) if v["status"] == "confirmed"]
    vault_hashes = {str(v["canonical_hash"]) for v in vault_rows}

    fam_buckets: dict[str, list[tuple[float, str]]] = {}
    valid_by_hash: dict[str, list[dict[str, Any]]] = {}
    for ch, grp in by_hash.items():
        by_sd = {int(x["seed"]): x for x in grp}
        if len(by_sd) < 2 and ch not in vault_hashes:
            continue
        rep = list(by_sd.values())[0]
        try:
            g_obj = EverEvoGraph.from_dict(rep["genome"])
            if not verify_graph_v1(g_obj, pol)["valid"]:
                continue
        except Exception:
            continue
        valid_by_hash[ch] = list(by_sd.values())
        mq = sum(float((x.get("metrics") or {}).get("quality_q", 0.0) or 0.0) for x in by_sd.values()) / len(by_sd)
        fam = _classify_fam(rep["genome"])
        fam_buckets.setdefault(fam, []).append((mq, ch))

    chosen_hashes: set[str] = set(ch for ch in vault_hashes if ch in valid_by_hash)
    for fam, items in fam_buckets.items():
        items.sort(key=lambda t: t[0], reverse=True)
        for _q, ch in items[: max(1, int(top_k_per_family))]:
            chosen_hashes.add(ch)

    rows_inserted = 0
    for ch in sorted(chosen_hashes):
        for r in valid_by_hash[ch]:
            dst_store.record_experiment({
                "row_key": str(r["row_key"]),
                "exp_id": str(r["exp_id"]),
                "source_version": "ever_evo",
                "arch_id": str(r["arch_id"]),
                "canonical_hash": str(r["canonical_hash"]),
                "split": str(r["split"]),
                "is_sealed_holdout": False,
                "is_fixture": False,
                "rung": 2,
                "seed": int(r["seed"]),
                "stable": True,
                "quarantined": False,
                "abort_reason": "",
                "origin": str(r.get("origin") or "seeded_prior"),
                "stage": str(r.get("stage") or "seeded_prior"),
                "gen": 0,
                "anatomy_class": str(r.get("anatomy_class") or "seeded_prior"),
                "host_id": str(r.get("host_id") or ""),
                "mode": str(r.get("mode") or "seeded_prior"),
                "parent_ids": list(r.get("parent_ids") or []),
                "root_founders": list(r.get("root_founders") or []),
                "genome": r["genome"],
                "protocol": r.get("protocol") or {},
                "metrics": r.get("metrics") or {},
                "cost": r.get("cost") or {},
                "cycle_id": "",
                "job_id": "",
            })
            rows_inserted += 1

    # 3) Copy confirmed Alien Mechanism Vault entries
    vault_copied = 0
    for v in vault_rows:
        if str(v["canonical_hash"]) not in chosen_hashes:
            continue
        dst_store.upsert_vault_entry(
            exp_id=str(v["exp_id"]),
            arch_id=str(v["arch_id"]),
            canonical_hash=str(v["canonical_hash"]),
            host_id=str(v.get("host_id") or "seeded_prior"),
            round_num=0,
            novelty_category=str(v["novelty_category"]),
            alien_property=str(v["alien_property"]),
            conventional_bias_check=str(v.get("conventional_bias_check") or ""),
            recommended_action=str(v.get("recommended_action") or "preserve_as_stepping_stone"),
            is_conventional_family=bool(v.get("is_conventional_family", False)),
            extracted_subgraph=v.get("extracted_subgraph") if isinstance(v.get("extracted_subgraph"), dict) else None,
            scout_model_id=str(v.get("scout_model_id") or "seeded_prior"),
            scout_tokens=int(v.get("scout_tokens", 0) or 0),
            status="confirmed",
            outcome=v.get("outcome") if isinstance(v.get("outcome"), dict) else None,
        )
        vault_copied += 1

    return {
        "seeded_from": str(src_store.db_path),
        "seeded_to": str(dst_store.db_path),
        "blueprints_imported": bps_imported,
        "blueprint_names": bp_names,
        "confirmed_archs_seeded": len(chosen_hashes),
        "experiment_rows_seeded": rows_inserted,
        "vault_entries_seeded": vault_copied,
        "families_represented": sorted(fam_buckets.keys()),
    }


def run_continuous_campaign(
    store: EverEvoStore,
    cfg: EverEvoConfig,
    *,
    max_rounds: int = 1,
    device_str: str = "cpu",
    steps: int | None = None,
    batch_size: int | None = None,
    eval_n: int = 16,
    dim: int = 64,
    split: str = "smoke",
    enable_ai_review: bool = True,
    force_review_every_round: bool = False,
    proposals_per_round: int | None = None,
    confirmations_per_round: int | None = None,
    r0_screen_per_round: int = 0,
    r0_screen_steps: int = 250,
    r0_screen_eval_n: int = 16,
    r0_max_promote_per_round: int = 2,
    waves_per_round: int = 1,
    pack_ai_trials: bool = False,
    pipeline_r0_promoter: bool = False,
    solo_retime_every_rounds: int = 1,
    enable_deepseek_mutator: bool = False,
    deepseek_mutator_interval_s: float = 120.0,
    deepseek_mutator_slots_per_wave: int = 2,
    persistent_gpu_workers: bool = True,
    enable_surrogate: bool = False,
    surrogate_overpropose_factor: int = 3,
    surrogate_retrain_every_rounds: int = 5,
    surrogate_min_train_archs: int = 120,
    surrogate_epochs: int = 50,
    surrogate_blowup_thresh: float = 0.60,
    allow_simulated_devices: bool = False,
    use_subprocesses: bool | None = None,
) -> dict[str, Any]:
    """Persistent (`max_rounds=0`) or bounded (`max_rounds>0`) asynchronous multi-GPU campaign.

    Guarantees (v3):
      - Freezes and verifies the workspace discovery `EvaluationContract` BEFORE any write (`ValueError` on mismatch).
      - Commits round budget reservations, jobs, proposal counts, RNG state, and round manifest in ONE atomic transaction.
      - Protects BOTH the >=15% exploration floor AND the 10% AI review room (unless search-only `--no-ai-review`).
      - Snapshots deterministic evidence BEFORE draining round workers and runs LLM Stage 1 concurrently with GPUs
        (zero DB race, 100% deterministic across stop/resume boundaries).
      - Reconciles terminal batch job IDs and surfaces subprocess failures loudly.
      - Enqueues & executes checkpoint-based `retime_solo` (`c=1`) on round finalists when checkpoints exist.
    """
    cfg.validate_mode_compatibility()
    eff_budget = cfg.budget if enable_ai_review else replace(cfg.budget, reserve_ai_review_room=False)
    eff_cfg = replace(cfg, budget=eff_budget)
    eff_steps = int(steps if steps is not None else eff_cfg.default_steps)
    eff_bs = int(batch_size if batch_size is not None else eff_cfg.default_batch_size)

    # Freeze & verify library width, immutable policy hash, AND discovery EvaluationContract BEFORE any DB write!
    verify_seed_library_dim_compatible(store, dim=int(dim))
    eval_contract = build_eval_protocol_contract(
        split=split,
        steps=eff_steps,
        batch_size=eff_bs,
        eval_n=eval_n,
        arena_mix=eff_cfg.arena_mix,
        precision="bf16_amp" if str(device_str).startswith("cuda") else "fp32",
    )
    bound_contract = store.verify_or_bind_eval_contract(eval_contract)
    target_pf = str(bound_contract["protocol_fingerprint"])
    store.verify_or_bind_config_hash(eff_cfg.immutable_policy_sha256())
    seed_initial_library(store, dim=dim)

    rng_kv = dict(store.get_kv("rng_state", {}) or {})
    round_start = int(rng_kv.get("next_round", 1))
    base_seed = int(rng_kv.get("seed", 42001))
    rng = _restore_rng_state(rng_kv.get("py_state"), fallback_seed=base_seed)

    pool = MultiDeviceWorkerPool(
        store,
        eff_cfg,
        device_str=device_str,
        allow_simulated_devices=allow_simulated_devices,
        use_subprocesses=use_subprocesses,
        persistent_workers=bool(persistent_gpu_workers),
    )
    eff_waves_per_round = max(1, int(waves_per_round))
    round_target_jobs = max(4, len(pool.slots) * eff_waves_per_round)
    eff_max_conf = (
        max(0, int(confirmations_per_round))
        if confirmations_per_round is not None
        else max(1, min(14, round_target_jobs // 5))
    )
    eff_solo_every = max(1, int(solo_retime_every_rounds))
    eff_pipeline_r0 = bool(pipeline_r0_promoter or (eff_waves_per_round >= 2 and int(r0_screen_per_round) > 0))
    prof_key = f"{str(device_str).split(':')[0]}_d{int(dim)}_b{eff_bs}"

    # Optional M7 Surrogate Overpropose-and-Filter state (v9.9)
    surr_model: SurrogateEnsembleV2 | None = None
    surr_last_retrain_rd = -999
    surr_tot_pools = 0
    surr_tot_blowups_skp = 0
    eff_surr_factor = max(2, min(6, int(surrogate_overpropose_factor)))
    eff_surr_retrain_every = max(1, int(surrogate_retrain_every_rounds))
    eff_surr_min_archs = max(10, int(surrogate_min_train_archs))
    eff_surr_epochs = max(6, int(surrogate_epochs))
    eff_surr_dev = "cuda:0" if str(device_str).startswith("cuda") else "cpu"

    # Optional async background DeepSeek Masked Oddball Mutator (~every 2 min on free local GPUs 0-3!)
    mut_stop_ev = threading.Event()
    mut_lock = threading.Lock()
    mut_thread: threading.Thread | None = None
    if bool(enable_deepseek_mutator):
        def _bg_deepseek_mutator_loop() -> None:
            m_rng = random.Random(int(base_seed) + 7771)
            m_cli = LiveDeepSeekClient(eff_cfg.researcher) if eff_cfg.researcher.mode == "live_local" else ScriptedResearcherClient()
            tot_acc = 0
            tot_calls = 0
            while not mut_stop_ev.is_set():
                if not (store.is_paused() or store.is_draining()):
                    try:
                        with mut_lock:
                            q_now = list(store.get_kv("deepseek_mutator_queue", []) or [])
                        if len(q_now) < 20:
                            q_hashes = {str((item.get("graph") or {}).get("canonical_hash") or "") for item in q_now}
                            m_res = run_masked_oddball_mutator(
                                store,
                                m_cli,
                                m_rng,
                                policy=eff_cfg.campaign,
                                dim=int(dim),
                                max_proposals=max(1, min(3, int(deepseek_mutator_slots_per_wave))),
                                avoid_hashes=q_hashes,
                                timeout_seconds=float(eff_cfg.researcher.scout_timeout_seconds),
                            )
                            tot_calls += 1
                            added_here = 0
                            new_items = []
                            for p_item in (m_res.get("proposals") or []):
                                g_obj: EverEvoGraph = p_item["graph"]
                                new_items.append({
                                    "graph": g_obj.to_dict(),
                                    "host_id": str(p_item.get("host_id") or "deepseek_mutator"),
                                    "strategy": "deepseek_mutator",
                                    "bucket": "exploration",
                                    "edit_kind": str(p_item.get("edit_kind") or ""),
                                    "rationale": str(p_item.get("rationale") or ""),
                                    "masked_parents": list(p_item.get("masked_parents") or []),
                                })
                                added_here += 1
                            if new_items:
                                with mut_lock:
                                    q_cur = list(store.get_kv("deepseek_mutator_queue", []) or [])
                                    seen_q = {str((it.get("graph") or {}).get("canonical_hash") or "") for it in q_cur}
                                    for ni in new_items:
                                        h_ni = str((ni.get("graph") or {}).get("canonical_hash") or "")
                                        if h_ni and h_ni not in seen_q and len(q_cur) < 20:
                                            q_cur.append(ni)
                                            seen_q.add(h_ni)
                                    store.set_kv("deepseek_mutator_queue", q_cur)
                                tot_acc += added_here
                            store.set_kv("last_deepseek_mutator_status", {
                                "status": str(m_res.get("status") or ""),
                                "calls": tot_calls,
                                "total_accepted": tot_acc,
                                "last_n_valid": int(m_res.get("n_valid", 0) or 0),
                                "last_rejected": list(m_res.get("rejected") or [])[:4],
                                "last_tokens": int(m_res.get("tokens", 0) or 0),
                                "queue_depth": len(store.get_kv("deepseek_mutator_queue", []) or []),
                                "updated_utc": utc_now(),
                            })
                    except Exception:
                        pass
                mut_stop_ev.wait(max(5.0, float(deepseek_mutator_interval_s)))

        mut_thread = threading.Thread(target=_bg_deepseek_mutator_loop, name="ever_evo_ds_mutator", daemon=True)
        mut_thread.start()

    # Initialize review baseline clock if first run
    rs_init = dict(store.get_kv("review_state", {}) or {})
    if float(rs_init.get("last_review_epoch", 0.0)) <= 0.0:
        rs_init["last_review_epoch"] = time.time()
        c_init = store.count_experiments(include_fixtures=False, include_sealed=False)
        rs_init.setdefault("last_review_eval_count", max(0, int(c_init.get("total", 0)) - int(c_init.get("ever_evo_r0", 0))))
        rs_init.setdefault("last_review_committed_s", 0.0)
        store.set_kv("review_state", rs_init)

    completed_rounds: list[dict[str, Any]] = []
    rd = round_start
    rounds_run = 0
    unbounded = int(max_rounds) <= 0
    max_cap_rounds = 10_000 if unbounded else int(max_rounds)
    blocked_round: int | None = None
    unreconciled_jobs_info: list[dict[str, Any]] = []

    def _make_researcher_client() -> ScriptedResearcherClient | LiveDeepSeekClient:
        return LiveDeepSeekClient(eff_cfg.researcher) if eff_cfg.researcher.mode == "live_local" else ScriptedResearcherClient()

    def _plan_round_review(round_num: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Deterministically decide & snapshot this round's review plan BEFORE committing the round!

        Preserves BOTH triggered reviews (binding exact `cycle_id`, `cycle_index`, and frozen
        `evidence_snapshot_sha256` to the round) AND no-review decisions so restart recovery
        NEVER double-triggers or retroactively triggers a review on recovered batch observations!
        """
        want_rev = (
            enable_ai_review
            and (not store.list_nonterminal_cycles())
            and _should_trigger_review(store, eff_cfg, force=force_review_every_round)
        )
        if not want_rev:
            return {
                "round": int(round_num),
                "triggered": False,
                "cycle_index": None,
                "cycle_id": "",
                "evidence_snapshot_sha256": "",
                "serviced": True,
            }, None
        cidx = store.next_cycle_index()
        cid = f"cycle_{cidx:03d}"
        tb = ResearchToolbox(store)
        pkt = tb.build_compact_evidence_packet(source_version="auto", top_motifs=4, include_exposure=False)
        snap_sha = canonical_sha256(pkt)
        return {
            "round": int(round_num),
            "triggered": True,
            "cycle_index": int(cidx),
            "cycle_id": cid,
            "evidence_snapshot_sha256": snap_sha,
            "serviced": False,
        }, pkt

    def _service_and_commit_round_watermark(
        round_num: int,
        review_plan: dict[str, Any],
        *,
        client_override: ScriptedResearcherClient | LiveDeepSeekClient | None = None,
    ) -> str:
        """Service (or consume already-terminal!) round-bound review plan and commit review_state + watermark ATOMICALLY!"""
        plan_key = f"round_review_plan_r{round_num:03d}"
        ai_status = "not_triggered"
        if bool(review_plan.get("triggered")) and enable_ai_review:
            cid = str(review_plan["cycle_id"])
            cidx = int(review_plan["cycle_index"])
            cyc_cur = store.get_cycle(cid)
            if cyc_cur is not None and cyc_cur["status"] in ("completed", "rejected"):
                # Already terminal before crash: consume decision idempotently with ZERO new reviews!
                ai_status = str(cyc_cur["status"])
            elif not (store.is_paused() or store.is_draining()):
                cli = client_override or _make_researcher_client()
                stop_st = "enqueued" if bool(pack_ai_trials) else None
                cyc_done = run_research_cycle(
                    store, eff_cfg, cli, cycle_index=cidx, source_version="auto",
                    steps=eff_steps, batch_size=eff_bs, eval_n=eval_n, seeds=eff_cfg.default_seeds,
                    target_dim=dim, split=split, device_str=device_str, include_exposure=False,
                    stop_after_stage=stop_st,
                    allow_simulated_devices=allow_simulated_devices,
                )
                ai_status = str(cyc_done["status"])
            else:
                ai_status = str(cyc_cur["status"]) if cyc_cur is not None else "paused"

            is_terminal = ai_status in ("completed", "rejected")
            if is_terminal:
                bs_after = store.budget_summary(window_seconds=eff_budget.budget_window_seconds)
                c_after = store.count_experiments(include_fixtures=False, include_sealed=False)
                next_rs = {
                    "last_review_eval_count": max(0, int(c_after.get("total", 0)) - int(c_after.get("ever_evo_r0", 0))),
                    "last_review_epoch": time.time(),
                    "last_review_committed_s": sum(float(v["committed_gpu_s"]) for v in bs_after.values()),
                    "last_serviced_cycle_id": cid,
                    "last_serviced_round": int(round_num),
                }
                serviced_plan = {**review_plan, "serviced": True, "final_status": ai_status}
                # ATOMIC COMMIT: serviced flag + review_state counters + last_reconciled_round watermark!
                with store.tx() as conn:
                    store.set_kv(plan_key, serviced_plan, _conn=conn)
                    store.set_kv("review_state", next_rs, _conn=conn)
                    store.set_kv("last_reconciled_round", int(round_num), _conn=conn)
            elif not (store.is_paused() or store.is_draining()):
                # Transient researcher outage: preserve serviced=False & do NOT prematurely advance review_state!
                # The next round resumes this exact cycle_id and updates review_state when terminal.
                with store.tx() as conn:
                    store.set_kv(plan_key, {**review_plan, "serviced": False, "deferred_status": ai_status}, _conn=conn)
                    store.set_kv("last_reconciled_round", int(round_num), _conn=conn)
        else:
            with store.tx() as conn:
                if review_plan:
                    store.set_kv(plan_key, {**review_plan, "serviced": True}, _conn=conn)
                store.set_kv("last_reconciled_round", int(round_num), _conn=conn)
        return ai_status

    def _enqueue_and_run_solo_retime(round_num: int, rd_jobs: list[dict[str, Any]]) -> list[str]:
        solo_retimed_ids: list[str] = []
        if not eff_cfg.hardware.retime_finalists_solo or store.is_paused() or store.is_draining():
            return solo_retimed_ids
        if eff_solo_every > 1 and (int(round_num) % eff_solo_every != 0):
            return solo_retimed_ids
        done_solos = dict(store.get_kv("solo_timings", {}) or {})
        ckpt_cands = [
            j for j in rd_jobs
            if j["status"] == "completed"
            and isinstance(j.get("result"), dict)
            and j["result"].get("stable")
            and j["result"].get("checkpoint_path")
            and Path(str(j["result"]["checkpoint_path"])).exists()
            and str(j["result"].get("canonical_hash", "")) not in done_solos
        ]
        if ckpt_cands:
            best_j = max(ckpt_cands, key=lambda x: float((x["result"].get("metrics") or {}).get("quality_q", 0.0)))
            sjid = f"solo_r{round_num:03d}_{best_j['result']['canonical_hash'][:10]}"
            solo_est_s = 1.0
            try:
                with store.tx() as conn:
                    store.reserve_budget(
                        charge_key=f"job:{sjid}",
                        bucket="validation",
                        reserved_gpu_s=solo_est_s,
                        job_id=sjid,
                        note=f"round {round_num} checkpoint solo retime",
                        budget_policy=eff_budget,
                        _conn=conn,
                    )
                    if store.enqueue_job(
                        job_id=sjid, kind="retime_solo", bucket="validation",
                        batch_id=f"solo_r{round_num:03d}", priority=15, estimated_gpu_s=solo_est_s,
                        allow_duplicate_eval=True,
                        payload={
                            "checkpoint_path": str(best_j["result"]["checkpoint_path"]),
                            "graph": best_j["payload"]["graph"],
                            "canonical_hash": str(best_j["result"]["canonical_hash"]),
                            "seed": int(best_j["payload"]["seed"]),
                            "batch_size": int(best_j["payload"]["batch_size"]),
                        },
                        _conn=conn,
                    ):
                        solo_retimed_ids.append(sjid)
            except RuntimeError:
                pass
        pool.drain_solo_retime_jobs()
        return solo_retimed_ids

    try:
        # Reconcile ALL unfinished previously committed rounds (`last_reconciled_round + 1 .. round_start - 1`)
        # BEFORE sampling any new round! Never advance while an earlier round still has an active/unreconciled job!
        last_reconciled = int(store.get_kv("last_reconciled_round", 0) or 0)
        if not (store.is_paused() or store.is_draining()):
            pool.drain_pending(kinds=("train_eval", "r0_screen"))

        for u_rd in range(last_reconciled + 1, round_start):
            u_jobs = store.list_jobs(batch_id=f"explore_r{u_rd:03d}")
            u_nonterm = [j for j in u_jobs if j["status"] not in ("completed", "failed", "cancelled")]
            if u_nonterm:
                blocked_round = u_rd
                unreconciled_jobs_info = [
                    {
                        "job_id": j["job_id"],
                        "status": j["status"],
                        "worker_id": j["worker_id"],
                        "lease_expires_epoch": j["lease_expires_epoch"],
                    }
                    for j in u_nonterm
                ]
                break
            u_solo_ids = _enqueue_and_run_solo_retime(u_rd, u_jobs)
            u_plan = dict(store.get_kv(f"round_review_plan_r{u_rd:03d}", None) or {})
            if not u_plan:
                nonterm_c = store.list_nonterminal_cycles()
                if nonterm_c:
                    u_plan = {
                        "round": u_rd, "triggered": True,
                        "cycle_index": int(nonterm_c[0]["cycle_index"]),
                        "cycle_id": str(nonterm_c[0]["cycle_id"]),
                        "serviced": False,
                    }
                else:
                    u_plan = {"round": u_rd, "triggered": False, "cycle_index": None, "cycle_id": "", "serviced": True}
            u_ai_status = _service_and_commit_round_watermark(u_rd, u_plan)
            completed_rounds.append({
                "round": u_rd,
                "recovered": True,
                "enqueued": len(u_jobs),
                "completed_jobs": sum(1 for j in u_jobs if j["status"] == "completed"),
                "failed_jobs": sum(1 for j in u_jobs if j["status"] == "failed"),
                "worker_slots": len(pool.slots),
                "pool_mode": "recovered_reconcile",
                "worker_failures": [],
                "ai_cycle_status": u_ai_status,
                "solo_retimed": u_solo_ids,
            })
            rounds_run += 1

        def _finalize_completed_ai_cycles(cur_round: int) -> None:
            if not enable_ai_review:
                return
            nonterm_now = store.list_nonterminal_cycles()
            if not nonterm_now:
                return
            cli_fin_c = _make_researcher_client()
            for ncyc in nonterm_now:
                if ncyc["status"] == "running_trial":
                    c_jobs = store.list_jobs(cycle_id=ncyc["cycle_id"])
                    if any(j["status"] in ("pending", "leased") for j in c_jobs):
                        continue
                cyc_res = run_research_cycle(
                    store, eff_cfg, cli_fin_c, cycle_index=int(ncyc["cycle_index"]),
                    source_version="auto", steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                    seeds=eff_cfg.default_seeds, target_dim=dim, split=split, device_str=device_str,
                    include_exposure=False,
                    stop_after_stage=("enqueued" if (bool(pack_ai_trials) and ncyc["status"] != "running_trial") else None),
                    allow_simulated_devices=allow_simulated_devices,
                )
                if cyc_res["status"] in ("completed", "rejected"):
                    bs_after = store.budget_summary(window_seconds=eff_budget.budget_window_seconds)
                    c_after = store.count_experiments(include_fixtures=False, include_sealed=False)
                    next_rs = {
                        "last_review_eval_count": max(0, int(c_after.get("total", 0)) - int(c_after.get("ever_evo_r0", 0))),
                        "last_review_epoch": time.time(),
                        "last_review_committed_s": sum(float(v["committed_gpu_s"]) for v in bs_after.values()),
                        "last_serviced_cycle_id": str(cyc_res["cycle_id"]),
                        "last_serviced_round": int(cur_round),
                    }
                    with store.tx() as conn:
                        for prev_r in range(max(1, cur_round - 4), cur_round + 1):
                            pk = f"round_review_plan_r{prev_r:03d}"
                            pv = store.get_kv(pk, None, _conn=conn)
                            if isinstance(pv, dict) and pv.get("cycle_id") == cyc_res["cycle_id"] and not pv.get("serviced"):
                                store.set_kv(pk, {**pv, "serviced": True, "final_status": str(cyc_res["status"])}, _conn=conn)
                        store.set_kv("review_state", next_rs, _conn=conn)

        while blocked_round is None and rounds_run < max_cap_rounds:
            if store.is_paused() or store.is_draining():
                break

            # 1) Resume / advance nonterminal research cycles!
            #    When `pack_ai_trials=True`, critiqued cycles advance to `enqueued` (`running_trial`) WITHOUT
            #    running their 4 jobs alone -- they pack directly into this round's full 32/64-lane wave!
            if enable_ai_review:
                nonterm = store.list_nonterminal_cycles()
                if nonterm:
                    client = _make_researcher_client()
                    for ncyc in nonterm:
                        if bool(pack_ai_trials) and ncyc["status"] == "running_trial":
                            c_jobs = store.list_jobs(cycle_id=ncyc["cycle_id"])
                            if any(j["status"] in ("pending", "leased") for j in c_jobs):
                                continue  # Packed into this round's full wave below!
                        cyc_res = run_research_cycle(
                            store, eff_cfg, client, cycle_index=int(ncyc["cycle_index"]),
                            source_version="auto", steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                            seeds=eff_cfg.default_seeds, target_dim=dim, split=split, device_str=device_str,
                            include_exposure=False,
                            stop_after_stage=("enqueued" if (bool(pack_ai_trials) and ncyc["status"] != "running_trial") else None),
                            allow_simulated_devices=allow_simulated_devices,
                        )
                        if cyc_res["status"] in ("completed", "rejected"):
                            bs_after = store.budget_summary(window_seconds=eff_budget.budget_window_seconds)
                            c_after = store.count_experiments(include_fixtures=False, include_sealed=False)
                            next_rs = {
                                "last_review_eval_count": max(0, int(c_after.get("total", 0)) - int(c_after.get("ever_evo_r0", 0))),
                                "last_review_epoch": time.time(),
                                "last_review_committed_s": sum(float(v["committed_gpu_s"]) for v in bs_after.values()),
                                "last_serviced_cycle_id": str(cyc_res["cycle_id"]),
                                "last_serviced_round": int(rd - 1),
                            }
                            with store.tx() as conn:
                                for prev_r in range(max(1, rd - 4), rd):
                                    pk = f"round_review_plan_r{prev_r:03d}"
                                    pv = store.get_kv(pk, None, _conn=conn)
                                    if isinstance(pv, dict) and pv.get("cycle_id") == cyc_res["cycle_id"] and not pv.get("serviced"):
                                        store.set_kv(pk, {**pv, "serviced": True, "final_status": str(cyc_res["status"])}, _conn=conn)
                                store.set_kv("review_state", next_rs, _conn=conn)

            # 2) Build comparable, breeding-eligible population archive (excludes AI trials, controls & failed leaders!)
            seed_off = allocate_ever_evo_seed_offset(split, slot_index=0)
            validate_derived_seeds_disjoint(split, seed_off)
            est_job_s = store.estimate_job_gpu_seconds(prof_key, eff_steps)

            archive = build_measured_population_archive(
                store, policy=eff_cfg.campaign, eligible_for_breeding_only=True, target_protocol_fingerprint=target_pf
            )
            use_scout = bool(getattr(eff_cfg.researcher, "enable_alien_scout", False))
            use_postmortem = bool(getattr(eff_cfg.researcher, "enable_postmortem_lessons", False))

            # Bounded Alien Scout Confirmation Slot (at most 1 of eff_max_conf, ONLY when eff_max_conf >= 2
            # AND strictly restricted to non-conventional vaulted aliens! Remaining >=2 slots stay 100% unbiased!)
            scout_confirm_cand: dict[str, Any] | None = None
            if use_scout and eff_max_conf >= 2:
                scout_confirm_cand = select_scout_confirmation_candidate(
                    store,
                    archive,
                    target_seeds=eff_cfg.default_seeds,
                    arena_mix=eff_cfg.arena_mix,
                    default_seed_offset=seed_off,
                )

            confirm_cursor = int(store.get_kv("confirm_niche_cursor", 0) or 0)
            n_ring_conf = max(0, eff_max_conf - (1 if scout_confirm_cand is not None else 0))
            confirm_cands = (
                select_multiseed_confirmation_candidates(
                    archive, target_seeds=eff_cfg.default_seeds, max_promote=n_ring_conf + (1 if scout_confirm_cand else 0),
                    store=store, arena_mix=eff_cfg.arena_mix, default_seed_offset=seed_off,
                    start_cursor=confirm_cursor,
                )
                if n_ring_conf > 0
                else []
            )
            if scout_confirm_cand is not None:
                sc_h = str(scout_confirm_cand["entry"]["canonical_hash"])
                confirm_cands = [cc for cc in confirm_cands if str(cc["entry"]["canonical_hash"]) != sc_h][:n_ring_conf]

            # Build deduplicated confirmation jobs FIRST so lane-aligned rounds size new proposals to
            # `round_target_jobs - len(confirm_jobs)` (e.g. 13 new + 3 confirm = 16 exact jobs on 16 lanes,
            # eliminating the 17th-job single-lane tail straggler wave!).
            want_ckpt = bool(eff_cfg.hardware.retime_finalists_solo and (ex.run_ever_evo_trial is ex._REAL_TRIAL_FN_EXEC))
            confirm_jobs: list[dict[str, Any]] = []
            confirm_charges: list[dict[str, Any]] = []
            all_conf_specs: list[tuple[bool, dict[str, Any]]] = []
            if scout_confirm_cand is not None:
                all_conf_specs.append((True, scout_confirm_cand))
            for cc in confirm_cands:
                all_conf_specs.append((False, cc))

            for c_idx, (is_scout_c, cc) in enumerate(all_conf_specs):
                ent = cc["entry"]
                c_proto = cc.get("protocol") or {}
                c_steps = int(c_proto.get("steps") or eff_steps)
                c_bs = int(c_proto.get("batch_size") or eff_bs)
                c_eval_n = int(c_proto.get("eval_n") or eval_n)
                c_split = str(c_proto.get("split") or split)
                c_mix = str(c_proto.get("arena_mix") or eff_cfg.arena_mix)
                c_soff = int(c_proto.get("seed_offset") or seed_off)
                for msd in cc["missing_seeds"][:1]:
                    jid = f"cfm_r{rd:03d}_{c_idx}_{ent['canonical_hash'][:8]}_s{msd}"
                    ev_sig = compute_eval_contract_sha256(
                        ent["canonical_hash"],
                        seed=int(msd), steps=c_steps, batch_size=c_bs, eval_n=c_eval_n,
                        split=c_split, seed_offset=c_soff, arena_mix=c_mix,
                    )
                    if store.has_eval_signature(ev_sig, include_failed=True):
                        continue
                    confirm_charges.append({
                        "charge_key": f"job:{jid}",
                        "bucket": "validation",
                        "reserved_gpu_s": est_job_s,
                        "job_id": jid,
                        "note": f"round {rd} {'scout_confirm' if is_scout_c else 'multiseed confirm'} ({cc['niche']}) seed {msd}",
                    })
                    j_dict: dict[str, Any] = {
                        "job_id": jid,
                        "bucket": "validation",
                        "priority": 24 if is_scout_c else 25,
                        "eval_contract_sha256": ev_sig,
                        "allow_duplicate_eval": False,
                        "strategy": "scout_confirm" if is_scout_c else "multiseed_confirmation",
                        "payload": {
                            "exp_id": f"ee:{jid}",
                            "host_id": ent["host_id"],
                            "role": "scout_confirm" if is_scout_c else "multiseed_confirmation",
                            "origin": f"scout_confirm_r{rd}:{cc['niche']}" if is_scout_c else f"confirm_r{rd}:{cc['niche']}",
                            "stage": "confirmation",
                            "gen": rd,
                            "seed": int(msd),
                            "steps": c_steps,
                            "batch_size": c_bs,
                            "eval_n": c_eval_n,
                            "split": c_split,
                            "arena_mix": c_mix,
                            "seed_offset": c_soff,
                            "save_checkpoint": bool(want_ckpt),
                            "graph": ent["graph"].to_dict(),
                        },
                    }
                    if not is_scout_c and "next_cursor" in cc:
                        j_dict["next_confirm_cursor"] = int(cc["next_cursor"])
                    confirm_jobs.append(j_dict)

            # 3) Generate genuinely evolving proposals (avoid both stable AND known-unstable hashes!)
            n_packed_ai = (
                sum(
                    1 for j in store.list_jobs()
                    if j["status"] == "pending" and j["kind"] == "train_eval" and j["bucket"] == "ai_trial"
                )
                if bool(pack_ai_trials)
                else 0
            )
            eff_n_props_rd = (
                int(proposals_per_round)
                if proposals_per_round is not None
                else max(1, round_target_jobs - n_packed_ai - len(confirm_jobs))
            )
            existing_hashes = (
                {e["canonical_hash"] for e in archive["entries"]}
                | {e["canonical_hash"] for e in archive.get("unstable_entries", [])}
            )

            # 3a) Optional Fast Rung-0 Screening -> DeepSeek R0-to-R2 Promotion Funnel!
            #     When `eff_pipeline_r0=True`, Round N consumes winners promoted asynchronously during Round N-1
            #     and runs Round N's R0 DeepSeek promoter IN PARALLEL WITH Round N's R2 GPU waves (zero GPU wait!).
            r0_promoted_props: list[dict[str, Any]] = []
            bg_r0_promoter_payload: dict[str, Any] | None = None
            if eff_pipeline_r0:
                prev_r0_prom = list(store.get_kv("pending_r0_promoted_graphs", []) or [])
                if prev_r0_prom:
                    store.set_kv("pending_r0_promoted_graphs", [])
                    for item in prev_r0_prom:
                        try:
                            g_p = EverEvoGraph.from_dict(item["graph"])
                            if g_p.canonical_hash not in existing_hashes:
                                existing_hashes.add(g_p.canonical_hash)
                                r0_promoted_props.append({
                                    "graph": g_p,
                                    "host_id": str(item.get("host_id") or "r0_promoted"),
                                    "strategy": str(item.get("strategy") or "r0_deepseek_promoted"),
                                    "bucket": "exploration",
                                })
                        except Exception:
                            pass

            n_r0_req = max(0, int(r0_screen_per_round))
            if n_r0_req > 0 and not (store.is_paused() or store.is_draining()):
                t_r0_start = time.monotonic()
                eff_r0_steps = max(8, min(eff_steps, int(r0_screen_steps)))
                eff_r0_eval_n = max(8, min(int(eval_n), int(r0_screen_eval_n)))
                r0_est_s = max(0.5, float(est_job_s) * (float(eff_r0_steps) / max(1.0, float(eff_steps))) * 0.6)
                prior_r0_rows = store.query_experiments(
                    source_version="ever_evo", rung=0, stable_only=False, include_fixtures=False, include_sealed_holdouts=False,
                )
                r0_avoid = set(existing_hashes) | {str(r["canonical_hash"]) for r in prior_r0_rows}
                r0_raw_props = build_evolution_proposals(
                    store, rng, dim=dim, n_proposals=n_r0_req, policy=eff_cfg.campaign,
                    avoid_hashes=r0_avoid, host_offset=(rd - 1) * 7,
                    target_protocol_fingerprint=target_pf,
                )
                r0_batch_jobs: list[dict[str, Any]] = []
                r0_batch_charges: list[dict[str, Any]] = []
                r0_prop_by_jid: dict[str, dict[str, Any]] = {}
                sd0 = int(eff_cfg.default_seeds[0])
                for idx_r0, r0p in enumerate(r0_raw_props):
                    g0: EverEvoGraph = r0p["graph"]
                    jid0 = f"r0_r{rd:03d}_p{idx_r0:03d}_{r0p['strategy']}_s{sd0}"
                    ev_sig0 = compute_eval_contract_sha256(
                        g0.canonical_hash,
                        seed=sd0, steps=eff_r0_steps, batch_size=eff_bs, eval_n=eff_r0_eval_n,
                        split=split, seed_offset=seed_off, arena_mix=eff_cfg.arena_mix,
                    )
                    if store.has_eval_signature(ev_sig0, include_failed=True):
                        continue
                    r0_batch_charges.append({
                        "charge_key": f"job:{jid0}",
                        "bucket": "exploration",
                        "reserved_gpu_s": r0_est_s,
                        "job_id": jid0,
                        "note": f"round {rd} r0_screen {r0p['strategy']}",
                    })
                    r0_batch_jobs.append({
                        "job_id": jid0,
                        "bucket": "exploration",
                        "priority": 35,
                        "eval_contract_sha256": ev_sig0,
                        "allow_duplicate_eval": False,
                        "strategy": r0p["strategy"],
                        "payload": {
                            "exp_id": f"ee:{jid0}",
                            "host_id": r0p["host_id"],
                            "role": f"r0_{r0p['strategy']}",
                            "origin": f"r0_screen_r{rd}:{r0p['strategy']}",
                            "stage": "r0_screen",
                            "gen": rd,
                            "seed": sd0,
                            "steps": eff_r0_steps,
                            "batch_size": eff_bs,
                            "eval_n": eff_r0_eval_n,
                            "split": split,
                            "arena_mix": eff_cfg.arena_mix,
                            "seed_offset": seed_off,
                            "graph": g0.to_dict(),
                        },
                    })
                    r0_prop_by_jid[jid0] = r0p

                r0_act_c, r0_act_j = _fit_affordable_round_batch(store, eff_budget, r0_batch_charges, r0_batch_jobs)
                if r0_act_j:
                    r0_enq_ids: list[str] = []
                    try:
                        with store.tx() as conn:
                            store.reserve_budget_batch(r0_act_c, budget_policy=eff_budget, _conn=conn)
                            for bj0 in r0_act_j:
                                if store.enqueue_job(
                                    job_id=bj0["job_id"], kind="r0_screen", bucket=bj0["bucket"],
                                    batch_id=f"r0_r{rd:03d}", priority=bj0["priority"],
                                    estimated_gpu_s=r0_est_s,
                                    eval_contract_sha256=bj0["eval_contract_sha256"],
                                    allow_duplicate_eval=False,
                                    payload=bj0["payload"], _conn=conn,
                                ):
                                    r0_enq_ids.append(bj0["job_id"])
                    except RuntimeError:
                        r0_enq_ids = []

                    if r0_enq_ids:
                        pool.drain_pending(kinds=("r0_screen",))
                        if store.is_paused() or store.is_draining():
                            break
                        r0_done_jobs = store.list_jobs(batch_id=f"r0_r{rd:03d}")
                        r0_cands_for_ai: list[dict[str, Any]] = []
                        r0_by_cid: dict[str, tuple[dict[str, Any], float]] = {}
                        for rj in r0_done_jobs:
                            if rj["status"] != "completed" or not isinstance(rj.get("result"), dict):
                                continue
                            rr = rj["result"]
                            if not rr.get("stable"):
                                continue
                            rm = rr.get("metrics") or {}
                            rc = rr.get("cost") or {}
                            r_ws = rm.get("world_swap_probe") or {}
                            r_rt = rm.get("reg_telemetry") or {}
                            cid0 = str(rj["job_id"])
                            sw0 = float(r_ws.get("both_correct_frac", 0.0) or 0.0)
                            fl0 = float(rm.get("final_loss", 9.9) or 9.9)
                            sl0 = float(rm.get("loss_slope", 0.0) or 0.0)
                            cand_item = {
                                "candidate_id": cid0,
                                "exp_id": str(rr.get("exp_id") or f"ee:{cid0}"),
                                "canonical_hash": str(rr.get("canonical_hash") or ""),
                                "origin": str((rj.get("payload") or {}).get("origin") or "r0_screen"),
                                "final_loss": round(fl0, 4),
                                "loss_slope": round(sl0, 4),
                                "swap_both": round(sw0, 4),
                                "bytes_read_per_tok": r_rt.get("bytes_read_per_tok"),
                                "parameters": int(rc.get("parameters", 0) or 0),
                                "state_floats": int(rc.get("total_state_floats", 0) or 0),
                                "genome": (rj.get("payload") or {}).get("graph") or {},
                            }
                            rank_sc = sw0 * 2.0 + max(0.0, sl0) * 0.25 - fl0 * 0.15
                            r0_cands_for_ai.append(cand_item)
                            if cid0 in r0_prop_by_jid:
                                r0_by_cid[cid0] = (r0_prop_by_jid[cid0], rank_sc)

                        r0_cands_for_ai.sort(
                            key=lambda x: r0_by_cid.get(x["candidate_id"], ({}, -999.0))[1], reverse=True
                        )
                        max_prom = max(0, min(int(r0_max_promote_per_round), max(1, eff_n_props_rd // 3)))
                        if eff_pipeline_r0 and max_prom > 0 and r0_cands_for_ai:
                            # Defer DeepSeek R0 promotion to background thread DURING Round rd's R2 GPU wave (0s GPU wait!)
                            bg_r0_promoter_payload = {
                                "round": int(rd),
                                "enqueued": len(r0_enq_ids),
                                "r0_cands_for_ai": r0_cands_for_ai,
                                "r0_by_cid": r0_by_cid,
                                "max_prom": max_prom,
                                "t_r0_start": t_r0_start,
                            }
                        else:
                            prom_ids: list[str] = []
                            ai_prom_res: dict[str, Any] = {"status": "skipped", "promote_ids": [], "tokens": 0}
                            if max_prom > 0 and r0_cands_for_ai:
                                try:
                                    ai_prom_res = run_r0_scout_promoter(
                                        _make_researcher_client(),
                                        r0_cands_for_ai[:12],
                                        max_promote=max_prom,
                                        timeout_seconds=float(eff_cfg.researcher.scout_timeout_seconds),
                                    )
                                    prom_ids = [pid for pid in (ai_prom_res.get("promote_ids") or []) if pid in r0_by_cid]
                                except Exception as exc_p:
                                    ai_prom_res = {"status": "deferred", "promote_ids": [], "error": str(exc_p)[:160], "tokens": 0}
                                if not prom_ids and r0_cands_for_ai:
                                    for cc0 in r0_cands_for_ai:
                                        if cc0["candidate_id"] in r0_by_cid:
                                            prom_ids.append(cc0["candidate_id"])
                                        if len(prom_ids) >= min(1, max_prom):
                                            break
                            for pid in prom_ids[:max_prom]:
                                base_p = r0_by_cid[pid][0]
                                g_prom: EverEvoGraph = base_p["graph"]
                                if g_prom.canonical_hash in existing_hashes:
                                    continue
                                existing_hashes.add(g_prom.canonical_hash)
                                r0_promoted_props.append({
                                    **base_p,
                                    "strategy": "r0_deepseek_promoted" if pid in (ai_prom_res.get("promote_ids") or []) else "r0_top_promoted",
                                    "bucket": "exploration",
                                })
                            store.set_kv("last_r0_funnel_status", {
                                "round": int(rd),
                                "enqueued": len(r0_enq_ids),
                                "stable": len(r0_cands_for_ai),
                                "promoted_ids": prom_ids[:max_prom],
                                "n_promoted": len(r0_promoted_props),
                                "promoter_status": str(ai_prom_res.get("status") or ""),
                                "promoter_tokens": int(ai_prom_res.get("tokens", 0) or 0),
                                "elapsed_s": round(time.monotonic() - t_r0_start, 2),
                            })

            # 3b) Bounded Async DeepSeek Masked Oddball Mutator Slots (<= slots_per_wave * waves, capped < 20% of props!)
            ds_mut_props: list[dict[str, Any]] = []
            if bool(enable_deepseek_mutator):
                max_ds_slots = max(1, min(int(deepseek_mutator_slots_per_wave) * eff_waves_per_round, max(1, eff_n_props_rd // 4)))
                with mut_lock:
                    q_mut = list(store.get_kv("deepseek_mutator_queue", []) or [])
                    keep_q = []
                    for item in q_mut:
                        if len(ds_mut_props) < max_ds_slots:
                            try:
                                gm = EverEvoGraph.from_dict(item["graph"])
                                if gm.canonical_hash not in existing_hashes:
                                    existing_hashes.add(gm.canonical_hash)
                                    ds_mut_props.append({
                                        "graph": gm,
                                        "host_id": str(item.get("host_id") or "deepseek_mutator"),
                                        "strategy": "deepseek_mutator",
                                        "bucket": "exploration",
                                    })
                                    continue
                            except Exception:
                                continue
                        keep_q.append(item)
                    if len(keep_q) != len(q_mut):
                        store.set_kv("deepseek_mutator_queue", keep_q)

            # Bounded Alien Scout Stepping-Stone Slot (at most 1 slot when eff_n_props_rd >= 6, strictly non-conventional!)
            scout_ss_prop: dict[str, Any] | None = None
            if use_scout and eff_n_props_rd >= 6:
                scout_ss_prop = build_scout_stepping_stone_proposal(
                    store,
                    archive,
                    rng,
                    dim=dim,
                    policy=eff_cfg.campaign,
                    avoid_hashes=existing_hashes,
                    host_offset=(rd - 1),
                )
                if scout_ss_prop is not None:
                    existing_hashes.add(scout_ss_prop["graph"].canonical_hash)

            n_reserved_special = len(r0_promoted_props) + len(ds_mut_props) + (1 if scout_ss_prop is not None else 0)
            n_unbiased_props = max(1, eff_n_props_rd - n_reserved_special)

            # 3c) Optional M7 Surrogate Overpropose-and-Filter (3x-4x CPU candidate pool -> 0.24s M7 score -> top 1x!)
            #     Strictly preserves independent shuffled_prior_ctrl, R0 promotions, DeepSeek mutator, Scout & confirmations.
            surr_used_this_round = False
            if bool(enable_surrogate) and n_unbiased_props >= 4:
                try:
                    if surr_model is None or (rd - surr_last_retrain_rd) >= eff_surr_retrain_every:
                        r2_ds, _, r0_ds = load_ever_evo_surrogate_dataset_v2(
                            store.db_path, dim=dim, exclude_invalid_graph=True, include_r0=True
                        )
                        if len(r2_ds) >= eff_surr_min_archs:
                            cand_m = SurrogateEnsembleV2(
                                n_gnn=2,
                                n_graphormer=2,
                                hidden=96 if len(r2_ds) >= 60 else 48,
                                device_str=eff_surr_dev,
                                seed=int(base_seed) + rd * 13,
                            )
                            fit_info = cand_m.fit(
                                r2_ds,
                                r0_records=(r0_ds if r0_ds else None),
                                epochs=eff_surr_epochs,
                            )
                            surr_model = cand_m
                            surr_last_retrain_rd = rd
                            store.set_kv("last_surrogate_train_info", {
                                **fit_info,
                                "trained_at_round": int(rd),
                            })
                        else:
                            store.set_kv("last_surrogate_status", {
                                "status": "warming_up",
                                "round": int(rd),
                                "available_r2": len(r2_ds),
                                "min_required_r2": eff_surr_min_archs,
                            })

                    if surr_model is not None:
                        target_pool_n = max(n_unbiased_props * eff_surr_factor, n_unbiased_props + 8)
                        pool_props: list[dict[str, Any]] = []
                        pool_avoid = set(existing_hashes)
                        preserved_ctrl_props: list[dict[str, Any]] = []
                        for _attempt_over in range(eff_surr_factor + 1):
                            if len(pool_props) >= target_pool_n:
                                break
                            want_chunk = min(target_pool_n - len(pool_props), max(n_unbiased_props, 16))
                            chunk_p = build_evolution_proposals(
                                store, rng, dim=dim, n_proposals=want_chunk, policy=eff_cfg.campaign,
                                avoid_hashes=pool_avoid, host_offset=(rd - 1) + _attempt_over * 11,
                                target_protocol_fingerprint=target_pf,
                            )
                            if not chunk_p:
                                break
                            for cp in chunk_p:
                                ch_p = cp["graph"].canonical_hash
                                if ch_p in pool_avoid:
                                    continue
                                pool_avoid.add(ch_p)
                                if cp.get("strategy") == "shuffled_prior_ctrl" and not preserved_ctrl_props:
                                    preserved_ctrl_props.append(cp)
                                else:
                                    pool_props.append(cp)

                        k_filter = max(1, n_unbiased_props - len(preserved_ctrl_props))
                        if len(pool_props) > k_filter:
                            t_sc0 = time.monotonic()
                            feats_v2 = [featurize_graph_for_surrogate_v2(cp["graph"]) for cp in pool_props]
                            preds_v2 = surr_model.predict(feats_v2)
                            sel_v2 = select_surrogate_batch_v2(
                                preds_v2,
                                k_select=k_filter,
                                blowup_skip_prob_thresh=float(surrogate_blowup_thresh),
                                seed=int(base_seed) + rd * 31,
                            )
                            score_ms = round((time.monotonic() - t_sc0) * 1000.0, 1)
                            # Release GPU VRAM cleanly before persistent wave daemons start!
                            surr_model.to_cpu()

                            chosen_props: list[dict[str, Any]] = list(preserved_ctrl_props)
                            for si in sel_v2["selected_indices"]:
                                cp = dict(pool_props[si])
                                pr = preds_v2[si]
                                cp["surrogate_meta"] = {
                                    "bucket": str(sel_v2["selection_tags"].get(si, "surrogate_ucb")),
                                    "pred_q": float(pr["mu"]["q"]),
                                    "pred_h2": float(pr["mu"]["h2cf"]),
                                    "pred_swap": float(pr["mu"]["swap"]),
                                    "p_stable": float(pr["p_stable_mu"]),
                                    "p_grok_h2": float(pr["p_grok_h2"]),
                                    "q85_q": float(pr["q85"]["q"]),
                                    "unc": float(pr["uncertainty_score"]),
                                }
                                chosen_props.append(cp)
                            props = chosen_props
                            surr_used_this_round = True
                            surr_tot_pools += 1
                            surr_tot_blowups_skp += int(sel_v2.get("predicted_blowups_skipped", 0))
                            tr_inf = dict(store.get_kv("last_surrogate_train_info", {}) or {})
                            store.set_kv("last_surrogate_status", {
                                "status": "active",
                                "round": int(rd),
                                "model_kind": str(tr_inf.get("model_kind") or "M7_2xGatedGNN+2xGraphormer_R0MT"),
                                "trained_r2": int(tr_inf.get("n_records", 0) or 0),
                                "trained_r0": int(tr_inf.get("n_r0_records", 0) or 0),
                                "trained_at_round": int(tr_inf.get("trained_at_round", rd) or rd),
                                "fit_seconds": float(tr_inf.get("fit_seconds", 0.0) or 0.0),
                                "pool_size": int(sel_v2["pool_size"]),
                                "selected_n": len(sel_v2["selected_indices"]),
                                "skipped_n": len(sel_v2["skipped_indices"]),
                                "predicted_blowups_skipped": int(sel_v2["predicted_blowups_skipped"]),
                                "cumulative_blowups_skipped": int(surr_tot_blowups_skp),
                                "cumulative_pools_filtered": int(surr_tot_pools),
                                "mean_pred_q_kept": float(sel_v2["mean_pred_q_kept"]),
                                "mean_pred_q_skipped": float(sel_v2["mean_pred_q_skipped"]),
                                "score_ms": score_ms,
                                "bucket_counts": {k: len(v) for k, v in sel_v2["buckets"].items()},
                            })
                        else:
                            props = preserved_ctrl_props + pool_props
                            surr_used_this_round = True
                except Exception as exc_s:
                    store.set_kv("last_surrogate_status", {
                        "status": "error_fallback",
                        "round": int(rd),
                        "error": f"{type(exc_s).__name__}: {str(exc_s)[:180]}",
                    })
                    surr_used_this_round = False

            if not surr_used_this_round:
                props = build_evolution_proposals(
                    store, rng, dim=dim, n_proposals=n_unbiased_props, policy=eff_cfg.campaign,
                    avoid_hashes=existing_hashes, host_offset=(rd - 1),
                    target_protocol_fingerprint=target_pf,
                )
            if r0_promoted_props:
                props.extend(r0_promoted_props)
            if ds_mut_props:
                props.extend(ds_mut_props)
            if scout_ss_prop is not None:
                props.append(scout_ss_prop)

            # Build candidate round batch
            batch_jobs: list[dict[str, Any]] = []
            batch_charges: list[dict[str, Any]] = []
            surr_pred_index_updates: dict[str, dict[str, Any]] = {}

            for idx_p, prop in enumerate(props):
                g: EverEvoGraph = prop["graph"]
                sd = int(eff_cfg.default_seeds[0])
                jid = f"exp_r{rd:03d}_p{idx_p:02d}_{prop['strategy']}_s{sd}"
                ev_sig = compute_eval_contract_sha256(
                    g.canonical_hash,
                    seed=sd, steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                    split=split, seed_offset=seed_off, arena_mix=eff_cfg.arena_mix,
                )
                if store.has_eval_signature(ev_sig, include_failed=True):
                    continue
                bucket = str(prop.get("bucket", "exploration"))
                batch_charges.append({
                    "charge_key": f"job:{jid}",
                    "bucket": bucket,
                    "reserved_gpu_s": est_job_s,
                    "job_id": jid,
                    "note": f"round {rd} {prop['strategy']}",
                })
                j_payload: dict[str, Any] = {
                    "exp_id": f"ee:{jid}",
                    "host_id": prop["host_id"],
                    "role": prop["strategy"],
                    "origin": f"campaign_r{rd}:{prop['strategy']}",
                    "stage": "evolution",
                    "gen": rd,
                    "seed": sd,
                    "steps": eff_steps,
                    "batch_size": eff_bs,
                    "eval_n": eval_n,
                    "split": split,
                    "arena_mix": eff_cfg.arena_mix,
                    "seed_offset": seed_off,
                    "save_checkpoint": bool(want_ckpt and idx_p == 0),
                    "graph": g.to_dict(),
                }
                if isinstance(prop.get("surrogate_meta"), dict):
                    j_payload["surrogate_meta"] = dict(prop["surrogate_meta"])
                    surr_pred_index_updates[f"ee:{jid}"] = dict(prop["surrogate_meta"])
                batch_jobs.append({
                    "job_id": jid,
                    "bucket": bucket,
                    "priority": 40 if bucket == "exploration" else 50,
                    "eval_contract_sha256": ev_sig,
                    "allow_duplicate_eval": False,
                    "strategy": prop["strategy"],
                    "payload": j_payload,
                })

            if surr_pred_index_updates:
                prev_idx = dict(store.get_kv("surrogate_predictions_index", {}) or {})
                prev_idx.update(surr_pred_index_updates)
                # Keep most recent 2,500 entries so kv_state stays tiny and fast
                if len(prev_idx) > 2500:
                    keep_keys = list(prev_idx.keys())[-2500:]
                    prev_idx = {k: prev_idx[k] for k in keep_keys}
                store.set_kv("surrogate_predictions_index", prev_idx)

            batch_charges.extend(confirm_charges)
            batch_jobs.extend(confirm_jobs)

            # Select affordable subset within rolling budget (preserving >=15% exploration floor & 10% AI review room!)
            active_charges, active_jobs = _fit_affordable_round_batch(store, eff_budget, batch_charges, batch_jobs)
            if not active_jobs:
                # Search budget exhausted in this window; if AI review room remains and new evals exist, run final review before exit!
                if enable_ai_review and _should_trigger_review(store, eff_cfg, force=False):
                    bstat = store.budget_window_status(eff_budget, concurrency_per_gpu=eff_cfg.hardware.concurrent_jobs_per_gpu)
                    if float(bstat["ai_remaining_lane_seconds"]) >= est_job_s * len(eff_cfg.default_seeds) * 2:
                        fin_plan, fin_pkt = _plan_round_review(rd)
                        if fin_plan["triggered"] and fin_pkt is not None:
                            cli_fin = _make_researcher_client()
                            model_lbl = getattr(cli_fin, "model_id", None) or getattr(eff_cfg.researcher, "model_id", None) or "local_deepseek"
                            store.create_or_get_cycle(
                                cycle_id=str(fin_plan["cycle_id"]),
                                idempotency_key=f"{eff_cfg.journal_mode}:{fin_plan['cycle_id']}",
                                cycle_index=int(fin_plan["cycle_index"]),
                                model_id=str(model_lbl),
                                prompt_version=NEURAL_MECHANIC_PROMPT_VERSION,
                                evidence_snapshot=fin_pkt,
                            )
                            run_research_cycle(
                                store, eff_cfg, cli_fin, cycle_index=int(fin_plan["cycle_index"]), source_version="auto",
                                steps=eff_steps, batch_size=eff_bs, eval_n=eval_n, seeds=eff_cfg.default_seeds,
                                target_dim=dim, split=split, device_str=device_str, include_exposure=False,
                                allow_simulated_devices=allow_simulated_devices,
                            )
                            bs_after = store.budget_summary(window_seconds=eff_budget.budget_window_seconds)
                            c_fin = store.count_experiments(include_fixtures=False, include_sealed=False)
                            store.set_kv("review_state", {
                                "last_review_eval_count": max(0, int(c_fin.get("total", 0)) - int(c_fin.get("ever_evo_r0", 0))),
                                "last_review_epoch": time.time(),
                                "last_review_committed_s": sum(float(v["committed_gpu_s"]) for v in bs_after.values()),
                                "last_serviced_cycle_id": str(fin_plan["cycle_id"]),
                            })
                break

            # Plan this round's review decision (triggered + cycle_id + frozen snapshot OR preserved no-review!) BEFORE atomic commit!
            round_review_plan, round_review_pkt = _plan_round_review(rd)
            client_rev: ScriptedResearcherClient | LiveDeepSeekClient | None = (
                _make_researcher_client() if round_review_plan["triggered"] else None
            )

            # Prepare atomic round commit: charges + jobs + optional queued review cycle + review_plan + counts + RNG + manifest!
            src_counts = dict(store.get_kv("proposal_source_counts", {}) or {})
            next_src_counts = dict(src_counts)
            funded_confirm_cursors: list[int] = []
            for bj in active_jobs:
                st_k = str(bj["strategy"])
                next_src_counts[st_k] = int(next_src_counts.get(st_k, 0)) + 1
                if st_k == "multiseed_confirmation" and "next_confirm_cursor" in bj:
                    funded_confirm_cursors.append(int(bj["next_confirm_cursor"]))
            next_confirm_cursor = funded_confirm_cursors[-1] if funded_confirm_cursors else None
            next_rng_blob = {"seed": base_seed, "next_round": rd + 1, "py_state": _serialize_rng_state(rng)}
            round_manifest = {
                "round": rd,
                "protocol_fingerprint": target_pf,
                "job_ids": [bj["job_id"] for bj in active_jobs],
                "canonical_hashes": [bj["payload"]["graph"]["canonical_hash"] for bj in active_jobs],
                "review_plan": round_review_plan,
                "confirm_niche_cursor_after": next_confirm_cursor if next_confirm_cursor is not None else confirm_cursor,
            }

            enqueued_ids: list[str] = []
            try:
                with store.tx() as conn:
                    store.reserve_budget_batch(active_charges, budget_policy=eff_budget, _conn=conn)
                    for bj in active_jobs:
                        if store.enqueue_job(
                            job_id=bj["job_id"], kind="train_eval", bucket=bj["bucket"],
                            batch_id=f"explore_r{rd:03d}", priority=bj["priority"],
                            estimated_gpu_s=est_job_s,
                            eval_contract_sha256=bj["eval_contract_sha256"],
                            allow_duplicate_eval=bj["allow_duplicate_eval"],
                            payload=bj["payload"], _conn=conn,
                        ):
                            enqueued_ids.append(bj["job_id"])
                    if round_review_plan["triggered"] and round_review_pkt is not None:
                        model_lbl = getattr(client_rev, "model_id", None) or getattr(eff_cfg.researcher, "model_id", None) or "local_deepseek"
                        store.create_or_get_cycle(
                            cycle_id=str(round_review_plan["cycle_id"]),
                            idempotency_key=f"{eff_cfg.journal_mode}:{round_review_plan['cycle_id']}",
                            cycle_index=int(round_review_plan["cycle_index"]),
                            model_id=str(model_lbl),
                            prompt_version=NEURAL_MECHANIC_PROMPT_VERSION,
                            evidence_snapshot=round_review_pkt,
                            _conn=conn,
                        )
                    if next_confirm_cursor is not None:
                        store.set_kv("confirm_niche_cursor", int(next_confirm_cursor), _conn=conn)
                    store.set_kv(f"round_review_plan_r{rd:03d}", round_review_plan, _conn=conn)
                    store.set_kv("proposal_source_counts", next_src_counts, _conn=conn)
                    store.set_kv("rng_state", next_rng_blob, _conn=conn)
                    store.save_snapshot(f"round_manifest_r{rd:03d}", "round_manifest", round_manifest, _conn=conn)
            except RuntimeError:
                break

            # 4) Execute jobs asynchronously across ALL device workers AND run frozen-snapshot AI Stage 1
            #    (+ optional non-blocking Alien Mechanism Scout & Post-Mortem on free local GPUs 0-3!) concurrently!
            want_bg_scout = bool(use_scout and archive.get("n_measured_archs", 0) >= 3)
            want_bg_pm = bool(use_postmortem)
            want_bg_rev = bool(round_review_plan["triggered"] and client_rev is not None)
            want_bg_r0_prom = bg_r0_promoter_payload is not None

            def _run_local_llm_background_tasks() -> None:
                bg_cli = client_rev if client_rev is not None else _make_researcher_client()
                if want_bg_r0_prom and bg_r0_promoter_payload is not None:
                    try:
                        pl_r0 = bg_r0_promoter_payload
                        cands_r0 = pl_r0["r0_cands_for_ai"]
                        by_cid_r0 = pl_r0["r0_by_cid"]
                        max_p0 = int(pl_r0["max_prom"])
                        ai_p_res: dict[str, Any] = {"status": "skipped", "promote_ids": [], "tokens": 0}
                        p_ids: list[str] = []
                        try:
                            ai_p_res = run_r0_scout_promoter(
                                bg_cli, cands_r0[:12], max_promote=max_p0,
                                timeout_seconds=float(eff_cfg.researcher.scout_timeout_seconds),
                            )
                            p_ids = [pid for pid in (ai_p_res.get("promote_ids") or []) if pid in by_cid_r0]
                        except Exception as exc_pr:
                            ai_p_res = {"status": "deferred", "promote_ids": [], "error": str(exc_pr)[:160], "tokens": 0}
                        if not p_ids and cands_r0:
                            for cc0 in cands_r0:
                                if cc0["candidate_id"] in by_cid_r0:
                                    p_ids.append(cc0["candidate_id"])
                                if len(p_ids) >= min(1, max_p0):
                                    break
                        next_prom_list = []
                        for pid in p_ids[:max_p0]:
                            bp0 = by_cid_r0[pid][0]
                            next_prom_list.append({
                                "graph": bp0["graph"].to_dict(),
                                "host_id": str(bp0.get("host_id") or "r0_promoted"),
                                "strategy": "r0_deepseek_promoted" if pid in (ai_p_res.get("promote_ids") or []) else "r0_top_promoted",
                            })
                        store.set_kv("pending_r0_promoted_graphs", next_prom_list)
                        store.set_kv("last_r0_funnel_status", {
                            "round": int(pl_r0["round"]),
                            "enqueued": int(pl_r0["enqueued"]),
                            "stable": len(cands_r0),
                            "promoted_ids": p_ids[:max_p0],
                            "n_promoted": len(next_prom_list),
                            "promoter_status": str(ai_p_res.get("status") or ""),
                            "promoter_tokens": int(ai_p_res.get("tokens", 0) or 0),
                            "pipelined": True,
                            "elapsed_s": round(time.monotonic() - float(pl_r0["t_r0_start"]), 2),
                        })
                    except Exception:
                        pass
                if want_bg_scout:
                    try:
                        sc_res = run_alien_mechanism_scout(
                            store,
                            bg_cli,
                            round_num=max(1, rd - 1),
                            max_bookmarks=int(eff_cfg.researcher.scout_max_bookmarks_per_round),
                            dim=dim,
                            policy=eff_cfg.campaign,
                            timeout_seconds=float(eff_cfg.researcher.scout_timeout_seconds),
                        )
                        store.set_kv("last_alien_scout_status", {**sc_res, "ran_during_round": rd})
                    except Exception:
                        pass
                if want_bg_pm:
                    try:
                        done_cycs = [c for c in store.list_cycles() if c["status"] == "completed"]
                        recorded_lids = {ls["lesson_id"] for ls in store.list_research_lessons(limit=200)}
                        for dc in done_cycs:
                            if f"lesson_{dc['cycle_id']}" not in recorded_lids:
                                run_experiment_postmortem(
                                    store, bg_cli, dc["cycle_id"],
                                    timeout_seconds=float(eff_cfg.researcher.scout_timeout_seconds),
                                )
                                break  # At most 1 post-mortem per round to stay crisp
                    except Exception:
                        pass
                if want_bg_rev:
                    run_research_cycle(
                        store, eff_cfg, bg_cli,
                        cycle_index=int(round_review_plan["cycle_index"]), source_version="auto",
                        steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                        seeds=eff_cfg.default_seeds, target_dim=dim, split=split,
                        device_str=device_str, include_exposure=False,
                        stop_after_stage="critiqued",
                        allow_simulated_devices=allow_simulated_devices,
                    )

            if want_bg_rev or want_bg_scout or want_bg_pm or want_bg_r0_prom:
                with ThreadPoolExecutor(max_workers=1) as rev_ex:
                    rev_fut = rev_ex.submit(_run_local_llm_background_tasks)
                    pool_res = pool.drain_pending(kinds=("train_eval",))
                    _ = rev_fut.result()
            else:
                pool_res = pool.drain_pending(kinds=("train_eval",))

            # 5) Reconcile terminal status of ALL enqueued jobs in this round before completing review or advancing watermark!
            rd_jobs = store.list_jobs(batch_id=f"explore_r{rd:03d}")
            rd_by_id = {j["job_id"]: j for j in rd_jobs}
            nonterminal_ids = [
                jid for jid in enqueued_ids
                if jid not in rd_by_id or rd_by_id[jid]["status"] not in ("completed", "failed", "cancelled")
            ]
            if nonterminal_ids:
                if store.is_paused() or store.is_draining():
                    blocked_round = rd
                    unreconciled_jobs_info = [
                        {
                            "job_id": jid,
                            "status": rd_by_id[jid]["status"] if jid in rd_by_id else "missing",
                            "worker_id": rd_by_id[jid]["worker_id"] if jid in rd_by_id else "",
                            "lease_expires_epoch": rd_by_id[jid]["lease_expires_epoch"] if jid in rd_by_id else 0.0,
                        }
                        for jid in nonterminal_ids
                    ]
                    break
                raise RuntimeError(
                    f"Round {rd} batch reconciliation failed: {len(nonterminal_ids)}/{len(enqueued_ids)} jobs remained nonterminal "
                    f"({nonterminal_ids[:4]}); worker_failures={pool_res.get('worker_failures', [])}"
                )

            # 5b) Finalize any packed AI trials whose 4 matched jobs just completed inside this wave!
            if bool(pack_ai_trials):
                _finalize_completed_ai_cycles(rd)

            # 6) Optional checkpoint-based solo finalist re-timing (`c=1`, budgeted & settled in ledger!)
            solo_retimed_ids = _enqueue_and_run_solo_retime(rd, rd_jobs)

            # 7) Complete (or consume) this round's exact review plan + atomically commit review_state & watermark!
            ai_cycle_status = _service_and_commit_round_watermark(rd, round_review_plan, client_override=client_rev)

            completed_rounds.append({
                "round": rd,
                "enqueued": len(enqueued_ids),
                "completed_jobs": sum(1 for jid in enqueued_ids if jid in rd_by_id and rd_by_id[jid]["status"] == "completed"),
                "failed_jobs": sum(1 for jid in enqueued_ids if jid in rd_by_id and rd_by_id[jid]["status"] == "failed"),
                "worker_slots": len(pool.slots),
                "pool_mode": pool_res.get("mode", "none"),
                "worker_failures": list(pool_res.get("worker_failures") or []),
                "ai_cycle_status": ai_cycle_status,
                "solo_retimed": solo_retimed_ids,
            })
            rd += 1
            rounds_run += 1

        # On finite bounded runs with `pack_ai_trials=True`, flush any remaining packed AI trial cleanly before exiting!
        if bool(pack_ai_trials) and (not unbounded) and (not (store.is_paused() or store.is_draining())):
            rem_ai = [
                c for c in store.list_nonterminal_cycles()
                if c["status"] == "running_trial"
            ]
            if rem_ai:
                pool.drain_pending(kinds=("train_eval",))
                _finalize_completed_ai_cycles(max(1, rd - 1))

    finally:
        mut_stop_ev.set()
        if mut_thread is not None:
            mut_thread.join(timeout=5.0)
        pool.close()

    journal_txt = render_research_journal(store)
    eff_cfg.journal_path().write_text(journal_txt, encoding="utf-8")
    return {
        "search_only_run": not bool(enable_ai_review),
        "discovery_eval_contract": bound_contract,
        "last_reconciled_round": int(store.get_kv("last_reconciled_round", 0) or 0),
        "blocked_on_unreconciled_round": blocked_round,
        "unreconciled_jobs": unreconciled_jobs_info,
        "rounds_completed": completed_rounds,
        "worker_slots": [
            {"worker_id": s.worker_id, "device": s.device_str, "physical_gpu_slot": s.physical_gpu_slot}
            for s in pool.slots
        ],
        "proposal_source_counts": store.get_kv("proposal_source_counts", {}),
        "device_timeline": build_device_timeline(store),
        "queue": store.queue_summary(),
        "budget": store.budget_summary(),
        "budget_window": store.budget_window_status(eff_budget, concurrency_per_gpu=eff_cfg.hardware.concurrent_jobs_per_gpu),
        "solo_timings": store.get_kv("solo_timings", {}),
        "paused": store.is_paused(),
        "draining": store.is_draining(),
    }
