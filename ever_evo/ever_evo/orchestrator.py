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
import json
from pathlib import Path
import random
import time
from typing import Any

from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    BudgetPolicy,
    EverEvoConfig,
    PromotionPolicy,
    ResearcherConfig,
    allocate_ever_evo_seed_offset,
    canonical_sha256,
    validate_derived_seeds_disjoint,
)
from ever_evo.db import EverEvoStore, utc_now
from ever_evo.evolution import (
    build_evolution_proposals,
    build_measured_population_archive,
    compute_eval_contract_sha256,
    select_multiseed_confirmation_candidates,
)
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
    EndpointUnavailableError,
    LiveDeepSeekClient,
    ResearchToolbox,
    ScriptedResearcherClient,
    validate_research_proposal,
)
from ever_evo.scheduler import MultiDeviceWorkerPool, build_device_timeline


def _serialize_rng_state(rng: random.Random) -> dict[str, Any]:
    ver, internal, gauss = rng.getstate()
    return {"version": int(ver), "internal": list(internal), "gauss": gauss}


def _restore_rng_state(blob: dict[str, Any] | None, fallback_seed: int) -> random.Random:
    rng = random.Random(int(fallback_seed))
    if isinstance(blob, dict) and "internal" in blob:
        rng.setstate((int(blob["version"]), tuple(blob["internal"]), blob.get("gauss")))
    return rng


def seed_initial_library(store: EverEvoStore, *, dim: int = 64) -> list[dict[str, Any]]:
    """Idempotently register the initial NM Labs blueprint library in SQLite."""
    out: list[dict[str, Any]] = []
    for bp in build_seed_blueprint_library(dim=dim):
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
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Gather prior completed matched trial rows on OTHER hosts for multi-host generalization evidence!"""
    extra_hosts: list[str] = []
    extra_cand: list[dict[str, Any]] = []
    extra_ctrl: list[dict[str, Any]] = []
    for c in store.list_cycles():
        if c["cycle_id"] == exclude_cycle_id or c["status"] != "completed":
            continue
        tc = c.get("trial_contract") or {}
        if tc.get("blueprint_canonical_hash") != blueprint_hash:
            continue
        if [int(s) for s in (tc.get("planned_seeds") or [])] != planned_seeds:
            continue
        c_hosts = [h for h in (tc.get("target_hosts") or []) if h != current_target_host]
        if not c_hosts:
            continue
        jobs_p = store.list_jobs(cycle_id=c["cycle_id"])
        cand_p = [j["result"] for j in jobs_p if j["status"] == "completed" and j["payload"].get("role") == "candidate"]
        ctrl_p = [j["result"] for j in jobs_p if j["status"] == "completed" and j["payload"].get("role") == "matched_control"]
        if cand_p and ctrl_p:
            for h in c_hosts:
                if h not in extra_hosts:
                    extra_hosts.append(h)
            extra_cand.extend(cand_p)
            extra_ctrl.extend(ctrl_p)
    return extra_hosts, extra_cand, extra_ctrl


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
    # Stage 1: Two-Pass Local Neural Mechanic (+ Bounded Revision Loop!)
    # ------------------------------------------------------------------
    if cyc["status"] == "queued":
        pkt = cyc["evidence_snapshot"]
        proposal: dict[str, Any] = {}
        critique: dict[str, Any] = {}
        pass_logs: list[dict[str, Any]] = []
        total_tokens = 0
        last_err = ""
        model_used = str(cyc["model_id"])

        for _attempt in range(max(1, cfg.budget.max_ai_retries + 1)):
            try:
                revision_feedback: dict[str, Any] | None = None
                for rev_idx in range(max(0, int(cfg.budget.max_ai_revisions)) + 1):
                    if total_tokens > int(cfg.budget.max_ai_tokens_per_review):
                        raise ValueError(f"token budget exceeded before pass: {total_tokens} > {cfg.budget.max_ai_tokens_per_review}")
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

                    if proposal.get("action") == "abstain":
                        critique = {"verdict": "abstain", "identified_confounders": [], "cheaper_falsification_test": "none"}
                        break

                    # Fresh-context critic pass (zero proposer scratchpad!)
                    critique, u2 = client.chat_json(
                        CRITIC_SYSTEM_PROMPT,
                        {"evidence_packet": pkt, "proposal_to_critique": proposal, "cycle_id": cycle_id, "revision_index": rev_idx},
                    )
                    t2 = int((u2 or {}).get("total_tokens", 0))
                    total_tokens += t2
                    pass_logs.append({"role": "critic", "rev": rev_idx, "usage": u2, "verdict": critique.get("verdict")})

                    if critique.get("verdict") == "revise" and rev_idx < int(cfg.budget.max_ai_revisions):
                        # Only attempt revision if token budget has headroom; otherwise preserve proposal & critique cleanly!
                        if total_tokens >= int(cfg.budget.max_ai_tokens_per_review):
                            break
                        revision_feedback = critique
                        continue
                    break

                tok_cost = {
                    "passes": pass_logs,
                    "total_tokens": total_tokens,
                    "n_passes": len(pass_logs),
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
                    token_cost={"passes": pass_logs, "total_tokens": total_tokens},
                )
                return store.get_cycle(cycle_id)  # type: ignore[return-value]
            except Exception as exc:
                last_err = str(exc)
                if total_tokens > int(cfg.budget.max_ai_tokens_per_review):
                    break
        if last_err:
            store.update_cycle(
                cycle_id,
                status="rejected",
                model_id=model_used,
                proposal=proposal,
                critique=critique,
                validation={"valid": False, "errors": [f"malformed_or_failed_response:{last_err}"]},
                token_cost={"passes": pass_logs, "total_tokens": total_tokens},
            )
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

    if stop_after_stage == "critiqued":
        return cyc

    # ------------------------------------------------------------------
    # Stage 2: Strict Approval + Deterministic Validation + Atomic Budget Reserve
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

        val = validate_research_proposal(
            store,
            proposal,
            campaign_policy=cfg.campaign,
            budget_policy=cfg.budget,
            estimated_trial_gpu_s=est_total_gpu_s,
            token_usage_total=tok_tot,
            target_dim=target_dim,
        )

        # Require EXPLICIT `verdict == "approve"` from Fresh-Context Critic!
        # `"revise"`, `"reject"`, `"abstain"`, or unknown verdicts NEVER proceed to trials!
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

        # Allocate strictly disjoint Ever_Evo seed namespace & validate BEFORE freezing contract!
        world_seed_off = allocate_ever_evo_seed_offset(split, slot_index=cycle_index)
        validate_derived_seeds_disjoint(split, world_seed_off)

        target_host = str(proposal["target_host"])
        host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
        cand_g = EverEvoGraph.from_dict(val["candidate_graph"])

        action = str(proposal["action"])
        if action == "request_ablation":
            bp_id = f"ablation_{proposal.get('ablation_kind', 'ablation')}_{cycle_id}"
            bp_ver = 1
            bp_hash = cand_g.canonical_hash
            ctrl_g = EverEvoGraph.from_dict(val["control_graph"]) if val.get("control_graph") else host_g
            req_ext_ret = str(proposal.get("ablation_kind", "")) != "disable_reads"
        else:
            bp_spec = BlueprintSpec.from_dict(val["blueprint"])
            ctrl_g = build_matched_capacity_control_graph(cand_g, target_host=target_host, dim=target_dim, blueprint=bp_spec)
            bp_id, bp_ver, _ = store.register_blueprint(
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
            )
            bp_hash = bp_spec.canonical_hash
            req_ext_ret = True

        hyp_id = f"hyp_{cycle_id}_{bp_hash[:10]}"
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
        )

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
            "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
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

        # Atomic batch budget reservation + cycle state transition in ONE SQLite transaction!
        try:
            with store.tx() as conn:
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

        # Multi-host generalization accumulation across completed frozen trials for the same blueprint!
        eval_contract = dict(tc)
        all_cand = list(cand_rows)
        all_ctrl = list(ctrl_rows)
        if tc.get("action") != "request_ablation":
            extra_hosts, extra_cand, extra_ctrl = _collect_prior_validated_host_rows(
                store,
                blueprint_hash=str(tc["blueprint_canonical_hash"]),
                exclude_cycle_id=cycle_id,
                current_target_host=str(tc["target_hosts"][0]),
                planned_seeds=[int(s) for s in tc["planned_seeds"]],
            )
            if extra_hosts:
                eval_contract["target_hosts"] = sorted(set(tc["target_hosts"]) | set(extra_hosts))
                # Multi-host contract validates per-host rows cleanly without cross-host hash collision
                eval_contract.pop("candidate_graph", None)
                eval_contract.pop("control_graph", None)
                all_cand.extend(extra_cand)
                all_ctrl.extend(extra_ctrl)

        decision = evaluate_validation_batch(
            contract=eval_contract,
            candidate_rows=all_cand,
            control_rows=all_ctrl,
            policy=cfg.promotion,
        )
        trial_exp_ids = [r["exp_id"] for r in (cand_rows + ctrl_rows) if isinstance(r, dict) and r.get("exp_id")]

        # Idempotent library transition + hypothesis update + cycle completion inside ONE transaction!
        bp_id = str(tc["blueprint_id"])
        bp_ver = int(tc["blueprint_version"])
        new_bp_status = str(decision["recommended_blueprint_status"])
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
                        reason=f"{cycle_id} matched comparison verdict={decision['verdict']}",
                        evidence_ids=trial_exp_ids,
                        extra_spec_updates={"last_trial_decision": decision},
                        _conn=conn,
                    )

            store.upsert_hypothesis(
                hypothesis_id=str(tc["hypothesis_id"]),
                cycle_id=cycle_id,
                canonical_blueprint_hash=str(tc["blueprint_canonical_hash"]),
                title=str(cyc["proposal"]["proposal_name"]),
                status=("validated" if decision["verdict"].startswith("validated") else "dormant"),
                prediction=own_pred,
                outcome=decision,
                _conn=conn,
            )
            decision["library_revision_applied"] = lib_changed
            outcome_summary = {
                "candidate_exp_ids": [r["exp_id"] for r in cand_rows],
                "control_exp_ids": [r["exp_id"] for r in ctrl_rows],
                "n_completed_jobs": len(cand_rows) + len(ctrl_rows),
                "per_host": decision["per_host"],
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
    total_gpu_s = sum(float(v.get("actual_gpu_s", 0.0)) for v in bsum.values())
    ee_exps = store.query_experiments(source_version="ever_evo", include_fixtures=False, include_sealed_holdouts=False)
    n_uniq_ee = len({r["canonical_hash"] for r in ee_exps})
    uniq_per_gpu_hr = (n_uniq_ee / (total_gpu_s / 3600.0)) if total_gpu_s > 1e-6 else 0.0

    lines: list[str] = [
        f"# NM Labs Ever_Evo -- Research Journal ({hdr_lbl})",
        "",
        f"- **Journal Mode:** `{j_mode}` | **Updated (UTC):** `{utc_now()}` | **DB:** `{store.db_path.name}`",
        f"- **Queue Status:** `{store.queue_summary()}` | **Control Flags:** `paused={store.is_paused()}`, `drain={store.is_draining()}`",
        f"- **Experiment Counts (Measured Dev Only, Holdouts & Fixtures Excluded):** `{store.count_experiments(include_fixtures=False, include_sealed=False)}`",
        f"- **Evolutionary Throughput:** unique Ever_Evo graphs=`{n_uniq_ee}`, actual GPU-s=`{total_gpu_s:.2f}`, unique graphs/GPU-hr=`{uniq_per_gpu_hr:.1f}`, proposal sources=`{src_counts}`",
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
    cur_evals = int(store.count_experiments(include_fixtures=False, include_sealed=False).get("total", 0))
    new_evals = max(0, cur_evals - last_evals)
    elapsed_hr = (time.time() - last_epoch) / 3600.0 if last_epoch > 0.0 else 0.0
    if new_evals >= int(cfg.budget.review_trigger_new_evals):
        return True
    if last_epoch > 0.0 and elapsed_hr >= float(cfg.budget.review_trigger_hours) and new_evals > 0:
        return True
    return False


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
    allow_simulated_devices: bool = False,
    use_subprocesses: bool | None = None,
) -> dict[str, Any]:
    """Persistent (`max_rounds=0`) or bounded (`max_rounds>0`) asynchronous multi-GPU campaign.

    Guarantees:
      - Exact RNG state persistence across stop/resume (0 mismatched proposals between `[5]` and `[1, 4]`!).
      - Resumes nonterminal research cycles FIRST before scheduling new ones.
      - Uses genuine measured-parent evolution, unrelated crossover, multi-seed confirmation, persistent
        niches, and deduplication by executable graph + eval contract.
      - Dispatches across ALL configured device/lane workers via `MultiDeviceWorkerPool`.
      - Honors `BudgetPolicy` review triggers (`review_trigger_new_evals`, `review_trigger_hours`),
        AI 10% cap, aggregate window cap, and >=15% independent exploration floor.
      - Runs Neural Mechanic reviews in an independent review worker thread so worker GPUs stay fed!
    """
    cfg.validate_mode_compatibility()
    store.verify_or_bind_config_hash(cfg.immutable_policy_sha256())
    seed_initial_library(store, dim=dim)

    rng_kv = dict(store.get_kv("rng_state", {}) or {})
    round_start = int(rng_kv.get("next_round", 1))
    base_seed = int(rng_kv.get("seed", 42001))
    rng = _restore_rng_state(rng_kv.get("py_state"), fallback_seed=base_seed)

    eff_steps = int(steps if steps is not None else cfg.default_steps)
    eff_bs = int(batch_size if batch_size is not None else cfg.default_batch_size)
    pool = MultiDeviceWorkerPool(
        store,
        cfg,
        device_str=device_str,
        allow_simulated_devices=allow_simulated_devices,
        use_subprocesses=use_subprocesses,
    )
    eff_n_props = int(proposals_per_round) if proposals_per_round is not None else max(4, len(pool.slots))
    prof_key = f"{str(device_str).split(':')[0]}_d{int(dim)}_b{eff_bs}"

    # Initialize review baseline clock if first run
    rs_init = dict(store.get_kv("review_state", {}) or {})
    if float(rs_init.get("last_review_epoch", 0.0)) <= 0.0:
        rs_init["last_review_epoch"] = time.time()
        rs_init.setdefault("last_review_eval_count", int(store.count_experiments().get("total", 0)))
        store.set_kv("review_state", rs_init)

    completed_rounds: list[dict[str, Any]] = []
    rd = round_start
    rounds_run = 0
    unbounded = int(max_rounds) <= 0
    max_cap_rounds = 10_000 if unbounded else int(max_rounds)

    # First: finish any pending/leased jobs from an interrupted prior run before proposing new work!
    if not (store.is_paused() or store.is_draining()):
        pool.drain_pending(kinds=("train_eval",))

    while rounds_run < max_cap_rounds:
        if store.is_paused() or store.is_draining():
            break

        # 1) Resume ANY nonterminal research cycle FIRST!
        if enable_ai_review:
            nonterm = store.list_nonterminal_cycles()
            if nonterm:
                client: ScriptedResearcherClient | LiveDeepSeekClient = (
                    LiveDeepSeekClient(cfg.researcher) if cfg.researcher.mode == "live_local" else ScriptedResearcherClient()
                )
                for ncyc in nonterm:
                    run_research_cycle(
                        store, cfg, client, cycle_index=int(ncyc["cycle_index"]),
                        source_version="auto", steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                        seeds=cfg.default_seeds, target_dim=dim, split=split, device_str=device_str,
                        include_exposure=False, allow_simulated_devices=allow_simulated_devices,
                    )

        # 2) Check for promising 1-seed niche leaders needing comparable multi-seed confirmation!
        archive = build_measured_population_archive(store, policy=cfg.campaign)
        confirm_cands = select_multiseed_confirmation_candidates(archive, target_seeds=cfg.default_seeds, max_promote=1)

        # 3) Generate genuinely evolving proposals (measured parents + crossover + primitive scratch + components)!
        seed_off = allocate_ever_evo_seed_offset(split, slot_index=0)
        validate_derived_seeds_disjoint(split, seed_off)
        est_job_s = store.estimate_job_gpu_seconds(prof_key, eff_steps)

        existing_hashes = {e["canonical_hash"] for e in archive["entries"]}
        props = build_evolution_proposals(
            store, rng, dim=dim, n_proposals=eff_n_props, policy=cfg.campaign,
            avoid_hashes=existing_hashes, host_offset=(rd - 1),
        )

        # Build atomic job & budget batch (evolutionary proposals + multi-seed confirmation!)
        batch_jobs: list[dict[str, Any]] = []
        batch_charges: list[dict[str, Any]] = []
        src_counts = dict(store.get_kv("proposal_source_counts", {}) or {})

        for idx_p, prop in enumerate(props):
            g: EverEvoGraph = prop["graph"]
            sd = int(cfg.default_seeds[0])
            jid = f"exp_r{rd:03d}_p{idx_p:02d}_{prop['strategy']}_s{sd}"
            ev_sig = compute_eval_contract_sha256(
                g.canonical_hash,
                seed=sd, steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                split=split, seed_offset=seed_off, arena_mix=cfg.arena_mix,
            )
            if store.has_eval_signature(ev_sig):
                continue
            bucket = str(prop.get("bucket", "exploration"))
            batch_charges.append({
                "charge_key": f"job:{jid}",
                "bucket": bucket,
                "reserved_gpu_s": est_job_s,
                "job_id": jid,
                "note": f"round {rd} {prop['strategy']}",
            })
            batch_jobs.append({
                "job_id": jid,
                "bucket": bucket,
                "priority": 40 if bucket == "exploration" else 50,
                "eval_contract_sha256": ev_sig,
                "allow_duplicate_eval": False,
                "strategy": prop["strategy"],
                "payload": {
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
                    "seed_offset": seed_off,
                    "graph": g.to_dict(),
                },
            })

        # Add comparable multi-seed confirmation job(s) (explicit replication on missing seed!)
        for c_idx, cc in enumerate(confirm_cands):
            ent = cc["entry"]
            for msd in cc["missing_seeds"][:1]:
                jid = f"cfm_r{rd:03d}_{c_idx}_{ent['canonical_hash'][:8]}_s{msd}"
                ev_sig = compute_eval_contract_sha256(
                    ent["canonical_hash"],
                    seed=int(msd), steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                    split=split, seed_offset=seed_off, arena_mix=cfg.arena_mix,
                )
                if store.has_eval_signature(ev_sig):
                    continue
                batch_charges.append({
                    "charge_key": f"job:{jid}",
                    "bucket": "validation",
                    "reserved_gpu_s": est_job_s,
                    "job_id": jid,
                    "note": f"round {rd} multiseed confirm ({cc['niche']}) seed {msd}",
                })
                batch_jobs.append({
                    "job_id": jid,
                    "bucket": "validation",
                    "priority": 25,
                    "eval_contract_sha256": ev_sig,
                    "allow_duplicate_eval": False,
                    "strategy": "multiseed_confirmation",
                    "payload": {
                        "exp_id": f"ee:{jid}",
                        "host_id": ent["host_id"],
                        "role": "multiseed_confirmation",
                        "origin": f"confirm_r{rd}:{cc['niche']}",
                        "stage": "confirmation",
                        "gen": rd,
                        "seed": int(msd),
                        "steps": eff_steps,
                        "batch_size": eff_bs,
                        "eval_n": eval_n,
                        "split": split,
                        "seed_offset": seed_off,
                        "graph": ent["graph"].to_dict(),
                    },
                })

        # Reserve budget atomically (if non-exploration cap blocks `evolution`/`validation`, fall back to protected `exploration`!)
        enqueued_ids: list[str] = []
        if batch_jobs:
            try:
                with store.tx() as conn:
                    store.reserve_budget_batch(batch_charges, budget_policy=cfg.budget, _conn=conn)
                    for bj in batch_jobs:
                        if store.enqueue_job(
                            job_id=bj["job_id"], kind="train_eval", bucket=bj["bucket"],
                            batch_id=f"explore_r{rd:03d}", priority=bj["priority"],
                            estimated_gpu_s=est_job_s,
                            eval_contract_sha256=bj["eval_contract_sha256"],
                            allow_duplicate_eval=bj["allow_duplicate_eval"],
                            payload=bj["payload"], _conn=conn,
                        ):
                            enqueued_ids.append(bj["job_id"])
                            st_k = str(bj["strategy"])
                            src_counts[st_k] = int(src_counts.get(st_k, 0)) + 1
            except RuntimeError:
                # Try independent exploration jobs alone (protected >=15% floor!)
                exp_pairs = [(ch, bj) for ch, bj in zip(batch_charges, batch_jobs) if bj["bucket"] == "exploration"]
                if not exp_pairs:
                    break
                try:
                    with store.tx() as conn:
                        store.reserve_budget_batch([c for c, _ in exp_pairs], budget_policy=cfg.budget, _conn=conn)
                        for _, bj in exp_pairs:
                            if store.enqueue_job(
                                job_id=bj["job_id"], kind="train_eval", bucket=bj["bucket"],
                                batch_id=f"explore_r{rd:03d}", priority=bj["priority"],
                                estimated_gpu_s=est_job_s,
                                eval_contract_sha256=bj["eval_contract_sha256"],
                                allow_duplicate_eval=bj["allow_duplicate_eval"],
                                payload=bj["payload"], _conn=conn,
                            ):
                                enqueued_ids.append(bj["job_id"])
                                st_k = str(bj["strategy"])
                                src_counts[st_k] = int(src_counts.get(st_k, 0)) + 1
                except RuntimeError:
                    break

        store.set_kv("proposal_source_counts", src_counts)

        # Persist exact RNG state & next_round atomically BEFORE executing jobs so resume is 100% deterministic!
        store.set_kv("rng_state", {"seed": base_seed, "next_round": rd + 1, "py_state": _serialize_rng_state(rng)})

        # 4) Execute jobs asynchronously across ALL device workers AND optionally run Neural Mechanic review concurrently!
        ai_cycle_status = "not_triggered"
        trigger_review = enable_ai_review and _should_trigger_review(store, cfg, force=force_review_every_round)

        if trigger_review:
            client_rev: ScriptedResearcherClient | LiveDeepSeekClient = (
                LiveDeepSeekClient(cfg.researcher) if cfg.researcher.mode == "live_local" else ScriptedResearcherClient()
            )
            next_cidx = store.next_cycle_index()
            # Run independent AI review pass concurrently while GPU workers execute this round's batch!
            with ThreadPoolExecutor(max_workers=1) as rev_ex:
                rev_fut = rev_ex.submit(
                    run_research_cycle,
                    store, cfg, client_rev,
                    cycle_index=next_cidx, source_version="auto",
                    steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                    seeds=cfg.default_seeds, target_dim=dim, split=split,
                    device_str=device_str, include_exposure=False,
                    stop_after_stage="enqueued",
                    allow_simulated_devices=allow_simulated_devices,
                )
                pool_res = pool.drain_pending(kinds=("train_eval",))
                rev_cyc = rev_fut.result()
            ai_cycle_status = str(rev_cyc["status"])
            # Drain any newly enqueued AI trial jobs & finalize if all terminal
            if ai_cycle_status == "running_trial" and not (store.is_paused() or store.is_draining()):
                rev_done = run_research_cycle(
                    store, cfg, client_rev,
                    cycle_index=next_cidx, source_version="auto",
                    steps=eff_steps, batch_size=eff_bs, eval_n=eval_n,
                    seeds=cfg.default_seeds, target_dim=dim, split=split,
                    device_str=device_str, include_exposure=False,
                    allow_simulated_devices=allow_simulated_devices,
                )
                ai_cycle_status = str(rev_done["status"])
            store.set_kv("review_state", {
                "last_review_eval_count": int(store.count_experiments(include_fixtures=False, include_sealed=False).get("total", 0)),
                "last_review_epoch": time.time(),
            })
        else:
            pool_res = pool.drain_pending(kinds=("train_eval",))

        # 5) Optional solo finalist re-timing (c=1 exclusive device slot!)
        if cfg.hardware.retime_finalists_solo:
            pool.drain_solo_retime_jobs()

        completed_rounds.append({
            "round": rd,
            "enqueued": len(enqueued_ids),
            "worker_slots": len(pool.slots),
            "pool_mode": pool_res.get("mode", "none"),
            "ai_cycle_status": ai_cycle_status,
        })
        rd += 1
        rounds_run += 1

    journal_txt = render_research_journal(store)
    cfg.journal_path().write_text(journal_txt, encoding="utf-8")
    return {
        "rounds_completed": completed_rounds,
        "worker_slots": [
            {"worker_id": s.worker_id, "device": s.device_str, "physical_gpu_slot": s.physical_gpu_slot}
            for s in pool.slots
        ],
        "proposal_source_counts": store.get_kv("proposal_source_counts", {}),
        "device_timeline": build_device_timeline(store),
        "queue": store.queue_summary(),
        "budget": store.budget_summary(),
        "paused": store.is_paused(),
        "draining": store.is_draining(),
    }
