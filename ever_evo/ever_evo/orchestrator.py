"""Ever_Evo Research Orchestrator: Crash-Safe Cycles, Offline Demo, Promotion Fixture & Research Journal.

Guarantees:
  - Stopping and resuming between ANY two steps of a research cycle applies the same proposal,
    budget reservation/settlement, completed job result, and library revision AT MOST ONCE.
  - Strictly separates offline plumbing-check journals (`offline_demo`) from live journals (`live`),
    and strictly isolates deterministic promotion fixtures (`is_fixture=True`) from measured evidence.
  - Supports continuous bounded operation mixing independent exploration (>=15% budget protected),
    component composition, random/shuffled controls, and periodic Neural Mechanic reviews (<=10% AI cap).
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

from ever_evo.config import (
    BudgetPolicy,
    CampaignPolicy,
    EverEvoConfig,
    PromotionPolicy,
    ResearcherConfig,
    canonical_sha256,
)
from ever_evo.db import EverEvoStore, utc_now
from ever_evo.executor import (
    EverEvoQueueRunner,
    build_diverse_exploration_proposals,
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


def run_research_cycle(
    store: EverEvoStore,
    cfg: EverEvoConfig,
    client: ScriptedResearcherClient | LiveDeepSeekClient,
    *,
    cycle_index: int,
    source_version: str = "evo8",
    steps: int = 12,
    batch_size: int = 32,
    eval_n: int = 16,
    seeds: tuple[int, ...] = (6101, 6102),
    target_dim: int = 64,
    split: str = "smoke",
    device_str: str = "cpu",
    estimated_job_gpu_s: float = 5.0,
    include_exposure: bool = True,
    stop_after_stage: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute (or cleanly resume!) one complete crash-safe Neural Mechanic research cycle.

    State machine stages:
      `queued` -> `critiqued` -> `validated` -> `running_trial` -> `completed` (or `rejected`).
    Stopping after ANY stage and re-calling with the same `cycle_index` / `idempotency_key`
    resumes cleanly without duplicating proposals, budget charges, job results, or library revisions!
    """
    cycle_id = f"cycle_{cycle_index:03d}"
    idem_key = idempotency_key or f"{cfg.journal_mode}:{cycle_id}"
    toolbox = ResearchToolbox(store)

    # Check if cycle ALREADY exists (resume path!)
    existing_cycle = store.get_cycle(cycle_id)
    if existing_cycle is not None:
        cyc = existing_cycle
    else:
        pkt = toolbox.build_compact_evidence_packet(
            source_version=source_version,
            top_motifs=6,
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
    # Stage 1: Two-Pass Local Neural Mechanic (Proposer -> Fresh-Context Critic)
    # ------------------------------------------------------------------
    if cyc["status"] == "queued":
        pkt = cyc["evidence_snapshot"]
        proposal: dict[str, Any] = {}
        critique: dict[str, Any] = {}
        tok_cost = {"pass1": {}, "pass2": {}, "total_tokens": 0}
        last_err = ""
        for _attempt in range(max(1, cfg.budget.max_ai_retries + 1)):
            try:
                proposal, u1 = client.chat_json(
                    NEURAL_MECHANIC_SYSTEM_PROMPT,
                    {"evidence_packet": pkt, "target_dim": int(target_dim), "cycle_id": cycle_id},
                )
                # Fresh-context critic pass (zero proposer scratchpad!)
                critique, u2 = client.chat_json(
                    CRITIC_SYSTEM_PROMPT,
                    {"evidence_packet": pkt, "proposal_to_critique": proposal, "cycle_id": cycle_id},
                )
                tok_cost = {
                    "pass1": u1,
                    "pass2": u2,
                    "total_tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
                }
                model_used = str(u1.get("model_id") or cyc["model_id"])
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
                # Queue review cleanly & let ordinary evolution continue!
                store.update_cycle(cycle_id, status="queued", validation={"endpoint_deferred": str(exc)})
                return store.get_cycle(cycle_id)  # type: ignore[return-value]
            except Exception as exc:
                last_err = str(exc)
        if last_err:
            store.update_cycle(cycle_id, status="rejected", validation={"valid": False, "errors": [f"malformed_response:{last_err}"]})
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

    if stop_after_stage == "critiqued":
        return cyc

    # ------------------------------------------------------------------
    # Stage 2: Deterministic Validation + Frozen Trial Contract + Budget Reservation
    # ------------------------------------------------------------------
    if cyc["status"] == "critiqued":
        proposal = cyc["proposal"]
        critique = cyc["critique"]
        tok_tot = int((cyc.get("token_cost") or {}).get("total_tokens", 0))

        n_trial_jobs = len(seeds) * 2  # candidate + matched control per seed
        est_total_gpu_s = float(estimated_job_gpu_s) * n_trial_jobs

        val = validate_research_proposal(
            store,
            proposal,
            campaign_policy=cfg.campaign,
            budget_policy=cfg.budget,
            estimated_trial_gpu_s=est_total_gpu_s,
            token_usage_total=tok_tot,
            target_dim=target_dim,
        )

        if critique.get("verdict") in ("reject", "abstain") and val["valid"] and not val.get("abstained"):
            val["valid"] = False
            val["errors"] = list(val.get("errors", [])) + [f"critic_verdict:{critique.get('verdict')}"]

        if not val["valid"] or val.get("abstained"):
            st_final = "completed" if val.get("abstained") else "rejected"
            store.update_cycle(
                cycle_id,
                status=st_final,
                validation=val,
                decision={"verdict": "abstained" if val.get("abstained") else "rejected", "errors": val.get("errors", [])},
            )
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

        bp_spec = BlueprintSpec.from_dict(val["blueprint"])
        target_host = str(proposal["target_host"])
        host_g = make_internal_register_recurrent_host(target_host, dim=target_dim)
        cand_g = EverEvoGraph.from_dict(val["candidate_graph"])
        ctrl_g = build_matched_capacity_control_graph(cand_g, target_host=target_host, dim=target_dim, blueprint=bp_spec)

        # Register proposed blueprint as `experimental` (idempotent; resolves alias hashes to existing identity!)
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

        # Record hypothesis in research memory
        hyp_id = f"hyp_{cycle_id}_{bp_spec.canonical_hash[:10]}"
        store.upsert_hypothesis(
            hypothesis_id=hyp_id,
            cycle_id=cycle_id,
            canonical_blueprint_hash=bp_spec.canonical_hash,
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
            },
            reopen=bool(val.get("reopening_dormant", False)),
        )

        # Freeze pre-declared validation contract BEFORE launching any trial jobs!
        trial_contract = {
            "cycle_id": cycle_id,
            "hypothesis_id": hyp_id,
            "blueprint_id": bp_id,
            "blueprint_version": bp_ver,
            "blueprint_canonical_hash": bp_spec.canonical_hash,
            "target_hosts": [target_host],
            "planned_seeds": [int(s) for s in seeds],
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_n": int(eval_n),
            "split": split,
            "world_seed_offset": 50000 + cycle_index * 1000,
            "graph_diff": _summarize_graph_diff(host_g, cand_g, ctrl_g),
            "candidate_graph": cand_g.to_dict(),
            "control_graph": ctrl_g.to_dict(),
            "promotion_policy": cfg.promotion.to_dict(),
            "estimated_total_gpu_s": est_total_gpu_s,
            "frozen_utc": utc_now(),
        }
        trial_contract["contract_sha256"] = canonical_sha256(trial_contract)

        # Idempotently reserve AI trial budget for ALL candidate + matched control jobs (charging controls!)
        cap_ai = None if cfg.budget.allow_unbounded_budget else cfg.budget.ai_trial_cap_gpu_seconds
        for sd in seeds:
            for role in ("candidate", "matched_control"):
                jid = f"{cycle_id}_{target_host}_{role}_s{sd}"
                store.reserve_budget(
                    charge_key=f"job:{jid}",
                    bucket="ai_trial",
                    reserved_gpu_s=float(estimated_job_gpu_s),
                    cycle_id=cycle_id,
                    job_id=jid,
                    note=f"{cycle_id} {role} on {target_host} seed {sd}",
                    cap_gpu_s=cap_ai,
                )

        store.update_cycle(cycle_id, status="validated", validation=val, trial_contract=trial_contract)
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    if stop_after_stage == "validated":
        return cyc

    # ------------------------------------------------------------------
    # Stage 3: Enqueue Matched Candidate & Control Jobs into Persistent Queue
    # ------------------------------------------------------------------
    if cyc["status"] == "validated":
        tc = cyc["trial_contract"]
        target_host = tc["target_hosts"][0]
        for sd in tc["planned_seeds"]:
            for role, g_key in (("candidate", "candidate_graph"), ("matched_control", "control_graph")):
                jid = f"{cycle_id}_{target_host}_{role}_s{sd}"
                store.enqueue_job(
                    job_id=jid,
                    kind="train_eval",
                    bucket="ai_trial",
                    cycle_id=cycle_id,
                    batch_id=f"batch_{cycle_id}",
                    priority=10,
                    estimated_gpu_s=float(estimated_job_gpu_s),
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
                )
        store.update_cycle(cycle_id, status="running_trial")
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    if stop_after_stage == "enqueued":
        return cyc

    # ------------------------------------------------------------------
    # Stage 4: Execute Pending Queue Jobs (Resumable!) & Apply Final Decision Once
    # ------------------------------------------------------------------
    if cyc["status"] == "running_trial":
        runner = EverEvoQueueRunner(store, cfg, worker_id=f"worker_{cycle_id}")
        runner.drain_all_pending(device_str=device_str)
        if stop_after_stage == "executed":
            return store.get_cycle(cycle_id)  # type: ignore[return-value]

        jobs_c = store.list_jobs(cycle_id=cycle_id)
        cand_rows = [j["result"] for j in jobs_c if j["status"] == "completed" and j["payload"].get("role") == "candidate"]
        ctrl_rows = [j["result"] for j in jobs_c if j["status"] == "completed" and j["payload"].get("role") == "matched_control"]

        tc = cyc["trial_contract"]
        decision = evaluate_validation_batch(
            contract=tc,
            candidate_rows=cand_rows,
            control_rows=ctrl_rows,
            policy=cfg.promotion,
        )
        trial_exp_ids = [r["exp_id"] for r in (cand_rows + ctrl_rows) if isinstance(r, dict) and r.get("exp_id")]

        # Idempotent library status transition (applied AT MOST ONCE via `decision_key`!)
        bp_id = str(tc["blueprint_id"])
        bp_ver = int(tc["blueprint_version"])
        new_bp_status = str(decision["recommended_blueprint_status"])
        # Never downgrade an already-validated blueprint back to dormant on a negative secondary transfer;
        # instead record the cross-host outcome cleanly in evidence & hypothesis memory!
        cur_bp = store.get_blueprint(bp_id, bp_ver)
        if cur_bp is not None and cur_bp["status"] in ("validated", "established") and new_bp_status == "dormant":
            lib_changed = False
        else:
            lib_changed = store.transition_blueprint_status(
                blueprint_id=bp_id,
                version=bp_ver,
                to_status=new_bp_status,
                decision_key=f"cycle_decision:{cycle_id}:{bp_id}:v{bp_ver}",
                reason=f"{cycle_id} matched comparison verdict={decision['verdict']}",
                evidence_ids=trial_exp_ids,
                extra_spec_updates={"last_trial_decision": decision},
            )

        store.upsert_hypothesis(
            hypothesis_id=str(tc["hypothesis_id"]),
            cycle_id=cycle_id,
            canonical_blueprint_hash=str(tc["blueprint_canonical_hash"]),
            title=str(cyc["proposal"]["proposal_name"]),
            status=("validated" if decision["verdict"].startswith("validated") else "dormant"),
            prediction=store.list_hypotheses(include_fixtures=False)[-1]["prediction"] if store.list_hypotheses(include_fixtures=False) else {},
            outcome=decision,
        )
        decision["library_revision_applied"] = lib_changed
        outcome_summary = {
            "candidate_exp_ids": [r["exp_id"] for r in cand_rows],
            "control_exp_ids": [r["exp_id"] for r in ctrl_rows],
            "n_completed_jobs": len(cand_rows) + len(ctrl_rows),
            "per_host": decision["per_host"],
        }
        store.save_snapshot(f"snap_{cycle_id}", "cycle_completion", {"cycle_id": cycle_id, "decision": decision, "outcome": outcome_summary})
        store.update_cycle(cycle_id, status="completed", outcome=outcome_summary, decision=decision)
        cyc = store.get_cycle(cycle_id)  # type: ignore[assignment]

    return cyc


# ---------------------------------------------------------------------------
# Separate Deterministic Promotion Fixture (NEVER Mixed With Measured Evidence!)
# ---------------------------------------------------------------------------
def run_deterministic_promotion_fixture(db_path: Path) -> dict[str, Any]:
    """Separate deterministic fixture proving a qualifying blueprint promotes & becomes selectable in Cycle 2.

    Uses a dedicated fixture store (and `is_fixture=True`) so fixture evidence NEVER mixes with
    real measured experiments!
    """
    store = EverEvoStore(db_path, journal_mode="offline_demo")
    bp = build_seed_blueprint_library(dim=64)[2]  # Evo8 Gated-Add Bilinear subgraph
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

    # Construct deterministic multi-host paired outcomes exceeding PromotionPolicy thresholds!
    policy = PromotionPolicy(min_independent_hosts_general=2, min_complete_seeds=2, min_primary_delta=0.015, max_legacy_regression=0.020)
    contract = {
        "blueprint_id": fix_bp.blueprint_id,
        "blueprint_version": 1,
        "target_hosts": ["gru_internal_reg", "hilbert_internal_reg"],
        "planned_seeds": [7001, 7002],
        "is_fixture": True,
    }
    cand_rows, ctrl_rows = [], []
    for h_idx, h_id in enumerate(contract["target_hosts"]):
        for sd in contract["planned_seeds"]:
            base_q = 0.32 + 0.03 * h_idx
            cand_rows.append({
                "exp_id": f"fixture:cand:{h_id}:s{sd}",
                "host_id": h_id,
                "seed": sd,
                "stable": True,
                "metrics": {
                    "quality_q": base_q + 0.042,
                    "evo8_legacy_overall": 0.45 + 0.005,
                    "world_swap_probe": {"both_correct_frac": 0.65, "unchanged_incorrect_flip_rate": 0.08},
                },
            })
            ctrl_rows.append({
                "exp_id": f"fixture:ctrl:{h_id}:s{sd}",
                "host_id": h_id,
                "seed": sd,
                "stable": True,
                "metrics": {
                    "quality_q": base_q,
                    "evo8_legacy_overall": 0.45,
                    "world_swap_probe": {"both_correct_frac": 0.55, "unchanged_incorrect_flip_rate": 0.10},
                },
            })

    decision = evaluate_validation_batch(contract=contract, candidate_rows=cand_rows, control_rows=ctrl_rows, policy=policy)
    assert decision["verdict"] == "validated_general"
    changed = store.transition_blueprint_status(
        blueprint_id=fix_bp.blueprint_id,
        version=1,
        to_status="validated",
        decision_key="fixture_promote:bp_fixture_qualifying_v1",
        reason="deterministic_fixture_multi_host_gain",
        evidence_ids=[r["exp_id"] for r in cand_rows],
    )
    # Re-applying the exact same decision MUST be a no-op!
    changed_again = store.transition_blueprint_status(
        blueprint_id=fix_bp.blueprint_id,
        version=1,
        to_status="validated",
        decision_key="fixture_promote:bp_fixture_qualifying_v1",
        reason="duplicate_should_noop",
    )
    assert changed is True and changed_again is False

    # Verify it is now selectable in Cycle 2 fixture blueprints AND strictly invisible to measured queries!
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
    lines: list[str] = [
        f"# NM Labs Ever_Evo -- Research Journal ({hdr_lbl})",
        "",
        f"- **Journal Mode:** `{j_mode}` | **Updated (UTC):** `{utc_now()}` | **DB:** `{store.db_path.name}`",
        f"- **Queue Status:** `{store.queue_summary()}` | **Control Flags:** `paused={store.is_paused()}`, `drain={store.is_draining()}`",
        f"- **Experiment Counts (Measured Dev Only, Holdouts & Fixtures Excluded):** `{store.count_experiments(include_fixtures=False, include_sealed=False)}`",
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

    bsum = store.budget_summary()
    if bsum:
        lines.append("## 4. Budget Ledger (GPU-Seconds, Controls & Retries Charged)")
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
                    lines.append(
                        f"  - Host `{h_id}`: paired dQ=`{100*ph['paired_delta_q_mean']:+.2f}% +/- {100*ph['paired_delta_q_stderr']:.2f}%`, "
                        f"dLegacy=`{100*ph['paired_delta_legacy_mean']:+.2f}%`, dSwapBOTH=`{100*ph['paired_delta_swap_both_mean']:+.2f}%`, "
                        f"flip=`{100*ph['cand_unchanged_flip_mean']:.1f}%`"
                    )
            lines.append("")

    # Guarantee 100% ASCII safety on Windows cp1252 and Linux terminals!
    txt = "\n".join(lines) + "\n"
    return txt.encode("ascii", errors="replace").decode("ascii")


# ---------------------------------------------------------------------------
# Single-Command Offline CPU Plumbing-Check Demo (Milestone Acceptance Loop!)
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
    """Run the complete First Acceptance Milestone offline CPU plumbing check end-to-end:
      1. Import real Evo8 dev sample (+ optional Evo10 dev records if present) & reconcile identities.
      2. Mine recurring connected motifs, verify top-10 shared-crossover ancestry, flag confounders.
      3. Cycle 1 with stop-and-resume checkpoints (`validated` -> reopen -> `enqueued` -> reopen -> `completed`):
         compile proposed blueprint into unrelated host, train candidate & matched control on identical
         stream, verify single application of proposal, budget charges, results, and library revision.
      4. Cycle 2 observing Cycle 1's recorded decision and reusing or following up on failure.
      5. Separate deterministic promotion fixture (strictly isolated DB!) proving promotion & selection.
      6. Render `RESEARCH_JOURNAL.md` clearly labeled as an OFFLINE PLUMBING CHECK.
    """
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    db_path = ws / "ever_evo_offline_demo.sqlite"
    cfg = EverEvoConfig(
        workspace_dir=str(ws),
        journal_mode="offline_demo",
        budget=BudgetPolicy(total_search_gpu_seconds=3600.0, max_ai_trial_gpu_frac=0.25),
        researcher=ResearcherConfig(mode="scripted"),
        default_steps=steps,
        default_batch_size=batch_size,
        default_seeds=seeds,
    )
    cfg.save(ws / "config.json")

    store = EverEvoStore(db_path, journal_mode="offline_demo")
    seed_initial_library(store, dim=target_dim)

    # 1. Import real Evo8 dev sample (ALL 890 R2 rows + bounded R0/R1 sample for fast CPU demo!)
    imp8 = import_evo8_archive(
        store,
        evo8_dir,
        rungs=(0, 1, 2),
        max_rows_per_rung={0: max_r0_sample, 1: max_r1_sample},
    )
    imp10 = import_evo10_dev_archive(store, evo10_dir)

    client = ScriptedResearcherClient()

    # 2 & 3. Cycle 1 WITH real stop-and-resume crash recovery between stages!
    c1_a = run_research_cycle(
        store, cfg, client, cycle_index=1, steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu", stop_after_stage="validated",
    )
    assert c1_a["status"] == "validated"
    charges_after_val = store.budget_summary()["ai_trial"]["n_charges"]

    # Simulate process restart: instantiate brand-new EverEvoStore handle!
    store_r1 = EverEvoStore(db_path, journal_mode="offline_demo")
    c1_b = run_research_cycle(
        store_r1, cfg, client, cycle_index=1, steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu", stop_after_stage="enqueued",
    )
    assert c1_b["status"] == "running_trial"
    assert store_r1.budget_summary()["ai_trial"]["n_charges"] == charges_after_val  # ZERO double-charges!

    # Second restart -> execute jobs & finalize Cycle 1!
    store_r2 = EverEvoStore(db_path, journal_mode="offline_demo")
    c1_done = run_research_cycle(
        store_r2, cfg, client, cycle_index=1, steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert c1_done["status"] == "completed"
    assert int((c1_done.get("outcome") or {}).get("n_completed_jobs", 0)) == len(seeds) * 2, f"Cycle 1 jobs did not all complete: {c1_done.get('outcome')}"
    # Calling Cycle 1 AGAIN after completion MUST be a complete no-op!
    rev_count_before = len(store_r2.list_library_revisions(include_fixtures=False))
    c1_noop = run_research_cycle(
        store_r2, cfg, client, cycle_index=1, steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert len(store_r2.list_library_revisions(include_fixtures=False)) == rev_count_before
    assert store_r2.budget_summary()["ai_trial"]["n_charges"] == charges_after_val

    # 4. Cycle 2: sees Cycle 1's recorded decision and either reuses or follows up on failure!
    c2_done = run_research_cycle(
        store_r2, cfg, client, cycle_index=2, steps=steps, batch_size=batch_size, eval_n=eval_n,
        seeds=seeds, target_dim=target_dim, split="smoke", device_str="cpu",
    )
    assert c2_done["status"] == "completed"
    assert int((c2_done.get("outcome") or {}).get("n_completed_jobs", 0)) == len(seeds) * 2, f"Cycle 2 jobs did not all complete: {c2_done.get('outcome')}"

    # 5. Separate deterministic promotion fixture in its OWN isolated SQLite DB!
    fix_res = run_deterministic_promotion_fixture(ws / "ever_evo_promotion_fixture.sqlite")

    # 6. Render human-readable ASCII journal (explicitly labeled OFFLINE PLUMBING CHECK!)
    journal_txt = render_research_journal(store_r2, label="OFFLINE PLUMBING CHECK (CPU BOUNDED DEMO)")
    journal_path = ws / "RESEARCH_JOURNAL.md"
    journal_path.write_text(journal_txt, encoding="utf-8")

    summary = {
        "demo_kind": "offline_plumbing_check_cpu",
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
# Bounded Continuous Evolution Runner (Exploration + Composition + AI Review)
# ---------------------------------------------------------------------------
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
) -> dict[str, Any]:
    """Bounded continuous evolution loop protecting >=15% exploration budget & capping AI trials at <=10%.

    Respects `drain_requested` and `paused` flags cleanly on every round boundary.
    """
    seed_initial_library(store, dim=dim)
    rng_state = store.get_kv("rng_state", {})
    round_start = int(rng_state.get("next_round", 1))
    rng = random.Random(int(rng_state.get("seed", 42001)) + round_start)
    eff_steps = int(steps if steps is not None else cfg.default_steps)
    eff_bs = int(batch_size if batch_size is not None else cfg.default_batch_size)
    runner = EverEvoQueueRunner(store, cfg, worker_id="campaign_worker_0")
    completed_rounds: list[dict[str, Any]] = []

    for rd in range(round_start, round_start + max(1, int(max_rounds))):
        if store.is_paused() or store.is_draining():
            break
        props = build_diverse_exploration_proposals(store, rng, dim=dim, n_proposals=3, policy=cfg.campaign)
        enqueued_ids: list[str] = []
        for idx_p, prop in enumerate(props):
            jid = f"exp_r{rd:03d}_p{idx_p}_{prop['strategy']}_s{cfg.default_seeds[0]}"
            store.reserve_budget(
                charge_key=f"job:{jid}",
                bucket="exploration",
                reserved_gpu_s=5.0,
                job_id=jid,
                note=f"round {rd} {prop['strategy']}",
            )
            if store.enqueue_job(
                job_id=jid,
                kind="train_eval",
                bucket="exploration",
                batch_id=f"explore_r{rd:03d}",
                priority=50,
                estimated_gpu_s=5.0,
                payload={
                    "exp_id": f"ee:{jid}",
                    "host_id": prop["host_id"],
                    "role": prop["strategy"],
                    "origin": prop["strategy"],
                    "stage": "exploration",
                    "gen": rd,
                    "seed": int(cfg.default_seeds[0]),
                    "steps": eff_steps,
                    "batch_size": eff_bs,
                    "eval_n": int(eval_n),
                    "split": split,
                    "graph": prop["graph"].to_dict(),
                },
            ):
                enqueued_ids.append(jid)

        done_jobs = runner.drain_all_pending(device_str=device_str)
        ai_status = "skipped"
        if enable_ai_review and (not store.is_draining()) and (not store.is_paused()):
            client: ScriptedResearcherClient | LiveDeepSeekClient = (
                LiveDeepSeekClient(cfg.researcher) if cfg.researcher.mode == "live_local" else ScriptedResearcherClient()
            )
            n_cycles = len(store.list_cycles())
            cyc = run_research_cycle(
                store, cfg, client, cycle_index=n_cycles + 1, steps=eff_steps, batch_size=eff_bs,
                eval_n=eval_n, seeds=cfg.default_seeds, target_dim=dim, split=split, device_str=device_str,
            )
            ai_status = cyc["status"]

        store.set_kv("rng_state", {"seed": int(rng_state.get("seed", 42001)), "next_round": rd + 1})
        completed_rounds.append({"round": rd, "exploration_jobs": len(done_jobs), "ai_review_status": ai_status})

    journal_p = Path(cfg.workspace_dir) / "RESEARCH_JOURNAL.md"
    journal_p.write_text(render_research_journal(store), encoding="utf-8")
    return {
        "completed_rounds": completed_rounds,
        "queue": store.queue_summary(),
        "budget": store.budget_summary(),
        "draining": store.is_draining(),
        "paused": store.is_paused(),
        "journal_path": str(journal_p),
    }
