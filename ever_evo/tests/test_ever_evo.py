"""Comprehensive Positive + Negative Unit & Integration Test Suite for NM Labs Ever_Evo.

Explicitly covers every milestone & negative test requested in `docs/ever_evo_neon_brief.md`:
  - Archive reconciliation (real Evo8 25,380 rows / 413 complete dev R2 + sealed holdout exclusion + Evo10 optional dev importer)
  - Top-10 lineage inflation audit (real Evo8 gen-4 crossover / gen-6 `252a4327`) & connected motif mining
  - Seed blueprint library (GRU, Evo5 HilbertDelta cell, Evo8 motifs, Evo10 reader, experimental VReg backend)
    + alias canonical-identity deduplication + custom op extensibility without runner forks
  - Compositional graph edits (insert, duplicate, replace, bypass, rewire) + BIT-EXACT lossless component expansion
  - Internal external-register proof: swapping ONLY `world_store` changes mid-graph hidden state & recurrent state BEFORE readout
  - Concrete `d17194ce` query-only `a_state` intervention probe (`intact`, `sham==0`, `zero`, `shuffle`, token record trace)
  - Negative tests: lineage inflation, defective graphs, missing seeds, fabricated/sealed evidence, endpoint failure +
    cloud rejection, duplicate proposals (including renamed alias), budget exhaustion, and interrupted recovery
  - Complete 2-cycle offline plumbing demo with mid-cycle stop/resume idempotency + isolated deterministic promotion fixture
  - Persistent async queue leases, expired lease reclamation, duplicate return rejection, drain/pause/resume & journal isolation
"""
from __future__ import annotations

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    HARDWARE_PRESETS,
    LEGACY_QUARANTINED_PROTOCOL_VERSION,
    BudgetPolicy,
    CampaignPolicy,
    EverEvoConfig,
    PromotionPolicy,
    ResearcherConfig,
    allocate_ever_evo_seed_offset,
    build_eval_protocol_contract,
    validate_derived_seeds_disjoint,
    validate_local_endpoint_url,
)
from ever_evo.db import EverEvoStore
from ever_evo.evolution import (
    build_evolution_proposals,
    build_measured_population_archive,
    crossover_unrelated_parents,
    select_parents_with_ancestry_cap,
)
import ever_evo.executor as ex
from ever_evo.executor import EverEvoQueueRunner, evaluate_validation_batch
from ever_evo.feedback_probe import run_d17194ce_feedback_probe, trace_per_token_record_weights
from ever_evo.graph_ir import (
    AVAILABLE_INTERNAL_HOSTS_V1,
    BlueprintSpec,
    CompiledEverEvoModel,
    EverEvoGraph,
    GraphEdgeV1,
    GraphNodeV1,
    build_seed_blueprint_library,
    bypass_component,
    duplicate_component,
    expand_compiled_model,
    insert_component,
    make_internal_register_recurrent_host,
    register_custom_op,
    replace_component,
    rewire_edge,
    verify_compiled_model_v1,
    verify_external_register_functional,
    verify_graph_v1,
)
from ever_evo.importers import import_evo8_archive, import_evo10_dev_archive
from ever_evo.miner import audit_top_k_ancestry, mine_recurring_subgraphs, trace_ancestry
from ever_evo.orchestrator import (
    render_research_journal,
    run_continuous_campaign,
    run_deterministic_promotion_fixture,
    run_offline_plumbing_demo,
    run_research_cycle,
    seed_initial_library,
)
from ever_evo.researcher import (
    LiveDeepSeekClient,
    ResearchToolbox,
    ScriptedResearcherClient,
    validate_research_proposal,
)
from ever_evo.scheduler import MultiDeviceWorkerPool, build_device_timeline, resolve_worker_slots
from evo_v10_worlds import build_knowledge_suite_v10


def _locate_evo8_archive() -> Path | None:
    cands = (
        ROOT.parent / "WorkInProgress" / "evo_v8" / "runs" / "evo8_astra",
        ROOT / ".." / "evo_v8" / "runs" / "evo8_astra",
        ROOT / "fixtures" / "evo8_sample",
    )
    for c in cands:
        if (c / "genesis_census.jsonl").exists():
            return c.resolve()
    return None


class EverEvoTests(unittest.TestCase):
    def test_01_seed_library_canonical_identity_expansion_internal_register_and_edits(self) -> None:
        lib = build_seed_blueprint_library(dim=64)
        ids = {b.blueprint_id for b in lib}
        self.assertTrue({
            "bp_cell_gru_v1",
            "bp_cell_hilbert_delta_evo5_v1",
            "bp_subgraph_evo8_gated_bilinear_v1",
            "bp_subgraph_evo8_minmax_branch_v1",
            "bp_adapter_evo10_assoc_reader_v1",
            "bp_backend_evo10_vreg_v1",
        }.issubset(ids))

        # Different names for the exact same executable structure MUST resolve to the exact same canonical_hash!
        b_gru = lib[0]
        b_gru_renamed = BlueprintSpec.from_dict({**b_gru.to_dict(), "blueprint_id": "bp_other_name", "name": "Totally Different Name"})
        self.assertEqual(b_gru.canonical_hash, b_gru_renamed.canonical_hash)
        # Fresh training default (weights_inherited = False)
        for b in lib:
            self.assertFalse(bool(b.parentage.get("weights_inherited", True)))

        # Verify all 3 internal-register recurrent hosts: causality, chunked streaming, episode isolation,
        # bit-exact lossless expansion, and store-swap altering mid-graph hidden state BEFORE readout!
        eb = build_knowledge_suite_v10("smoke", n_per_task=8)
        st_a = eb["swap_bench"]["pack_a"].to_device(torch.device("cpu"))
        st_b = eb["swap_bench"]["pack_b"].to_device(torch.device("cpu"))
        toks = torch.as_tensor(eb["swap_bench"]["changed_tokens_a"][:4], dtype=torch.long)
        w0 = torch.zeros((4,), dtype=torch.long)

        for hk in ("gru_internal_reg", "hilbert_internal_reg", "evo8_d17194ce_internal_reg", "evo8_7c608ee3_internal_reg"):
            g = make_internal_register_recurrent_host(hk, dim=64)
            vr = verify_graph_v1(g)
            self.assertTrue(vr["valid"], msg=f"{hk}: {vr}")
            m = CompiledEverEvoModel(g, seed=19).eval()
            cv = verify_compiled_model_v1(m, world_store=st_a)
            self.assertTrue(cv["valid"], msg=f"{hk}: {cv}")

            # Lossless expansion of composite cell node 3 preserves BOTH outputs AND recurrent state!
            m_exp, _ = expand_compiled_model(m, comp_idx=3)
            with torch.no_grad():
                la, sta = m.forward_logits(toks, world_store=st_a, world_ids=w0, return_final_state=True, force_fp32=True)
                le, ste = m_exp.forward_logits(toks, world_store=st_a, world_ids=w0, return_final_state=True, force_fp32=True)
                self.assertEqual(float((la - le).abs().max().item()), 0.0)
                self.assertEqual(float((sta[0] - ste[0]).abs().max().item()), 0.0)

                # Changing ONLY world_store alters mid-graph hidden activation AND delayed recurrent state BEFORE readout!
                _, sa_h, da = m.forward_logits(toks, world_store=st_a, world_ids=w0, return_final_state=True, return_hidden_trace=True, force_fp32=True)
                _, sb_h, db = m.forward_logits(toks, world_store=st_b, world_ids=w0, return_final_state=True, return_hidden_trace=True, force_fp32=True)
                mid_diff = float((da["hidden_trace"][m.N - 2] - db["hidden_trace"][m.N - 2]).abs().max().item())
                rec_diff = float((sa_h[0] - sb_h[0]).abs().max().item())
                self.assertGreater(mid_diff, 1e-4, msg=f"{hk}: store swap did not change hidden state before readout")
                self.assertGreater(rec_diff, 1e-4, msg=f"{hk}: store swap did not change recurrent state")

        # Verify all compositional edits (insert, duplicate, replace, bypass, rewire) produce valid graphs!
        g0 = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
        self.assertTrue(verify_graph_v1(insert_component(g0, lib[2], attach_src=1, attach_dst=4))["valid"])
        self.assertTrue(verify_graph_v1(duplicate_component(g0, 1))["valid"])
        self.assertTrue(verify_graph_v1(replace_component(g0, 3, lib[1]))["valid"])
        self.assertTrue(verify_graph_v1(bypass_component(g0, 4))["valid"])
        self.assertTrue(verify_graph_v1(rewire_edge(g0, 1, new_delay=2))["valid"])

        # Custom op extensibility without forking any runner!
        class _HalfShiftOp(torch.nn.Module):
            def __init__(self, dim: int, bound: str, init_mode: str):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.5))
            def forward(self, vecs: list[torch.Tensor]) -> torch.Tensor:
                return sum(vecs[1:], vecs[0]) * self.scale

        register_custom_op("custom_half_shift_test", _HalfShiftOp)
        g_cust = EverEvoGraph(
            nodes=(
                GraphNodeV1(64, "input"),
                GraphNodeV1(64, "reg_read", "rmsnorm"),
                GraphNodeV1(64, "custom_half_shift_test", "none"),
                GraphNodeV1(64, "output", "rmsnorm"),
            ),
            edges=(
                GraphEdgeV1(0, 1, 0, "linear", 0),
                GraphEdgeV1(2, 1, 1, "linear", 0),
                GraphEdgeV1(1, 2, 0, "direct", 0),
                GraphEdgeV1(2, 3, 0, "direct", 0),
            ),
            name="custom_op_graph",
        )
        self.assertTrue(verify_graph_v1(g_cust)["valid"])
        mc = CompiledEverEvoModel(g_cust, seed=7).eval()
        self.assertTrue(verify_compiled_model_v1(mc, world_store=st_a)["valid"])

    def test_02_negative_defective_graphs_and_campaign_exemptions(self) -> None:
        pol = CampaignPolicy(require_feedback_cycle=True, require_reachable_external_read=True)

        # 1) Zero-delay cycle (non-causal instantaneous feedback!) -> REJECTED
        g_zcyc = EverEvoGraph(
            nodes=(GraphNodeV1(64, "input"), GraphNodeV1(64, "tanh"), GraphNodeV1(64, "reg_read"), GraphNodeV1(64, "output")),
            edges=(GraphEdgeV1(0, 1, 0), GraphEdgeV1(1, 2, 0), GraphEdgeV1(2, 1, 0), GraphEdgeV1(2, 3, 0)),
        )
        self.assertFalse(verify_graph_v1(g_zcyc, pol)["valid"])

        # 2) Pure delay-line (delayed edge NOT in a feedback cycle!) -> REJECTED
        g_fir = EverEvoGraph(
            nodes=(GraphNodeV1(64, "input"), GraphNodeV1(64, "reg_read"), GraphNodeV1(64, "tanh"), GraphNodeV1(64, "output")),
            edges=(GraphEdgeV1(0, 1, 0), GraphEdgeV1(1, 2, 1), GraphEdgeV1(2, 3, 0)),
        )
        v_fir = verify_graph_v1(g_fir, pol)
        self.assertFalse(v_fir["valid"])
        self.assertFalse(v_fir["has_feedback_cycle"])

        # 3) Recurrent graph WITHOUT reachable external read -> REJECTED for active search, EXEMPT for disabled/historical control!
        g_noreg = EverEvoGraph(
            nodes=(GraphNodeV1(64, "input"), GraphNodeV1(64, "tanh"), GraphNodeV1(64, "output")),
            edges=(GraphEdgeV1(0, 1, 0), GraphEdgeV1(1, 1, 1), GraphEdgeV1(1, 2, 0)),
        )
        self.assertFalse(verify_graph_v1(g_noreg, pol)["valid"])
        g_hist = EverEvoGraph(nodes=g_noreg.nodes, edges=g_noreg.edges, is_historical_control=True)
        g_dis = EverEvoGraph(nodes=g_noreg.nodes, edges=g_noreg.edges, is_access_disabled_control=True)
        self.assertTrue(verify_graph_v1(g_hist, pol)["valid"])
        self.assertTrue(verify_graph_v1(g_dis, pol)["valid"])

        # 4) Unknown op & disconnected output -> REJECTED
        g_badop = EverEvoGraph(
            nodes=(GraphNodeV1(64, "input"), GraphNodeV1(64, "not_a_real_op"), GraphNodeV1(64, "output")),
            edges=(GraphEdgeV1(0, 1, 0),),
        )
        self.assertFalse(verify_graph_v1(g_badop, pol)["valid"])

    def test_03_negative_fabricated_evidence_duplicates_budget_missing_seeds_endpoint_and_journals(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="ever_evo_neg_"))
        try:
            # 1) Separate offline vs live journal mode MUST raise on mismatch!
            db_p = td / "neg.sqlite"
            store = EverEvoStore(db_p, journal_mode="offline_demo")
            with self.assertRaises(RuntimeError):
                EverEvoStore(db_p, journal_mode="live")

            # Insert 1 normal dev row + 1 SEALED holdout row + 1 FIXTURE row
            store.record_experiment({
                "row_key": "evo8:A1:r2:s2201:dev", "exp_id": "evo8:A1:r2:s2201", "source_version": "evo8",
                "arch_id": "A1", "rung": 2, "seed": 2201, "stable": True, "is_sealed_holdout": False, "is_fixture": False,
                "metrics": {"raw_overall": 0.42},
            })
            store.record_experiment({
                "row_key": "evo8:TEST_SECRET:r2:s2401:test", "exp_id": "evo8:TEST_SECRET:r2:s2401", "source_version": "evo8",
                "arch_id": "TEST_SECRET", "rung": 2, "seed": 2401, "stable": True, "is_sealed_holdout": True, "is_fixture": False,
                "metrics": {"raw_overall": 0.99},
            })
            store.record_experiment({
                "row_key": "fix:F1:r2:s1:smoke", "exp_id": "fix:F1:r2:s1", "source_version": "ever_evo",
                "arch_id": "F1", "rung": 2, "seed": 1, "stable": True, "is_sealed_holdout": False, "is_fixture": True,
                "metrics": {"quality_q": 0.99},
            })
            # Toolbox MUST NEVER see sealed holdouts or fixtures!
            tb = ResearchToolbox(store)
            seen_ids = {r["exp_id"] for r in tb.search_experiments(source_version=None, rung=2, limit=50)}
            self.assertEqual(seen_ids, {"evo8:A1:r2:s2201"})

            bp_ok = build_seed_blueprint_library(dim=64)[2].to_dict()
            bp_ok["evidence_ids"] = ["evo8:A1:r2:s2201"]
            base_prop = {
                "action": "propose_blueprint",
                "proposal_name": "Test Subgraph",
                "blueprint": bp_ok,
                "cited_exp_ids": ["evo8:A1:r2:s2201"],
                "hypothesis_statement": "Test hypothesis.",
                "strongest_competing_explanation": "Capacity.",
                "what_would_change_mind": "Null effect.",
                "failure_criterion": "Delta <= 0.",
                "target_host": "gru_internal_reg",
            }
            c_pol = CampaignPolicy()
            b_pol = BudgetPolicy(total_search_gpu_seconds=100.0, max_ai_trial_gpu_frac=0.10, max_ai_tokens_per_review=2000)

            # 2) Fabricated evidence ID & sealed holdout citation -> REJECTED
            v_fab = validate_research_proposal(store, {**base_prop, "cited_exp_ids": ["evo8:DOES_NOT_EXIST"]}, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=5.0)
            self.assertFalse(v_fab["valid"])
            v_seal = validate_research_proposal(store, {**base_prop, "cited_exp_ids": ["evo8:TEST_SECRET:r2:s2401"]}, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=5.0)
            self.assertFalse(v_seal["valid"])

            # 3) Budget exhaustion (> 10% AI cap = 10.0s) -> REJECTED!
            v_over = validate_research_proposal(store, base_prop, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=12.0)
            self.assertFalse(v_over["valid"])
            with self.assertRaises(RuntimeError):
                store.reserve_budget(charge_key="over_1", bucket="ai_trial", reserved_gpu_s=12.0, cap_gpu_s=10.0)

            # 4) Token cap exhaustion -> REJECTED!
            v_tok = validate_research_proposal(store, base_prop, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=5.0, token_usage_total=9999)
            self.assertFalse(v_tok["valid"])

            # 5) Duplicate proposal (even with a DIFFERENT name!) -> REJECTED!
            v_ok = validate_research_proposal(store, base_prop, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=5.0)
            self.assertTrue(v_ok["valid"])
            store.upsert_hypothesis(
                hypothesis_id="h_existing", cycle_id="cycle_001",
                canonical_blueprint_hash=v_ok["blueprint_canonical_hash"],
                title="Original Name", status="dormant",
                prediction={"cited_exp_ids": ["evo8:A1:r2:s2201"]},
            )
            renamed_bp = {**bp_ok, "blueprint_id": "bp_renamed_alias", "name": "Renamed Alias"}
            v_dup = validate_research_proposal(store, {**base_prop, "blueprint": renamed_bp}, campaign_policy=c_pol, budget_policy=b_pol, estimated_trial_gpu_s=5.0)
            self.assertFalse(v_dup["valid"])

            # 6) Missing seed in validation batch -> NEVER promotes!
            dec_miss = evaluate_validation_batch(
                contract={"target_hosts": ["gru_internal_reg"], "planned_seeds": [1, 2]},
                candidate_rows=[{"host_id": "gru_internal_reg", "seed": 1, "stable": True, "metrics": {"quality_q": 0.9, "evo8_legacy_overall": 0.5}}],
                control_rows=[{"host_id": "gru_internal_reg", "seed": 1, "stable": True, "metrics": {"quality_q": 0.1, "evo8_legacy_overall": 0.5}}],
                policy=PromotionPolicy(),
            )
            self.assertEqual(dec_miss["verdict"], "inconclusive_missing_runs")
            self.assertEqual(dec_miss["recommended_blueprint_status"], "dormant")

            # 7) Non-local cloud URL rejected & unreachable endpoint queues cleanly without crashing!
            with self.assertRaises(ValueError):
                LiveDeepSeekClient(ResearcherConfig(mode="live_local", base_url="https://api.openai.com/v1"))
            cfg = EverEvoConfig(workspace_dir=str(td), journal_mode="offline_demo")
            c_q = run_research_cycle(store, cfg, ScriptedResearcherClient(force_fail_endpoint=True), cycle_index=99, include_exposure=False)
            self.assertEqual(c_q["status"], "queued")

            # 8) Queue lease expiration, stale worker rejection, duplicate return idempotency, pause & drain!
            self.assertTrue(store.enqueue_job(job_id="j_lease", kind="train_eval", payload={"x": 1}))
            self.assertFalse(store.enqueue_job(job_id="j_lease", kind="train_eval", payload={"x": 1}))  # idempotent!
            l1 = store.lease_next_job("worker_dead", lease_ttl_seconds=10.0, now_epoch=1000.0)
            self.assertIsNotNone(l1)
            # Reclaim after lease expiry (now=1020 > 1010)
            l2 = store.lease_next_job("worker_live", lease_ttl_seconds=60.0, now_epoch=1020.0)
            self.assertIsNotNone(l2)
            self.assertEqual(l2["attempts"], 2)
            # Stale dead worker return rejected; live worker commits once; duplicate return rejected!
            self.assertFalse(store.complete_job("j_lease", "worker_dead", {"ok": False}, 1.0))
            self.assertTrue(store.complete_job("j_lease", "worker_live", {"ok": True}, 1.5))
            self.assertFalse(store.complete_job("j_lease", "worker_live", {"ok": True}, 1.5))
            # Pause & drain prevent leasing new jobs!
            store.enqueue_job(job_id="j_next", kind="train_eval", payload={"x": 2})
            store.set_drain(True)
            self.assertIsNone(store.lease_next_job("worker_live"))
            store.set_drain(False)
            store.set_paused(True)
            self.assertIsNone(store.lease_next_job("worker_live"))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_04_evo8_lineage_inflation_importer_and_offline_two_cycle_resume_demo(self) -> None:
        evo8_dir = _locate_evo8_archive()
        if evo8_dir is None:
            self.skipTest("Evo8 archive snapshot not present in sibling WorkInProgress")

        td = Path(tempfile.mkdtemp(prefix="ever_evo_demo_test_"))
        try:
            # 1) Full-fidelity Evo8 import reconciliation & top-10 shared-crossover ancestry check!
            st_imp = EverEvoStore(td / "imp_check.sqlite", journal_mode="offline_demo")
            # Import all 890 R2 rows + small R0/R1 slice for fast test runtime
            imp1 = import_evo8_archive(st_imp, evo8_dir, rungs=(0, 1, 2), max_rows_per_rung={0: 200, 1: 200})
            self.assertEqual(imp1["raw_rows_by_rung"]["r0"], 18768)
            self.assertEqual(imp1["raw_rows_by_rung"]["r1"], 5722)
            self.assertEqual(imp1["raw_rows_by_rung"]["r2"], 890)
            self.assertEqual(imp1["r2_complete_both_2201_2202_stable"], 413)
            self.assertGreaterEqual(imp1["sealed_final_test_files_excluded"], 1)
            # Re-importing MUST be 100% idempotent (0 new inserts)!
            imp2 = import_evo8_archive(st_imp, evo8_dir, rungs=(0, 1, 2), max_rows_per_rung={0: 200, 1: 200})
            self.assertEqual(imp2["inserted"], 0)
            # Missing Evo10 directory runs gracefully without error!
            imp10_none = import_evo10_dev_archive(st_imp, td / "does_not_exist")
            self.assertFalse(imp10_none["available"])

            # Top-10 Evo8 dev leaders share the gen-4 crossover / gen-6 descendant 252a4327 -> 1 effective lineage!
            anc10 = audit_top_k_ancestry(st_imp, source_version="evo8", rung=2, req_seeds=(2201, 2202), top_k=10)
            self.assertEqual(anc10["effective_independent_lineages"], 1)
            self.assertTrue(anc10["lineage_inflation_flagged"])
            self.assertTrue(any(a.endswith("252a4327") for a in anc10["shared_by_all_top_k"]))

            # 2) Complete End-to-End Offline CPU Plumbing Demo (2 cycles + stop/resume idempotency + isolated promotion fixture!)
            demo_ws = td / "demo_ws"
            res = run_offline_plumbing_demo(
                evo8_dir=evo8_dir,
                workspace_dir=demo_ws,
                steps=2,
                batch_size=32,
                eval_n=8,
                seeds=(6101, 6102),
                target_dim=64,
                max_r0_sample=120,
                max_r1_sample=80,
            )
            self.assertEqual(res["cycle_1"]["status"], "completed")
            self.assertEqual(res["cycle_2"]["status"], "completed")
            self.assertNotEqual(res["cycle_1"]["decision"]["verdict"], "inconclusive_missing_runs")
            self.assertNotEqual(res["cycle_2"]["decision"]["verdict"], "inconclusive_missing_runs")
            self.assertTrue(res["cycle_1"]["resume_idempotency_verified"])
            self.assertTrue(res["promotion_fixture"]["fixture_isolated"])
            self.assertTrue(res["promotion_fixture"]["measured_experiments_untouched"])
            j_txt = Path(res["journal_path"]).read_text(encoding="utf-8")
            self.assertIn("OFFLINE PLUMBING CHECK", j_txt)
            self.assertTrue(all(ord(c) < 128 for c in j_txt))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_05_d17194ce_adapter_state_query_feedback_probe_smoke(self) -> None:
        """Smoke-test the concrete Evo10 d17194ce query-only a_state causal intervention & record trace."""
        res = run_d17194ce_feedback_probe(
            seeds=(6301,),
            steps=2,
            batch_size=32,
            eval_n=8,
            split="smoke",
            device_str="cpu",
            include_transplant_host=None,
        )
        self.assertTrue(res["distinct_from_evo8_mining"])
        self.assertEqual(len(res["per_seed"]), 1)
        s0 = res["per_seed"][0]
        self.assertTrue(s0["sham_sanity_exact_zero"])
        self.assertEqual(s0["sham_max_abs_logit_diff"], 0.0)
        ivs = s0["d17194ce_tokst_rec_upd_interventions"]
        self.assertEqual(set(ivs.keys()), {"intact", "sham", "zero_query_a_state", "shuffle_query_a_state"})
        self.assertGreaterEqual(len(ivs["intact"]["hop2_token_weight_trace"]), 6)
        self.assertIn("slot_level_trace_interpretation", ivs["intact"])

    def test_06_v2_genuine_evolution_parent_selection_crossover_niches_and_new_evidence_mining(self) -> None:
        """Finding 1: measured parent selection, unrelated crossover, niches, ancestry cap, dedup & Ever_Evo mining."""
        td = Path(tempfile.mkdtemp(prefix="ever_evo_f1_"))
        try:
            def _make_seeded_store(tag: str, scores: dict[str, float]) -> EverEvoStore:
                st = EverEvoStore(td / f"{tag}.sqlite", journal_mode="offline_demo")
                seed_initial_library(st, dim=64)
                # Register an unvalidated experimental blueprint -- MUST NOT enter ordinary library pool!
                exp_bp = build_seed_blueprint_library(dim=64)[2]
                st.register_blueprint(
                    blueprint_id="bp_unvalidated_exp_only", version=1,
                    canonical_hash="e" * 64, name="Unvalidated Exp", kind="subgraph",
                    status="experimental", spec={**exp_bp.to_dict(), "blueprint_id": "bp_unvalidated_exp_only"},
                    decision_key="reg:unval",
                )
                for h_id, q_val in scores.items():
                    g = make_internal_register_recurrent_host(h_id, dim=64)
                    for sd in (6101, 6102):
                        st.record_experiment({
                            "row_key": f"ever_evo:{h_id}:s{sd}:dev", "exp_id": f"ee:{h_id}:s{sd}",
                            "source_version": "ever_evo", "arch_id": f"EE_{g.canonical_hash[:12]}",
                            "canonical_hash": g.canonical_hash, "split": "dev", "rung": 2, "seed": sd,
                            "stable": True, "host_id": h_id, "anatomy_class": h_id,
                            "root_founders": list(g.root_founders), "genome": g.to_dict(),
                            "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION},
                            "metrics": {"quality_q": q_val, "evo8_legacy_overall": 0.4, "world_swap_probe": {"both_correct_frac": 0.5}},
                            "cost": {"parameters": 100_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                        })
                return st

            st_a = _make_seeded_store("a", {
                "gru_internal_reg": 0.65,
                "hilbert_internal_reg": 0.25,
                "evo8_d17194ce_internal_reg": 0.30,
                "evo8_7c608ee3_internal_reg": 0.28,
            })
            st_b = _make_seeded_store("b", {
                "gru_internal_reg": 0.22,
                "hilbert_internal_reg": 0.68,
                "evo8_d17194ce_internal_reg": 0.30,
                "evo8_7c608ee3_internal_reg": 0.28,
            })

            # 1) Changing measured winners MUST change selected parents under the EXACT SAME RNG seed!
            pa = select_parents_with_ancestry_cap(build_measured_population_archive(st_a), random.Random(77), k=4, max_founder_share=0.5)
            pb = select_parents_with_ancestry_cap(build_measured_population_archive(st_b), random.Random(77), k=4, max_founder_share=0.5)
            self.assertEqual(pa[0]["host_id"], "gru_internal_reg")
            self.assertEqual(pb[0]["host_id"], "hilbert_internal_reg")
            # Ancestry cap: no single founder exceeds 50% of k=4 (<= 2)
            from collections import Counter
            fc = Counter(p["root_founders"][0] for p in pa)
            self.assertLessEqual(max(fc.values()), 2)

            # 2) Proposals include measured-parent child, unrelated crossover, primitive scratch & zero unvalidated experimental BPs!
            props = build_evolution_proposals(st_a, random.Random(101), dim=64, n_proposals=6)
            strats = {p["strategy"] for p in props}
            self.assertIn("primitive_scratch", strats)
            self.assertIn("structural_mutation", strats)
            self.assertIn("unrelated_crossover", strats)
            measured_hashes = {e["canonical_hash"] for e in build_measured_population_archive(st_a)["entries"]}
            self.assertTrue(any(set(p.get("parent_hashes", [])) & measured_hashes for p in props))
            self.assertTrue(all(p.get("blueprint_id") != "bp_unvalidated_exp_only" for p in props))

            # 3) Explicit unrelated crossover combines two distinct founder lineages!
            ga = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            gb = make_internal_register_recurrent_host("evo8_d17194ce_internal_reg", dim=64)
            xg = crossover_unrelated_parents(ga, gb, random.Random(17), dim=64)
            self.assertIsNotNone(xg)
            self.assertEqual(len(xg.parent_ids), 2)
            self.assertGreaterEqual(len(xg.root_founders), 2)

            # 4) Rich structural mutation diversity (NOT 1 fixed duplicate!)
            rng_pop = random.Random(42002)
            many = [p for _ in range(50) for p in build_evolution_proposals(st_a, rng_pop, dim=64, n_proposals=3)]
            uniq_struct = {p["graph"].canonical_hash for p in many if p["strategy"] == "structural_mutation"}
            self.assertGreater(len(uniq_struct), 15)

            # 5) Mining NEW Ever_Evo results automatically (with empty Evo8 archive)!
            pkt = ResearchToolbox(st_a).build_compact_evidence_packet(source_version="auto")
            self.assertEqual(pkt["source_version"], "ever_evo")
            self.assertGreater(len(pkt["recurring_motifs"]), 0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_07_v2_multi_gpu_scheduler_unequal_durations_pause_drain_and_missing_cuda(self) -> None:
        """Finding 2: 4 simulated devices, unequal durations, dynamic assignment, timelines, pause/drain, no silent CUDA fallback."""
        td = Path(tempfile.mkdtemp(prefix="ever_evo_f2_"))
        try:
            hw4 = replace(HARDWARE_PRESETS["h200_4gpu_shared"], concurrent_jobs_per_gpu=1)
            cfg = EverEvoConfig(workspace_dir=str(td), journal_mode="offline_demo", hardware=hw4)
            st = EverEvoStore(td / "multi.sqlite", journal_mode="offline_demo")

            # Missing CUDA MUST raise loudly when real trial is NOT mocked (zero silent CPU fallback!)
            if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
                with self.assertRaises(RuntimeError):
                    resolve_worker_slots(cfg, "cuda", allow_simulated_devices=False)

            # 4 simulated devices with unequal durations: fast devices steal more jobs dynamically!
            seen_devs: list[str] = []
            lock = threading.Lock()
            def _unequal_sim(g, **kw):
                dev = kw["device_str"]
                with lock:
                    seen_devs.append(dev)
                # cuda:0 is slow; cuda:1..3 are fast -> fast workers dynamically complete more jobs!
                time.sleep(0.08 if dev == "cuda:0" else 0.005)
                return {
                    "exp_id": kw["exp_id"], "arch_id": f"EE_{g.canonical_hash[:12]}",
                    "canonical_hash": g.canonical_hash, "seed": kw["seed"], "stable": True, "seconds": 0.05,
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION},
                    "metrics": {"quality_q": 0.35, "evo8_legacy_overall": 0.40, "world_swap_probe": {"both_correct_frac": 0.4}},
                    "cost": {"parameters": 80_000, "total_state_floats": 256, "tokens_per_second": 300_000.0},
                }

            with patch.object(ex, "run_ever_evo_trial", _unequal_sim):
                res = run_continuous_campaign(
                    st, cfg, max_rounds=3, device_str="cuda", split="dev",
                    proposals_per_round=6, allow_simulated_devices=True, enable_ai_review=False,
                )
            self.assertEqual(sorted(set(seen_devs)), ["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
            self.assertGreaterEqual(len(res["device_timeline"]), 12)
            # Solo retime runs exclusively on 1 device!
            g0 = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            st.enqueue_job(job_id="solo_1", kind="retime_solo", payload={"graph": g0.to_dict(), "seed": 1, "steps": 1, "batch_size": 32, "eval_n": 8})
            with patch.object(ex, "run_ever_evo_trial", _unequal_sim):
                pool = MultiDeviceWorkerPool(st, cfg, device_str="cuda", allow_simulated_devices=True)
                sr = pool.drain_solo_retime_jobs()
            self.assertEqual(sr["n_processed"], 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_08_v2_reference_scorer_parity_and_seed_namespace_isolation(self) -> None:
        """Findings 3 & 4: 0/19 reference scorer diff, disjoint seed namespaces across 1500 cycles, live/scripted rejection."""
        from evo_v4_worker import evaluate_arena_v4
        from evo_v5_reasoning_domains import AXES_V5

        # 1) Exact reference scorer equality on identical untrained model (0/19 tasks changed!)
        suite = ex.build_eval_suite_v5(n_per_task=8, seed_offset=8_100_000)
        net = CompiledEverEvoModel(make_internal_register_recurrent_host("gru_internal_reg", dim=64), seed=42).eval()
        with patch("evo_v4_worker._eval_bool_fixed15", return_value=0.0), \
             patch("evo_v4_worker._eval_timeseries_rollout", return_value=0.0), \
             patch("evo_v4_worker._eval_prog_branch", return_value=0.0):
            base_m, _ = evaluate_arena_v4(net, suite, torch.device("cpu"), batch_size=8)
            ee_m, _ = ex._eval_legacy_suite_compact(net, suite, torch.device("cpu"), batch_size=8)
        scored_keys = set(sum(AXES_V5.values(), ()))
        self.assertEqual(sum(ee_m[k]["accuracy"] != base_m[k]["accuracy"] for k in scored_keys), 0)

        # 2) Seed-only namespace disjointness across cycles 0..1499 (NEVER touches Evo10 1,440,000 or Evo8 80k!)
        for cyc_i in (0, 1, 160, 500, 1499):
            off = allocate_ever_evo_seed_offset("dev", slot_index=cyc_i)
            chk = validate_derived_seeds_disjoint("dev", off)
            self.assertTrue(chk["disjoint_from_all_protected"])
            self.assertNotIn(1_440_000, range(chk["knowledge_range"][0], chk["knowledge_range"][1]))
        # Colliding offset (Evo10 cycle-160 arithmetic = 1,440,000) MUST raise ValueError!
        with self.assertRaises(ValueError):
            validate_derived_seeds_disjoint("dev", 50_000 + 160 * 1000)
        with self.assertRaises(ValueError):
            validate_derived_seeds_disjoint("test", 0)

        # 3) Live + scripted rejection and strict file isolation
        cfg_bad = EverEvoConfig(workspace_dir=".", journal_mode="live", researcher=ResearcherConfig(mode="scripted"))
        with self.assertRaises(ValueError):
            cfg_bad.validate_mode_compatibility()
        cfg_live = EverEvoConfig(workspace_dir="ws", journal_mode="live", researcher=ResearcherConfig(mode="live_local"))
        cfg_demo = EverEvoConfig(workspace_dir="ws", journal_mode="offline_demo", researcher=ResearcherConfig(mode="scripted"))
        self.assertNotEqual(cfg_live.config_path(), cfg_demo.config_path())
        self.assertNotEqual(cfg_live.journal_path(), cfg_demo.journal_path())
        self.assertNotEqual(cfg_live.db_path(), cfg_demo.db_path())

    def test_09_v2_fenced_leases_pause_resume_budgets_and_multihost_promotion(self) -> None:
        """Findings 5 & 6: fenced leases, paused trial preservation, per-attempt retry billing, exploration floor & promotion gates."""
        td = Path(tempfile.mkdtemp(prefix="ever_evo_f56_"))
        try:
            st = EverEvoStore(td / "f56.sqlite", journal_mode="offline_demo")
            st.enqueue_job(job_id="j1", kind="train_eval", bucket="ai_trial", payload={"k": 1})
            l_old = st.lease_next_job("old", now_epoch=1.0, lease_ttl_seconds=1.0)
            l_new = st.lease_next_job("new", now_epoch=3.0, lease_ttl_seconds=100.0)
            self.assertNotEqual(l_old["attempt_id"], l_new["attempt_id"])
            # Stale fail & stale complete MUST be ignored!
            self.assertFalse(st.fail_job("j1", "old", "stale", actual_gpu_s=8.0, attempt_id=l_old["attempt_id"]))
            self.assertEqual(st.list_jobs()[0]["status"], "leased")
            self.assertFalse(st.complete_job("j1", "old", {"x": 1}, 1.0, attempt_id=l_old["attempt_id"]))
            # Active worker fails with 8s -> charged to budget_ledger!
            st.reserve_budget(charge_key="job:j1", bucket="ai_trial", reserved_gpu_s=5.0, job_id="j1")
            self.assertTrue(st.fail_job("j1", "new", "oom", actual_gpu_s=8.0, attempt_id=l_new["attempt_id"]))
            l_r = st.lease_next_job("new2", now_epoch=4.0, lease_ttl_seconds=100.0)
            self.assertTrue(st.complete_job("j1", "new2", {"ok": True}, 2.0, attempt_id=l_r["attempt_id"]))
            st.settle_budget("job:j1", 2.0)
            # Total = 1.0s (lease-bounded expired attempt 1: started=1.0, expires=2.0) + 8.0s (failed attempt 2) + 2.0s (succeeded attempt 3) = 11.0s!
            self.assertAlmostEqual(st.budget_summary()["ai_trial"]["actual_gpu_s"], 11.0, places=3)
            self.assertAlmostEqual(st.budget_summary()["ai_trial"]["estimated_lost_gpu_s"], 1.0, places=3)
            self.assertAlmostEqual(st.budget_summary()["ai_trial"]["measured_gpu_s"], 10.0, places=3)

            # Protected >=15% independent exploration floor AND protected 10% AI review room!
            bpol_no_room = BudgetPolicy(
                total_search_gpu_seconds=100.0, min_exploration_gpu_frac=0.15,
                max_ai_trial_gpu_frac=0.10, reserve_ai_review_room=False,
            )
            st_b = EverEvoStore(td / "bfloor.sqlite", journal_mode="offline_demo")
            st_b.reserve_budget(charge_key="ev1", bucket="evolution", reserved_gpu_s=80.0, budget_policy=bpol_no_room)
            with self.assertRaises(RuntimeError):
                st_b.reserve_budget(charge_key="ev2", bucket="evolution", reserved_gpu_s=10.0, budget_policy=bpol_no_room)
            # Exploration CAN still reserve inside its protected 15%!
            self.assertTrue(st_b.reserve_budget(charge_key="ex1", bucket="exploration", reserved_gpu_s=15.0, budget_policy=bpol_no_room))

            # With reserve_ai_review_room=True (default), evolution cannot starve EITHER 15% exploration OR 10% AI room!
            bpol_room = BudgetPolicy(
                total_search_gpu_seconds=100.0, min_exploration_gpu_frac=0.15,
                max_ai_trial_gpu_frac=0.10, reserve_ai_review_room=True,
            )
            st_br = EverEvoStore(td / "broom.sqlite", journal_mode="offline_demo")
            st_br.reserve_budget(charge_key="ev1", bucket="evolution", reserved_gpu_s=75.0, budget_policy=bpol_room)
            with self.assertRaises(RuntimeError):
                st_br.reserve_budget(charge_key="ev2", bucket="evolution", reserved_gpu_s=5.0, budget_policy=bpol_room)
            self.assertTrue(st_br.reserve_budget(charge_key="ex1", bucket="exploration", reserved_gpu_s=15.0, budget_policy=bpol_room))
            self.assertTrue(st_br.reserve_budget(charge_key="ai1", bucket="ai_trial", reserved_gpu_s=10.0, budget_policy=bpol_room))

            # Paused 4-job cycle MUST stay `running_trial` (NEVER `completed` with pending jobs!)
            st_p = EverEvoStore(td / "pause.sqlite", journal_mode="offline_demo")
            st_p.record_experiment({"row_key": "e1", "exp_id": "e1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            cfg_p = EverEvoConfig(workspace_dir=str(td), journal_mode="offline_demo")
            prop_m = {
                "motif_id": "M1", "ops": ["abs", "min"], "readable": "abs->min", "delta_overall": 0.03,
                "delta_stderr": 0.01, "unique_confirmed_archs": 4, "n_independent_families": 2,
                "nodes": [{"op": "abs", "bound": "tanh_clamp"}, {"op": "min", "bound": "none"}],
                "edges": [{"src": 0, "dst": 1, "delay": 1, "etype": "direct", "port": 0}],
                "successful_examples": [{"arch_id": "a1", "exp_ids": ["e1"]}],
            }
            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"recurring_motifs": [prop_m]}):
                c_enq = run_research_cycle(st_p, cfg_p, ScriptedResearcherClient(), cycle_index=1, stop_after_stage="enqueued", steps=1)
                self.assertEqual(c_enq["status"], "running_trial")
                st_p.set_paused(True)
                c_paused = run_research_cycle(st_p, cfg_p, ScriptedResearcherClient(), cycle_index=1, steps=1)
                self.assertEqual(c_paused["status"], "running_trial")
                self.assertEqual(st_p.queue_summary().get("pending"), 4)

            # Frozen policy, duplicate seeds, conflicting rows, zero swap_both, and quarantined compact protocol checks!
            def _row(q: float, sd: int = 1, h: str = "gru_internal_reg", both: float = 0.5, proto: str = EVER_EVO_EVAL_PROTOCOL_VERSION):
                return {
                    "host_id": h, "seed": sd, "stable": True,
                    "protocol": {"eval_protocol_version": proto, "stream_hash": f"sh_{sd}"},
                    "metrics": {"quality_q": q, "evo8_legacy_overall": 0.4, "world_swap_probe": {"both_correct_frac": both, "unchanged_incorrect_flip_rate": 0.05}},
                }
            pol_strict = PromotionPolicy(min_primary_delta=0.02, min_swap_both_if_external=0.15)
            pol_lax = PromotionPolicy(min_primary_delta=0.001, min_swap_both_if_external=0.0)
            # Frozen strict policy inside contract MUST override caller's lax policy!
            d_froz = evaluate_validation_batch(
                contract={"planned_seeds": [1, 2], "target_hosts": ["gru_internal_reg"], "promotion_policy": pol_strict.to_dict()},
                candidate_rows=[_row(0.31, 1), _row(0.31, 2)], control_rows=[_row(0.30, 1), _row(0.30, 2)], policy=pol_lax,
            )
            self.assertEqual(d_froz["verdict"], "negative_or_inconclusive")
            # Quarantined compact protocol rows rejected!
            d_q = evaluate_validation_batch(
                contract={"planned_seeds": [1, 2], "target_hosts": ["gru_internal_reg"], "promotion_policy": pol_strict.to_dict()},
                candidate_rows=[_row(0.5, 1, proto=LEGACY_QUARANTINED_PROTOCOL_VERSION), _row(0.5, 2)],
                control_rows=[_row(0.3, 1), _row(0.3, 2)], policy=pol_strict,
            )
            self.assertEqual(d_q["verdict"], "inconclusive_missing_runs")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_10_v2_vreg_arity_attributions_live_client_mock_and_ineval_bsp_trace(self) -> None:
        """Findings 7, 8, 9 & Historical Attribution: vreg guard, arity, forced-open 2-world, live HTTP mock, in-eval BSP trace."""
        # 1) Historical attribution: 86ed1ec5 exact min/max/rmsnorm edges & d17194ce faithful cell!
        lib = {bp.blueprint_id: bp for bp in build_seed_blueprint_library(dim=64)}
        mm = lib["bp_subgraph_evo8_minmax_branch_v1"].constituent_graph
        self.assertEqual(len(mm["edges"]), 5)  # includes rmsnorm self-loop!
        self.assertEqual([e["etype"] for e in mm["edges"]], ["scale", "direct", "linear", "direct", "scale"])
        self.assertIn("bp_cell_evo8_d17194ce_v1", lib)
        d17_ops = [n["op"] for n in lib["bp_cell_evo8_d17194ce_v1"].constituent_graph["nodes"]]
        self.assertIn("cos", d17_ops)
        self.assertIn("convex_lerp", d17_ops)

        # 2) Forced-open 2-world functional check across ALL 4 hosts AND unwired vreg_read rejection!
        pack = build_knowledge_suite_v10(split="smoke", n_per_task=8)["pack"].to_device(torch.device("cpu"))
        for hk in AVAILABLE_INTERNAL_HOSTS_V1:
            g_h = make_internal_register_recurrent_host(hk, dim=64)
            f_chk = verify_external_register_functional(g_h, pack)
            self.assertTrue(f_chk["functional"], msg=f"{hk}: {f_chk}")

        g_vreg = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
        g_vreg = replace(g_vreg, nodes=tuple(replace(n, op="vreg_read") if n.op == "reg_read" else n for n in g_vreg.nodes))
        self.assertFalse(verify_graph_v1(g_vreg)["valid"])
        with self.assertRaises(ValueError):
            CompiledEverEvoModel(g_vreg)

        # 3-input bilinear MUST be rejected by arity check; properly wired 2-input primitive bilinear MUST pass forced-open 2-world check!
        g_bad_bil = EverEvoGraph(
            nodes=(GraphNodeV1(64, "input"), GraphNodeV1(64, "reg_read"), GraphNodeV1(64, "bilinear"), GraphNodeV1(64, "output")),
            edges=(GraphEdgeV1(0, 1, 0), GraphEdgeV1(0, 2, 0, "linear", 0), GraphEdgeV1(2, 2, 1, "direct", 0), GraphEdgeV1(1, 2, 0, "direct", 1), GraphEdgeV1(2, 3, 0)),
        )
        self.assertFalse(verify_graph_v1(g_bad_bil)["valid"])
        from ever_evo.evolution import sample_primitive_scratch_graph
        rng_b = random.Random(1234)
        g_ok_bil = None
        for _ in range(100):
            cand_p = sample_primitive_scratch_graph(rng_b, dim=64)
            if cand_p.metadata.get("core_op") == "bilinear":
                g_ok_bil = cand_p
                break
        self.assertIsNotNone(g_ok_bil)
        self.assertTrue(verify_graph_v1(g_ok_bil)["valid"])
        bil_chk = verify_external_register_functional(g_ok_bil, pack)
        self.assertTrue(bil_chk["functional"], msg=f"primitive bilinear failed forced-open check: {bil_chk}")

        # 3) Exact loopback URL parsing, blueprint identity conflict, and live local HTTP mock with 400 JSON fallback + two-pass proposal!
        with self.assertRaises(ValueError):
            validate_local_endpoint_url("http://localhost.invalid/v1")
        with self.assertRaises(ValueError):
            validate_local_endpoint_url("http://localhost@evil.com/v1")
        validate_local_endpoint_url("http://127.0.0.1:8001/v1")

        td = Path(tempfile.mkdtemp(prefix="ever_evo_f89_"))
        try:
            st = EverEvoStore(td / "f8.sqlite", journal_mode="offline_demo")
            st.record_experiment({"row_key": "e1", "exp_id": "e1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            st.register_blueprint(
                blueprint_id="bp_id_1", version=1, canonical_hash="a" * 64, name="Orig", kind="subgraph",
                status="observed", spec={"a": 1}, decision_key="k1",
            )
            with self.assertRaises(ValueError):
                st.register_blueprint(
                    blueprint_id="bp_id_1", version=1, canonical_hash="b" * 64, name="Conflict", kind="subgraph",
                    status="observed", spec={"a": 2}, decision_key="k2",
                )

            # Spin up a tiny loopback mock server testing GET /v1/models, HTTP 400 response_format fallback, and valid 2-pass proposal!
            valid_prop = ScriptedResearcherClient().chat_json("", {
                "target_dim": 64,
                "evidence_packet": {"recurring_motifs": [{
                    "motif_id": "M1", "ops": ["abs", "min"], "readable": "abs->min", "delta_overall": 0.03,
                    "delta_stderr": 0.01, "unique_confirmed_archs": 4, "n_independent_families": 2,
                    "nodes": [{"op": "abs", "bound": "tanh_clamp"}, {"op": "min", "bound": "none"}],
                    "edges": [{"src": 0, "dst": 1, "delay": 1, "etype": "direct", "port": 0}],
                    "successful_examples": [{"arch_id": "a1", "exp_ids": ["e1"]}],
                }]},
            })[0]
            call_log = {"rf_400_triggered": False, "saw_schema": False}

            class _MockHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    pass
                def do_GET(self):
                    if self.path.endswith("/models"):
                        body = json.dumps({"data": [{"id": "deepseek-v4.1-flash-1214-local"}]}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)
                def do_POST(self):
                    ln = int(self.headers.get("Content-Length", "0"))
                    req_j = json.loads(self.rfile.read(ln).decode("utf-8"))
                    if "response_format" in req_j:
                        call_log["rf_400_triggered"] = True
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(b'{"error":"response_format unsupported"}')
                        return
                    user_obj = json.loads(req_j["messages"][1]["content"])
                    if "proposal_schema" in user_obj or "critic_schema" in user_obj:
                        call_log["saw_schema"] = True
                    out_obj = {"verdict": "approve", "identified_confounders": ["lineage"], "cheaper_falsification_test": "ctrl"} if "proposal_to_critique" in user_obj else valid_prop
                    body = json.dumps({
                        "choices": [{"message": {"content": json.dumps(out_obj)}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
            port = srv.server_address[1]
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            try:
                cli = LiveDeepSeekClient(ResearcherConfig(mode="live_local", base_url=f"http://127.0.0.1:{port}/v1"))
                self.assertEqual(cli.discover_model_id(), "deepseek-v4.1-flash-1214-local")
                cfg_l = EverEvoConfig(workspace_dir=str(td), journal_mode="offline_demo", researcher=ResearcherConfig(mode="live_local", base_url=f"http://127.0.0.1:{port}/v1"))
                with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"ids": ["e1"]}):
                    cyc_l = run_research_cycle(st, cfg_l, cli, cycle_index=1, stop_after_stage="validated", steps=1)
                self.assertEqual(cyc_l["status"], "validated")
                self.assertTrue(call_log["rf_400_triggered"])
                self.assertTrue(call_log["saw_schema"])
            finally:
                srv.shutdown()
                srv.server_close()

            # 4) In-eval BSP trace reports 0 records when skip gate is forced closed!
            from evo_v10_hosts import Evo10HostedModel, RegisterInterfaceGeneV10
            iface = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update")
            fb = Evo10HostedModel("host_evo8_d17194ce", iface, seed=11).eval()
            with torch.no_grad():
                fb.read1.skip_head.weight.zero_()
                fb.read1.skip_head.bias.fill_(-100.0)
            tr = trace_per_token_record_weights(fb, torch.arange(16).reshape(2, 8), pack, torch.tensor([0, 0]))
            self.assertEqual(sum(t["mean_read_prob"] == 0.0 for t in tr), 7)
            self.assertEqual(sum(len(t["top_records_prompt0"]) for t in tr), 0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_11_v3_all_p1_p2_regressions_protocol_stability_ancestry_retry_solo_and_priors(self) -> None:
        """v3 regressions for ALL 10 findings from Astra's ever_evo_v2_review.md."""
        from ever_evo.evolution import fit_markov_op_prior, sample_primitive_scratch_graph
        from ever_evo.executor import retime_checkpoint_solo
        from ever_evo.graph_ir import expand_all_components
        from ever_evo.miner import aggregate_dev_architectures

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v3_reg_"))
        try:
            # 1) P2-9: Equivalent wrapped, expanded, and renamed graphs MUST share identical canonical_hash (executable_hash),
            #    while intentionally distinct operand orders / delays / disabled-access controls differ!
            g_wrap = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            g_exp = expand_all_components(g_wrap)
            g_ren = replace(g_wrap, name="totally_renamed_gru_alias")
            g_dis = make_internal_register_recurrent_host("gru_internal_reg", dim=64, access_disabled=True)
            g_del = rewire_edge(g_wrap, 1, new_delay=2)
            self.assertEqual(g_wrap.canonical_hash, g_exp.canonical_hash)
            self.assertEqual(g_wrap.canonical_hash, g_ren.canonical_hash)
            self.assertNotEqual(g_wrap.representation_hash, g_exp.representation_hash)
            self.assertNotEqual(g_wrap.canonical_hash, g_dis.canonical_hash)
            self.assertNotEqual(g_wrap.canonical_hash, g_del.canonical_hash)

            # 2) P1-1: Workspace discovery evaluation contract blocks smoke -> dev protocol mixing,
            #    and miner/archive separate protocol groups even if injected directly!
            st_mix = EverEvoStore(td / "mix.sqlite", journal_mode="offline_demo")
            cfg_mix = EverEvoConfig(workspace_dir=str(td), journal_mode="offline_demo")

            def _sim_trial(g, **p):
                proto = {
                    "split": p["split"], "steps": p["steps"], "batch_size": p["batch_size"],
                    "seed_offset": p["seed_offset"], "arena_mix": p["arena_mix"], "eval_n": p["eval_n"],
                    "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                    "stream_hash": f"st_{p['seed']}",
                }
                return {
                    "exp_id": p["exp_id"], "canonical_hash": g.canonical_hash, "seed": p["seed"],
                    "arch_id": f"EE_{g.canonical_hash[:12]}", "role": p["role"], "seconds": 2.0, "stable": True,
                    "protocol": proto,
                    "metrics": {
                        "quality_q": 0.42 if p["role"] == "candidate" else 0.30,
                        "evo8_legacy_overall": 0.35,
                        "world_swap_probe": {"both_correct_frac": 0.60, "unchanged_incorrect_flip_rate": 0.08},
                    },
                    "cost": {"parameters": 90_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                }

            with patch.object(ex, "run_ever_evo_trial", _sim_trial):
                run_continuous_campaign(st_mix, cfg_mix, max_rounds=1, steps=4, batch_size=32, eval_n=8, split="smoke", enable_ai_review=False)
                with self.assertRaises(ValueError):
                    run_continuous_campaign(st_mix, cfg_mix, max_rounds=1, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)

            # Direct DB injection of mixed smoke + dev rows for the SAME arch MUST NOT merge into confirmed!
            st_sep = EverEvoStore(td / "sep.sqlite", journal_mode="offline_demo")
            for sd, sp, steps_v, evn_v in ((6101, "smoke", 4, 8), (6102, "dev", 1800, 64)):
                st_sep.record_experiment({
                    "row_key": f"ever_evo:mix_a:s{sd}:{sp}", "exp_id": f"ee:mix_a:s{sd}:{sp}",
                    "source_version": "ever_evo", "arch_id": f"EE_{g_wrap.canonical_hash[:12]}",
                    "canonical_hash": g_wrap.canonical_hash, "split": sp, "rung": 2, "seed": sd, "stable": True,
                    "stage": "evolution", "mode": "primitive_scratch", "host_id": "gru_internal_reg",
                    "genome": g_wrap.to_dict(),
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "split": sp, "steps": steps_v, "batch_size": 32, "eval_n": evn_v, "arena_mix": "v5_reasoning"},
                    "metrics": {"quality_q": 0.4}, "cost": {"parameters": 1000, "total_state_floats": 128, "tokens_per_second": 1000.0},
                })
            arch_sep = build_measured_population_archive(st_sep, min_seeds_confirmed=2)
            self.assertEqual(arch_sep["n_confirmed_archs"], 0)
            conf_m, _ = aggregate_dev_architectures(st_sep, source_version="ever_evo", min_seeds_ever_evo=2)
            self.assertEqual(len(conf_m), 0)

            # 3) P1-4: Every-founder ancestry cap strictly enforces cap across ALL contributing founders (NEVER drops cap!)
            entries = [
                {
                    "canonical_hash": f"h{i}", "quality_q": 1.0 - i / 100.0, "confirmed": True, "swap_both": 0.0,
                    "root_founders": [f"u{i}", "zshared"] if i < 8 else [f"u{i}"],
                }
                for i in range(16)
            ]
            chosen = select_parents_with_ancestry_cap({"entries": entries}, random.Random(1), k=8, max_founder_share=0.5)
            self.assertEqual(len(chosen), 8)
            self.assertLessEqual(sum("zshared" in p["root_founders"] for p in chosen), 4)
            # When ONLY capped founders exist, selector stops at the cap rather than violating it!
            only_shared = entries[:8]
            chosen_capped = select_parents_with_ancestry_cap({"entries": only_shared}, random.Random(1), k=8, max_founder_share=0.5)
            self.assertLessEqual(len(chosen_capped), 4)

            # 4) P1-8: Retry admission re-checks active budget cap and settles pending reservation cleanly!
            st_ret = EverEvoStore(td / "retry_cap.sqlite", journal_mode="offline_demo")
            bpol_r = BudgetPolicy(total_search_gpu_seconds=100.0, max_ai_trial_gpu_frac=0.10)
            st_ret.reserve_budget(charge_key="job:r1", bucket="ai_trial", reserved_gpu_s=10.0, job_id="r1", budget_policy=bpol_r)
            st_ret.enqueue_job(job_id="r1", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=10.0)
            lj = st_ret.lease_next_job("w1")
            st_ret.fail_job("r1", "w1", "interrupted", actual_gpu_s=10.0, attempt_id=lj["attempt_id"])
            self.assertIsNone(st_ret.lease_next_job("w2"))
            self.assertAlmostEqual(st_ret.budget_summary()["ai_trial"]["committed_gpu_s"], 10.0, places=3)

            # 5) P2-10: True conditional Markov prior, matched shuffled-score control, and checkpoint solo re-timing (no retrain!)
            st_pr = EverEvoStore(td / "priors.sqlite", journal_mode="offline_demo")
            for idx_h, hk in enumerate(AVAILABLE_INTERNAL_HOSTS_V1):
                gh = make_internal_register_recurrent_host(hk, dim=64)
                st_pr.record_experiment({
                    "row_key": f"ever_evo:{hk}:s6101:dev", "exp_id": f"ee:{hk}:s6101",
                    "source_version": "ever_evo", "arch_id": f"EE_{gh.canonical_hash[:12]}",
                    "canonical_hash": gh.canonical_hash, "split": "dev", "rung": 2, "seed": 6101, "stable": True,
                    "stage": "evolution", "mode": "primitive_scratch", "host_id": hk,
                    "root_founders": list(gh.root_founders), "genome": gh.to_dict(),
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "split": "dev", "steps": 1800, "batch_size": 128, "eval_n": 64, "arena_mix": "v5_reasoning"},
                    "metrics": {"quality_q": 0.30 + 0.1 * idx_h}, "cost": {"parameters": 90_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                })
            arch_pr = build_measured_population_archive(st_pr)
            mk_true = fit_markov_op_prior(arch_pr)
            mk_shuf = fit_markov_op_prior(arch_pr, shuffle_scores_rng=random.Random(9))
            self.assertTrue(mk_true["active"] and len(mk_true["cond_transitions"]) > 0)
            self.assertTrue(mk_shuf["active"] and mk_shuf["shuffled"])
            props_pr = build_evolution_proposals(st_pr, random.Random(3), dim=64, n_proposals=6)
            strats_pr = [p["strategy"] for p in props_pr]
            self.assertIn("primitive_scratch", strats_pr)
            self.assertIn("markov_guided", strats_pr)
            self.assertIn("shuffled_prior_ctrl", strats_pr)
            # Pure primitive_scratch is strictly unweighted!
            g_unw = sample_primitive_scratch_graph(random.Random(5), dim=64, markov_prior=None)
            self.assertFalse(g_unw.metadata["markov_guided"])
            self.assertFalse(g_unw.metadata["shuffled_prior_ctrl"])

            # Checkpoint solo re-timing loads trained checkpoint WITHOUT retraining!
            ckpt_p = td / "trained_finalist.pt"
            res_tr = ex.run_ever_evo_trial(
                g_wrap, seed=6101, steps=2, batch_size=32, eval_n=8,
                stream_cache_dir=td / "streams", split="smoke", device_str="cpu",
                save_checkpoint_path=ckpt_p,
            )
            self.assertTrue(ckpt_p.exists())
            self.assertIn("setup_seconds", res_tr["cost"])
            self.assertIn("train_seconds", res_tr["cost"])
            solo_r = retime_checkpoint_solo(ckpt_p, device_str="cpu", warmup_iters=1, measure_iters=3, batch_size=8, seq_len=16)
            self.assertTrue(solo_r["loaded_checkpoint"])
            self.assertFalse(solo_r["retrained"])
            self.assertGreater(solo_r["solo_infer_tokens_per_second"], 0.0)
            self.assertGreater(solo_r["solo_batch1_decode_ms_per_tok"], 0.0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_12_v3_integrated_bounded_4gpu_fault_campaign(self) -> None:
        """Astra's requested integrated 4-GPU bounded fault campaign:
        - Automatic review triggers & completes inside rolling budget with matched training & specialist transfer/decision
        - One failed scientific seed demotes unstable leader & promotes next candidate
        - One child subprocess exit surfaces visibly (RuntimeError) & reclaims leases
        - One interrupted critic resumes without regenerating proposer reply or forgetting tokens
        - One mid-transaction restart rolls back atomically & reproduces exact queue conservation
        - Verifies parent eligibility, 100% ancestry resolution, retry limits, and zero holdout access!
        """
        from ever_evo.researcher import EndpointUnavailableError

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v3_fault4gpu_"))
        try:
            hw4 = replace(HARDWARE_PRESETS["h200_4gpu_shared"], concurrent_jobs_per_gpu=1)
            bpol = BudgetPolicy(
                total_search_gpu_seconds=36_000.0,
                max_ai_trial_gpu_frac=0.10,
                min_exploration_gpu_frac=0.15,
                reserve_ai_review_room=True,
                review_trigger_new_evals=12,
                review_trigger_hours=6.0,
                review_trigger_budget_frac=0.25,
            )
            cfg = EverEvoConfig(
                workspace_dir=str(td),
                journal_mode="offline_demo",
                hardware=hw4,
                budget=bpol,
            )
            st = EverEvoStore(cfg.db_path(), journal_mode="offline_demo")

            # 1) Fault A: Mid-transaction restart at `rng_state` during round 1 -> atomic rollback (0 queued jobs!),
            #    then clean resume through 4 rounds with 1 failed scientific seed AND 1 interrupted critic!
            orig_set_kv = st.set_kv
            injected_crash = {"fired": False}

            def _crash_once_rng(k, *args, **kwargs):
                if k == "rng_state" and not injected_crash["fired"]:
                    injected_crash["fired"] = True
                    raise SystemExit("simulated_power_loss_mid_round_tx")
                return orig_set_kv(k, *args, **kwargs)

            def _sim_4gpu_trial(g, **p):
                proto = {
                    "split": p["split"], "steps": p["steps"], "batch_size": p["batch_size"],
                    "seed_offset": p["seed_offset"], "arena_mix": p["arena_mix"], "eval_n": p["eval_n"],
                    "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                    "stream_hash": f"stream_{p['seed']}",
                }
                # Inject 1 scientific failure on the very first multi-seed confirmation!
                if p["role"] == "multiseed_confirmation" and "_r002_" in p["exp_id"]:
                    return {
                        "exp_id": p["exp_id"], "canonical_hash": g.canonical_hash, "seed": p["seed"],
                        "arch_id": f"EE_{g.canonical_hash[:12]}", "role": p["role"], "seconds": 250.0,
                        "stable": False, "abort_reason": "eval_state_blowup", "protocol": proto,
                        "metrics": {}, "cost": {"parameters": 95_000, "total_state_floats": 256, "tokens_per_second": 150_000.0},
                    }
                if "_r001_p00_" in p["exp_id"]:
                    q = 0.72
                elif p["role"] == "candidate":
                    q = 0.48
                elif p["role"] == "matched_control":
                    q = 0.34
                else:
                    q = 0.36
                return {
                    "exp_id": p["exp_id"], "canonical_hash": g.canonical_hash, "seed": p["seed"],
                    "arch_id": f"EE_{g.canonical_hash[:12]}", "role": p["role"], "seconds": 250.0,
                    "stable": True, "protocol": proto,
                    "metrics": {
                        "quality_q": q, "evo8_legacy_overall": 0.42,
                        "world_swap_probe": {"both_correct_frac": 0.62, "unchanged_incorrect_flip_rate": 0.08},
                    },
                    "cost": {"parameters": 95_000, "total_state_floats": 256, "tokens_per_second": 180_000.0},
                }

            # Trigger mid-round transaction crash -> verify full atomic rollback (0 jobs persisted!)
            with patch.object(st, "set_kv", _crash_once_rng), patch.object(ex, "run_ever_evo_trial", _sim_4gpu_trial):
                try:
                    run_continuous_campaign(
                        st, cfg, max_rounds=1, steps=1800, batch_size=128, eval_n=64, dim=64,
                        split="dev", device_str="cuda", allow_simulated_devices=True,
                    )
                except SystemExit:
                    pass
            self.assertEqual(len(st.list_jobs()), 0)

            # 2) Fault B: Interrupted critic on the first automatic review call -> resumes cleanly on next round
            #    without regenerating proposer reply or forgetting tokens, completes matched trial, and promotes specialist!
            orig_chat = ScriptedResearcherClient.chat_json
            critic_outage = {"fired": False, "proposer_calls": 0, "critic_calls": 0}

            def _flaky_critic(self_cli, sys_p, user_p, **kw):
                if "proposal_to_critique" in user_p:
                    critic_outage["critic_calls"] += 1
                    if not critic_outage["fired"]:
                        critic_outage["fired"] = True
                        raise EndpointUnavailableError("simulated_critic_outage")
                else:
                    critic_outage["proposer_calls"] += 1
                return orig_chat(self_cli, sys_p, user_p, **kw)

            with patch.object(ex, "run_ever_evo_trial", _sim_4gpu_trial), \
                 patch.object(ScriptedResearcherClient, "chat_json", _flaky_critic):
                res = run_continuous_campaign(
                    st, cfg, max_rounds=5, steps=1800, batch_size=128, eval_n=64, dim=64,
                    split="dev", device_str="cuda", allow_simulated_devices=True,
                )

            # Verify 4 simulated GPUs executed work & automatic review triggered and completed after critic recovery!
            self.assertEqual(len(res["worker_slots"]), 4)
            self.assertTrue(critic_outage["fired"])
            cycles = st.list_cycles()
            self.assertGreaterEqual(len(cycles), 1)
            c1 = cycles[0]
            self.assertEqual(c1["status"], "completed")
            self.assertEqual(c1["decision"]["verdict"], "validated_specialist")
            # Critic outage resumed WITHOUT calling proposer a second time for cycle 1!
            self.assertEqual(c1["token_cost"]["n_passes"], 2)

            # Verify failed scientific seed (Round 2 confirm) demoted leader & Round 3+ promoted next eligible candidates!
            cfm_jobs = [j for j in st.list_jobs() if j["payload"].get("role") == "multiseed_confirmation"]
            self.assertGreaterEqual(len(cfm_jobs), 3)
            arch = build_measured_population_archive(st, eligible_for_breeding_only=True)
            failed_hashes = {j["result"]["canonical_hash"] for j in cfm_jobs if not j["result"]["stable"]}
            self.assertTrue(bool(failed_hashes))
            self.assertFalse(any(e["canonical_hash"] in failed_hashes for e in arch["entries"]))

            # Verify parent eligibility: ZERO AI trial or matched_control rows appear in breeding archive!
            ai_exp_ids = {
                r["exp_id"] for r in st.query_experiments(source_version="ever_evo")
                if r["stage"] == "ai_trial" or r["mode"] in ("candidate", "matched_control")
            }
            self.assertGreaterEqual(len(ai_exp_ids), 4)
            archive_exp_ids = {eid for e in arch["entries"] for eid in e["exp_ids"]}
            self.assertEqual(ai_exp_ids & archive_exp_ids, set())

            # Verify 100% ancestry resolution across ALL measured parent links!
            all_ee = st.query_experiments(source_version="ever_evo")
            h_to_aid = {r["canonical_hash"]: r["arch_id"] for r in all_ee}
            parent_pairs = [(r["arch_id"], h_to_aid[p]) for r in all_ee for p in r["parent_ids"] if p in h_to_aid]
            self.assertGreater(len(parent_pairs), 0)
            resolved_cnt = sum(
                any(a["arch_id"] == pid and a["found_in_db"] for a in trace_ancestry(st, aid, source_version="ever_evo")["ancestors"])
                for aid, pid in parent_pairs
            )
            self.assertEqual(resolved_cnt, len(parent_pairs))

            # Verify queue conservation (0 stranded pending/leased jobs) and sealed holdout count == 0!
            qsum = st.queue_summary()
            self.assertEqual(qsum.get("pending", 0), 0)
            self.assertEqual(qsum.get("leased", 0), 0)
            self.assertEqual(len(st.query_experiments(include_sealed_holdouts=True)) - len(st.query_experiments(include_sealed_holdouts=False)), 0)

            # 3) Fault C: Subprocess child failure surfaces visibly with RuntimeError (zero silent completion!)
            st_sub = EverEvoStore(td / "sub_fail.sqlite", journal_mode="offline_demo")
            cfg_sub = EverEvoConfig(workspace_dir=str(td / "sub_ws"), journal_mode="offline_demo")
            with patch.object(
                MultiDeviceWorkerPool, "_run_subprocess_pool",
                return_value=[{"worker_id": "worker_cpu_c0", "returncode": 1, "stderr": "simulated_child_crash"}],
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    run_continuous_campaign(st_sub, cfg_sub, max_rounds=1, use_subprocesses=True, enable_ai_review=False)
                self.assertIn("simulated_child_crash", str(ctx.exception))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_13_v4_restart_expiry_crosshost_drift_selfcross_and_solo_ledger(self) -> None:
        """v4 regressions for ALL 6 findings from Astra's ever_evo_v3_review.md (3 P1 + 3 P2)."""
        from ever_evo.executor import retime_checkpoint_solo

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v4_reg_"))
        try:
            # 1) P1-1: Restart BEFORE lease expiry blocks cleanly (zero round-2 advancement);
            #    restart AFTER lease expiry (with the previously-leased job made the #1 best parent!)
            #    reconciles round 1 FIRST and generates IDENTICAL round-2 proposals to a clean 2-round run!
            def _make_trial_best_p00():
                def _fn(g, **p):
                    proto = {
                        "split": p["split"], "steps": p["steps"], "batch_size": p["batch_size"],
                        "seed_offset": p["seed_offset"], "arena_mix": p["arena_mix"], "eval_n": p["eval_n"],
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "stream_hash": f"st_{p['seed']}",
                    }
                    # Make the very first leased job (p00) the decisive #1 parent!
                    q = 0.85 if "_r001_p00_" in p["exp_id"] else 0.30
                    return {
                        "exp_id": p["exp_id"], "canonical_hash": g.canonical_hash, "seed": p["seed"],
                        "arch_id": f"EE_{g.canonical_hash[:12]}", "role": p["role"], "seconds": 2.0, "stable": True,
                        "protocol": proto,
                        "metrics": {"quality_q": q, "evo8_legacy_overall": 0.4, "world_swap_probe": {"both_correct_frac": 0.6, "unchanged_incorrect_flip_rate": 0.05}},
                        "cost": {"parameters": 90_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                    }
                return _fn

            cfg_clean = EverEvoConfig(workspace_dir=str(td / "clean2"), journal_mode="offline_demo")
            st_clean = EverEvoStore(cfg_clean.db_path(), journal_mode="offline_demo")
            with patch.object(ex, "run_ever_evo_trial", _make_trial_best_p00()):
                run_continuous_campaign(st_clean, cfg_clean, max_rounds=2, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)

            cfg_int = EverEvoConfig(workspace_dir=str(td / "interrupted2"), journal_mode="offline_demo")
            st_int = EverEvoStore(cfg_int.db_path(), journal_mode="offline_demo")
            orig_drain = MultiDeviceWorkerPool.drain_pending

            def _crash_after_lease(pool, *a, **kw):
                if st_int.count_runnable_jobs():
                    assert st_int.lease_next_job("dead_worker", lease_ttl_seconds=1800.0)
                    raise SystemExit("simulated_crash_with_active_lease")
                return orig_drain(pool, *a, **kw)

            with patch.object(MultiDeviceWorkerPool, "drain_pending", _crash_after_lease), \
                 patch.object(ex, "run_ever_evo_trial", _make_trial_best_p00()):
                try:
                    run_continuous_campaign(st_int, cfg_int, max_rounds=1, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)
                except SystemExit:
                    pass

            # Immediate restart BEFORE lease expiry: MUST stay blocked on round 1 with ZERO round-2 jobs!
            with patch.object(ex, "run_ever_evo_trial", _make_trial_best_p00()):
                r_pre = run_continuous_campaign(st_int, cfg_int, max_rounds=1, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)
            self.assertEqual(r_pre["rounds_completed"], [])
            self.assertEqual(r_pre["blocked_on_unreconciled_round"], 1)
            self.assertEqual(len(st_int.list_jobs(batch_id="explore_r002")), 0)

            # Now simulate lease expiry (fence/expire the dead worker) & restart with max_rounds=2 ->
            # recovers round 1 (including best parent p00!) AND generates IDENTICAL round-2 proposals!
            fenced = st_int.fence_dead_worker("dead_worker", "confirmed_dead")
            self.assertEqual(len(fenced), 1)
            with patch.object(ex, "run_ever_evo_trial", _make_trial_best_p00()):
                r_post = run_continuous_campaign(st_int, cfg_int, max_rounds=2, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)
            self.assertEqual([x["round"] for x in r_post["rounds_completed"]], [1, 2])
            self.assertEqual(r_post["last_reconciled_round"], 2)
            r2_clean = {(j["job_id"], j["payload"]["graph"]["canonical_hash"]) for j in st_clean.list_jobs(batch_id="explore_r002")}
            r2_int = {(j["job_id"], j["payload"]["graph"]["canonical_hash"]) for j in st_int.list_jobs(batch_id="explore_r002")}
            self.assertEqual(r2_clean, r2_int)

            # 2) P1-2: Restarting 2 hours vs 12 hours after expiry MUST produce IDENTICAL lease-bounded charges,
            #    charged exactly once, separating measured vs estimated_lost! Same rule for explicit dead-worker fencing!
            charges_by_delay = {}
            for lbl, delay_s in (("2h", 7200.0), ("12h", 43200.0)):
                st_ex = EverEvoStore(td / f"exp_{lbl}.sqlite", journal_mode="offline_demo")
                bpol = BudgetPolicy(total_search_gpu_seconds=36_000.0, max_ai_trial_gpu_frac=0.10)
                st_ex.reserve_budget(charge_key="job:r", bucket="ai_trial", reserved_gpu_s=90.0, job_id="r", budget_policy=bpol)
                st_ex.enqueue_job(job_id="r", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=90.0)
                t0 = 1_700_000_000.0
                lj = st_ex.lease_next_job("died", now_epoch=t0, lease_ttl_seconds=1800.0)
                self.assertIsNotNone(lj)
                lk = st_ex.lease_next_job("restart", now_epoch=t0 + delay_s)
                self.assertIsNotNone(lk)
                charges_by_delay[lbl] = st_ex.budget_summary()["ai_trial"]
            self.assertEqual(charges_by_delay["2h"], charges_by_delay["12h"])
            self.assertAlmostEqual(charges_by_delay["12h"]["estimated_lost_gpu_s"], 1800.0, places=3)
            self.assertAlmostEqual(charges_by_delay["12h"]["measured_gpu_s"], 0.0, places=3)
            self.assertAlmostEqual(charges_by_delay["12h"]["committed_gpu_s"], 1890.0, places=3)

            # Explicit dead-worker recovery at t0 + 43200 ALSO bounds strictly by lease_expires_epoch (1800s)!
            st_fw = EverEvoStore(td / "fence_12h.sqlite", journal_mode="offline_demo")
            st_fw.reserve_budget(charge_key="job:fw", bucket="ai_trial", reserved_gpu_s=90.0, job_id="fw", budget_policy=BudgetPolicy())
            st_fw.enqueue_job(job_id="fw", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=90.0)
            st_fw.lease_next_job("died", now_epoch=1_700_000_000.0, lease_ttl_seconds=1800.0)
            st_fw.fence_dead_worker("died", "dead", now_epoch=1_700_000_000.0 + 43200.0)
            self.assertAlmostEqual(st_fw.budget_summary()["ai_trial"]["estimated_lost_gpu_s"], 1800.0, places=3)

            # 3) P1-3: Cross-host transfer: BOTH failed second host (dormant hypothesis, retained GRU specialist,
            #    accurate evidence packet & scripted follow-up host selection) AND passing second host (validated_general)!
            m_seed = {
                "motif_id": "M1", "ops": ["abs", "min"], "readable": "abs->min", "delta_overall": 0.03,
                "delta_stderr": 0.01, "unique_confirmed_archs": 4, "n_independent_families": 2,
                "nodes": [{"op": "abs", "bound": "tanh_clamp"}, {"op": "min", "bound": "none"}],
                "edges": [{"src": 0, "dst": 1, "delay": 1, "etype": "direct", "port": 0}],
                "successful_examples": [{"arch_id": "a1", "exp_ids": ["id1"]}],
            }
            p_base = ScriptedResearcherClient().chat_json("", {"evidence_packet": {"recurring_motifs": [m_seed]}, "target_dim": 64})[0]

            class _ApproveCli:
                def __init__(self, prop):
                    self._p = prop
                def chat_json(self, sys_p, user_p):
                    return ({"verdict": "approve"} if "proposal_to_critique" in user_p else self._p), {}

            def _make_host_trial(*, cand_q: float, cand_both: float):
                def _fn(g, **kw):
                    proto = {
                        "split": kw["split"], "steps": kw["steps"], "batch_size": kw["batch_size"],
                        "seed_offset": kw["seed_offset"], "arena_mix": kw["arena_mix"], "eval_n": kw["eval_n"],
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "stream_hash": f"sh_{kw['seed']}",
                    }
                    is_c = kw["role"] == "candidate"
                    return {
                        "exp_id": kw["exp_id"], "canonical_hash": g.canonical_hash, "seed": kw["seed"],
                        "arch_id": f"EE_{g.canonical_hash[:12]}", "role": kw["role"], "seconds": 2.0, "stable": True,
                        "protocol": proto,
                        "metrics": {
                            "quality_q": cand_q if is_c else 0.30, "evo8_legacy_overall": 0.40,
                            "world_swap_probe": {"both_correct_frac": cand_both if is_c else 0.50, "unchanged_incorrect_flip_rate": 0.08},
                        },
                        "cost": {"parameters": 90_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                    }
                return _fn

            # Case 3a: Losing second host (Hilbert fails, GRU specialist retained, packet reports Hilbert dormant!)
            st_fail2 = EverEvoStore(td / "hosts_fail2.sqlite", journal_mode="offline_demo")
            cfg_h = EverEvoConfig(workspace_dir=str(td / "hosts_fail2_ws"), journal_mode="offline_demo")
            st_fail2.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                 patch.object(ex, "run_ever_evo_trial", _make_host_trial(cand_q=0.45, cand_both=0.65)):
                c1_ok = run_research_cycle(st_fail2, cfg_h, _ApproveCli(p_base), cycle_index=1, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
            self.assertEqual(c1_ok["decision"]["verdict"], "validated_specialist")
            pkt1 = ResearchToolbox(st_fail2).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            nxt_prop = ScriptedResearcherClient().chat_json("", {"evidence_packet": pkt1, "target_dim": 64})[0]
            self.assertEqual(nxt_prop["target_host"], "hilbert_internal_reg")
            p_reuse = {**p_base, "action": "request_experiment", "reuse_blueprint_id": p_base["blueprint"]["blueprint_id"], "reuse_blueprint_version": 1, "target_host": "hilbert_internal_reg"}
            p_reuse.pop("blueprint")
            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                 patch.object(ex, "run_ever_evo_trial", _make_host_trial(cand_q=0.10, cand_both=0.0)):
                c2_lose = run_research_cycle(st_fail2, cfg_h, _ApproveCli(p_reuse), cycle_index=2, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
            self.assertEqual(c2_lose["decision"]["verdict"], "negative_or_inconclusive")
            self.assertEqual(c2_lose["decision"]["qualifying_families"], [])
            self.assertEqual(c2_lose["decision"]["library_decision"]["verdict"], "validated_specialist")
            self.assertEqual(st_fail2.get_blueprint(p_base["blueprint"]["blueprint_id"], 1)["status"], "validated")
            pkt2 = ResearchToolbox(st_fail2).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            self.assertEqual([(h["target_host"], h["status"], h["host_qualified"]) for h in pkt2["previous_hypotheses"]], [
                ("gru_internal_reg", "validated", True),
                ("hilbert_internal_reg", "dormant", False),
            ])

            # Case 3b: Passing second host on SAME dev protocol -> promotes cleanly to `validated_general` across 2 families!
            st_pass2 = EverEvoStore(td / "hosts_pass2.sqlite", journal_mode="offline_demo")
            cfg_hp = EverEvoConfig(workspace_dir=str(td / "hosts_pass2_ws"), journal_mode="offline_demo")
            st_pass2.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                 patch.object(ex, "run_ever_evo_trial", _make_host_trial(cand_q=0.45, cand_both=0.65)):
                run_research_cycle(st_pass2, cfg_hp, _ApproveCli(p_base), cycle_index=1, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
                c2_win = run_research_cycle(st_pass2, cfg_hp, _ApproveCli(p_reuse), cycle_index=2, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
            self.assertEqual(c2_win["decision"]["verdict"], "validated_general")
            self.assertEqual(c2_win["decision"]["qualifying_families"], ["gru", "hilbert_evo5"])
            pkt_w = ResearchToolbox(st_pass2).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            self.assertEqual([(h["target_host"], h["status"], h["host_qualified"]) for h in pkt_w["previous_hypotheses"]], [
                ("gru_internal_reg", "validated", True),
                ("hilbert_internal_reg", "validated", True),
            ])

            # 4) P2-4: Drifted returned protocol fields recompute their true fingerprint & fail validation!
            st_dr = EverEvoStore(td / "drift.sqlite", journal_mode="offline_demo")
            cfg_dr = EverEvoConfig(workspace_dir=str(td / "drift_ws"), journal_mode="offline_demo")
            st_dr.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            base_ok_fn = _make_host_trial(cand_q=0.45, cand_both=0.65)
            def _drifted_fn(g, **kw):
                r = base_ok_fn(g, **kw)
                if kw["role"] == "candidate":
                    r["protocol"].update(steps=4, split="smoke", eval_n=8)
                return r
            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                 patch.object(ex, "run_ever_evo_trial", _drifted_fn):
                c_dr = run_research_cycle(st_dr, cfg_dr, _ApproveCli(p_base), cycle_index=1, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
            self.assertEqual(c_dr["decision"]["verdict"], "inconclusive_missing_runs")
            fps = {r["protocol"]["protocol_fingerprint"] for r in st_dr.query_experiments(source_version="ever_evo")}
            self.assertEqual(len(fps), 2)

            # 5) P2-5: Sole measured parent -> 0 self-crosses labeled unrelated_crossover & actual offspring <= 4/8!
            st_sc = EverEvoStore(td / "selfcross.sqlite", journal_mode="offline_demo")
            cfg_sc = EverEvoConfig(workspace_dir=str(td / "selfcross_ws"), journal_mode="offline_demo")
            with patch.object(ex, "run_ever_evo_trial", _make_trial_best_p00()):
                run_continuous_campaign(st_sc, cfg_sc, max_rounds=1, proposals_per_round=1, steps=1800, batch_size=128, eval_n=64, split="dev", enable_ai_review=False)
            sole_h = st_sc.query_experiments(source_version="ever_evo")[0]["canonical_hash"]
            props_sc = build_evolution_proposals(st_sc, random.Random(1), dim=64, n_proposals=8, policy=cfg_sc.campaign)
            xover_pairs = [p["parent_hashes"] for p in props_sc if p["strategy"] == "unrelated_crossover"]
            self.assertEqual(len(xover_pairs), 0)
            self.assertLessEqual(sum(sole_h in p["parent_hashes"] for p in props_sc), 4)

            # 6) P2-6: Solo timing rejects missing & mismatched checkpoints (no cache leak) & keeps exact ledger equality!
            st_solo = EverEvoStore(td / "solo_v4.sqlite", journal_mode="offline_demo")
            cfg_solo = EverEvoConfig(workspace_dir=str(td / "solo_v4_ws"), journal_mode="offline_demo")
            g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            g_hil = make_internal_register_recurrent_host("hilbert_internal_reg", dim=64)
            # Missing checkpoint -> permanent failure, NOT cached in solo_timings!
            st_solo.enqueue_job(
                job_id="solo_miss", kind="retime_solo", bucket="validation",
                payload={"graph": g_gru.to_dict(), "checkpoint_path": str(td / "nonexistent.pt"), "seed": 6101, "batch_size": 1, "seq_len": 8, "warmup_iters": 1, "measure_iters": 2},
            )
            r_miss = EverEvoQueueRunner(st_solo, cfg_solo).process_one_job()
            self.assertEqual(r_miss["status"], "failed")
            self.assertEqual(st_solo.get_kv("solo_timings", {}), {})
            # Mismatched checkpoint (wrong graph or wrong seed!) -> permanent failure, NOT cached!
            bad_ckpt = td / "wrong_ckpt.pt"
            torch.save({"graph": g_hil.to_dict(), "state_dict": CompiledEverEvoModel(g_hil, seed=99).state_dict(), "seed": 99}, str(bad_ckpt))
            st_solo.enqueue_job(
                job_id="solo_bad_graph", kind="retime_solo", bucket="validation",
                payload={"graph": g_gru.to_dict(), "checkpoint_path": str(bad_ckpt), "seed": 99, "batch_size": 1, "seq_len": 8, "warmup_iters": 1, "measure_iters": 2},
            )
            r_bg = EverEvoQueueRunner(st_solo, cfg_solo).process_one_job()
            self.assertEqual(r_bg["status"], "failed")
            self.assertEqual(st_solo.get_kv("solo_timings", {}), {})
            st_solo.enqueue_job(
                job_id="solo_bad_seed", kind="retime_solo", bucket="validation",
                payload={"graph": g_hil.to_dict(), "checkpoint_path": str(bad_ckpt), "seed": 6101, "batch_size": 1, "seq_len": 8, "warmup_iters": 1, "measure_iters": 2},
            )
            r_bs = EverEvoQueueRunner(st_solo, cfg_solo).process_one_job()
            self.assertEqual(r_bs["status"], "failed")
            self.assertEqual(st_solo.get_kv("solo_timings", {}), {})
            # Valid matching checkpoint -> succeeds, cached in solo_timings, AND exact ledger equality (gap == 0.0)!
            st_solo_ok = EverEvoStore(td / "solo_ok.sqlite", journal_mode="offline_demo")
            cfg_solo_ok = EverEvoConfig(workspace_dir=str(td / "solo_ok_ws"), journal_mode="offline_demo")
            st_solo_ok.reserve_budget(charge_key="job:solo_good", bucket="validation", reserved_gpu_s=1.0, job_id="solo_good", budget_policy=cfg_solo_ok.budget)
            st_solo_ok.enqueue_job(
                job_id="solo_good", kind="retime_solo", bucket="validation",
                payload={"graph": g_hil.to_dict(), "checkpoint_path": str(bad_ckpt), "seed": 99, "batch_size": 1, "seq_len": 8, "warmup_iters": 1, "measure_iters": 2},
            )
            r_good = EverEvoQueueRunner(st_solo_ok, cfg_solo_ok).process_one_job()
            self.assertEqual(r_good["status"], "completed")
            self.assertTrue(r_good["result"]["loaded_checkpoint"])
            self.assertIn("warmup_seconds", r_good["result"])
            self.assertIn("decode_bench_seconds", r_good["result"])
            self.assertIn(g_hil.canonical_hash, st_solo_ok.get_kv("solo_timings", {}))
            bw_ok = st_solo_ok.budget_window_status(cfg_solo_ok.budget)
            self.assertAlmostEqual(
                bw_ok["physical_gpu_accounting"]["worker_lane_seconds"] - bw_ok["committed_lane_seconds"], 0.0, places=3
            )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_14_v5_round_review_plan_rollover_revision_and_raw_protocol(self) -> None:
        """v5 regressions for ALL 4 findings from Astra's ever_evo_v4_review.md (2 P1 + 2 P2)."""
        from ever_evo.researcher import EndpointUnavailableError

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v5_reg_"))
        try:
            # ------------------------------------------------------------------
            # 1) P1-1: Round-bound review plan across ALL 4 interruption boundaries
            #    (before dispatch, after decision/before review_state, before round watermark,
            #    AND no-review preservation during round 3 recovery)!
            # ------------------------------------------------------------------
            def _make_v5_campaign_trial():
                def _fn(g, **p):
                    proto = {
                        "split": p["split"], "steps": p["steps"], "batch_size": p["batch_size"],
                        "seed_offset": p["seed_offset"], "arena_mix": p["arena_mix"], "eval_n": p["eval_n"],
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "stream_hash": f"st_{p['seed']}",
                    }
                    is_c = p["role"] == "candidate"
                    return {
                        "exp_id": p["exp_id"], "canonical_hash": g.canonical_hash, "seed": p["seed"],
                        "arch_id": f"EE_{g.canonical_hash[:12]}", "role": p["role"], "seconds": 90.0, "stable": True,
                        "protocol": proto,
                        "metrics": {
                            "quality_q": 0.45 if is_c else 0.30, "evo8_legacy_overall": 0.40,
                            "world_swap_probe": {"both_correct_frac": 0.65 if is_c else 0.50, "unchanged_incorrect_flip_rate": 0.08},
                        },
                        "cost": {"parameters": 95_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                    }
                return _fn

            def _run_campaign_mode(mode: str) -> dict[str, Any]:
                cfg_m = EverEvoConfig(
                    workspace_dir=str(td / f"camp_{mode}"),
                    journal_mode="offline_demo",
                    hardware=HARDWARE_PRESETS["h200_4gpu_shared"],
                )
                st_m = EverEvoStore(cfg_m.db_path(), journal_mode="offline_demo")
                calls: list[str] = []
                orig_chat = ScriptedResearcherClient.chat_json

                def _rec_chat(self_c, sys_p, user_p):
                    calls.append(str(user_p["cycle_id"]))
                    return orig_chat(self_c, sys_p, user_p)

                def _launch(n_rds: int):
                    return run_continuous_campaign(
                        st_m, cfg_m, max_rounds=n_rds, steps=1800, batch_size=128, eval_n=64, dim=128,
                        split="dev", device_str="cuda", allow_simulated_devices=True,
                    )

                with patch.object(ScriptedResearcherClient, "chat_json", _rec_chat), \
                     patch.object(ex, "run_ever_evo_trial", _make_v5_campaign_trial()):
                    if mode == "no_review_r3":
                        # Crash during round 3 AFTER round-3 atomic commit (triggered=False), BEFORE dispatch!
                        # Round 3 adds 9 jobs (pushing evals from 17 -> 26 >= 24 trigger!), yet round 3
                        # recovery MUST preserve triggered=False so review still happens ONLY in round 4!
                        _launch(2)
                        orig_drain = MultiDeviceWorkerPool.drain_pending
                        tripped = {"done": False}
                        def _crash_pre_r3(pool_self, *a, **kw):
                            if not tripped["done"]:
                                tripped["done"] = True
                                raise SystemExit("pre_dispatch_r3")
                            return orig_drain(pool_self, *a, **kw)
                        try:
                            with patch.object(MultiDeviceWorkerPool, "drain_pending", _crash_pre_r3):
                                _launch(1)
                        except SystemExit:
                            pass
                        else:
                            raise AssertionError("pre_dispatch_r3 fault not reached")
                        _launch(1)  # recovers round 3 (no review!)
                        self.assertEqual(calls, [])
                        self.assertEqual(st_m.get_kv("last_reconciled_round"), 3)
                        _launch(2)  # runs round 4 (1 review) + round 5
                    else:
                        _launch(3)
                        self.assertEqual(calls, [])
                        if mode == "clean":
                            _launch(2)
                        elif mode == "before_dispatch":
                            orig_drain = MultiDeviceWorkerPool.drain_pending
                            tripped = {"done": False}
                            def _crash_pre_disp(pool_self, *a, **kw):
                                if not tripped["done"]:
                                    tripped["done"] = True
                                    raise SystemExit("before_dispatch_r4")
                                return orig_drain(pool_self, *a, **kw)
                            try:
                                with patch.object(MultiDeviceWorkerPool, "drain_pending", _crash_pre_disp):
                                    _launch(1)
                            except SystemExit:
                                pass
                            else:
                                raise AssertionError("before_dispatch fault not reached")
                            _launch(2)
                        elif mode == "before_review_state":
                            orig_setkv = st_m.set_kv
                            def _kill_rs(k, v, **kw):
                                if k == "review_state" and isinstance(v, dict) and v.get("last_review_eval_count", 0) > 0:
                                    raise SystemExit("before_review_state")
                                return orig_setkv(k, v, **kw)
                            try:
                                with patch.object(st_m, "set_kv", _kill_rs):
                                    _launch(1)
                            except SystemExit:
                                pass
                            else:
                                raise AssertionError("before_review_state fault not reached")
                            _launch(2)
                        elif mode == "before_watermark":
                            orig_setkv = st_m.set_kv
                            def _kill_wm(k, v, **kw):
                                if k == "last_reconciled_round" and int(v) == 4:
                                    raise SystemExit("before_watermark")
                                return orig_setkv(k, v, **kw)
                            try:
                                with patch.object(st_m, "set_kv", _kill_wm):
                                    _launch(1)
                            except SystemExit:
                                pass
                            else:
                                raise AssertionError("before_watermark fault not reached")
                            _launch(2)
                        else:
                            raise ValueError(mode)

                cycles = st_m.list_cycles()
                jobs_r4 = [j["job_id"] for j in st_m.list_jobs() if not str(j["batch_id"]).startswith("explore_r005")]
                r5_props = sorted((j["job_id"], j["payload"]["graph"]["canonical_hash"]) for j in st_m.list_jobs(batch_id="explore_r005"))
                return {
                    "reconciled": st_m.get_kv("last_reconciled_round"),
                    "calls": calls,
                    "cycles": [(c["cycle_id"], c["status"], c["decision"].get("verdict"), (c.get("proposal") or {}).get("target_host")) for c in cycles],
                    "jobs_through_r4": len(jobs_r4),
                    "total_jobs": len(st_m.list_jobs()),
                    "budget": st_m.budget_summary(),
                    "eligible_bps": sorted((b["blueprint_id"], b["status"]) for b in st_m.list_blueprints()),
                    "r5_props": r5_props,
                }

            clean_snap = _run_campaign_mode("clean")
            self.assertEqual(clean_snap["reconciled"], 5)
            # Lane-aligned 8-lane rounds: R1(8) + R2(7+1=8) + R3(7+1=8) + R4(7+1=8) + AI cycle_001(4) = 36 exact jobs!
            self.assertEqual(clean_snap["jobs_through_r4"], 36)
            self.assertEqual(clean_snap["calls"], ["cycle_001", "cycle_001"])
            self.assertEqual(clean_snap["cycles"], [("cycle_001", "completed", "validated_specialist", "gru_internal_reg")])
            for fault_mode in ("before_dispatch", "before_review_state", "before_watermark", "no_review_r3"):
                snap = _run_campaign_mode(fault_mode)
                self.assertEqual(snap, clean_snap, f"Trajectory mismatch under fault mode '{fault_mode}'")

            # ------------------------------------------------------------------
            # 2) P1-2: Pending reservations crossing 24h window + retry across boundary!
            # ------------------------------------------------------------------
            st_roll = EverEvoStore(td / "rollover.sqlite", journal_mode="offline_demo")
            pol_r = BudgetPolicy(total_search_gpu_seconds=36_000.0, max_ai_trial_gpu_frac=0.10, budget_window_seconds=86_400.0)
            now = 1_750_000_000.0
            # Case 2a: Reserved before window -> stays counted while pending -> executes & settles inside window!
            self.assertTrue(st_roll.reserve_budget(
                charge_key="job:old1", bucket="ai_trial", reserved_gpu_s=90.0, job_id="old1",
                budget_policy=pol_r, now_epoch=now - pol_r.budget_window_seconds - 180.0,
            ))
            st_roll.enqueue_job(job_id="old1", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=90.0)
            # Even BEFORE leasing, unsettled reservation MUST count in current window!
            bw_pend = st_roll.budget_window_status(pol_r, now_epoch=now - 100.0)
            self.assertAlmostEqual(bw_pend["ai_committed_lane_seconds"], 90.0, places=3)
            j_old = st_roll.lease_next_job("resumed", now_epoch=now - 90.0)
            self.assertIsNotNone(j_old)
            self.assertTrue(st_roll.complete_job("old1", "resumed", {}, actual_gpu_s=90.0, attempt_id=j_old["attempt_id"], now_epoch=now))
            self.assertTrue(st_roll.settle_budget("job:old1", 90.0, now_epoch=now))
            self.assertFalse(st_roll.settle_budget("job:old1", 90.0, now_epoch=now))  # exactly-once!
            bw_now = st_roll.budget_window_status(pol_r, now_epoch=now + 1.0)
            self.assertAlmostEqual(bw_now["ai_committed_lane_seconds"], 90.0, places=3)
            self.assertAlmostEqual(bw_now["ai_remaining_lane_seconds"], 3510.0, places=3)
            bs_now = st_roll.budget_summary(window_seconds=pol_r.budget_window_seconds, now_epoch=now + 1.0)
            self.assertAlmostEqual(bs_now["ai_trial"]["committed_gpu_s"], 90.0, places=3)
            with self.assertRaises(RuntimeError):
                st_roll.reserve_budget(
                    charge_key="job:too_big", bucket="ai_trial", reserved_gpu_s=3600.0, job_id="too_big",
                    budget_policy=pol_r, now_epoch=now + 1.0,
                )

            # Case 2b: Retry crossing 24h boundary -> old failed attempt ages out, new settled retry counts once!
            st_rb = EverEvoStore(td / "retry_boundary.sqlite", journal_mode="offline_demo")
            t_old = now - pol_r.budget_window_seconds - 500.0
            st_rb.reserve_budget(charge_key="job:rb1", bucket="ai_trial", reserved_gpu_s=90.0, job_id="rb1", budget_policy=pol_r, now_epoch=t_old)
            st_rb.enqueue_job(job_id="rb1", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=90.0)
            ja1 = st_rb.lease_next_job("w1", now_epoch=t_old + 10.0)
            st_rb.fail_job("rb1", "w1", "transient_fail", actual_gpu_s=40.0, attempt_id=ja1["attempt_id"], now_epoch=t_old + 50.0)
            # Retry executes inside current window & settles once!
            ja2 = st_rb.lease_next_job("w2", now_epoch=now - 60.0)
            self.assertIsNotNone(ja2)
            st_rb.complete_job("rb1", "w2", {}, actual_gpu_s=90.0, attempt_id=ja2["attempt_id"], now_epoch=now)
            self.assertTrue(st_rb.settle_budget("job:rb1", 90.0, now_epoch=now))
            self.assertFalse(st_rb.settle_budget("job:rb1", 90.0, now_epoch=now))
            bw_rb = st_rb.budget_window_status(pol_r, now_epoch=now + 1.0)
            self.assertAlmostEqual(bw_rb["ai_committed_lane_seconds"], 90.0, places=3)
            self.assertAlmostEqual(st_rb.budget_summary()["ai_trial"]["measured_gpu_s"], 130.0, places=3)

            # Case 2c: Aged pending reservation revalidation rejects dispatch if active cap is already exceeded!
            st_ag = EverEvoStore(td / "aged_reject.sqlite", journal_mode="offline_demo")
            pol_sm = BudgetPolicy(total_search_gpu_seconds=1000.0, max_ai_trial_gpu_frac=0.10, budget_window_seconds=86_400.0)
            st_ag.reserve_budget(charge_key="job:ag1", bucket="ai_trial", reserved_gpu_s=80.0, job_id="ag1", budget_policy=pol_sm, now_epoch=t_old)
            st_ag.enqueue_job(job_id="ag1", kind="train_eval", bucket="ai_trial", payload={}, estimated_gpu_s=80.0)
            # Simulate extra settled attempt pushing in-window AI usage over the 100s cap (80 reserved + 50 settled = 130 > 100)
            st_ag.record_attempt_charge(charge_key="attempt:other:a1", bucket="ai_trial", actual_gpu_s=50.0, job_id="other", now_epoch=now - 10.0)
            self.assertIsNone(st_ag.lease_next_job("w_ag", now_epoch=now))
            ag_row = st_ag.list_jobs()[0]
            self.assertEqual(ag_row["status"], "failed")
            self.assertIn("aged_reservation_budget_cap_exceeded", ag_row["error_text"])
            self.assertAlmostEqual(st_ag.budget_window_status(pol_sm, now_epoch=now)["ai_committed_lane_seconds"], 50.0, places=3)

            # ------------------------------------------------------------------
            # 3) P2-3: Revision outage recovery (`proposer1 -> critic1`) + cumulative revision limit!
            # ------------------------------------------------------------------
            m_seed = {
                "motif_id": "M1", "ops": ["abs", "min"], "readable": "abs->min", "delta_overall": 0.03,
                "delta_stderr": 0.01, "unique_confirmed_archs": 4, "n_independent_families": 2,
                "nodes": [{"op": "abs", "bound": "tanh_clamp"}, {"op": "min", "bound": "none"}],
                "edges": [{"src": 0, "dst": 1, "delay": 1, "etype": "direct", "port": 0}],
                "successful_examples": [{"arch_id": "a1", "exp_ids": ["id1"]}],
            }
            prop_v5 = ScriptedResearcherClient().chat_json("", {"evidence_packet": {"recurring_motifs": [m_seed]}, "target_dim": 64})[0]

            def _run_rev_outage(*, second_critic_verdict: str):
                st_rv = EverEvoStore(td / f"rev_{second_critic_verdict}.sqlite", journal_mode="offline_demo")
                cfg_rv = EverEvoConfig(workspace_dir=str(td / f"rev_{second_critic_verdict}_ws"), journal_mode="offline_demo")
                st_rv.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
                trace: list[str] = []
                saw_feedback = {"ok": False}

                class _FlakyRevClient:
                    def chat_json(self, sys_p, user_p):
                        role = "critic" if "proposal_to_critique" in user_p else "proposer"
                        trace.append(f"{role}{user_p.get('revision_index')}")
                        if role == "proposer" and user_p.get("revision_index") == 1:
                            saw_feedback["ok"] = bool(user_p.get("critic_revision_feedback"))
                        if len(trace) == 3:
                            raise EndpointUnavailableError("outage_during_revision_proposer")
                        if role == "critic":
                            v = "revise" if len(trace) == 2 else second_critic_verdict
                            return {"verdict": v, "identified_confounders": ["c1"]}, {"total_tokens": 10}
                        return prop_v5, {"total_tokens": 10}

                cli = _FlakyRevClient()
                with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}):
                    c_first = run_research_cycle(st_rv, cfg_rv, cli, cycle_index=1, stop_after_stage="enqueued")
                    c_second = run_research_cycle(st_rv, cfg_rv, cli, cycle_index=1, stop_after_stage="enqueued")
                return trace, saw_feedback["ok"], c_first, c_second, len(st_rv.list_jobs())

            tr_ok, fb_ok, c1_a, c2_a, nj_ok = _run_rev_outage(second_critic_verdict="approve")
            self.assertEqual(tr_ok, ["proposer0", "critic0", "proposer1", "proposer1", "critic1"])
            self.assertTrue(fb_ok)
            self.assertEqual(c1_a["status"], "queued")
            self.assertEqual(c2_a["status"], "running_trial")
            self.assertEqual(nj_ok, 4)

            # Cumulative max_ai_revisions=1 enforced: second critic "revise" rejects cleanly without proposer2!
            tr_cap, fb_cap, c1_b, c2_b, nj_cap = _run_rev_outage(second_critic_verdict="revise")
            self.assertEqual(tr_cap, ["proposer0", "critic0", "proposer1", "proposer1", "critic1"])
            self.assertTrue(fb_cap)
            self.assertEqual(c1_b["status"], "queued")
            self.assertEqual(c2_b["status"], "rejected")
            self.assertEqual(nj_cap, 0)

            # ------------------------------------------------------------------
            # 4) P2-4: Raw live missing fields + per-job & within-pair seed_offset checks
            #    while allowing separate cycles on different hosts to use distinct offsets!
            # ------------------------------------------------------------------
            class _ApproveP:
                def __init__(self, p):
                    self._p = p
                def chat_json(self, s_p, u_p):
                    return ({"verdict": "approve"} if "proposal_to_critique" in u_p else self._p), {}

            base_ok = _make_v5_campaign_trial()
            for field in ("steps", "seed_offset"):
                st_d = EverEvoStore(td / f"raw_{field}.sqlite", journal_mode="offline_demo")
                cfg_d = EverEvoConfig(workspace_dir=str(td / f"raw_{field}_ws"), journal_mode="offline_demo")
                st_d.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})

                def _malformed_live(g, **kw):
                    r = base_ok(g, **kw)
                    r["protocol"].update(build_eval_protocol_contract(
                        split=kw["split"], steps=kw["steps"], batch_size=kw["batch_size"],
                        eval_n=kw["eval_n"], arena_mix=kw["arena_mix"], precision="fp32",
                    ))
                    if kw["role"] == "candidate":
                        if field == "steps":
                            r["protocol"].pop("steps")
                        else:
                            r["protocol"]["seed_offset"] = int(r["protocol"]["seed_offset"]) + 5000
                    return r

                with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                     patch.object(ex, "_REAL_TRIAL_FN_EXEC", _malformed_live), \
                     patch.object(ex, "run_ever_evo_trial", _malformed_live):
                    c_bad = run_research_cycle(
                        st_d, cfg_d, _ApproveP(prop_v5), cycle_index=1,
                        steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0,
                    )
                self.assertEqual(c_bad["decision"]["verdict"], "inconclusive_missing_runs")
                rows_d = st_d.query_experiments(source_version="ever_evo")
                self.assertEqual(sum(1 for r in rows_d if r["stable"]), 2)
                if field == "steps":
                    self.assertEqual(sorted({r["protocol"]["steps"] for r in rows_d}), [0, 1800])
                else:
                    vals_so = sorted({r["protocol"]["seed_offset"] for r in rows_d})
                    self.assertEqual(len(vals_so), 2)
                    self.assertEqual(vals_so[1] - vals_so[0], 5000)

            # Separate cycles on different hosts legitimately use DIFFERENT valid disjoint seed_offsets -> validated_general!
            st_x2 = EverEvoStore(td / "disjoint_hosts.sqlite", journal_mode="offline_demo")
            cfg_x2 = EverEvoConfig(workspace_dir=str(td / "disjoint_hosts_ws"), journal_mode="offline_demo")
            st_x2.record_experiment({"row_key": "id1", "exp_id": "id1", "arch_id": "a1", "source_version": "evo8", "seed": 2201, "stable": True})
            prop_h2 = {
                **prop_v5, "action": "request_experiment",
                "reuse_blueprint_id": prop_v5["blueprint"]["blueprint_id"], "reuse_blueprint_version": 1,
                "target_host": "hilbert_internal_reg",
            }
            prop_h2.pop("blueprint")

            def _good_live(g, **kw):
                r = base_ok(g, **kw)
                r["protocol"].update(build_eval_protocol_contract(
                    split=kw["split"], steps=kw["steps"], batch_size=kw["batch_size"],
                    eval_n=kw["eval_n"], arena_mix=kw["arena_mix"], precision="fp32",
                ))
                return r

            with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": ["id1"]}), \
                 patch.object(ex, "_REAL_TRIAL_FN_EXEC", _good_live), \
                 patch.object(ex, "run_ever_evo_trial", _good_live):
                c_h1 = run_research_cycle(st_x2, cfg_x2, _ApproveP(prop_v5), cycle_index=1, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
                c_h2 = run_research_cycle(st_x2, cfg_x2, _ApproveP(prop_h2), cycle_index=2, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
            self.assertEqual(c_h1["decision"]["verdict"], "validated_specialist")
            self.assertEqual(c_h2["decision"]["verdict"], "validated_general")
            so_h1 = {j["payload"]["seed_offset"] for j in st_x2.list_jobs(cycle_id="cycle_001")}
            so_h2 = {j["payload"]["seed_offset"] for j in st_x2.list_jobs(cycle_id="cycle_002")}
            self.assertEqual(len(so_h1), 1)
            self.assertEqual(len(so_h2), 1)
            self.assertNotEqual(so_h1, so_h2)

            # Direct evaluate_validation_batch check: within-pair seed_offset mismatch fails even if rows claim stable=True!
            cand_mm = [
                {"host_id": "gru_internal_reg", "seed": s, "role": "candidate", "stable": True,
                 "protocol": {"seed_offset": 2876000, "stream_hash": f"st_{s}", "steps": 1800, "split": "dev"},
                 "metrics": {"quality_q": 0.50, "evo8_legacy_overall": 0.45, "world_swap_probe": {"both_correct_frac": 0.70, "unchanged_incorrect_flip_rate": 0.05}}}
                for s in (6101, 6102)
            ]
            ctrl_mm = [
                {"host_id": "gru_internal_reg", "seed": s, "role": "matched_control", "stable": True,
                 "protocol": {"seed_offset": 2871000, "stream_hash": f"st_{s}", "steps": 1800, "split": "dev"},
                 "metrics": {"quality_q": 0.30, "evo8_legacy_overall": 0.40, "world_swap_probe": {"both_correct_frac": 0.50, "unchanged_incorrect_flip_rate": 0.08}}}
                for s in (6101, 6102)
            ]
            dec_mm = evaluate_validation_batch(
                contract={"target_hosts": ["gru_internal_reg"], "planned_seeds": [6101, 6102], "world_seed_offset": 2871000},
                candidate_rows=cand_mm,
                control_rows=ctrl_mm,
                policy=PromotionPolicy(),
            )
            self.assertEqual(dec_mm["verdict"], "inconclusive_missing_runs")
            self.assertTrue(any("pair_seed_offset_mismatch" in x for x in dec_mm["missing_or_failed_runs"]))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_15_v5_evo10_register_blueprints_multihop_niches_gate_and_evidence(self) -> None:
        """v5 Evo10-discovery scientific requirements:
        1. Three independently identifiable register reader blueprints (Direct, Recurrent, Gated) — all experimental,
           distinct hashes, lossless 0.0 expansion, causality + streaming + forced-open register proof!
        2. Experimental `state_query_gate`: scalar & vector modes, all 4 gate sources, evolvable bias init,
           clean gradient flow, optional mutation without forcing it onto every architecture!
        3. Extended QD niches (`direct_retrieval`, `multihop_retrieval`, `knowledge_generalist`, `memory_efficiency`
           with retrieval-quality gate) proving a strong multi-hop specialist survives parent selection AND
           multi-seed confirmation despite weaker direct retrieval AND weaker overall Q!
        4. Extended Neural Mechanic evidence packet exposing direct-vs-multihop trade-offs, H1CF/H2CF, query-state
           zeroing/shuffling probes, traffic/read frequency, Evo10 dev recovered genes, & overlooked specialists!
        5. Evo10 dev importer recovers exact D192/direct interface genes while keeping `transfer_test/` sealed!
        """
        from evo_v10_worlds import build_knowledge_suite_v10
        from ever_evo.evolution import mutate_graph_v1, select_multiseed_confirmation_candidates
        from ever_evo.graph_ir import STATE_QUERY_GATE_MODES_V1, STATE_QUERY_GATE_SOURCES_V1, StateQueryGateNodeV1

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v5_evo10_"))
        try:
            # 1) Three independently identifiable register blueprints — distinct hashes, experimental, lossless expand!
            lib = {bp.blueprint_id: bp for bp in build_seed_blueprint_library(dim=64)}
            reg_ids = (
                "bp_adapter_direct_register_reader_v1",
                "bp_adapter_recurrent_register_reader_v1",
                "bp_adapter_gated_register_reader_v1",
            )
            for rid in reg_ids:
                self.assertIn(rid, lib)
                self.assertEqual(lib[rid].validation_status, "experimental")
                self.assertTrue(bool(lib[rid].approximation_note))
            self.assertEqual(len({lib[rid].canonical_hash for rid in reg_ids}), 3)

            wstore = build_knowledge_suite_v10("smoke", n_per_task=8)["pack"].to_device(torch.device("cpu"))
            toks = torch.arange(16, dtype=torch.long).reshape(2, 8) % 64
            wids = torch.tensor([0, 1], dtype=torch.long)
            mode_hashes: set[str] = set()
            for rmode in ("direct", "recurrent", "gated"):
                g_h = make_internal_register_recurrent_host("hilbert_internal_reg", dim=64, reader_mode=rmode)
                self.assertTrue(verify_graph_v1(g_h)["valid"], f"Invalid graph for reader_mode={rmode}")
                mode_hashes.add(g_h.canonical_hash)
                m = CompiledEverEvoModel(g_h, seed=17).eval()
                # Lossless expansion of the reader component (node 2) -> exact 0.0 output & state diff!
                m_exp, g_exp = expand_compiled_model(m, 2)
                self.assertEqual(g_h.executable_hash, g_exp.executable_hash)
                l1, s1 = m.forward_logits(toks, world_store=wstore, world_ids=wids, return_final_state=True, force_fp32=True)
                l2, s2 = m_exp.forward_logits(toks, world_store=wstore, world_ids=wids, return_final_state=True, force_fp32=True)
                self.assertEqual(float((l1 - l2).abs().max().item()), 0.0)
                self.assertEqual(float((s1[0] - s2[0]).abs().max().item()), 0.0)
                # Causality + streaming + episode isolation + forced-open register proof!
                self.assertTrue(verify_compiled_model_v1(m, world_store=wstore)["valid"])
                self.assertTrue(verify_external_register_functional(g_h, wstore, seed=17)["functional"])
            self.assertEqual(len(mode_hashes), 3)

            # 2) `state_query_gate`: scalar & vector modes, all 4 sources, evolvable bias init, gradient flow!
            torch.manual_seed(7)
            x_tok = torch.randn(4, 32, requires_grad=True)
            x_st = torch.randn(4, 32, requires_grad=True)
            x_ext = torch.randn(4, 32, requires_grad=True)
            for gm in STATE_QUERY_GATE_MODES_V1:
                for gs in STATE_QUERY_GATE_SOURCES_V1:
                    sqg_closed = StateQueryGateNodeV1(32, bound="none", gate_mode=gm, gate_source=gs, gate_bias_init=-3.0)
                    sqg_open = StateQueryGateNodeV1(32, bound="none", gate_mode=gm, gate_source=gs, gate_bias_init=3.0)
                    # Share tok/state weights to isolate bias_init effect!
                    sqg_open.tok_proj.load_state_dict(sqg_closed.tok_proj.state_dict())
                    sqg_open.state_proj.load_state_dict(sqg_closed.state_proj.state_dict())
                    sqg_open.gate_proj.weight.data.copy_(sqg_closed.gate_proj.weight.data)
                    out_c = sqg_closed(x_tok, x_st, x_ext)
                    out_o = sqg_open(x_tok, x_st, x_ext)
                    tok_only = sqg_closed.tok_proj(x_tok)
                    # Closed bias (-3.0) stays much closer to token-only than open bias (+3.0)!
                    self.assertLess(
                        float((out_c - tok_only).abs().mean().item()),
                        float((out_o - tok_only).abs().mean().item()) * 0.25,
                    )
                    # Gradients flow cleanly into tok_proj, state_proj, and gate_proj!
                    loss_g = out_c.pow(2).mean()
                    loss_g.backward()
                    self.assertGreater(float(sqg_closed.tok_proj.weight.grad.abs().sum().item()), 0.0)
                    self.assertGreater(float(sqg_closed.state_proj.weight.grad.abs().sum().item()), 0.0)
                    self.assertGreater(float(sqg_closed.gate_proj.bias.grad.abs().sum().item()), 0.0)

            # Mutation can evolve `state_query_gate` AND can also keep ungated/token-only graphs without forcing it!
            g_gated = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode="gated")
            g_gated_exp, _ = expand_compiled_model(CompiledEverEvoModel(g_gated, seed=1), 2)
            mut_labels = set()
            for r_i in range(40):
                _, lbl = mutate_graph_v1(g_gated_exp.original_graph, random.Random(100 + r_i), dim=64)
                mut_labels.add(lbl)
            self.assertIn("mutate_state_query_gate", mut_labels)
            # Token-only direct host stays untouched as token-only unless mutated; primitive scratch does NOT force gate!
            g_direct = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode="direct")
            self.assertFalse(any(n.op == "state_query_gate" for n in expand_compiled_model(CompiledEverEvoModel(g_direct, seed=1), 2)[1].nodes))

            # 3) Multi-hop specialist survival regression + memory_efficiency retrieval gate!
            st = EverEvoStore(td / "niches.sqlite", journal_mode="offline_demo")
            proto_dev = {
                "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                "split": "dev", "steps": 1800, "batch_size": 128, "eval_n": 64, "arena_mix": "v5_reasoning",
                "seed_offset": 2871000,
            }
            # 6 strong overall / direct-retrieval specialists (Q=0.42..0.47, direct BOTH=0.90..0.95, H1/H2=0.02/0.02)
            host_cycle = list(AVAILABLE_INTERNAL_HOSTS_V1)
            for idx_d in range(6):
                g_d = make_internal_register_recurrent_host(host_cycle[idx_d % len(host_cycle)], dim=64, reader_mode="direct")
                if idx_d >= 4:
                    g_d, _ = mutate_graph_v1(g_d, random.Random(500 + idx_d), dim=64)
                st.record_experiment({
                    "row_key": f"ee:direct_{idx_d}:s6101", "exp_id": f"ee:direct_{idx_d}:s6101",
                    "source_version": "ever_evo", "arch_id": f"EE_DIRECT_{idx_d}",
                    "canonical_hash": g_d.canonical_hash, "split": "dev", "rung": 2, "seed": 6101, "stable": True,
                    "stage": "evolution", "mode": "structural_mutation", "host_id": f"host_dir_{idx_d}",
                    "root_founders": [f"founder_dir_{idx_d}"], "genome": g_d.to_dict(), "protocol": proto_dev,
                    "metrics": {
                        "quality_q": 0.42 + 0.01 * idx_d, "evo8_legacy_overall": 0.46, "knowledge_mean": 0.39,
                        "knowledge_task_scores": {"dir": 0.88, "assoc": 0.70, "mh": 0.05, "app": 0.20, "cnf": 0.12},
                        "world_swap_probe": {"both_correct_frac": 0.90 + 0.008 * idx_d},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.02, "n_pairs": 100}, "hop2_only_cf": {"both_correct_frac": 0.02, "n_pairs": 100}},
                        "reg_telemetry": {"bytes_read_per_tok": 17664.0, "reads_per_eval_pos": 1.9},
                    },
                    "cost": {"parameters": 200_000, "total_state_floats": 512, "tokens_per_second": 40_000.0, "batch1_decode_ms_per_tok": 5.2},
                })
            # 1 zero-retrieval / 0-byte model (MUST be excluded from memory_efficiency despite 0 bytes!)
            g_zero = make_internal_register_recurrent_host("evo8_7c608ee3_internal_reg", dim=64, reader_mode="default")
            st.record_experiment({
                "row_key": "ee:zero_ret:s6101", "exp_id": "ee:zero_ret:s6101",
                "source_version": "ever_evo", "arch_id": "EE_ZERO_RET",
                "canonical_hash": g_zero.canonical_hash, "split": "dev", "rung": 2, "seed": 6101, "stable": True,
                "stage": "evolution", "mode": "primitive_scratch", "host_id": "host_zero",
                "root_founders": ["founder_zero"], "genome": g_zero.to_dict(), "protocol": proto_dev,
                "metrics": {
                    "quality_q": 0.35, "evo8_legacy_overall": 0.45, "knowledge_mean": 0.16,
                    "world_swap_probe": {"both_correct_frac": 0.01},
                    "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.0, "n_pairs": 100}, "hop2_only_cf": {"both_correct_frac": 0.0, "n_pairs": 100}},
                    "reg_telemetry": {"bytes_read_per_tok": 0.0, "reads_per_eval_pos": 0.0},
                },
                "cost": {"parameters": 90_000, "total_state_floats": 256, "tokens_per_second": 180_000.0, "batch1_decode_ms_per_tok": 0.8},
            })
            # 1 strong MULTI-HOP specialist with WEAKER direct retrieval (76% vs 94%) and MEDIOCRE overall Q (0.36 vs 0.47)!
            g_mh = make_internal_register_recurrent_host("hilbert_internal_reg", dim=64, reader_mode="recurrent")
            st.record_experiment({
                "row_key": "ee:mh_spec:s6101", "exp_id": "ee:mh_spec:s6101",
                "source_version": "ever_evo", "arch_id": "EE_MULTIHOP_SPEC",
                "canonical_hash": g_mh.canonical_hash, "split": "dev", "rung": 2, "seed": 6101, "stable": True,
                "stage": "evolution", "mode": "structural_mutation", "host_id": "host_mh",
                "root_founders": ["founder_mh_unique"], "genome": g_mh.to_dict(), "protocol": proto_dev,
                "metrics": {
                    "quality_q": 0.36, "evo8_legacy_overall": 0.44, "knowledge_mean": 0.60,
                    "knowledge_task_scores": {"dir": 0.78, "assoc": 0.72, "mh": 0.58, "app": 0.50, "cnf": 0.42},
                    "world_swap_probe": {"both_correct_frac": 0.76},
                    "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.52, "n_pairs": 100}, "hop2_only_cf": {"both_correct_frac": 0.58, "n_pairs": 100}},
                    "reg_telemetry": {"bytes_read_per_tok": 4400.0, "reads_per_eval_pos": 0.5},
                    "query_state_interventions": {
                        "zero_query_a_state": {"direct_both_delta": +0.16, "hop2_cf_delta": -0.55},
                        "shuffle_query_a_state": {"direct_both_delta": -0.04, "hop2_cf_delta": -0.54},
                    },
                },
                "cost": {"parameters": 150_000, "total_state_floats": 384, "tokens_per_second": 38_000.0, "batch1_decode_ms_per_tok": 2.4},
            })

            arch = build_measured_population_archive(st, eligible_for_breeding_only=True)
            niches = arch["niches"]
            self.assertEqual(niches["multihop_retrieval"][0]["canonical_hash"], g_mh.canonical_hash)
            self.assertEqual(niches["knowledge_generalist"][0]["canonical_hash"], g_mh.canonical_hash)
            self.assertEqual(niches["memory_efficiency"][0]["canonical_hash"], g_mh.canonical_hash)
            # Zero-retrieval model MUST NOT enter memory_efficiency!
            self.assertFalse(any(e["canonical_hash"] == g_zero.canonical_hash for e in niches["memory_efficiency"]))
            # Multi-hop specialist MUST survive parent selection despite weaker direct retrieval AND weaker overall Q!
            parents = select_parents_with_ancestry_cap(arch, random.Random(1), k=4, max_founder_share=0.5)
            self.assertIn(g_mh.canonical_hash, [p["canonical_hash"] for p in parents])
            # Multi-hop specialist MUST survive multi-seed confirmation (rank-0 round-robin across niches!)
            confirms = select_multiseed_confirmation_candidates(arch, target_seeds=(6101, 6102), max_promote=2, store=st)
            self.assertIn(g_mh.canonical_hash, [c["entry"]["canonical_hash"] for c in confirms])

            # 4 & 5) Evo10 dev importer recovers exact D192 genes while sealing transfer_test/ + Neural Mechanic sees everything!
            e10_dir = td / "mock_evo10_dev"
            (e10_dir / "evolve").mkdir(parents=True)
            (e10_dir / "transfer_test").mkdir(parents=True)
            d192_gene = {
                "query_source": "recent_tokens_plus_state", "return_path": "recurrent_update",
                "n_reads": 1, "query_window": 4, "adapter_dim": 192,
                "skip_bias_init": 2.0, "val_gate_bias_init": 0.5,
                "read2_mode": "concat_val_bus", "state_ema_bias": 0.5, "query_delay_tap": 1,
            }
            (e10_dir / "evolve" / "evo5_d192_s4201.json").write_text(json.dumps({
                "job_id": "evo5_d192_s4201", "host_id": "host_evo5_gen27", "mode": "learned_access",
                "interface_id": "IF10_tokst_rec_R1_W4_D192_test0001", "seed": 4201, "split": "dev",
                "steps": 1800, "stable": True, "quality_q": 0.4771, "knowledge_mean": 0.593,
                "world_swap_probe": {"both_correct_frac": 0.802},
                "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.52, "n_pairs": 100}, "hop2_only_cf": {"both_correct_frac": 0.58, "n_pairs": 100}},
                "reg_telemetry": {"bytes_read_per_tok": 8832.0, "reads_per_eval_pos": 1.0},
                "interface": d192_gene,
            }), encoding="utf-8")
            (e10_dir / "transfer_test" / "sealed_evo6.json").write_text(json.dumps({
                "job_id": "sealed_evo6", "host_id": "host_evo6_middle", "mode": "learned_access",
                "seed": 4201, "split": "test", "final": True, "stable": True, "quality_q": 0.99,
            }), encoding="utf-8")

            imp10 = import_evo10_dev_archive(st, e10_dir)
            self.assertTrue(imp10["available"])
            self.assertEqual(imp10["inserted"], 1)
            self.assertEqual(imp10["sealed_transfer_test_files_excluded"], 1)
            self.assertEqual(imp10["recovered_multihop_specialists"], 1)
            rec_if = st.get_kv("evo10_dev_recovered_interfaces")
            self.assertEqual(rec_if["top_multihop_specialists"][0]["interface_genes"], d192_gene)

            pkt = ResearchToolbox(st).build_compact_evidence_packet(source_version="ever_evo", include_exposure=False)
            self.assertEqual(pkt["evidence_schema"], "ever_evo_packet_v3")
            rse = pkt["retrieval_and_specialist_evidence"]
            self.assertEqual(rse["specialist_niches"]["multihop_retrieval"][0]["arch_id"], "EE_MULTIHOP_SPEC")
            self.assertTrue(any(o["arch_id"] == "EE_MULTIHOP_SPEC" for o in pkt["overlooked_by_generalist"]))
            self.assertGreaterEqual(len(rse["query_state_causal_interventions"]), 1)
            self.assertIn("host_evo5_gen27", rse["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"])
            self.assertNotIn("host_evo6_middle", rse["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"])
            self.assertIn("ee:mh_spec:s6101", pkt["resolvable_exp_ids"])
            self.assertIn("evo10:evo5_d192_s4201", pkt["resolvable_exp_ids"])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_16_v6_real_evaluator_schema_adapter_lifecycle_cursor_and_efficiency(self) -> None:
        """v6 regressions for ALL 5 findings from Astra's ever_evo_v5_review.md (3 P1 + 2 P2) + causal probe status."""
        from ever_evo.config import extract_hop2_cf_scores
        from ever_evo.evolution import CONFIRMATION_NICHE_RING, mutate_graph_v1
        from ever_evo.graph_ir import expand_all_components, replace_register_adapter
        from ever_evo.importers import recompute_evo10_dev_summaries, record_causal_feedback_probe_artifact
        from evo_v10_hosts import RegisterInterfaceGeneV10

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v6_reg_"))
        try:
            # 1) P1-1: Real stock evaluator (`eval_second_hop_counterfactual_v10`) -> exact 0.52 / 0.58
            #    MUST survive BOTH persistence paths (Evo10 importer + Ever_Evo archive) AND ResearchToolbox packet!
            class _Pack:
                def __init__(self, n: int):
                    self.n = n
                def to_device(self, dev):
                    return self.n

            class _StubNet(torch.nn.Module):
                uses_register = True
                def forward_logits(self, tokens, world_store, world_ids, disable_reads):
                    out = torch.zeros((100, 2, 64))
                    out[:, :, 0] = 1.0
                    if world_store and not disable_reads:
                        out[:world_store, :, 1] = 2.0
                    return out

            sub = dict(n_pairs=100, tokens_a=[[2, 0]] * 100, tokens_b=[[2, 1]] * 100, mask=[[False, True]] * 100, oracle_a_acc=1.0, oracle_b_acc=1.0)
            cf_bundle = dict(pack_a=_Pack(0), pack_b_hop1=_Pack(52), pack_b_hop2=_Pack(58), hop1_only_cf=sub, hop2_only_cf=sub)
            real_probe = ex.eval_second_hop_counterfactual_v10(_StubNet(), cf_bundle, torch.device("cpu"))
            ex_ok = extract_hop2_cf_scores(real_probe)
            self.assertEqual((ex_ok["status"], ex_ok["hop1_cf_both"], ex_ok["hop2_cf_both"]), ("ok_nested", 0.52, 0.58))
            # Strictly separates missing, invalid, conflict, and true zero!
            self.assertEqual(extract_hop2_cf_scores({})["status"], "missing")
            self.assertIsNone(extract_hop2_cf_scores({})["hop1_cf_both"])
            self.assertEqual(extract_hop2_cf_scores({"hop1_only_cf": {"both_correct_frac": 1.5}, "hop2_only_cf": {"both_correct_frac": 0.5}})["status"], "invalid")
            self.assertEqual(extract_hop2_cf_scores({**real_probe, "hop1_cf_both_correct_frac": 0.10, "hop2_cf_both_correct_frac": 0.20})["status"], "conflict")
            ex_zero = extract_hop2_cf_scores({"hop1_only_cf": {"both_correct_frac": 0.0}, "hop2_only_cf": {"both_correct_frac": 0.0}})
            self.assertEqual((ex_zero["status"], ex_zero["hop1_cf_both"], ex_zero["hop2_cf_both"]), ("ok_nested", 0.0, 0.0))

            # 2) P1-1 + P2-4: Evo10 import separates 1800-step evolve vs 3600-step long_retrain & deduplicates seeds!
            e10_d = td / "evo10_v6"
            (e10_d / "evolve").mkdir(parents=True)
            (e10_d / "long_retrain").mkdir(parents=True)
            gene = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update", adapter_dim=192)
            for phase, sd, q in (("evolve", 4201, 0.47), ("evolve", 4202, 0.47), ("long_retrain", 4201, 0.20)):
                k = f"{phase}_{sd}"
                (e10_d / phase / f"{k}.json").write_text(json.dumps({
                    "host_id": "host_evo5_gen27", "job_id": k, "mode": "learned_access",
                    "interface": gene.to_dict(), "interface_id": gene.canonical_key,
                    "stable": True, "steps": 1800 if phase == "evolve" else 3600, "seed": sd, "quality_q": q,
                    "split": "dev", "knowledge_mean": 0.59, "hop2_cf_probe": real_probe,
                    "world_swap_probe": {"both_correct_frac": 0.80},
                    "reg_telemetry": {"bytes_read_per_tok": 8832.0, "reads_per_eval_pos": 1.0},
                }), encoding="utf-8")

            st_imp = EverEvoStore(td / "imp_v6.sqlite", journal_mode="offline_demo")
            imp_s = import_evo10_dev_archive(st_imp, e10_d)
            self.assertEqual(imp_s["recovered_multihop_specialists"], 1)
            self.assertEqual(imp_s["long_retrain_observations"], 1)
            rec = st_imp.get_kv("evo10_dev_recovered_interfaces")
            top_mh = rec["top_multihop_specialists"][0]
            self.assertEqual((top_mh["hop1_cf_both"], top_mh["hop2_cf_both"], top_mh["n_seeds"], top_mh["quality_q"]), (0.52, 0.58, 2, 0.47))
            self.assertEqual(rec["long_retrain_observations"][0]["steps"], 3600)
            self.assertEqual(rec["long_retrain_observations"][0]["quality_q"], 0.20)
            # Recompute from retained raw rows repairs stale zeroed kv summary!
            st_imp.set_kv("evo10_dev_recovered_interfaces", {"top_multihop_specialists": []})
            recomp = recompute_evo10_dev_summaries(st_imp)
            self.assertEqual(len(recomp["top_multihop_specialists"]), 1)
            self.assertEqual((recomp["top_multihop_specialists"][0]["hop1_cf_both"], recomp["top_multihop_specialists"][0]["hop2_cf_both"]), (0.52, 0.58))
            # ResearchToolbox packet uses exact same aggregates & explicitly labels unmeasured causal probes!
            pkt_unm = ResearchToolbox(st_imp).build_compact_evidence_packet(source_version="auto", include_exposure=False)["retrieval_and_specialist_evidence"]
            best_mh_pkt = pkt_unm["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"]["host_evo5_gen27"]["best_multihop"]
            self.assertEqual((best_mh_pkt["hop1_cf_both"], best_mh_pkt["hop2_cf_both"], best_mh_pkt["n_seeds"], best_mh_pkt["quality_q"]), (0.52, 0.58, 2, 0.47))
            self.assertEqual(pkt_unm["query_state_causal_interventions_status"], "unmeasured")
            # Attaching explicit sourced feedback_probe artifact flips status to "measured"!
            probe_art = td / "fb_probe.json"
            probe_art.write_text(json.dumps({
                "host_id": "host_evo8_d17194ce", "split": "smoke", "steps": 1800,
                "per_seed": [{"seed": 6302, "sham_sanity_exact_zero": True, "sham_max_abs_logit_diff": 0.0, "d17194ce_tokst_rec_upd_interventions": {
                    "intact": {"direct_both_3pair": 0.474, "hop1_cf_both": 0.52, "hop2_cf_both": 0.58},
                    "sham": {"direct_both_3pair": 0.474, "hop1_cf_both": 0.52, "hop2_cf_both": 0.58},
                    "zero_query_a_state": {"direct_both_3pair": 0.448, "hop1_cf_both": 0.0, "hop2_cf_both": 0.031},
                    "shuffle_query_a_state": {"direct_both_3pair": 0.474, "hop1_cf_both": 0.0156, "hop2_cf_both": 0.031},
                }}],
            }), encoding="utf-8")
            record_causal_feedback_probe_artifact(st_imp, probe_art)
            pkt_m = ResearchToolbox(st_imp).build_compact_evidence_packet(source_version="auto", include_exposure=False)["retrieval_and_specialist_evidence"]
            self.assertEqual(pkt_m["query_state_causal_interventions_status"], "measured")
            self.assertTrue(bool(pkt_m["query_state_causal_interventions"][0].get("artifact_sha256")))

            # 3) P1-1 + P2-5: Native Ever_Evo archive preserves real nested 0.52/0.58 AND blocks 0-read memory_efficiency!
            st_n = EverEvoStore(td / "niche_v6.sqlite", journal_mode="offline_demo")
            for mode, q, direct, know, traffic, hop in (
                ("direct", 0.47, 0.94, 0.39, 8832.0, {}),
                ("recurrent", 0.36, 0.76, 0.59, 8832.0, real_probe),
                ("gated", 0.31, 0.0, 0.26, 0.0, {}),
            ):
                g = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode=mode)
                st_n.record_experiment({
                    "row_key": mode, "exp_id": mode, "source_version": "ever_evo", "seed": 6101,
                    "arch_id": mode, "canonical_hash": g.canonical_hash, "split": "dev", "rung": 2, "stable": True,
                    "stage": "evolution", "mode": "structural_mutation", "host_id": "gru_internal_reg",
                    "genome": g.to_dict(),
                    "metrics": {
                        "quality_q": q, "knowledge_mean": know,
                        "world_swap_probe": {"both_correct_frac": direct},
                        "hop2_cf_probe": hop,
                        "reg_telemetry": {"bytes_read_per_tok": traffic, "reads_per_eval_pos": float(traffic > 0)},
                    },
                    "cost": {"batch1_decode_ms_per_tok": 2.0, "tokens_per_second": 50_000.0},
                })
            arch_n = build_measured_population_archive(st_n)
            self.assertEqual([e["arch_id"] for e in arch_n["niches"]["multihop_retrieval"]], ["recurrent"])
            self.assertEqual((arch_n["niches"]["multihop_retrieval"][0]["hop1_cf_both"], arch_n["niches"]["multihop_retrieval"][0]["hop2_cf_both"]), (0.52, 0.58))
            eff_ids = [e["arch_id"] for e in arch_n["niches"]["memory_efficiency"]]
            self.assertEqual(eff_ids, ["recurrent", "direct"])
            self.assertNotIn("gated", eff_ids)  # 0-read model strictly excluded from memory_efficiency!
            self.assertIn("gated", [e["arch_id"] for e in arch_n["niches"]["knowledge_generalist"]])  # general knowledge kept separate!

            # 4) P1-2: End-to-end lifecycle of ALL 3 named register readers (request -> 1-vs-1 matched trial ->
            #    direct zero-recurrent-query purity -> validated -> real bred descendant with 1 reader!)
            st_lib = EverEvoStore(td / "lib_v6.sqlite", journal_mode="offline_demo")
            cfg_lib = EverEvoConfig(workspace_dir=str(td / "lib_v6_ws"), journal_mode="offline_demo")
            seed_initial_library(st_lib, dim=64)
            import_evo10_dev_archive(st_lib, e10_d)
            reader_ids = [
                "bp_adapter_direct_register_reader_v1",
                "bp_adapter_recurrent_register_reader_v1",
                "bp_adapter_gated_register_reader_v1",
            ]
            # Before validation, ZERO experimental named readers enter ordinary breeding!
            seen_before: set[str] = set()
            orig_mut = mutate_graph_v1
            def _tap_b(*a, **kw):
                seen_before.update(b.blueprint_id for b in (kw.get("eligible_blueprints") or []))
                return orig_mut(*a, **kw)
            with patch("ever_evo.evolution.mutate_graph_v1", _tap_b):
                build_evolution_proposals(st_lib, random.Random(1), dim=64, n_proposals=8)
            self.assertEqual(set(reader_ids) & seen_before, set())

            def _has_delayed_path_to_reg_read(graph: EverEvoGraph) -> bool:
                exp = expand_all_components(graph)
                reg_nodes = [i for i, n in enumerate(exp.nodes) if n.op == "reg_read"]
                self.assertEqual(len(reg_nodes), 1, f"Expected exactly 1 reg_read, found {len(reg_nodes)}")
                # Backward BFS from reg_read: check if ANY edge on ANY backward path to reg_read has delay >= 1!
                rev_e: dict[int, list[GraphEdgeV1]] = {}
                for e in exp.edges:
                    rev_e.setdefault(e.dst, []).append(e)
                seen = set(reg_nodes)
                stk = list(reg_nodes)
                while stk:
                    u = stk.pop()
                    for e in rev_e.get(u, ()):
                        if e.delay >= 1:
                            return True
                        if e.src not in seen:
                            seen.add(e.src)
                            stk.append(e.src)
                return False

            def _trial_win(g, **kw):
                proto = {
                    "split": kw["split"], "steps": kw["steps"], "batch_size": kw["batch_size"],
                    "seed_offset": kw["seed_offset"], "arena_mix": kw["arena_mix"], "eval_n": kw["eval_n"],
                    "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "stream_hash": f"sh_{kw['seed']}",
                }
                is_c = kw["role"] == "candidate"
                return {
                    "exp_id": kw["exp_id"], "canonical_hash": g.canonical_hash, "seed": kw["seed"],
                    "arch_id": f"EE_{g.canonical_hash[:12]}", "role": kw["role"], "seconds": 2.0, "stable": True,
                    "protocol": proto,
                    "metrics": {
                        "quality_q": 0.45 if is_c else 0.30, "evo8_legacy_overall": 0.40,
                        "world_swap_probe": {"both_correct_frac": 0.65 if is_c else 0.50, "unchanged_incorrect_flip_rate": 0.08},
                        "hop2_cf_probe": real_probe if is_c else {},
                    },
                    "cost": {"parameters": 95_000, "total_state_floats": 256, "tokens_per_second": 200_000.0},
                }

            cited_dev = "evo10:evolve_4201"
            for idx_r, rid in enumerate(reader_ids, 1):
                prop_r = {
                    "action": "request_experiment",
                    "proposal_name": f"Test {rid}",
                    "hypothesis_statement": f"Evaluate {rid} on GRU host.",
                    "strongest_competing_explanation": "Capacity alone.",
                    "what_would_change_mind": "No delta Q gain.",
                    "failure_criterion": "dQ < 0.015.",
                    "target_host": "gru_internal_reg",
                    "cited_exp_ids": [cited_dev],
                    "reuse_blueprint_id": rid,
                    "reuse_blueprint_version": 1,
                }
                class _AppR:
                    def __init__(self, p): self._p = p
                    def chat_json(self, s_p, u_p): return ({"verdict": "approve"} if "proposal_to_critique" in u_p else self._p), {}
                with patch.object(ResearchToolbox, "build_compact_evidence_packet", return_value={"resolvable_exp_ids": [cited_dev]}), \
                     patch.object(ex, "run_ever_evo_trial", _trial_win):
                    cy = run_research_cycle(st_lib, cfg_lib, _AppR(prop_r), cycle_index=idx_r, steps=1800, eval_n=64, split="dev", estimated_job_gpu_s=90.0)
                self.assertEqual(cy["validation"]["errors"], [])
                self.assertEqual(cy["decision"]["verdict"], "validated_specialist")
                # Controlled reader count: candidate == 1 reader AND matched_control == 1 reader!
                cand_g = EverEvoGraph.from_dict(cy["trial_contract"]["candidate_graph"])
                ctrl_g = EverEvoGraph.from_dict(cy["trial_contract"]["control_graph"])
                self.assertEqual(len(verify_graph_v1(cand_g)["live_register_nodes"]), 1)
                self.assertEqual(len(verify_graph_v1(ctrl_g)["live_register_nodes"]), 1)
                # Direct mode MUST have ZERO recurrent query input!
                if rid == "bp_adapter_direct_register_reader_v1":
                    self.assertFalse(_has_delayed_path_to_reg_read(cand_g))
                else:
                    self.assertTrue(_has_delayed_path_to_reg_read(cand_g))

            # After validation, ALL 3 readers enter breeding & produce valid 1-reader descendants!
            seen_after: set[str] = set()
            def _tap_a(*a, **kw):
                seen_after.update(b.blueprint_id for b in (kw.get("eligible_blueprints") or []))
                return orig_mut(*a, **kw)
            with patch("ever_evo.evolution.mutate_graph_v1", _tap_a):
                for s_i in range(5):
                    build_evolution_proposals(st_lib, random.Random(s_i), dim=64, n_proposals=8)
            self.assertEqual(sorted(set(reader_ids) & seen_after), sorted(reader_ids))
            # Direct descendant via replace_register_adapter preserves 1 reader & zero recurrent query input!
            bp_dir = BlueprintSpec.from_dict(st_lib.get_blueprint("bp_adapter_direct_register_reader_v1", 1)["spec"])
            desc_dir = replace_register_adapter(make_internal_register_recurrent_host("hilbert_internal_reg", dim=64), bp_dir)
            self.assertTrue(verify_graph_v1(desc_dir)["valid"])
            self.assertEqual(len(verify_graph_v1(desc_dir)["live_register_nodes"]), 1)
            self.assertFalse(_has_delayed_path_to_reg_read(desc_dir))

            # 5) P1-3: Persistent confirmation cursor prevents starvation under continuous overall improvement
            #    AND reproduces the EXACT same confirmation sequence across restart!
            self.assertNotIn("retrieval", CONFIRMATION_NICHE_RING)
            def _run_cursor_campaign(tag: str, *, split_at: int | None = None):
                cfg_c = EverEvoConfig(workspace_dir=str(td / f"cur_{tag}"), journal_mode="offline_demo", hardware=HARDWARE_PRESETS["h200_4gpu_shared"])
                st_c = EverEvoStore(cfg_c.db_path(), journal_mode="offline_demo")
                def _inc_trial(g, **kw):
                    proto = {
                        "split": kw["split"], "steps": kw["steps"], "batch_size": kw["batch_size"],
                        "seed_offset": kw["seed_offset"], "arena_mix": kw["arena_mix"], "eval_n": kw["eval_n"],
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "stream_hash": f"sh_{kw['seed']}",
                    }
                    is_mh = "_r001_p00_" in kw["exp_id"]
                    rd_n = int(kw["exp_id"].split("_r")[1][:3]) if "_r" in kw["exp_id"] else 1
                    q = 0.36 if is_mh else (0.40 + rd_n * 0.005)
                    return {
                        "exp_id": kw["exp_id"], "canonical_hash": g.canonical_hash, "seed": kw["seed"],
                        "arch_id": f"EE_{g.canonical_hash[:12]}", "role": kw["role"], "seconds": 5.0, "stable": True,
                        "protocol": proto,
                        "metrics": {
                            "quality_q": q, "evo8_legacy_overall": 0.42, "knowledge_mean": 0.59 if is_mh else 0.35,
                            "world_swap_probe": {"both_correct_frac": 0.76 if is_mh else 0.90},
                            "hop2_cf_probe": real_probe if is_mh else {},
                            "reg_telemetry": {"bytes_read_per_tok": 8832.0, "reads_per_eval_pos": 1.0},
                        },
                        "cost": {"parameters": 95_000, "total_state_floats": 256, "tokens_per_second": 150_000.0, "batch1_decode_ms_per_tok": 2.0},
                    }
                with patch.object(ex, "run_ever_evo_trial", _inc_trial):
                    if split_at is None:
                        run_continuous_campaign(st_c, cfg_c, max_rounds=7, steps=1800, batch_size=128, eval_n=64, dim=128, split="dev", device_str="cuda", allow_simulated_devices=True, enable_ai_review=False)
                    else:
                        run_continuous_campaign(st_c, cfg_c, max_rounds=split_at, steps=1800, batch_size=128, eval_n=64, dim=128, split="dev", device_str="cuda", allow_simulated_devices=True, enable_ai_review=False)
                        run_continuous_campaign(st_c, cfg_c, max_rounds=7 - split_at, steps=1800, batch_size=128, eval_n=64, dim=128, split="dev", device_str="cuda", allow_simulated_devices=True, enable_ai_review=False)
                a_c = build_measured_population_archive(st_c)
                mh_c = a_c["niches"]["multihop_retrieval"][0]
                choices = [j["payload"]["origin"] for j in st_c.list_jobs() if j["payload"].get("role") == "multiseed_confirmation"]
                return mh_c["seeds"], choices, st_c.get_kv("confirm_niche_cursor")

            seeds_clean, choices_clean, cur_clean = _run_cursor_campaign("clean")
            seeds_res, choices_res, cur_res = _run_cursor_campaign("resumed", split_at=2)
            self.assertEqual(seeds_clean, [6101, 6102])
            self.assertEqual(choices_clean[0], "confirm_r2:overall")
            self.assertEqual(choices_clean[1], "confirm_r3:multihop_retrieval")
            self.assertEqual((seeds_clean, choices_clean, cur_clean), (seeds_res, choices_res, cur_res))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_17_v7_cli_import_width_direct_query_purity_causal_artifacts_and_seed_plan(self) -> None:
        """v7 regressions for ALL 4 findings from Astra's ever_evo_v6_review.md (2 P1 + 2 P2)."""
        import contextlib
        import io
        from ever_evo import cli, orchestrator as orch
        from ever_evo.evolution import mutate_graph_v1
        from ever_evo.graph_ir import (
            InternalRegReadNodeV1,
            expand_all_components,
            has_delayed_query_dependency,
            replace_register_adapter,
        )
        from ever_evo.importers import aggregate_evo10_dev_records, record_causal_feedback_probe_artifact
        from evo_v9_worlds import generate_synthetic_world
        from evo_v10_hosts import RegisterInterfaceGeneV10
        from evo_v10_worlds import _pack_single_world_compact

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v7_reg_"))
        try:
            # Build disposable Evo8 + Evo10 archive
            arc = td / "arc"
            arc.mkdir()
            (arc / "genesis_census.jsonl").write_text(
                "\n".join(json.dumps({"id": f"dev{i}", "rung": 0, "stable": True, "seed": 2201}) for i in range(6)) + "\n",
                encoding="utf-8",
            )
            for stg in ("evolve", "long_retrain"):
                (arc / stg).mkdir()
                for hid in ("host_evo5_gen27", "host_evo8_7c608ee3", "host_evo8_d17194ce"):
                    for i in range(2 if stg == "evolve" else 1):
                        g10 = RegisterInterfaceGeneV10(
                            query_source="recent_tokens_plus_state" if i else "recent_tokens",
                            return_path="recurrent_update",
                            adapter_dim=192 if i else 128,
                            n_reads=1,
                        )
                        for sd in ([4201, 4202] if stg == "evolve" else [4201]):
                            jid = f"{stg}_{hid}_{g10.canonical_key}_s{sd}"
                            (arc / stg / f"{jid}.json").write_text(json.dumps({
                                "job_id": jid, "host_id": hid, "mode": "learned_access",
                                "interface": g10.to_dict(), "interface_id": g10.canonical_key,
                                "split": "dev", "stable": True, "seed": sd,
                                "steps": 1800 if stg == "evolve" else 3600, "quality_q": 0.47, "knowledge_mean": 0.58,
                                "hop2_cf_probe": {
                                    "hop1_only_cf": {"both_correct_frac": 0.52 if i else 0.02},
                                    "hop2_only_cf": {"both_correct_frac": 0.58 if i else 0.02},
                                },
                                "world_swap_probe": {"both_correct_frac": 0.80 if i else 0.94},
                            }), encoding="utf-8")

            # 1) P1-1: Real CLI `import-archive` -> `run --dim 128` -> reimport -> resume + intentional width change!
            ws_cli = td / "ws_cli"
            base_args = ["--workspace", str(ws_cli), "--journal-mode", "live"]
            with contextlib.redirect_stdout(io.StringIO()):
                rc_imp = cli.main(["import-archive", *base_args, "--evo8-dir", str(arc), "--evo10-dir", str(arc)])
            self.assertEqual(rc_imp, 0)
            st_cli = cli._open_store(ws_cli, "live")
            self.assertEqual(len(st_cli.list_blueprints()), 0)  # deferred until `run` knows target dim!

            def _run_args(dim_v: int) -> list[str]:
                return [
                    "run", *base_args, "--researcher-mode", "live_local", "--hardware", "h200_4gpu_shared",
                    "--concurrency", "2", "--rounds", "2", "--steps", "1800", "--batch-size", "128",
                    "--eval-n", "64", "--dim", str(dim_v), "--split", "dev",
                    "--budget-gpu-seconds", "36000", "--review-every-evals", "8", "--device", "cuda",
                ]

            with contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(orch, "MultiDeviceWorkerPool", side_effect=RuntimeError("pool_reached_v7")) as m_pool:
                with self.assertRaisesRegex(RuntimeError, "pool_reached_v7"):
                    cli.main(_run_args(128))
            self.assertEqual(m_pool.call_count, 1)
            self.assertEqual(st_cli.get_kv("seed_library_dim"), 128)
            gru_hash_128 = st_cli.get_blueprint("bp_cell_gru_v1", 1)["canonical_hash"]

            # Re-import + resume at same width 128 succeeds cleanly!
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["import-archive", *base_args, "--evo8-dir", str(arc), "--evo10-dir", str(arc)]), 0)
            with contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(orch, "MultiDeviceWorkerPool", side_effect=RuntimeError("pool_resumed_v7")) as m_pool2:
                with self.assertRaisesRegex(RuntimeError, "pool_resumed_v7"):
                    cli.main(_run_args(128))
            self.assertEqual(m_pool2.call_count, 1)

            # Intentional width change on existing workspace (128 -> 64) rejected BEFORE overwriting config or revisions!
            cfg_p = EverEvoConfig(workspace_dir=str(ws_cli), journal_mode="live").config_path()
            cfg_before = cfg_p.read_text(encoding="utf-8")
            revs_before = len(st_cli.list_library_revisions())
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Seed library width mismatch"):
                    cli.main(_run_args(64))
            self.assertEqual(cfg_p.read_text(encoding="utf-8"), cfg_before)
            self.assertEqual(len(st_cli.list_library_revisions()), revs_before)
            self.assertEqual(st_cli.get_blueprint("bp_cell_gru_v1", 1)["canonical_hash"], gru_hash_128)

            # 2) P1-2: DirectRegisterReader query-projection perturbation == 0.0 on packed, expanded, AND 2-mutation!
            w_store = _pack_single_world_compact(generate_synthetic_world(123), 123).to_device(torch.device("cpu"))

            @torch.no_grad()
            def _measure_query_state_sensitivity(g_obj: EverEvoGraph) -> float:
                m = CompiledEverEvoModel(g_obj, seed=53).eval()
                readers = [nd for nd in m.node_mods if isinstance(nd, InternalRegReadNodeV1)]
                self.assertEqual(len(readers), 1)
                readers[0].reader.skip_head.weight.zero_()
                readers[0].reader.skip_head.bias.fill_(20.0)
                captured = []
                readers[0].reader.q_proj.register_forward_hook(
                    lambda _mod, _inp, y: captured.append(torch.nn.functional.normalize(y, dim=-1, eps=1e-6))
                )
                toks = torch.tensor([[3], [3]])
                st_in = torch.zeros(2, m.total_state_floats)
                torch.manual_seed(9)
                st_in[1] = torch.randn_like(st_in[1])
                m.forward_logits(toks, init_state=(st_in, None), world_store=w_store, world_ids=torch.zeros(2, dtype=torch.long))
                return float((captured[0][0] - captured[0][1]).abs().max().item())

            lib128 = {b.blueprint_id: b for b in build_seed_blueprint_library(dim=128)}
            bp_direct = lib128["bp_adapter_direct_register_reader_v1"]
            bp_rec = lib128["bp_adapter_recurrent_register_reader_v1"]
            bp_gated = lib128["bp_adapter_gated_register_reader_v1"]
            parent_rec = make_internal_register_recurrent_host("gru_internal_reg", dim=128, reader_mode="recurrent")
            parent_exp = expand_all_components(parent_rec)

            for form_g in (parent_rec, parent_exp):
                cand_d = replace_register_adapter(form_g, bp_direct)
                self.assertTrue(verify_graph_v1(cand_d)["valid"])
                self.assertTrue(cand_d.metadata.get("direct_token_only_query"))
                self.assertFalse(has_delayed_query_dependency(cand_d)["has_delayed_dependency"])
                self.assertEqual(_measure_query_state_sensitivity(cand_d), 0.0)
            # State-aware readers remain genuinely state-aware!
            self.assertGreater(_measure_query_state_sensitivity(replace_register_adapter(parent_exp, bp_rec)), 1e-4)
            self.assertGreater(_measure_query_state_sensitivity(replace_register_adapter(parent_exp, bp_gated)), 1e-4)

            # Exact 2-mutation sequence (`expand_and_*` -> `insert_library_bp` with direct reader): ZERO counterexamples!
            tested_two_step = 0
            for i in range(25):
                g_a, op1 = mutate_graph_v1(parent_rec, random.Random(i), dim=128)
                if not op1.startswith("expand_and_") or not any(n.op == "reg_read" for n in g_a.nodes):
                    continue
                for j in range(20):
                    g_b, op2 = mutate_graph_v1(g_a, random.Random(j), dim=128, eligible_blueprints=[bp_direct])
                    if op2 == "insert_library_bp" and g_b.metadata.get("direct_token_only_query"):
                        tested_two_step += 1
                        self.assertEqual(_measure_query_state_sensitivity(g_b), 0.0)
                        break
            self.assertGreater(tested_two_step, 0)

            # 3) P2-3: Round-trip BOTH packaged smoke feedback probe artifacts (24/24 and 12/12, 0 nulls) + reject empty/invalid!
            ev_dir = ROOT / "docs" / "ever_evo" / "evidence"
            if not ev_dir.exists():
                ev_dir = ROOT / "docs" / "evidence"
            for art_name, expected_n in (
                ("feedback_probe_d17194ce_1800_rtx5000.json", 24),
                ("feedback_probe_v2_ineval_rtx5000.json", 12),
            ):
                art_p = ev_dir / art_name
                if art_p.exists():
                    raw_art = json.loads(art_p.read_text(encoding="utf-8"))
                    st_fb = EverEvoStore(td / f"fb_{art_name}.sqlite", journal_mode="offline_demo")
                    record_causal_feedback_probe_artifact(st_fb, art_p)
                    rse = ResearchToolbox(st_fb).build_compact_evidence_packet(source_version="auto", include_exposure=False)["retrieval_and_specialist_evidence"]
                    self.assertEqual(rse["query_state_causal_interventions_status"], "measured")
                    self.assertFalse(rse["query_state_causal_interventions_dev_measured"])  # smoke kept separate from dev!
                    stored_entry = rse["query_state_causal_interventions"][0]
                    self.assertEqual(stored_entry["split"], "smoke")
                    self.assertTrue(stored_entry["smoke_only_not_dev"])
                    matched = 0
                    for a_s, b_s in zip(raw_art["per_seed"], stored_entry["per_seed_summary"]):
                        for mk, iv in a_s["d17194ce_tokst_rec_upd_interventions"].items():
                            for src_k, dst_k in (("direct_both_3pair", "direct_both"), ("hop1_cf_both", "hop1_cf_both"), ("hop2_cf_both", "hop2_cf_both")):
                                self.assertEqual(iv[src_k], b_s["interventions"][mk][dst_k])
                                self.assertIsNotNone(b_s["interventions"][mk][dst_k])
                                matched += 1
                    self.assertEqual(matched, expected_n)

            # Empty / bad-sham artifacts MUST be rejected cleanly!
            st_emp = EverEvoStore(td / "fb_empty.sqlite", journal_mode="offline_demo")
            p_empty = td / "empty_fb.json"
            p_empty.write_text(json.dumps({"per_seed": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                record_causal_feedback_probe_artifact(st_emp, p_empty)
            rse_emp = ResearchToolbox(st_emp).build_compact_evidence_packet(source_version="auto", include_exposure=False)["retrieval_and_specialist_evidence"]
            self.assertEqual(rse_emp["query_state_causal_interventions_status"], "unmeasured")

            # 4) P2-4: Exact planned seed membership + complete beats higher-scoring incomplete + conflicting dup visibility!
            st_rk = EverEvoStore(td / "rank_v7.sqlite", journal_mode="offline_demo")
            # Add a higher-scoring 0.94/0.96 candidate with MISMATCHED seed 7777 instead of planned 4202!
            g_bad_seed = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update", adapter_dim=192, n_reads=2)
            for hid in ("host_evo5_gen27", "host_evo8_7c608ee3", "host_evo8_d17194ce"):
                for sd in (4201, 7777):
                    jid = f"evolve_{hid}_{g_bad_seed.canonical_key}_s{sd}"
                    (arc / "evolve" / f"{jid}.json").write_text(json.dumps({
                        "job_id": jid, "host_id": hid, "mode": "learned_access",
                        "interface": g_bad_seed.to_dict(), "interface_id": g_bad_seed.canonical_key,
                        "split": "dev", "stable": True, "seed": sd, "steps": 1800, "quality_q": 0.55, "knowledge_mean": 0.70,
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.94}, "hop2_only_cf": {"both_correct_frac": 0.96}},
                        "world_swap_probe": {"both_correct_frac": 0.90},
                    }), encoding="utf-8")
            import_evo10_dev_archive(st_rk, arc)
            rows_rk = st_rk.query_experiments(source_version="evo10")
            agg_rk = aggregate_evo10_dev_records(rows_rk)
            self.assertEqual(len(agg_rk["long_retrain_observations"]), 3)
            self.assertGreaterEqual(len(agg_rk["seed_integrity_issues"]), 3)
            # Complete [4201, 4202] MUST win over incomplete [4201, 7777] across ALL 3 hosts!
            pkt_rk = ResearchToolbox(st_rk).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            hb_rk = pkt_rk["retrieval_and_specialist_evidence"]["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"]
            for hid in ("host_evo5_gen27", "host_evo8_7c608ee3", "host_evo8_d17194ce"):
                self.assertEqual(hb_rk[hid]["best_multihop"]["seeds"], [4201, 4202])
                self.assertTrue(hb_rk[hid]["best_multihop"]["complete_seeds"])
            # Unexpected seed retained separately & conflicting duplicate rows flagged!
            inc_items = [x for x in agg_rk["primary_aggregates"] if not x["complete_seeds"]]
            self.assertTrue(all(x["seeds"] == [4201] and x["unexpected_seeds"] == [7777] for x in inc_items))
            dup_rows = [rows_rk[0], {**rows_rk[0], "exp_id": "dup_conflict", "metrics": {**rows_rk[0]["metrics"], "quality_q": 0.11}}]
            agg_dup = aggregate_evo10_dev_records(dup_rows)
            self.assertTrue(any(iss["issue"] == "conflicting_duplicate_seed_rows" for iss in agg_dup["seed_integrity_issues"]))
            self.assertFalse(agg_dup["primary_aggregates"][0]["complete_seeds"])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_18_v8_order_independent_import_conflicts_reimport_and_zero_planned_exclusion(self) -> None:
        """v8 regression for Astra's ever_evo_v7_review.md P2 archive-integrity findings through files -> SQLite -> packet."""
        from evo_v10_hosts import RegisterInterfaceGeneV10

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v8_reg_"))
        try:
            g_a = RegisterInterfaceGeneV10(
                query_source="recent_tokens_plus_state",
                return_path="recurrent_update",
                adapter_dim=192,
                n_reads=1,
            )
            g_b = RegisterInterfaceGeneV10(
                query_source="recent_tokens",
                return_path="recurrent_update",
                adapter_dim=128,
                n_reads=1,
            )
            host_id = "host_evo5_gen27"

            def _make_row(
                *,
                gene: RegisterInterfaceGeneV10 = g_a,
                seed: int = 4201,
                job_id: str = "j0",
                quality_q: float = 0.47,
                swap_both: float = 0.80,
                h1: float = 0.52,
                h2: float = 0.58,
                stable: bool = True,
                train_precision: str = "bf16",
                extra: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                r: dict[str, Any] = {
                    "job_id": job_id,
                    "host_id": host_id,
                    "mode": "learned_access",
                    "interface": gene.to_dict(),
                    "interface_id": gene.canonical_key,
                    "split": "dev",
                    "stable": stable,
                    "failure_kind": None,
                    "abort_reason": None,
                    "seed": seed,
                    "steps": 1800,
                    "train_precision": train_precision,
                    "eval_precision": "fp32",
                    "quality_q": quality_q,
                    "knowledge_mean": 0.58,
                    "world_swap_probe": {"both_correct_frac": swap_both},
                    "hop2_cf_probe": {
                        "hop1_only_cf": {"both_correct_frac": h1},
                        "hop2_only_cf": {"both_correct_frac": h2},
                    },
                }
                if extra:
                    r.update(extra)
                return r

            def _write_dir(name: str, files: list[tuple[str, dict[str, Any]]], *, seeds: list[int] | None = None) -> Path:
                d = td / name
                (d / "evolve").mkdir(parents=True, exist_ok=True)
                (d / "config.json").write_text(json.dumps({"seeds": seeds or [4201, 4202], "steps": 1800}), encoding="utf-8")
                for fn, payload in files:
                    (d / "evolve" / fn).write_text(json.dumps(payload), encoding="utf-8")
                return d

            def _packet_view(st: EverEvoStore) -> dict[str, Any]:
                evd = ResearchToolbox(st).build_compact_evidence_packet(source_version="auto", include_exposure=False)[
                    "retrieval_and_specialist_evidence"
                ]
                hb = (evd["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"].get(host_id) or {})
                rec_if = evd["evo10_dev_recovered_interfaces"] or {}
                return {
                    "best_direct": hb.get("best_direct"),
                    "best_multihop": hb.get("best_multihop"),
                    "top_direct": rec_if.get("top_direct_specialists", []),
                    "top_multihop": rec_if.get("top_multihop_specialists", []),
                    "unexpected": rec_if.get("unexpected_observations", []),
                    "conflicted": rec_if.get("conflicted_observations", []),
                    "issues": [x["issue"] for x in evd["seed_integrity_issues"]],
                }

            # 1) Scientifically equivalent copies (different filenames, job_id, incidental timestamps) collapse idempotently!
            d_eq = _write_dir("identical", [
                ("0.json", _make_row(seed=4201, job_id="job_a", extra={"timestamp": "2026-12-23T01:00:00Z"})),
                ("1.json", _make_row(seed=4201, job_id="job_b", extra={"timestamp": "2026-12-23T02:00:00Z"})),
                ("2.json", _make_row(seed=4202, job_id="job_c")),
            ])
            st_eq = EverEvoStore(td / "eq.sqlite", journal_mode="offline_demo")
            res_eq = import_evo10_dev_archive(st_eq, d_eq)
            self.assertEqual((res_eq["dev_rows_found"], res_eq["inserted"], res_eq["collapsed_equivalent_duplicates"], res_eq["conflicting_duplicate_keys"]), (3, 2, 1, 0))
            v_eq = _packet_view(st_eq)
            self.assertEqual(v_eq["issues"], [])
            self.assertTrue(v_eq["best_multihop"]["complete_seeds"])
            self.assertEqual(v_eq["best_multihop"]["seeds"], [4201, 4202])
            self.assertEqual(v_eq["best_multihop"]["quality_q"], 0.47)

            # 2) Conflicting duplicate copies in BOTH filename orders produce IDENTICAL excluded, surfaced results!
            d_hf = _write_dir("high_first", [
                ("0.json", _make_row(seed=4201, job_id="j_0", quality_q=0.97)),
                ("1.json", _make_row(seed=4201, job_id="j_1", quality_q=0.47)),
                ("2.json", _make_row(seed=4202, job_id="j_2", quality_q=0.47)),
            ])
            d_hl = _write_dir("high_last", [
                ("0.json", _make_row(seed=4201, job_id="j_0", quality_q=0.47)),
                ("1.json", _make_row(seed=4201, job_id="j_1", quality_q=0.97)),
                ("2.json", _make_row(seed=4202, job_id="j_2", quality_q=0.47)),
            ])
            st_hf = EverEvoStore(td / "hf.sqlite", journal_mode="offline_demo")
            st_hl = EverEvoStore(td / "hl.sqlite", journal_mode="offline_demo")
            r_hf = import_evo10_dev_archive(st_hf, d_hf)
            r_hl = import_evo10_dev_archive(st_hl, d_hl)
            self.assertEqual((r_hf["inserted"], r_hf["conflicting_duplicate_keys"]), (1, 1))
            self.assertEqual((r_hl["inserted"], r_hl["conflicting_duplicate_keys"]), (1, 1))
            v_hf, v_hl = _packet_view(st_hf), _packet_view(st_hl)
            self.assertEqual(v_hf, v_hl)
            self.assertIsNone(v_hf["best_direct"])
            self.assertIsNone(v_hf["best_multihop"])
            self.assertEqual(v_hf["top_direct"], [])
            self.assertEqual(v_hf["top_multihop"], [])
            self.assertEqual(v_hf["issues"], ["conflicting_duplicate_seed_rows"])
            cf_hf = list((st_hf.get_kv("evo10_import_conflicts") or {}).values())[0]
            cf_hl = list((st_hl.get_kv("evo10_import_conflicts") or {}).values())[0]
            self.assertEqual(cf_hf["distinct_payload_hashes"], cf_hl["distinct_payload_hashes"])
            self.assertEqual(cf_hf["quality_q_values"], [0.47, 0.97])
            self.assertEqual(cf_hl["quality_q_values"], [0.47, 0.97])

            # 3) Reimport conflict in BOTH orders + 3rd idempotent reimport keeps n_distinct_payloads == 2!
            for tag, q_first, q_second in (("low_then_high", 0.47, 0.97), ("high_then_low", 0.97, 0.47)):
                d1 = _write_dir(f"re_{tag}_1", [
                    ("0.json", _make_row(seed=4201, job_id="j_a", quality_q=q_first)),
                    ("1.json", _make_row(seed=4202, job_id="j_b", quality_q=0.47)),
                ])
                d2 = _write_dir(f"re_{tag}_2", [
                    ("0.json", _make_row(seed=4201, job_id="j_c", quality_q=q_second)),
                ])
                st_r = EverEvoStore(td / f"re_{tag}.sqlite", journal_mode="offline_demo")
                import_evo10_dev_archive(st_r, d1)
                v1 = _packet_view(st_r)
                self.assertTrue(v1["best_multihop"]["complete_seeds"])
                self.assertEqual(v1["issues"], [])
                r2 = import_evo10_dev_archive(st_r, d2)
                self.assertEqual(r2["conflicting_duplicate_keys"], 1)
                self.assertEqual(r2["quarantined_existing_on_conflict"], 1)
                v2 = _packet_view(st_r)
                self.assertIsNone(v2["best_direct"])
                self.assertIsNone(v2["best_multihop"])
                self.assertEqual(v2["issues"], ["conflicting_duplicate_seed_rows"])
                # Re-importing the original clean directory must NOT clear the conflict or invent a 3rd hash!
                import_evo10_dev_archive(st_r, d1)
                v3 = _packet_view(st_r)
                self.assertIsNone(v3["best_multihop"])
                self.assertEqual(v3["issues"], ["conflicting_duplicate_seed_rows"])
                cf_r = list((st_r.get_kv("evo10_import_conflicts") or {}).values())[0]
                self.assertEqual(cf_r["n_distinct_payloads"], 2)
                self.assertEqual(cf_r["quality_q_values"], [0.47, 0.97])

            # 4) Protocol, stability, and non-Q ranking metric conflicts are ALL caught even with identical quality_q!
            for tag, alt_kw in (
                ("hop_metric", {"h1": 0.10, "h2": 0.12}),
                ("swap_metric", {"swap_both": 0.95}),
                ("stability", {"stable": False}),
                ("protocol_prec", {"train_precision": "fp32"}),
            ):
                d_alt = _write_dir(f"alt_{tag}", [
                    ("0.json", _make_row(seed=4201, job_id="j_0")),
                    ("1.json", _make_row(seed=4201, job_id="j_1", **alt_kw)),
                    ("2.json", _make_row(seed=4202, job_id="j_2")),
                ])
                st_alt = EverEvoStore(td / f"alt_{tag}.sqlite", journal_mode="offline_demo")
                r_alt = import_evo10_dev_archive(st_alt, d_alt)
                self.assertEqual(r_alt["conflicting_duplicate_keys"], 1, f"Failed to detect conflict for {tag}")
                v_alt = _packet_view(st_alt)
                self.assertIsNone(v_alt["best_multihop"], f"Conflicted group leaked into rankings for {tag}")
                self.assertEqual(v_alt["issues"], ["conflicting_duplicate_seed_rows"])

            # 5) Clean sibling interface on the SAME host still ranks normally while conflicted sibling stays excluded!
            d_mix = _write_dir("mixed_host", [
                ("0.json", _make_row(gene=g_a, seed=4201, job_id="a0", quality_q=0.97)),
                ("1.json", _make_row(gene=g_a, seed=4201, job_id="a1", quality_q=0.47)),
                ("2.json", _make_row(gene=g_a, seed=4202, job_id="a2", quality_q=0.47)),
                ("3.json", _make_row(gene=g_b, seed=4201, job_id="b0", quality_q=0.42, swap_both=0.91, h1=0.20, h2=0.25)),
                ("4.json", _make_row(gene=g_b, seed=4202, job_id="b1", quality_q=0.42, swap_both=0.91, h1=0.20, h2=0.25)),
            ])
            st_mix = EverEvoStore(td / "mix.sqlite", journal_mode="offline_demo")
            import_evo10_dev_archive(st_mix, d_mix)
            v_mix = _packet_view(st_mix)
            self.assertEqual(v_mix["issues"], ["conflicting_duplicate_seed_rows"])
            self.assertTrue(v_mix["best_direct"]["complete_seeds"])
            self.assertEqual(v_mix["best_direct"]["arch_id"], f"{host_id}__learned_access__{g_b.canonical_key}")
            self.assertEqual(v_mix["best_multihop"]["arch_id"], f"{host_id}__learned_access__{g_b.canonical_key}")

            # 6) Zero-planned-seed group ([7777, 7778] vs planned [4201, 4202]) stays OUT of primary rankings
            #    while preserving full diagnostics in unexpected_observations & seed_integrity_issues!
            d_unexp = _write_dir("unexpected_only", [
                ("0.json", _make_row(seed=7777, job_id="u0")),
                ("1.json", _make_row(seed=7778, job_id="u1")),
            ])
            st_un = EverEvoStore(td / "unexp.sqlite", journal_mode="offline_demo")
            r_un = import_evo10_dev_archive(st_un, d_unexp)
            self.assertEqual((r_un["inserted"], r_un["unexpected_observations"]), (2, 1))
            v_un = _packet_view(st_un)
            self.assertIsNone(v_un["best_direct"])
            self.assertIsNone(v_un["best_multihop"])
            self.assertEqual(v_un["top_direct"], [])
            self.assertEqual(v_un["top_multihop"], [])
            self.assertEqual(v_un["issues"], ["unexpected_seed_outside_plan"])
            self.assertEqual(len(v_un["unexpected"]), 1)
            self.assertEqual(v_un["unexpected"][0]["unexpected_seeds"], [7777, 7778])
            self.assertEqual(v_un["unexpected"][0]["seeds"], [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_19_v9_deepseek_truncation_w4_bus_and_syncfree_parity(self) -> None:
        """v9 regressions from H200 calibration: DeepSeek reasoning-length auto-retry & failed-pass telemetry,
        causal W=4 public-bus visibility with tok_hist streaming parity, and sync-free training read parity."""
        from ever_evo.graph_ir import InternalRegReadNodeV1
        from ever_evo.researcher import LiveDeepSeekClient
        from evo_v9_worlds import generate_synthetic_world
        from evo_v10_worlds import _pack_single_world_compact

        # 1) Default v9 DeepSeek budget/token ceilings cover reasoning models cleanly
        self.assertGreaterEqual(ResearcherConfig().max_tokens, 8192)
        self.assertGreaterEqual(BudgetPolicy().max_ai_tokens_per_review, 96_000)

        # 2) DeepSeek auto-retries once on finish_reason='length' with content=None and sums usage honestly!
        rcfg = ResearcherConfig(mode="live_local", base_url="http://127.0.0.1:8001/v1", max_tokens=2560)
        client = LiveDeepSeekClient(rcfg)
        seen_max_tokens: list[int] = []

        def _fake_trunc_then_ok(method: str, path: str, body: dict[str, Any] | None = None, **kw):
            if method == "GET":
                return {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}]}
            assert body is not None
            seen_max_tokens.append(int(body["max_tokens"]))
            if len(seen_max_tokens) == 1:
                return {
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None, "reasoning": "thinking..." * 50}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 2560, "total_tokens": 3560},
                }
            return {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({"verdict": "approve"}), "reasoning": "ok"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            }

        with patch.object(client, "_http_json", side_effect=_fake_trunc_then_ok):
            parsed, usage = client.chat_json("sys", {"proposal_to_critique": {}, "evidence_packet": {}})
        self.assertEqual(parsed, {"verdict": "approve"})
        self.assertEqual(seen_max_tokens, [2560, 8192])
        self.assertEqual(usage["total_tokens"], 5060)  # 3560 + 1500 summed honestly!
        self.assertEqual(usage["length_retries"], 1)
        self.assertEqual(usage["finish_reason"], "stop")
        self.assertEqual(usage["model_id"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")

        # 3) Persistent length truncation inside run_research_cycle STILL records real model_id & consumed tokens!
        td = Path(tempfile.mkdtemp(prefix="ever_evo_v9_reg_"))
        try:
            cfg_t = EverEvoConfig(
                workspace_dir=str(td / "ws_trunc"),
                journal_mode="live",
                budget=BudgetPolicy(max_ai_retries=0),
                researcher=ResearcherConfig(mode="live_local", base_url="http://127.0.0.1:8001/v1", max_tokens=8192),
            )
            st_t = EverEvoStore(cfg_t.db_path(), journal_mode="live")
            seed_initial_library(st_t, dim=64)
            cl_fail = LiveDeepSeekClient(cfg_t.researcher)

            def _always_trunc(method: str, path: str, body: dict[str, Any] | None = None, **kw):
                if method == "GET":
                    return {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}]}
                return {
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None, "reasoning": "x" * 100}}],
                    "usage": {"prompt_tokens": 2000, "completion_tokens": 4000, "total_tokens": 6000},
                }

            with patch.object(cl_fail, "_http_json", side_effect=_always_trunc):
                cy_f = run_research_cycle(
                    st_t, cfg_t, cl_fail, cycle_index=1, steps=4, batch_size=32, eval_n=8,
                    target_dim=64, split="smoke", device_str="cpu", estimated_job_gpu_s=10.0,
                )
            self.assertEqual(cy_f["status"], "rejected")
            self.assertEqual(cy_f["model_id"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")
            self.assertGreaterEqual(int(cy_f["token_cost"]["total_tokens"]), 12_000)  # 6000 + 6000 across auto-retry!
            self.assertTrue(any("finish_reason='length'" in e for e in cy_f["validation"]["errors"]))

            # 4) Causal W=4 public bus + tok_hist streaming parity + entity(t-2) visibility + zero host-state leak!
            ws_cpu = _pack_single_world_compact(generate_synthetic_world(55), 55).to_device(torch.device("cpu"))
            for rm in ("direct", "recurrent", "gated"):
                g_rm = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode=rm)
                m_rm = CompiledEverEvoModel(g_rm, seed=17).eval()
                self.assertEqual(m_rm.bus_window, 4)
                self.assertEqual(m_rm.tok_hist_state_bytes, 24)
                cv = verify_compiled_model_v1(m_rm, world_store=ws_cpu)
                self.assertTrue(cv["valid"], msg=f"mode={rm}: {cv}")
                self.assertLess(cv["streaming_max_diff"], 1e-5)

            # DirectRegisterReader MUST see entity token at t-2 via causal W=4 bus, while remaining 0.0 sensitive to host state!
            g_dir = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode="direct")
            m_dir = CompiledEverEvoModel(g_dir, seed=29).eval()
            rd_mod = [nd for nd in m_dir.node_mods if isinstance(nd, InternalRegReadNodeV1)][0]
            with torch.no_grad():
                rd_mod.reader.skip_head.weight.zero_()
                rd_mod.reader.skip_head.bias.fill_(20.0)
            q_cap: list[torch.Tensor] = []
            rd_mod.reader.q_proj.register_forward_hook(
                lambda _m, _i, y: q_cap.append(torch.nn.functional.normalize(y.float(), dim=-1, eps=1e-6))
            )
            with torch.no_grad():
                # Row 0 & Row 1 differ ONLY at t-2 (entity token 4 vs 9), identical at t-1 (rel=21) and t (EQ=59)!
                toks_e = torch.tensor([[56, 4, 21, 59, 1], [56, 9, 21, 59, 1]], dtype=torch.long)
                q_cap.clear()
                m_dir.forward_logits(toks_e, world_store=ws_cpu, world_ids=torch.zeros(2, dtype=torch.long), force_fp32=True)
                # Step index 4 sees prev=[56, 4/9, 21, 59]: entity difference MUST change query key at EQ!
                q_diff_ent = float((q_cap[4][0] - q_cap[4][1]).abs().max().item())
                self.assertGreater(q_diff_ent, 1e-3, "DirectRegisterReader failed to see entity(t-2) at EQ position!")
                # Identical tokens with different recurrent state MUST yield exact 0.0 query change!
                q_cap.clear()
                st_in = torch.zeros((2, m_dir.total_state_floats))
                torch.manual_seed(13)
                st_in[1] = torch.randn_like(st_in[1])
                m_dir.forward_logits(toks_e[:1].repeat(2, 1), init_state=(st_in, None), world_store=ws_cpu, world_ids=torch.zeros(2, dtype=torch.long), force_fp32=True)
                q_diff_st = max(float((q[0] - q[1]).abs().max().item()) for q in q_cap)
                self.assertEqual(q_diff_st, 0.0)

            # 5) Sync-free training read (`_forward_read_precomp`) exact forward + gradient parity vs SparseRegisterReadV9!
            toks_p = torch.randint(0, 64, (8, 10), dtype=torch.long)
            wids_p = torch.tensor([0, -1, 0, 0, -1, 0, -1, 0], dtype=torch.long)
            for rm in ("direct", "gated"):
                g_p = make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode=rm)
                m1 = CompiledEverEvoModel(g_p, seed=31).train()
                m2 = CompiledEverEvoModel(g_p, seed=31).train()
                l1 = m1.forward_logits(toks_p, world_store=ws_cpu, world_ids=wids_p, force_fp32=True)
                l2, _ = m2.forward_logits(toks_p, world_store=ws_cpu, world_ids=wids_p, force_fp32=True, return_diag=True)
                self.assertLess(float((l1 - l2).abs().max().item()), 1e-5)
                l1.sum().backward()
                l2.sum().backward()
                max_gd = max(
                    float((p1.grad - p2.grad).abs().max().item())
                    for p1, p2 in zip(m1.parameters(), m2.parameters())
                    if p1.grad is not None and p2.grad is not None
                )
                self.assertLess(max_gd, 2e-4)

            # 6) Full-horizon T=64 mixed legacy/knowledge gradient stability across ALL 4 hosts x ALL 4 reader modes!
            #    Guards against RMSNorm(0)^64 -> Inf*0 = NaN on legacy rows (world_id = -1) in recurrent/gated adapters!
            toks_64 = torch.randint(0, 64, (4, 64), dtype=torch.long)
            wids_64 = torch.tensor([0, -1, 0, -1], dtype=torch.long)
            for hk in AVAILABLE_INTERNAL_HOSTS_V1:
                for rm in ("default", "direct", "recurrent", "gated"):
                    g_64 = make_internal_register_recurrent_host(hk, dim=64, reader_mode=rm)
                    m_64 = CompiledEverEvoModel(g_64, seed=6101).train()
                    l_64 = m_64.forward_logits(toks_64, world_store=ws_cpu, world_ids=wids_64, force_fp32=True)
                    l_64.sum().backward()
                    nan_p = [
                        n for n, p in m_64.named_parameters()
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
                    ]
                    self.assertEqual(nan_p, [], msg=f"NaN grad at T=64 on {hk}/{rm}: {nan_p[:5]}")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_20_v92_deepseek_token_cap_packet_dedup_and_query_state_ablations(self) -> None:
        """v9.2 regressions for Astra's live H200 DeepSeek findings:

          1) Review token allowance defaults to 192,000 while keeping the 10% AI experimental compute cap strictly intact;
             existing workspaces can bump `--max-ai-tokens-per-review` without breaking `immutable_policy_sha256` or `eval_contract`.
          2) `PROPOSAL_SCHEMA_V2` explicitly documents required `ablation_kind` for `action='request_ablation'` across all 4
             supported kinds (`disable_reads`, `bypass_node`, `zero_query_state`, `shuffle_query_state`).
          3) `build_compact_evidence_packet` deduplicates repeated Evo10/generalist records (compacting repeated `interface_genes`
             blobs, dropping duplicate `overlooked_by_generalist` & `long_retrains`) while preserving all integrity fields and
             resolvable IDs.
          4) `zero_query_state` and `shuffle_query_state` are real executable ablations via `apply_query_state_ablation` and
             `validate_research_proposal`:
             - `zero_query_state` yields EXACT 0.0 host-state sensitivity on `reg_read.q_proj` while preserving W=4 token-bus reads
               and intact host canonical hash separation;
             - `shuffle_query_state` changes `reg_read.q_proj` across distinct batch episodes while preserving exact 0.0 prefix
               causality and `< 1e-4` chunked streaming parity;
             - End-to-end 2-step `run_ever_evo_trial` on the ablation `matched_control` (`run_query_state_causal_eval=True`)
               populates `metrics['query_state_interventions']` (intact + zero + shuffle) and flips `ResearchToolbox`
               `query_state_causal_interventions_status` to `'measured'` (`dev_measured=True` on dev split!).
        """
        from evo_v9_worlds import generate_synthetic_world
        from evo_v10_worlds import _pack_single_world_compact
        from ever_evo.config import BudgetPolicy, CampaignPolicy, EverEvoConfig, build_eval_protocol_contract
        from ever_evo.executor import run_ever_evo_trial
        from ever_evo.graph_ir import (
            CompiledEverEvoModel,
            EverEvoGraph,
            InternalRegReadNodeV1,
            apply_query_state_ablation,
            make_internal_register_recurrent_host,
            verify_compiled_model_v1,
            verify_graph_v1,
        )
        from ever_evo.importers import import_evo10_dev_archive
        from ever_evo.researcher import (
            PROPOSAL_SCHEMA_V2,
            SUPPORTED_ABLATION_KINDS,
            ResearchToolbox,
            validate_research_proposal,
        )

        # 1) Policy defaults: >=192,000 review tokens, 10% AI compute cap preserved, resume-compatible!
        bp_def = BudgetPolicy()
        self.assertGreaterEqual(bp_def.max_ai_tokens_per_review, 192_000)
        self.assertAlmostEqual(bp_def.max_ai_trial_gpu_frac, 0.10, places=6)
        cfg_old = EverEvoConfig(workspace_dir="tmp_w", journal_mode="live", budget=BudgetPolicy(max_ai_tokens_per_review=96_000))
        cfg_new = EverEvoConfig(workspace_dir="tmp_w", journal_mode="live", budget=BudgetPolicy(max_ai_tokens_per_review=192_000))
        self.assertEqual(cfg_old.immutable_policy_sha256(), cfg_new.immutable_policy_sha256())

        # 2) Explicit ablation_kind schema requirements
        self.assertEqual(
            set(SUPPORTED_ABLATION_KINDS),
            {"disable_reads", "bypass_node", "zero_query_state", "shuffle_query_state"},
        )
        ab_req = PROPOSAL_SCHEMA_V2["action_specific_requirements"]["request_ablation"]
        self.assertIn("ablation_kind", ab_req["required_extra_keys"])
        self.assertEqual(set(ab_req["allowed_ablation_kinds"]), set(SUPPORTED_ABLATION_KINDS))

        td = Path(tempfile.mkdtemp(prefix="ee_v92_"))
        try:
            # 3) Deduplicated evidence packet compactness & fidelity on realistic multi-host Evo10 + Ever_Evo store
            st = EverEvoStore(td / "ws.sqlite", journal_mode="offline_demo")
            e10 = td / "e10"
            (e10 / "evolve").mkdir(parents=True, exist_ok=True)
            (e10 / "long_retrain").mkdir(parents=True, exist_ok=True)
            (e10 / "config.json").write_text(json.dumps({"seeds": [4201, 4202], "steps": 1800}), encoding="utf-8")
            for h_idx, hid in enumerate(["host_evo5_gen27", "host_evo8_7c608ee3", "host_evo8_d17194ce"]):
                for sd in (4201, 4202):
                    for mode_tag, qsrc, adim, sw, h1, h2 in [
                        ("direct", "tokens_only", 128, 0.90 + 0.01 * h_idx, 0.02, 0.02),
                        ("multihop", "tokens_plus_state", 192, 0.80 + 0.01 * h_idx, 0.52, 0.58),
                    ]:
                        iface = {
                            "query_source": qsrc,
                            "return_path": "recurrent_update",
                            "max_reads": 1,
                            "token_window": 4,
                            "adapter_dim": adim,
                            "read_threshold": 0.0,
                            "extra_padding_note": f"verbose_gene_{hid}_{mode_tag}",
                        }
                        (e10 / "evolve" / f"{hid}_{mode_tag}_s{sd}.json").write_text(
                            json.dumps({
                                "job_id": f"{hid}_{mode_tag}_s{sd}",
                                "host_id": hid,
                                "interface_id": f"if_{mode_tag}",
                                "arch_id": f"e10_{hid}_{mode_tag}",
                                "mode": "learned_access",
                                "seed": sd,
                                "split": "dev",
                                "steps": 1800,
                                "batch_size": 128,
                                "stable": True,
                                "quality_q": 0.45 if mode_tag == "multihop" else 0.41,
                                "knowledge_mean": 0.55,
                                "world_swap_probe": {"both_correct_frac": sw},
                                "hop2_cf_probe": {
                                    "hop1_only_cf": {"both_correct_frac": h1, "n_pairs": 100},
                                    "hop2_only_cf": {"both_correct_frac": h2, "n_pairs": 100},
                                },
                                "reg_telemetry": {"bytes_read_per_tok": 8832.0, "reads_per_eval_pos": 1.0},
                                "interface": iface,
                            }),
                            encoding="utf-8",
                        )
            import_evo10_dev_archive(st, e10)
            pkt = ResearchToolbox(st).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            pkt_json = json.dumps(pkt, sort_keys=True)
            rse = pkt["retrieval_and_specialist_evidence"]
            self.assertNotIn("overlooked_by_generalist", rse)  # No duplicate copy inside rse; kept once at top level!
            self.assertIn("overlooked_by_generalist", pkt)
            self.assertNotIn("interface_genes", pkt_json)      # Compacted to concise `interface` string in prompt!
            self.assertIn("tok+st/rec_upd/R1/W4/D192/T0.0", pkt_json)
            for hid in ("host_evo5_gen27", "host_evo8_7c608ee3", "host_evo8_d17194ce"):
                self.assertNotIn("long_retrains", rse["direct_vs_multihop_tradeoffs"]["evo10_dev_by_host"][hid])
            self.assertNotIn("long_retrain_observations", rse["evo10_dev_recovered_interfaces"])
            self.assertNotIn("seed_integrity_issues", rse["evo10_dev_recovered_interfaces"])
            self.assertLess(len(pkt_json), 12000)

            # 4) Executable zero_query_state & shuffle_query_state ablations + causal invariants
            host_g = make_internal_register_recurrent_host("evo8_d17194ce_internal_reg", dim=64)
            g_zero = apply_query_state_ablation(host_g, "zero_query_state")
            g_shuf = apply_query_state_ablation(host_g, "shuffle_query_state")
            self.assertEqual(len({host_g.canonical_hash, g_zero.canonical_hash, g_shuf.canonical_hash}), 3)
            self.assertTrue(verify_graph_v1(g_zero)["valid"])
            self.assertTrue(verify_graph_v1(g_shuf)["valid"])

            # Verify validator accepts BOTH new ablation kinds and tags matched_control with run_query_state_causal_eval!
            sample_eid = pkt["resolvable_exp_ids"][0]
            for ab_kind in ("zero_query_state", "shuffle_query_state"):
                v_ab = validate_research_proposal(
                    st,
                    {
                        "action": "request_ablation",
                        "ablation_kind": ab_kind,
                        "proposal_name": f"Causal {ab_kind} ablation on d17194ce",
                        "cited_exp_ids": [sample_eid],
                        "hypothesis_statement": "Query-state carries multi-hop intermediate facts into register queries.",
                        "strongest_competing_explanation": "Only W=4 causal token bus drives retrieval.",
                        "what_would_change_mind": "No drop in multi-hop counterfactual accuracy under zero/shuffle.",
                        "target_host": "evo8_d17194ce_internal_reg",
                        "failure_criterion": "Delta hop2_cf within noise (+/- 2 pp).",
                    },
                    campaign_policy=CampaignPolicy(),
                    budget_policy=BudgetPolicy(total_search_gpu_seconds=36000.0, max_ai_tokens_per_review=192_000),
                    estimated_trial_gpu_s=20.0,
                    token_usage_total=110_400,  # Would fail old 96k cap; cleanly passes 192k cap!
                    target_dim=64,
                    evidence_snapshot=pkt,
                )
                self.assertTrue(v_ab["valid"], msg=f"ab_kind={ab_kind}: {v_ab['errors']}")
                self.assertTrue(bool((v_ab["control_graph"].get("metadata") or {}).get("run_query_state_causal_eval")))
                cand_g_v = EverEvoGraph.from_dict(v_ab["candidate_graph"])
                self.assertNotEqual(cand_g_v.canonical_hash, host_g.canonical_hash)

            # Verify runtime behavioral effects on CompiledEverEvoModel!
            ws_cpu = _pack_single_world_compact(generate_synthetic_world(55), 55).to_device(torch.device("cpu"))

            # 4a) zero_query_state: exact 0.0 sensitivity to perturbed host recurrent state on reg_read.q_proj!
            m_zero = CompiledEverEvoModel(g_zero, seed=17).eval()
            cv_z = verify_compiled_model_v1(m_zero, world_store=ws_cpu)
            self.assertTrue(cv_z["valid"], msg=str(cv_z))
            rd_z = [m for m in m_zero.node_mods if isinstance(m, InternalRegReadNodeV1)][0]
            qz_cap: list[torch.Tensor] = []
            rd_z.reader.q_proj.register_forward_hook(
                lambda _m, _i, y: qz_cap.append(torch.nn.functional.normalize(y.float(), dim=-1, eps=1e-6))
            )
            with torch.no_grad():
                toks_z = torch.tensor([[56, 4, 21, 59, 1], [56, 4, 21, 59, 1]], dtype=torch.long)
                st_z = torch.zeros((2, m_zero.total_state_floats))
                torch.manual_seed(99)
                st_z[1] = torch.randn_like(st_z[1])
                m_zero.forward_logits(toks_z, init_state=(st_z, None), world_store=ws_cpu, world_ids=torch.zeros(2, dtype=torch.long), force_fp32=True)
                self.assertEqual(max(float((q[0] - q[1]).abs().max().item()) for q in qz_cap), 0.0)

            # 4b) shuffle_query_state: distinct episodes alter q_proj across batch rows, while causality==0.0 & streaming<1e-4!
            m_intact = CompiledEverEvoModel(host_g, seed=17).eval()
            m_shuf = CompiledEverEvoModel(g_shuf, seed=17).eval()
            cv_s = verify_compiled_model_v1(m_shuf, world_store=ws_cpu)
            self.assertTrue(cv_s["valid"], msg=str(cv_s))
            self.assertEqual(cv_s["causality_max_diff"], 0.0)
            self.assertLess(cv_s["streaming_max_diff"], 1e-4)
            self.assertTrue(cv_s["episode_isolation_skipped_for_shuffle_intervention"])

            rd_i = [m for m in m_intact.node_mods if isinstance(m, InternalRegReadNodeV1)][0]
            rd_s = [m for m in m_shuf.node_mods if isinstance(m, InternalRegReadNodeV1)][0]
            qi_cap, qs_cap = [], []
            rd_i.reader.q_proj.register_forward_hook(lambda _m, _i, y: qi_cap.append(y.detach().float().clone()))
            rd_s.reader.q_proj.register_forward_hook(lambda _m, _i, y: qs_cap.append(y.detach().float().clone()))
            with torch.no_grad():
                toks_s = torch.tensor([[56, 4, 21, 59, 1], [12, 9, 3, 27, 8]], dtype=torch.long)
                m_intact.forward_logits(toks_s, world_store=ws_cpu, world_ids=torch.zeros(2, dtype=torch.long), force_fp32=True)
                m_shuf.forward_logits(toks_s, world_store=ws_cpu, world_ids=torch.zeros(2, dtype=torch.long), force_fp32=True)
                self.assertGreater(max(float((a - b).abs().max().item()) for a, b in zip(qi_cap, qs_cap)), 1e-4)

            # 4c) End-to-end 2-step trial with `run_query_state_causal_eval=True` records frozen-weight interventions
            #     and flips `ResearchToolbox` causal status to `measured`!
            ctrl_g_eval = EverEvoGraph(
                nodes=host_g.nodes,
                edges=host_g.edges,
                schema_version=host_g.schema_version,
                name=host_g.name,
                metadata={**host_g.metadata, "run_query_state_causal_eval": True},
            )
            tr = run_ever_evo_trial(
                ctrl_g_eval,
                seed=6101,
                steps=1,
                batch_size=8,
                eval_n=2,
                split="smoke",
                seed_offset=3_100_000,
                device_str="cpu",
                exp_id="ee:ablation_ctrl_causal_s6101",
                stream_cache_dir=td / "cache",
            )
            self.assertTrue(tr["stable"], msg=str(tr))
            qiv = tr["metrics"].get("query_state_interventions")
            self.assertIsInstance(qiv, dict)
            self.assertEqual(set(qiv.keys()), {"intact", "zero_query_state", "shuffle_query_state"})
            for k_iv in ("intact", "zero_query_state", "shuffle_query_state"):
                self.assertIn("direct_both", qiv[k_iv])
                self.assertIn("hop1_cf_both", qiv[k_iv])
                self.assertIn("hop2_cf_both", qiv[k_iv])

            # Record as a dev-split experiment and verify ResearchToolbox flips `query_state_causal_interventions_dev_measured=True`!
            st.record_experiment({
                "row_key": f"ever_evo:{tr['exp_id']}",
                "exp_id": tr["exp_id"],
                "source_version": "ever_evo",
                "arch_id": tr["arch_id"],
                "canonical_hash": tr["canonical_hash"],
                "host_id": "evo8_d17194ce_internal_reg",
                "seed": 6101,
                "rung": 2,
                "split": "dev",
                "stage": "ai_trial",
                "mode": "learned_access",
                "stable": True,
                "abort_reason": "",
                "anatomy_class": "recurrent_external",
                "genome": ctrl_g_eval.to_dict(),
                "metrics": tr["metrics"],
                "cost": tr["cost"],
                "protocol": tr["protocol"],
            })
            pkt_after = ResearchToolbox(st).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            rse_after = pkt_after["retrieval_and_specialist_evidence"]
            self.assertEqual(rse_after["query_state_causal_interventions_status"], "measured")
            self.assertTrue(rse_after["query_state_causal_interventions_dev_measured"])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_21_v93_lane_aligned_rounds_preanswer_traffic_critic_rubric_and_diversity_dashboard(self) -> None:
        """v9.3 regressions for Astra's Round-12 live H200 recommendations:

          1) Lane-aligned round allocation on 16 lanes (`c=4` x 4 GPUs):
             - Round 1 (0 confirmations available): 16 new + 0 confirm = 16 exact jobs;
             - Round 2+ (3 confirmations available): 13 new + 3 confirm = 16 exact jobs (zero 17th-job tail wave!),
               advancing `confirm_niche_cursor` across 3 distinct niches per round (`overall`, `multihop_retrieval`, `direct_retrieval`).
          2) `run_ever_evo_trial` logs `pre_answer_bytes_per_pos` and `post_answer_pad_bytes_per_pos` inside `reg_telemetry`.
          3) `CRITIC_SCHEMA_V2` explicitly guides approval of valid `request_ablation` proposals without a `blueprint` dict
             and instructs decisive approve/reject on `revision_index >= 1`.
          4) `dashboard_ever_evo.py` computes and renders Astra's 3 diversity/convergence diagnostics:
             - Top-20 effective independent founder count (`N_eff`) and convergence warning;
             - Component enrichment (Confirmed & Top-20 vs Population);
             - Best confirmed (`Sd>=2`) & 1-seed `Q` per recurrent component family;
             - Pre-answer traffic (`B/PreB`) and NM Labs `<1M` milestone tracker.
        """
        from dataclasses import replace as dc_replace
        import importlib.util
        from ever_evo.config import EVER_EVO_EVAL_PROTOCOL_VERSION, EverEvoConfig, HARDWARE_PRESETS
        import ever_evo.executor as ex
        from ever_evo.graph_ir import make_internal_register_recurrent_host
        from ever_evo.orchestrator import run_continuous_campaign
        from ever_evo.researcher import CRITIC_SCHEMA_V2

        # 1) Critic rubric covers request_ablation & decisive revision_index >= 1
        rub = str(CRITIC_SCHEMA_V2["decision_rubric"])
        self.assertIn("request_ablation", rub)
        self.assertIn("zero_query_state", rub)
        self.assertIn("revision_index>=1", rub)

        td = Path(tempfile.mkdtemp(prefix="ee_v93_"))
        try:
            # 2) Lane-aligned 16-lane (4 GPUs x c=4) campaign: R1 = 16 new, R2 = 13 new + 3 confirm = 16 exact!
            hw16 = dc_replace(HARDWARE_PRESETS["h200_4gpu_shared"], concurrent_jobs_per_gpu=4)
            cfg = EverEvoConfig(workspace_dir=str(td / "ws16"), journal_mode="offline_demo", hardware=hw16)
            st = EverEvoStore(cfg.db_path(), journal_mode="offline_demo")

            def _sim_trial(g, **kw):
                proto = {
                    "split": kw["split"], "steps": kw["steps"], "batch_size": kw["batch_size"],
                    "seed_offset": kw["seed_offset"], "arena_mix": kw["arena_mix"], "eval_n": kw["eval_n"],
                    "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "stream_hash": f"sh_{kw['seed']}",
                }
                eid = str(kw["exp_id"])
                idx_p = 0
                if "_p" in eid:
                    try:
                        idx_p = int(eid.split("_p")[1][:2])
                    except ValueError:
                        idx_p = 0
                is_mh = (idx_p == 1)
                is_dir = (idx_p == 2)
                return {
                    "exp_id": eid,
                    "canonical_hash": g.canonical_hash,
                    "seed": int(kw["seed"]),
                    "arch_id": f"EE_{g.canonical_hash[:12]}",
                    "role": kw["role"],
                    "seconds": 5.0,
                    "stable": True,
                    "protocol": proto,
                    "metrics": {
                        "quality_q": 0.43 if idx_p == 0 else (0.38 if is_mh else 0.35 + 0.002 * idx_p),
                        "evo8_legacy_overall": 0.39,
                        "knowledge_mean": 0.59 if is_mh else 0.45,
                        "world_swap_probe": {"both_correct_frac": 0.94 if is_dir else 0.86},
                        "hop2_cf_probe": {
                            "hop1_only_cf": {"both_correct_frac": 0.64 if is_mh else 0.20, "n_pairs": 64},
                            "hop2_only_cf": {"both_correct_frac": 0.66 if is_mh else 0.22, "n_pairs": 64},
                        },
                        "reg_telemetry": {
                            "bytes_read_per_tok": 4200.0 if is_mh else 8800.0,
                            "reads_per_eval_pos": 0.50 if is_mh else 1.0,
                            "pre_answer_bytes_per_pos": 3950.0 if is_mh else 8750.0,
                            "post_answer_pad_bytes_per_pos": 4450.0 if is_mh else 8850.0,
                        },
                    },
                    "cost": {
                        "parameters": 320_000,
                        "total_state_floats": 256,
                        "tokens_per_second": 30_000.0,
                        "batch1_decode_ms_per_tok": 2.0,
                    },
                }

            with patch.object(ex, "run_ever_evo_trial", _sim_trial):
                run_continuous_campaign(
                    st, cfg, max_rounds=3, steps=1800, batch_size=128, eval_n=64, dim=128, split="dev",
                    device_str="cuda", allow_simulated_devices=True, enable_ai_review=False,
                )

            r1_jobs = st.list_jobs(batch_id="explore_r001")
            r2_jobs = st.list_jobs(batch_id="explore_r002")
            r3_jobs = st.list_jobs(batch_id="explore_r003")
            self.assertEqual(len(r1_jobs), 16)
            self.assertEqual(len(r2_jobs), 16)
            self.assertEqual(len(r3_jobs), 16)
            r2_conf = [j for j in r2_jobs if j["payload"].get("role") == "multiseed_confirmation"]
            r2_new = [j for j in r2_jobs if j["payload"].get("role") != "multiseed_confirmation"]
            r3_conf = [j for j in r3_jobs if j["payload"].get("role") == "multiseed_confirmation"]
            self.assertEqual((len(r2_new), len(r2_conf)), (13, 3))
            self.assertEqual(len(r3_conf), 3)
            r2_origins = [j["payload"]["origin"] for j in r2_conf]
            r3_origins = [j["payload"]["origin"] for j in r3_conf]
            self.assertEqual(r2_origins, ["confirm_r2:overall", "confirm_r2:multihop_retrieval", "confirm_r2:direct_retrieval"])
            self.assertEqual(r3_origins[0], "confirm_r3:knowledge_generalist")
            # Across Rounds 2+3 (6 confirmations), >=5 distinct niches rotate cleanly without starving any specialist!
            distinct_niches = {o.split(":", 1)[1] for o in (r2_origins + r3_origins)}
            self.assertGreaterEqual(len(distinct_niches), 5)

            # 3) Real executor logs `pre_answer_bytes_per_pos` & `post_answer_pad_bytes_per_pos`!
            g_small = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            tr = ex.run_ever_evo_trial(
                g_small, seed=6101, steps=1, batch_size=8, eval_n=2, split="smoke",
                seed_offset=3_100_000, device_str="cpu", exp_id="ee:v93_pre_traffic",
                stream_cache_dir=td / "cache",
            )
            self.assertTrue(tr["stable"])
            rt = tr["metrics"]["reg_telemetry"]
            self.assertIn("pre_answer_bytes_per_pos", rt)
            self.assertIn("post_answer_pad_bytes_per_pos", rt)

            # 4) Dashboard diversity metrics, family table, pre-answer traffic, and milestone render cleanly!
            dash_path = Path(__file__).resolve().parent.parent / "scripts" / "dashboard_ever_evo.py"
            spec = importlib.util.spec_from_file_location("dashboard_ever_evo_mod", str(dash_path))
            assert spec is not None and spec.loader is not None
            dash_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dash_mod)
            rendered = dash_mod.render_dashboard(Path(cfg.workspace_dir), journal_mode="offline_demo", use_color=False)
            self.assertIn("POPULATION DIVERSITY & FAMILY CONVERGENCE", rendered)
            self.assertIn("Top-20 Independent Founders : N_eff=", rendered)
            self.assertIn("Component Enrichment", rendered)
            self.assertIn("Recurrent Family", rendered)
            self.assertIn("alien_scratch", rendered)
            self.assertIn("B/PreB", rendered)
            self.assertIn("3950", rendered)
            self.assertIn("Milestone (<1M, Sd>=2, Q>=42%, Swap>=85%, H1&H2>=60%)", rendered)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_22_v94_alien_scout_vault_anti_conventional_guard_tournament_and_postmortem(self) -> None:
        """v9.4 regressions for Balanced Anti-Conventionality DeepSeek Scout, Vault, Tournament & Post-Mortem:

          1) Policy defaults: `max_ai_tokens_per_review == 384_000` with preserved `10%` AI GPU trial cap;
             `ResearcherConfig` v9.4 flags default off (`enable_alien_scout=False`, `tournament_candidates=1`,
             `enable_postmortem_lessons=False`) and do NOT alter `immutable_policy_sha256()`.
          2) Anti-conventional-gravity filter (`is_conventional_gru_organism`):
             - Standard GRU (`S=512`, `B/tok=8832`) -> True (BLOCKED from stealing Scout slots!);
             - Single-vector `complex_mul + min` alien (`S=128`) -> False (ELIGIBLE!);
             - Selective-skipping GRU (`B/tok=4111`) -> False (ELIGIBLE!);
             - `hilbert_delta` host -> False (ELIGIBLE!).
          3) `run_alien_mechanism_scout` validates `exp_id`s against SQLite (rejects fabricated IDs), verifies
             optional `extracted_subgraph` via `verify_graph_v1`, refuses `status='validated'`, and lets ONLY
             non-conventional vaulted aliens win `scout_confirm` (1/3 confirmations) and `scout_stepping_stone`
             (1/13 new proposals) on 16-lane rounds while keeping `primitive_scratch` & 2/3 ring confirmations intact.
          4) Multi-candidate CPU-verified tournament (`tournament_candidates=3`) filters out a defective candidate
             before calling the Fresh-Context Tournament Critic and validates the winning candidate cleanly.
          5) `run_experiment_postmortem` records idempotent lessons in `research_lessons`, surfaces Vault + Lessons
             in `ever_evo_packet_v3`, renders cleanly in `dashboard_ever_evo.py`, and `bench_h200_mayhem.py` runs
             cleanly on CPU smoke mode.
        """
        from dataclasses import replace as dc_replace
        import importlib.util
        import subprocess
        import sys
        from ever_evo.config import (
            EVER_EVO_EVAL_PROTOCOL_VERSION,
            BudgetPolicy,
            EverEvoConfig,
            HARDWARE_PRESETS,
            ResearcherConfig,
        )
        from ever_evo.evolution import (
            build_measured_population_archive,
            build_scout_stepping_stone_proposal,
            select_scout_confirmation_candidate,
        )
        import ever_evo.executor as ex
        from ever_evo.graph_ir import (
            EverEvoGraph,
            GraphEdgeV1,
            GraphNodeV1,
            make_internal_register_recurrent_host,
        )
        from ever_evo.orchestrator import run_continuous_campaign, run_research_cycle, seed_initial_library
        from ever_evo.researcher import (
            ResearchToolbox,
            is_conventional_gru_organism,
            run_alien_mechanism_scout,
            run_experiment_postmortem,
        )

        # 1) Policy & resume-compatibility checks
        bp = BudgetPolicy()
        self.assertEqual(bp.max_ai_tokens_per_review, 384_000)
        self.assertAlmostEqual(bp.max_ai_trial_gpu_frac, 0.10, places=6)
        rc_off = ResearcherConfig()
        self.assertFalse(rc_off.enable_alien_scout)
        self.assertEqual(rc_off.tournament_candidates, 1)
        self.assertFalse(rc_off.enable_postmortem_lessons)
        cfg_a = EverEvoConfig(workspace_dir="w_a", journal_mode="live", researcher=ResearcherConfig(mode="live_local"))
        cfg_b = EverEvoConfig(
            workspace_dir="w_a", journal_mode="live",
            researcher=ResearcherConfig(mode="live_local", enable_alien_scout=True, tournament_candidates=3, enable_postmortem_lessons=True),
        )
        self.assertEqual(cfg_a.immutable_policy_sha256(), cfg_b.immutable_policy_sha256())

        # 2) Anti-conventional-gravity classifier
        g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=128)
        g_hil = make_internal_register_recurrent_host("hilbert_internal_reg", dim=128)
        g_alien = EverEvoGraph(
            nodes=(
                GraphNodeV1(dim=128, op="input"),
                GraphNodeV1(dim=128, op="linear"),
                GraphNodeV1(dim=128, op="reg_read", bound="rmsnorm", use_pub_bus=True),
                GraphNodeV1(dim=128, op="min", bound="tanh_clamp"),
                GraphNodeV1(dim=128, op="complex_mul", bound="rmsnorm"),
                GraphNodeV1(dim=128, op="output", bound="rmsnorm"),
            ),
            edges=(
                GraphEdgeV1(0, 1, 0, "linear", 0),
                GraphEdgeV1(1, 2, 0, "linear", 0),
                GraphEdgeV1(2, 3, 0, "linear", 0),
                GraphEdgeV1(4, 3, 1, "linear", 0),
                GraphEdgeV1(3, 4, 0, "linear", 0),
                GraphEdgeV1(1, 4, 0, "linear", 1),
                GraphEdgeV1(4, 5, 0, "linear", 0),
            ),
            name="alien_complex_min_1vec",
            root_founders=("alien_f01",),
        )
        self.assertTrue(is_conventional_gru_organism(g_gru.to_dict(), state_floats=512, bytes_per_tok=8832.0))
        self.assertFalse(is_conventional_gru_organism(g_gru.to_dict(), state_floats=512, bytes_per_tok=4111.0))
        self.assertFalse(is_conventional_gru_organism(g_alien.to_dict(), state_floats=128, bytes_per_tok=8802.0))
        self.assertFalse(is_conventional_gru_organism(g_hil.to_dict(), state_floats=512, bytes_per_tok=8832.0))

        td = Path(tempfile.mkdtemp(prefix="ee_v94_"))
        try:
            st = EverEvoStore(td / "v94.sqlite", journal_mode="offline_demo")
            seed_initial_library(st, dim=128)
            proto = {
                "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                "split": "dev", "arena_mix": "v5_reasoning", "steps": 1800,
                "batch_size": 128, "eval_n": 64, "seed_offset": 4_100_000,
            }
            for tag, g_obj, hid, orig, qv, swv, h1v, h2v, st_f in [
                ("gru_conv", g_gru, "gru_internal_reg", "campaign_r1:structural_mutation", 0.41, 0.90, 0.35, 0.37, 512),
                ("alien_cm", g_alien, "shuffled_prior_ctrl", "campaign_r1:shuffled_prior_ctrl", 0.35, 0.91, 0.58, 0.70, 128),
                ("hil_alt", g_hil, "hilbert_internal_reg", "campaign_r1:component_composition", 0.34, 0.82, 0.44, 0.46, 512),
            ]:
                st.record_experiment({
                    "row_key": f"ever_evo:{tag}:s6101",
                    "exp_id": f"ee:{tag}_s6101",
                    "source_version": "ever_evo",
                    "arch_id": f"EE_{g_obj.canonical_hash[:12]}",
                    "canonical_hash": g_obj.canonical_hash,
                    "host_id": hid, "seed": 6101, "rung": 2, "split": "dev", "stage": "evolution",
                    "gen": 1, "mode": "learned_access", "stable": True, "origin": orig,
                    "root_founders": list(g_obj.root_founders or (g_obj.canonical_hash[:12],)),
                    "genome": g_obj.to_dict(),
                    "protocol": proto,
                    "metrics": {
                        "quality_q": qv, "evo8_legacy_overall": 0.30, "knowledge_mean": 0.59,
                        "world_swap_probe": {"both_correct_frac": swv},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": h1v, "n_pairs": 64}, "hop2_only_cf": {"both_correct_frac": h2v, "n_pairs": 64}},
                        "reg_telemetry": {"bytes_read_per_tok": 8800.0, "reads_per_eval_pos": 1.0, "pre_answer_bytes_per_pos": 8700.0},
                    },
                    "cost": {"parameters": 211_600 if tag == "alien_cm" else 550_000, "total_state_floats": st_f, "tokens_per_second": 25_000.0},
                })

            # Vault strictly rejects status='validated'
            with self.assertRaises(ValueError):
                st.upsert_vault_entry(
                    exp_id="ee:alien_cm_s6101", arch_id="EE_x", canonical_hash=g_alien.canonical_hash,
                    host_id="shuffled_prior_ctrl", round_num=1, novelty_category="tiny_state",
                    alien_property="test", status="validated",
                )

            # 3) Alien Mechanism Scout validates real exp_ids, rejects fabricated IDs, verifies extracted_subgraph,
            #    and blocks conventional GRU from claiming scout_confirm / scout_stepping_stone!
            class _FakeScoutClient:
                model_id = "fake_deepseek_scout"
                def chat_json(self, sys_p, payload, **kw):
                    return {
                        "round_observation": "Single-vector complex_mul+min alien hit 70% H2CF.",
                        "bookmarks": [
                            {
                                "exp_id": "ee:fabricated_ghost_999",
                                "novelty_category": "tiny_state",
                                "alien_property": "Hallucinated organism.",
                                "conventional_bias_check": "Fake.",
                                "recommended_action": "confirm_seed2",
                            },
                            {
                                "exp_id": "ee:gru_conv_s6101",
                                "novelty_category": "other",
                                "alien_property": "Conventional GRU baseline.",
                                "conventional_bias_check": "Actually GRU.",
                                "recommended_action": "confirm_seed2",
                            },
                            {
                                "exp_id": "ee:alien_cm_s6101",
                                "novelty_category": "tiny_state",
                                "alien_property": "1-vector S=128 min+complex_mul recurrence hitting 70% H2CF.",
                                "conventional_bias_check": "Zero GRU/SiLU cells; uses complex_mul+min.",
                                "recommended_action": "confirm_seed2",
                                "extracted_subgraph": {
                                    "entry_nodes": [0], "exit_node": 1,
                                    "nodes": [
                                        {"dim": 128, "op": "min", "bound": "tanh_clamp", "init_mode": "zeros"},
                                        {"dim": 128, "op": "complex_mul", "bound": "rmsnorm", "init_mode": "zeros"},
                                    ],
                                    "edges": [
                                        {"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0},
                                        {"src": 1, "dst": 0, "delay": 1, "etype": "linear", "port": 0},
                                    ],
                                },
                            },
                        ],
                    }, {"total_tokens": 1800, "model_id": "fake_deepseek_scout"}

            sc_out = run_alien_mechanism_scout(st, _FakeScoutClient(), round_num=1, max_bookmarks=3, dim=128)
            self.assertEqual(sc_out["status"], "completed")
            self.assertEqual(sc_out["bookmarks_added"], 2)  # gru_conv (flagged conventional!) + alien_cm; ghost rejected!
            self.assertTrue(any("fabricated_ghost_999" in x for x in sc_out["rejected"]))
            vault_all = {v["canonical_hash"]: v for v in st.list_vault_entries()}
            self.assertTrue(vault_all[g_gru.canonical_hash]["is_conventional_family"])
            self.assertFalse(vault_all[g_alien.canonical_hash]["is_conventional_family"])
            self.assertTrue(bool(vault_all[g_alien.canonical_hash]["extracted_subgraph"]))

            # Scout confirmation & stepping-stone selectors MUST skip conventional GRU and pick ONLY `alien_cm`!
            arch_v = build_measured_population_archive(st, eligible_for_breeding_only=True)
            sc_conf = select_scout_confirmation_candidate(st, arch_v, target_seeds=(6101, 6102))
            self.assertIsNotNone(sc_conf)
            self.assertEqual(sc_conf["entry"]["canonical_hash"], g_alien.canonical_hash)
            ss_prop = build_scout_stepping_stone_proposal(st, arch_v, random.Random(7), dim=128, host_offset=1)
            self.assertIsNotNone(ss_prop)
            self.assertEqual(ss_prop["strategy"], "scout_stepping_stone")
            self.assertEqual(ss_prop["vault_id"], vault_all[g_alien.canonical_hash]["vault_id"])

            # 4) Multi-candidate CPU-prevalidated tournament (`tournament_candidates=3`)
            class _FakeTournamentClient:
                model_id = "fake_deepseek_tourney"
                def __init__(self):
                    self.calls = []
                def chat_json(self, sys_p, payload, **kw):
                    if "tournament_critic_schema" in payload:
                        self.calls.append(("tournament_critic", len(payload["tournament_candidates"])))
                        return {
                            "selected_candidate_index": len(payload["tournament_candidates"]) - 1,
                            "verdict": "approve",
                            "selection_rationale": "Zero query-state ablation cleanly tests multi-hop mechanism.",
                            "identified_confounders": ["observational_only"],
                            "cheaper_falsification_test": "Frozen-weight zero_query_state check on control.",
                        }, {"total_tokens": 900, "model_id": self.model_id}
                    lens_id = (payload.get("tournament_lens") or {}).get("lens_id", "single")
                    self.calls.append(("proposer", lens_id))
                    if lens_id == "alien_vault_mechanism":
                        # Deliberately broken candidate (fabricated citation!) -> MUST be filtered out on CPU before Critic!
                        return {
                            "action": "request_ablation", "ablation_kind": "zero_query_state",
                            "proposal_name": "Broken fabricated cite", "cited_exp_ids": ["ee:not_real_000"],
                            "hypothesis_statement": "x", "strongest_competing_explanation": "y",
                            "what_would_change_mind": "z", "target_host": "gru_internal_reg", "failure_criterion": "f",
                        }, {"total_tokens": 700, "model_id": self.model_id}
                    ab_k = "zero_query_state" if lens_id == "causal_ablation" else "shuffle_query_state"
                    return {
                        "action": "request_ablation", "ablation_kind": ab_k,
                        "proposal_name": f"Valid {ab_k} causal probe",
                        "cited_exp_ids": ["ee:alien_cm_s6101"],
                        "hypothesis_statement": "Recurrent state carries hop-1 entity into hop-2 query.",
                        "strongest_competing_explanation": "W=4 token bus explains all retrieval.",
                        "what_would_change_mind": "No drop in hop2_cf under intervention.",
                        "target_host": "evo8_d17194ce_internal_reg",
                        "failure_criterion": "Delta hop2_cf < 2pp.",
                    }, {"total_tokens": 800, "model_id": self.model_id}

            cfg_t = EverEvoConfig(
                workspace_dir=str(td), journal_mode="offline_demo",
                budget=BudgetPolicy(total_search_gpu_seconds=36_000.0, max_ai_tokens_per_review=384_000),
                researcher=ResearcherConfig(mode="scripted", tournament_candidates=3, enable_alien_scout=True, enable_postmortem_lessons=True),
            )
            tc_cli = _FakeTournamentClient()
            cy_t = run_research_cycle(
                st, cfg_t, tc_cli, cycle_index=1, steps=4, batch_size=32, eval_n=8,
                target_dim=128, split="smoke", device_str="cpu", estimated_job_gpu_s=10.0, stop_after_stage="validated",
            )
            self.assertEqual(cy_t["status"], "validated", msg=str(cy_t.get("validation")))
            # Critic saw ONLY the 2 CPU-prevalidated candidates (broken candidate 0 was filtered out before Critic!)
            self.assertIn(("tournament_critic", 2), tc_cli.calls)
            self.assertEqual(cy_t["proposal"]["ablation_kind"], "shuffle_query_state")

            # 5) Post-mortem autopsy records idempotent lesson + surfaces in packet & dashboard!
            st.update_cycle(
                cy_t["cycle_id"],
                status="completed",
                outcome={"candidate_exp_ids": ["ee:alien_cm_s6101"], "control_exp_ids": ["ee:gru_conv_s6101"]},
                decision={"verdict": "negative_or_inconclusive", "per_host": {"evo8_d17194ce_internal_reg": {"paired_delta_q_mean": -0.012}}},
            )
            class _FakePMClient:
                model_id = "fake_deepseek_pm"
                def chat_json(self, sys_p, payload, **kw):
                    return {
                        "title": "Shuffle ablation dropped hop2_cf cleanly",
                        "mechanism_takeaway": "Shuffling query state broke multi-hop alignment without harming W=4 direct swaps.",
                        "next_experimental_clue": "Transplant complex_mul+min into gru_internal_reg.",
                        "cited_exp_ids": ["ee:alien_cm_s6101"],
                    }, {"total_tokens": 600, "model_id": self.model_id}

            pm1 = run_experiment_postmortem(st, _FakePMClient(), cy_t["cycle_id"])
            pm2 = run_experiment_postmortem(st, _FakePMClient(), cy_t["cycle_id"])
            self.assertEqual(pm1["status"], "recorded")
            self.assertEqual(pm2["status"], "already_recorded")  # strictly idempotent!

            pkt_v = ResearchToolbox(st).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            self.assertIn("alien_mechanism_vault", pkt_v)
            self.assertIn("research_lessons", pkt_v)
            self.assertEqual(len(pkt_v["research_lessons"]), 1)

            # Dashboard renders Vault, Lessons & Strategy A/B cleanly!
            dash_path = Path(__file__).resolve().parent.parent / "scripts" / "dashboard_ever_evo.py"
            spec = importlib.util.spec_from_file_location("dashboard_ever_evo_v94", str(dash_path))
            assert spec is not None and spec.loader is not None
            dash_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dash_mod)
            cfg_t.save()
            # Ensure dashboard finds `ever_evo_offline_demo.sqlite` in `td`
            shutil.copyfile(td / "v94.sqlite", td / "ever_evo_offline_demo.sqlite")
            rendered = dash_mod.render_dashboard(td, journal_mode="offline_demo", use_color=False)
            self.assertIn("ALIEN MECHANISM VAULT, LESSONS & STRATEGY A/B SCOREBOARD", rendered)
            self.assertIn("tiny_state", rendered)
            self.assertIn("Lesson [cycle_001/negative_or_inconclusive]", rendered)
            self.assertIn("Strategy A/B:", rendered)

            # 6) Disposable mayhem speed benchmark runs cleanly in CPU smoke mode!
            bench_path = Path(__file__).resolve().parent.parent / "scripts" / "bench_h200_mayhem.py"
            out_b = td / "bench_cpu.json"
            proc_b = subprocess.run(
                [sys.executable, str(bench_path), "--device", "cpu", "--skip-compile", "--dim", "64",
                 "--r0-batch-size", "4", "--seq-len", "8", "--streams", "1", "2", "--stream-steps", "2",
                 "--out-json", str(out_b)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc_b.returncode, 0, msg=proc_b.stderr)
            b_data = json.loads(out_b.read_text(encoding="utf-8"))
            self.assertEqual(len(b_data["multistream_results"]), 2)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_23_v95_static_cudagraph_parity_exact_reset_and_r0_promoter(self) -> None:
        """v9.5 regressions for Production CUDAGraph Engine & R0->R2 DeepSeek Promotion Gate:

          1) `StaticGraphTrainModule` matches `CompiledEverEvoModel.forward_logits` to <1e-5 forward &
             <2e-4 backward across ALL 4 hosts, `access_disabled`, `zero_query_state`, `shuffle_query_state`,
             `state_query_gate` (`gated` reader), and `alien_scratch` (including `rand_small` device buffer!).
          2) Exact in-place weight + AdamW state reset after warmup reproduces a fresh 5-step training
             trajectory (`loss_1..loss_5` and final parameters) to `< 1e-6` (zero extra warmup steps and
             zero gradient accumulation bug!).
          3) `run_r0_scout_promoter` strictly filters out conventional GRU candidates, promotes only verified
             non-conventional R0 alien candidates for Full R2 review, and NEVER writes unreviewed R0 models
             into `mechanism_vault` (Vault storage remains strictly post-Full-R2!).
        """
        from evo_v9_worker import compute_mixed_ce_loss_v9
        from evo_v9_worlds import generate_synthetic_world
        from evo_v10_worlds import _pack_single_world_compact
        from ever_evo.evolution import sample_primitive_scratch_graph
        from ever_evo.graph_ir import (
            AVAILABLE_INTERNAL_HOSTS_V1,
            CompiledEverEvoModel,
            StaticGraphTrainModule,
            apply_query_state_ablation,
            make_internal_register_recurrent_host,
        )
        from ever_evo.researcher import run_r0_scout_promoter

        ws = _pack_single_world_compact(generate_synthetic_world(42), 42).to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (8, 12), dtype=torch.long)
        wids = torch.tensor([0, -1, 0, -1, 0, -1, 0, -1], dtype=torch.long)
        mask = torch.ones((8, 12), dtype=torch.bool)

        # 1) Exact forward & backward parity across all hosts, interventions, gated reader, disabled & alien scratch!
        rng = random.Random(2026)
        g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
        g_alien = sample_primitive_scratch_graph(rng, dim=64, arm_label="primitive_scratch")
        test_graphs = [
            ("gru", g_gru),
            ("hilbert", make_internal_register_recurrent_host("hilbert_internal_reg", dim=64)),
            ("d17194ce", make_internal_register_recurrent_host("evo8_d17194ce_internal_reg", dim=64)),
            ("7c608ee3", make_internal_register_recurrent_host("evo8_7c608ee3_internal_reg", dim=64)),
            ("disabled", make_internal_register_recurrent_host("gru_internal_reg", dim=64, access_disabled=True)),
            ("gated", make_internal_register_recurrent_host("gru_internal_reg", dim=64, reader_mode="gated")),
            ("zero_qiv", apply_query_state_ablation(g_gru, "zero_query_state")),
            ("shuf_qiv", apply_query_state_ablation(g_gru, "shuffle_query_state")),
            ("alien_scratch", g_alien),
        ]
        for lbl, g_obj in test_graphs:
            m_ref = CompiledEverEvoModel(g_obj, seed=19).train()
            m_st = CompiledEverEvoModel(g_obj, seed=19).train()
            w_st = StaticGraphTrainModule(m_st, ws.keys, ws.vals).train()
            l_ref = m_ref.forward_logits(toks, world_store=ws, world_ids=wids, force_fp32=True)
            l_st = w_st(toks, wids, force_fp32=True)
            fwd_diff = float((l_ref - l_st).abs().max().item())
            self.assertLess(fwd_diff, 1e-5, msg=f"{lbl}: fwd_diff={fwd_diff}")
            compute_mixed_ce_loss_v9(l_ref, toks, wids, mask).backward()
            compute_mixed_ce_loss_v9(l_st, toks, wids, mask).backward()
            grad_diff = max(
                float((p1.grad - p2.grad).abs().max().item())
                for p1, p2 in zip(m_ref.parameters(), m_st.parameters())
                if p1.grad is not None and p2.grad is not None
            )
            self.assertLess(grad_diff, 2e-4, msg=f"{lbl}: grad_diff={grad_diff}")

        # 2) Warmup + in-place weight & AdamW reset reproduces fresh 5-step training trajectory identically!
        m_fresh = CompiledEverEvoModel(g_gru, seed=31).train()
        w_fresh = StaticGraphTrainModule(m_fresh, ws.keys, ws.vals).train()
        opt_fresh = torch.optim.AdamW(m_fresh.parameters(), lr=1.5e-3, betas=(0.9, 0.98), weight_decay=0.01)

        m_warm = CompiledEverEvoModel(g_gru, seed=31).train()
        w_warm = StaticGraphTrainModule(m_warm, ws.keys, ws.vals).train()
        init_sd = {k: v.detach().clone() for k, v in m_warm.state_dict().items()}
        opt_warm = torch.optim.AdamW(m_warm.parameters(), lr=1.5e-3, betas=(0.9, 0.98), weight_decay=0.01)

        # Run 2 warmup steps + 1 capture-like step, then reset weights & optimizer state in-place!
        for wi in range(3):
            opt_warm.zero_grad(set_to_none=(wi == 0))
            compute_mixed_ce_loss_v9(w_warm(toks, wids, force_fp32=True), toks, wids, mask).backward()
            torch.nn.utils.clip_grad_norm_(m_warm.parameters(), 1.0)
            opt_warm.step()
        with torch.no_grad():
            for k_sd, t_sd in m_warm.state_dict().items():
                t_sd.copy_(init_sd[k_sd])
            for st_d in opt_warm.state.values():
                for sv in st_d.values():
                    if torch.is_tensor(sv):
                        sv.zero_()
            for p in m_warm.parameters():
                if p.grad is not None:
                    p.grad.zero_()

        # Now run 5 identical steps on BOTH models with `zero_grad(set_to_none=False)` (matching CUDA Graph replay!)
        losses_f, losses_w = [], []
        for s_i in range(5):
            bt_i = (toks + s_i) % 64
            opt_fresh.zero_grad(set_to_none=True)
            lf = compute_mixed_ce_loss_v9(w_fresh(bt_i, wids, force_fp32=True), bt_i, wids, mask)
            lf.backward()
            torch.nn.utils.clip_grad_norm_(m_fresh.parameters(), 1.0)
            opt_fresh.step()
            losses_f.append(float(lf.item()))

            opt_warm.zero_grad(set_to_none=False)
            lw = compute_mixed_ce_loss_v9(w_warm(bt_i, wids, force_fp32=True), bt_i, wids, mask)
            lw.backward()
            torch.nn.utils.clip_grad_norm_(m_warm.parameters(), 1.0)
            opt_warm.step()
            losses_w.append(float(lw.item()))

        for lf, lw in zip(losses_f, losses_w):
            self.assertAlmostEqual(lf, lw, places=6)
        max_p_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(m_fresh.parameters(), m_warm.parameters()))
        self.assertLess(max_p_diff, 1e-6)

        # 3) R0->R2 DeepSeek Promoter filters conventional GRU & never touches Vault!
        class _FakeR0Client:
            model_id = "fake_r0_promoter"
            def __init__(self):
                self.seen_ids = []
            def chat_json(self, sys_p, payload, **kw):
                self.seen_ids = [c["candidate_id"] for c in payload["r0_candidates"]]
                return {
                    "promote_ids": ["r0_gru_conv", "r0_alien_1", "r0_fabricated"],
                    "rationale_by_id": {"r0_alien_1": "Compact alien scratch circuit with steep R0 slope."},
                }, {"total_tokens": 500, "model_id": self.model_id}

        r0_cli = _FakeR0Client()
        res_p = run_r0_scout_promoter(
            r0_cli,
            [
                {"candidate_id": "r0_gru_conv", "canonical_hash": g_gru.canonical_hash, "genome": g_gru.to_dict(), "state_floats": 512, "bytes_read_per_tok": 8832.0, "final_loss": 1.8},
                {"candidate_id": "r0_alien_1", "canonical_hash": g_alien.canonical_hash, "genome": g_alien.to_dict(), "state_floats": 128, "bytes_read_per_tok": 8800.0, "final_loss": 2.1, "loss_slope": 0.9},
            ],
            max_promote=2,
        )
        self.assertEqual(r0_cli.seen_ids, ["r0_alien_1"])   # Conventional GRU stripped BEFORE LLM even sees it!
        self.assertEqual(res_p["promote_ids"], ["r0_alien_1"])  # Fabricated & conventional IDs rejected!

    def test_24_v96_inprocess_gpu_wave_grouping_r0_funnel_and_rung_isolation(self) -> None:
        """v9.6 regressions for In-Process Multi-Stream GPU Wave & Optional R0->DeepSeek->R2 Funnel:

          1) `MultiDeviceWorkerPool._run_subprocess_pool` groups 4 GPUs x c=8 (32 lanes) into EXACTLY
             4 OS subprocesses (1 per physical GPU, each running `run_gpu_wave_worker_loop` with 8 lane
             worker_ids), reclaims ALL 8 lanes on a crashed GPU process, keeps `retime_solo` strictly solo
             (`c=1`), and honors `EVER_EVO_DISABLE_INPROCESS_WAVE=1`.
          2) Real CPU `run_ever_evo_trial(..., eval_mode='r0_screen')` runs fast screening cleanly and
             records `loss_slope`, `world_swap_probe`, `hop2_cf_probe`, `pre_answer_bytes_per_pos`,
             `cuda_graph_error`, and `wave_streams`.
          3) Bounded campaign with `r0_screen_per_round=4, r0_max_promote_per_round=2` runs R0 -> DeepSeek
             promoter -> Full R2 cleanly: R0 rows stay strictly at `rung=0`, NEVER leak into R2 breeding
             archive, `mechanism_vault`, review trigger counts, or Mission Control R2 leaderboards, while
             promoted R0 candidates enter Full R2 and `dashboard_ever_evo` renders `R0 Screened=` cleanly.
        """
        from dataclasses import replace as dc_replace
        import os
        import subprocess
        from unittest.mock import patch
        import numpy as np
        from ever_evo import executor as ex
        from ever_evo.config import EverEvoConfig, HARDWARE_PRESETS
        from ever_evo.evolution import build_measured_population_archive, sample_primitive_scratch_graph
        from ever_evo.orchestrator import _should_trigger_review, run_continuous_campaign
        from ever_evo.researcher import build_round_scout_digest
        from ever_evo.scheduler import MultiDeviceWorkerPool
        import dashboard_ever_evo as dash

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v96_"))
        try:
            # 1) Verify per-GPU wave subprocess grouping (4 GPUs x c=8 -> 4 OS processes, not 32!) + crash reclamation!
            hw8 = dc_replace(HARDWARE_PRESETS["h200_4gpu_shared"], concurrent_jobs_per_gpu=8)
            cfg_w = EverEvoConfig(workspace_dir=str(td / "wave_grp"), journal_mode="offline_demo", hardware=hw8)
            st_w = EverEvoStore(cfg_w.db_path(), journal_mode="offline_demo")
            pool_w = MultiDeviceWorkerPool(st_w, cfg_w, device_str="cuda", allow_simulated_devices=True, use_subprocesses=True)
            self.assertEqual(len(pool_w.slots), 32)

            spawned_calls: list[dict[str, Any]] = []
            class _FakeProc:
                def __init__(self, rc: int):
                    self.returncode = rc
                def poll(self):
                    return self.returncode
                def terminate(self):
                    pass
                def wait(self, timeout=None):
                    return self.returncode

            def _fake_popen(cmd, env=None, stdout=None, stderr=None, text=True):
                pl_arg = json.loads(cmd[3])
                spawned_calls.append({"script": cmd[2], "payload": pl_arg, "cuda_vis": (env or {}).get("CUDA_VISIBLE_DEVICES")})
                # Simulate GPU 4 process crashing (rc=1) while GPUs 5,6,7 succeed (rc=0)!
                rc = 1 if int(pl_arg.get("phys_slot", -1)) == 4 else 0
                return _FakeProc(rc)

            # Lease 2 synthetic jobs on GPU 4 lanes (c0 and c5) so we verify ALL GPU 4 lanes get reclaimed on crash!
            g_tmp = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            for l_i in (0, 5):
                st_w.enqueue_job(
                    job_id=f"j_g4_c{l_i}", kind="train_eval", bucket="exploration",
                    batch_id="b_g4", estimated_gpu_s=10.0, payload={"graph": g_tmp.to_dict()},
                )
                st_w.lease_next_job(f"worker_gpu4_c{l_i}", lease_ttl_seconds=300.0, kinds=("train_eval",))

            with patch.object(subprocess, "Popen", side_effect=_fake_popen):
                sums = pool_w._run_subprocess_pool(pool_w.slots, max_jobs_per_worker=10, kinds=("train_eval",))

            self.assertEqual(len(spawned_calls), 4)  # 4 GPU processes, NOT 32!
            self.assertEqual(sorted(c["cuda_vis"] for c in spawned_calls), ["4", "5", "6", "7"])
            for c_call in spawned_calls:
                self.assertIn("run_gpu_wave_worker_loop", c_call["script"])
                self.assertEqual(len(c_call["payload"]["worker_ids"]), 8)
            self.assertEqual(len(sums), 32)
            self.assertTrue(all(s["inprocess_wave_group"] and s["wave_group_size"] == 8 for s in sums))
            g4_sums = [s for s in sums if s["physical_gpu_slot"] == 4]
            self.assertEqual(len(g4_sums), 8)
            self.assertTrue(all(s["returncode"] == 1 for s in g4_sums))
            self.assertEqual(sorted(g4_sums[0]["reclaimed_jobs"]), ["j_g4_c0", "j_g4_c5"])

            # Solo retime MUST remain ungrouped (`c=1`), and EVER_EVO_DISABLE_INPROCESS_WAVE=1 disables grouping!
            spawned_calls.clear()
            with patch.object(subprocess, "Popen", side_effect=_fake_popen):
                sums_solo = pool_w._run_subprocess_pool([pool_w.slots[0]], max_jobs_per_worker=4, kinds=("retime_solo",))
            self.assertEqual(len(spawned_calls), 1)
            self.assertIn("EverEvoQueueRunner", spawned_calls[0]["script"])
            self.assertFalse(sums_solo[0]["inprocess_wave_group"])

            spawned_calls.clear()
            with patch.dict(os.environ, {"EVER_EVO_DISABLE_INPROCESS_WAVE": "1"}), \
                 patch.object(subprocess, "Popen", side_effect=_fake_popen):
                _ = pool_w._run_subprocess_pool(pool_w.slots[:8], max_jobs_per_worker=4, kinds=("train_eval",))
            self.assertEqual(len(spawned_calls), 8)  # 8 separate processes when wave disabled

            # 2) Real CPU `eval_mode='r0_screen'` trial check!
            g_al = sample_primitive_scratch_graph(random.Random(96), dim=64, arm_label="primitive_scratch")
            r0_real = ex.run_ever_evo_trial(
                g_al, seed=6101, steps=4, batch_size=32, eval_n=8,
                stream_cache_dir=td / "sc_r0", split="smoke", device_str="cpu",
                exp_id="ee:r0_real_smoke", role="r0_primitive_scratch", eval_mode="r0_screen",
            )
            self.assertTrue(r0_real["stable"], msg=r0_real.get("abort_reason"))
            self.assertEqual(r0_real["protocol"]["eval_mode"], "r0_screen")
            self.assertIn("loss_slope", r0_real["metrics"])
            self.assertIn("pre_answer_bytes_per_pos", r0_real["metrics"]["reg_telemetry"])
            self.assertEqual(r0_real["cost"]["wave_streams"], 1)
            self.assertEqual(r0_real["cost"]["cuda_graph_error"], "")

            # 3) Full R0 -> DeepSeek Promoter -> Full R2 funnel + strict Rung-0 isolation!
            cfg_f = EverEvoConfig(
                workspace_dir=str(td / "r0_funnel"),
                journal_mode="offline_demo",
                hardware=HARDWARE_PRESETS["cpu_dev"],
            )
            st_f = EverEvoStore(cfg_f.db_path(), journal_mode="offline_demo")

            def _mock_trial_r0_r2(g, **kw):
                is_r0 = str(kw.get("role", "")).startswith("r0_") or int(kw["steps"]) <= 12
                return {
                    "exp_id": kw["exp_id"],
                    "arch_id": f"EE_{g.canonical_hash[:12]}",
                    "canonical_hash": g.canonical_hash,
                    "role": kw["role"],
                    "seed": int(kw["seed"]),
                    "stable": True,
                    "abort_reason": "",
                    "seconds": 0.5 if is_r0 else 2.0,
                    "protocol": {
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "split": kw["split"],
                        "arena_mix": kw["arena_mix"],
                        "steps": int(kw["steps"]),
                        "batch_size": int(kw["batch_size"]),
                        "eval_n": int(kw["eval_n"]),
                        "seed_offset": int(kw["seed_offset"]),
                        "stream_hash": f"sh_{kw['seed']}_{kw['steps']}",
                        "eval_mode": "r0_screen" if is_r0 else "full",
                    },
                    "metrics": {
                        "quality_q": 0.36 if not is_r0 else 0.25,
                        "evo8_legacy_overall": 0.30,
                        "knowledge_mean": 0.45,
                        "init_loss": 3.5,
                        "final_loss": 1.9,
                        "loss_slope": 1.6,
                        "world_swap_probe": {"both_correct_frac": 0.72, "unchanged_incorrect_flip_rate": 0.05},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.40}, "hop2_only_cf": {"both_correct_frac": 0.45}},
                        "reg_telemetry": {"bytes_read_per_tok": 8500.0, "reads_per_eval_pos": 0.95, "pre_answer_bytes_per_pos": 8400.0},
                    },
                    "cost": {"parameters": 180_000, "total_state_floats": 256, "tokens_per_second": 90_000.0, "wave_streams": 8},
                }

            prom_calls: list[int] = []
            def _mock_r0_prom(client, cands, *, max_promote=2, timeout_seconds=60.0):
                prom_calls.append(len(cands))
                picks = [c["candidate_id"] for c in cands[:max_promote]]
                return {"status": "completed", "promote_ids": picks, "tokens": 420, "model_id": "mock_ds"}

            with patch.object(ex, "run_ever_evo_trial", _mock_trial_r0_r2), \
                 patch("ever_evo.orchestrator.run_r0_scout_promoter", side_effect=_mock_r0_prom):
                run_continuous_campaign(
                    st_f, cfg_f, max_rounds=1, device_str="cpu",
                    steps=60, batch_size=32, eval_n=16, dim=64, split="smoke",
                    enable_ai_review=False,
                    proposals_per_round=4, confirmations_per_round=0,
                    r0_screen_per_round=4, r0_screen_steps=10, r0_max_promote_per_round=2,
                )

            cnts = st_f.count_experiments(include_fixtures=False, include_sealed=False)
            self.assertEqual(cnts.get("ever_evo_r0", 0), 4)
            self.assertEqual(cnts.get("ever_evo_r2", 0), 4)
            self.assertEqual(len(prom_calls), 1)
            r0_stat = st_f.get_kv("last_r0_funnel_status")
            self.assertIsNotNone(r0_stat)
            self.assertEqual(r0_stat["enqueued"], 4)
            self.assertGreaterEqual(r0_stat["n_promoted"], 1)

            # Promoted R0 winners ran at Full R2 (`r0_deepseek_promoted`), while R0 rows stay isolated!
            r2_jobs = st_f.list_jobs(batch_id="explore_r001")
            self.assertTrue(any(j["payload"]["role"] == "r0_deepseek_promoted" for j in r2_jobs))
            arch_r2 = build_measured_population_archive(st_f)
            r0_hashes_only = {
                r["canonical_hash"] for r in st_f.query_experiments(source_version="ever_evo", rung=0)
            } - {
                r["canonical_hash"] for r in st_f.query_experiments(source_version="ever_evo", rung=2)
            }
            self.assertTrue(len(r0_hashes_only) >= 2)
            self.assertFalse(any(e["canonical_hash"] in r0_hashes_only for e in arch_r2["entries"]))

            # Vault NEVER populated from R0, and R0 rows do NOT falsely trigger review!
            self.assertEqual(st_f.list_vault_entries(), [])
            dig = build_round_scout_digest(st_f, round_num=1)
            self.assertFalse(any(c["canonical_hash"] in r0_hashes_only for c in dig["candidates"]))
            st_f.set_kv("review_state", {"last_review_eval_count": 4, "last_review_epoch": time.time(), "last_review_committed_s": 0.0})
            # Even though 4 R0 rows exist (`total=8`), non-R0 count is 4 == last_review_eval_count -> MUST NOT trigger!
            self.assertFalse(_should_trigger_review(st_f, cfg_f, force=False))

            # Mission Control renders R0 Screened & GPU Wave tag cleanly with strict R2 leaderboards!
            dash_txt = dash.render_dashboard(Path(cfg_f.workspace_dir), journal_mode="offline_demo", use_color=False)
            self.assertIn("Ever_Evo R2=4", dash_txt)
            self.assertIn("R0 Screened=4", dash_txt)
            self.assertIn("GPU Wave=1proc x 8streams", dash_txt)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_25_v97_persistent_pool_masked_mutator_packed_ai_and_workspace_seeding(self) -> None:
        """v9.7 regressions for Persistent GPU Wave Pool, Masked Oddball DeepSeek Mutator,
        Parameter Ceiling (`max_nodes=48, max_params=2M`), Packed AI Trials, Pipelined R0 & `seed-from-workspace`:

          1) `_format_genome_equations` renders `[access_disabled]` and `[qiv=...]` tags; `ResearchToolbox`
             emits `research_cadence_guidance` after 2 consecutive completed `request_ablation` cycles.
          2) `build_masked_oddball_pantry` strictly anonymizes parent IDs (`Organism_A..`) with zero identity
             leakage; `run_masked_oddball_mutator` validates `add_node_branch`, `swap_ops_and_rewire`,
             `insert_validated_blueprint`, and `graft_two_parents` through `verify_graph_v1` + CPU smoke check,
             while rejecting conventional GRU clones.
          3) `MultiDeviceWorkerPool(persistent_workers=True)` spawns 4 persistent per-GPU processes across
             multiple `drain_pending` calls (zero respawn!) and stops cleanly on `pool.close()`.
          4) `run_continuous_campaign` with `waves_per_round=2, pack_ai_trials=True, pipeline_r0_promoter=True,
             enable_deepseek_mutator=True` packs AI trials, injects `deepseek_mutator` proposals, and renders
             `ds_mut` / `DeepSeek Mutator:` on Mission Control.
          5) `seed_workspace_from_prior` transfers validated blueprints, confirmed Vault entries, and diverse
             confirmed `Sd>=2` elites to a fresh `max_nodes=48, max_params=2M` workspace cleanly.
        """
        from dataclasses import replace as dc_replace
        import subprocess
        from unittest.mock import patch
        import numpy as np
        from ever_evo import executor as ex
        from ever_evo.config import CampaignPolicy, EverEvoConfig, HARDWARE_PRESETS
        from ever_evo.evolution import sample_primitive_scratch_graph
        from ever_evo.graph_ir import (
            BlueprintSpec,
            PortSpec,
            apply_query_state_ablation,
            make_internal_register_recurrent_host,
        )
        from ever_evo.orchestrator import run_continuous_campaign, seed_initial_library, seed_workspace_from_prior
        from ever_evo.researcher import (
            ResearchToolbox,
            _format_genome_equations,
            build_masked_oddball_pantry,
            run_masked_oddball_mutator,
        )
        from ever_evo.scheduler import MultiDeviceWorkerPool
        import dashboard_ever_evo as dash

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v97_"))
        try:
            # 1) Equation ablation tags + ablation-alternation guidance
            g_dis = make_internal_register_recurrent_host("evo8_d17194ce_internal_reg", dim=64, access_disabled=True)
            g_qiv = apply_query_state_ablation(make_internal_register_recurrent_host("hilbert_internal_reg", dim=64), "zero_query_state")
            self.assertTrue(any("access_disabled" in ln for ln in _format_genome_equations(g_dis.to_dict())))
            self.assertTrue(any("qiv=zero_query_state" in ln for ln in _format_genome_equations(g_qiv.to_dict())))

            st_a = EverEvoStore(td / "ws_a" / "ever_evo_offline_demo.sqlite", journal_mode="offline_demo")
            seed_initial_library(st_a, dim=64)
            for ci in (1, 2):
                st_a.create_or_get_cycle(
                    cycle_id=f"cycle_{ci:03d}", idempotency_key=f"k_{ci}", cycle_index=ci,
                    model_id="m", prompt_version="v2", evidence_snapshot={},
                )
                st_a.update_cycle(f"cycle_{ci:03d}", status="completed", proposal={"action": "request_ablation"})
            pkt_a = ResearchToolbox(st_a).build_compact_evidence_packet(source_version="auto", include_exposure=False)
            self.assertIn("research_cadence_guidance", pkt_a)
            self.assertIn("propose_blueprint", pkt_a["research_cadence_guidance"])

            # 2) Masked Oddball Pantry + ALL 4 surgical edit kinds + CPU smoke check + anti-GRU-clone guard
            g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            g_hil = make_internal_register_recurrent_host("hilbert_internal_reg", dim=64)
            g_al = sample_primitive_scratch_graph(random.Random(97), dim=64, arm_label="primitive_scratch")
            # Register a custom validated blueprint (like bp_einstein_lag2_abs_gated_memory_v1!)
            bp_val = BlueprintSpec(
                blueprint_id="bp_test_cos_gate_v1", version=1, name="Cos Gate", kind="subgraph",
                input_ports=[PortSpec("x", 64, "activation")], output_ports=[PortSpec("y", 64, "activation")],
                shape_rules={"preserve_dim": True}, delay_semantics={"max_delay": 1},
                init_policy="zeros", permitted_mutations=["rewire"],
                constituent_graph={
                    "entry_nodes": [0], "exit_node": 1,
                    "nodes": [{"dim": 64, "op": "cos", "bound": "rmsnorm", "init_mode": "zeros"},
                              {"dim": 64, "op": "tanh", "bound": "none", "init_mode": "zeros"}],
                    "edges": [{"src": 0, "dst": 1, "delay": 0, "etype": "linear", "port": 0}],
                },
                parentage={"source_arch_ids": [], "parent_blueprints": [], "weights_inherited": False},
                evidence_ids=[], cost={"parameters": 4096}, validation_status="validated",
            )
            st_a.register_blueprint(
                blueprint_id=bp_val.blueprint_id, version=1, canonical_hash=bp_val.canonical_hash,
                name=bp_val.name, kind="subgraph", status="validated", spec=bp_val.to_dict(),
                decision_key="reg_bp_test_cos_gate_v1", reason="test validated bp", evidence_ids=[],
            )
            for tag, g_obj, q_v, h2_v, st_f in (
                ("gru_seed", g_gru, 0.42, 0.55, 512),
                ("hil_odd", g_hil, 0.37, 0.72, 256),
                ("al_vault", g_al, 0.36, 0.68, 128),
            ):
                for sd in (6101, 6102):
                    st_a.record_experiment({
                        "row_key": f"ever_evo:ee:{tag}:s{sd}:smoke", "exp_id": f"ee:{tag}_s{sd}",
                        "source_version": "ever_evo", "arch_id": f"EE_{g_obj.canonical_hash[:12]}",
                        "canonical_hash": g_obj.canonical_hash, "split": "smoke",
                        "is_sealed_holdout": False, "is_fixture": False, "rung": 2, "seed": sd,
                        "stable": True, "quarantined": False, "abort_reason": "",
                        "origin": f"campaign_r1:{tag}", "stage": "evolution", "gen": 1,
                        "anatomy_class": tag, "host_id": tag, "mode": tag,
                        "parent_ids": [], "root_founders": [f"founder_{tag}"],
                        "genome": g_obj.to_dict(),
                        "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "split": "smoke", "steps": 60, "batch_size": 32, "eval_n": 8},
                        "metrics": {
                            "quality_q": q_v, "evo8_legacy_overall": 0.30, "knowledge_mean": 0.55,
                            "world_swap_probe": {"both_correct_frac": 0.88},
                            "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.62}, "hop2_only_cf": {"both_correct_frac": h2_v}},
                            "reg_telemetry": {"bytes_read_per_tok": 8000.0, "pre_answer_bytes_per_pos": 6000.0},
                        },
                        "cost": {"parameters": 180_000, "total_state_floats": st_f, "tokens_per_second": 50_000.0},
                    })
            st_a.upsert_vault_entry(
                exp_id="ee:al_vault_s6101",
                arch_id=f"EE_{g_al.canonical_hash[:12]}",
                canonical_hash=g_al.canonical_hash,
                host_id="al_vault",
                round_num=1,
                novelty_category="tiny_state",
                alien_property="compact alien scratch",
                scout_model_id="test",
                status="confirmed",
            )

            pantry = build_masked_oddball_pantry(st_a, random.Random(11), max_organisms=5, dim=64)
            self.assertEqual(len(pantry["masked_organisms"]), 3)
            pantry_json = json.dumps(pantry["masked_organisms"])
            # Strict masking check: ZERO real IDs, hosts, or origins leaked!
            for forbidden_tok in ("ee:gru_seed", "ee:hil_odd", "ee:al_vault", "founder_", "campaign_r1"):
                self.assertNotIn(forbidden_tok, pantry_json)
            lbl_by_hash = {info["canonical_hash"]: lbl for lbl, info in pantry["unmasked_map"].items()}
            lbl_hil = lbl_by_hash[g_hil.canonical_hash]
            lbl_al = lbl_by_hash[g_al.canonical_hash]
            lbl_gru = lbl_by_hash[g_gru.canonical_hash]

            class _FakeMutClient:
                model_id = "fake_ds_mut"
                def chat_json(self, sys_p, payload, **kw):
                    return {
                        "proposals": [
                            {
                                "rationale": "Add cos+min branch onto masked oddball.",
                                "edit_kind": "add_node_branch",
                                "parent_label": lbl_hil,
                                "new_nodes": [{"op": "cos", "bound": "rmsnorm", "init_mode": "zeros"}],
                                "new_edges": [
                                    {"src": 1, "dst": "new_0", "delay": 0, "etype": "linear", "port": 0},
                                    {"src": "new_0", "dst": "exit", "delay": 0, "etype": "scale", "port": 0},
                                ],
                            },
                            {
                                "rationale": "Insert validated cos_gate blueprint onto masked vault alien.",
                                "edit_kind": "insert_validated_blueprint",
                                "parent_label": lbl_al,
                                "blueprint_id": "bp_test_cos_gate_v1",
                                "attach_src": 1,
                                "attach_dst": "exit",
                            },
                            {
                                "rationale": "Graft alien motif onto hilbert oddball.",
                                "edit_kind": "graft_two_parents",
                                "parent_label": lbl_hil,
                                "donor_label": lbl_al,
                                "donor_nodes": [1],
                                "attach_src": 1,
                                "attach_dst": "exit",
                            },
                            {
                                "rationale": "Conventional GRU clone should be rejected!",
                                "edit_kind": "add_node_branch",
                                "parent_label": lbl_gru,
                                "new_nodes": [{"op": "silu", "bound": "none", "init_mode": "zeros"}],
                                "new_edges": [
                                    {"src": 1, "dst": "new_0", "delay": 0, "etype": "linear", "port": 0},
                                    {"src": "new_0", "dst": "exit", "delay": 0, "etype": "scale", "port": 0},
                                ],
                            },
                        ]
                    }, {"total_tokens": 900, "model_id": self.model_id}

            pol_v2 = CampaignPolicy(max_nodes=48, max_params=2_000_000)
            m_res = run_masked_oddball_mutator(st_a, _FakeMutClient(), random.Random(11), policy=pol_v2, dim=64, max_proposals=4)
            self.assertEqual(m_res["status"], "completed")
            self.assertEqual(m_res["n_valid"], 3)  # All 3 alien edits pass verify + CPU smoke!
            self.assertIn("conventional_gru_clone_rejected", m_res["rejected"])

            # 3) Persistent Warm GPU Pool spawns 4 processes ONCE across 2 drain_pending calls & cleans up on close()!
            hw8 = dc_replace(HARDWARE_PRESETS["h200_4gpu_shared"], concurrent_jobs_per_gpu=8)
            cfg_p = EverEvoConfig(workspace_dir=str(td / "persist_pool"), journal_mode="offline_demo", hardware=hw8)
            st_p = EverEvoStore(cfg_p.db_path(), journal_mode="offline_demo")
            pool_p = MultiDeviceWorkerPool(
                st_p, cfg_p, device_str="cuda", allow_simulated_devices=True, use_subprocesses=True, persistent_workers=True,
            )
            spawn_count = {"n": 0}
            class _AliveFakeProc:
                def __init__(self):
                    self._rc = None
                def poll(self):
                    return self._rc
                def wait(self, timeout=None):
                    self._rc = 0
                    return 0
                def terminate(self):
                    self._rc = 0
            def _fake_persist_popen(cmd, env=None, stdout=None, stderr=None, text=True):
                spawn_count["n"] += 1
                self.assertIn("run_persistent_gpu_wave_daemon", cmd[2])
                return _AliveFakeProc()

            with patch.object(subprocess, "Popen", side_effect=_fake_persist_popen), \
                 patch.object(st_p, "count_runnable_jobs", side_effect=[2, 0, 0, 2, 0, 0]):
                r1 = pool_p.drain_pending(kinds=("train_eval",))
                r2 = pool_p.drain_pending(kinds=("train_eval",))
                self.assertEqual(r1["mode"], "persistent_gpu_wave_pool")
                self.assertEqual(r2["mode"], "persistent_gpu_wave_pool")
                self.assertEqual(spawn_count["n"], 4)  # 4 GPU daemons spawned ONCE, reused across both drains!
                pool_p.close()
                self.assertEqual(pool_p._persist_procs, [])

            # 4) Seed new `prod_v2` workspace (`max_nodes=48, max_params=2M`) from `st_a`!
            st_v2 = EverEvoStore(td / "ws_v2" / "ever_evo_offline_demo.sqlite", journal_mode="offline_demo")
            s_rep = seed_workspace_from_prior(st_a, st_v2, dim=64, top_k_per_family=4, policy=pol_v2)
            self.assertGreaterEqual(s_rep["blueprints_imported"], 1)
            self.assertIsNotNone(st_v2.get_blueprint("bp_test_cos_gate_v1", 1))
            self.assertEqual(s_rep["vault_entries_seeded"], 1)
            self.assertEqual(s_rep["confirmed_archs_seeded"], 3)

            # 5) Run 2-round campaign with waves_per_round=2, pack_ai_trials=True, pipeline_r0_promoter=True,
            #    and pre-queued deepseek_mutator proposals -> verify packed AI + ds_mut + dashboard!
            cfg_c = EverEvoConfig(
                workspace_dir=str(td / "ws_v2"),
                journal_mode="offline_demo",
                campaign=pol_v2,
                hardware=HARDWARE_PRESETS["cpu_dev"],
            )
            st_v2.set_kv("deepseek_mutator_queue", [{
                "graph": m_res["proposals"][0]["graph"].to_dict(),
                "host_id": m_res["proposals"][0]["host_id"],
                "strategy": "deepseek_mutator",
                "bucket": "exploration",
            }])
            st_v2.set_kv("last_deepseek_mutator_status", {"status": "completed", "calls": 1, "total_accepted": 1, "last_n_valid": 1, "queue_depth": 1})

            def _mock_trial_v97(g, **kw):
                is_r0 = str(kw.get("role", "")).startswith("r0_") or int(kw["steps"]) <= 12
                return {
                    "exp_id": kw["exp_id"], "arch_id": f"EE_{g.canonical_hash[:12]}",
                    "canonical_hash": g.canonical_hash, "role": kw["role"],
                    "seed": int(kw["seed"]), "stable": True, "abort_reason": "", "seconds": 0.5,
                    "protocol": {
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "split": kw["split"], "arena_mix": kw["arena_mix"],
                        "steps": int(kw["steps"]), "batch_size": int(kw["batch_size"]),
                        "eval_n": int(kw["eval_n"]), "seed_offset": int(kw["seed_offset"]),
                        "stream_hash": f"sh_{kw['seed']}_{kw['steps']}",
                    },
                    "metrics": {
                        "quality_q": 0.40 if not is_r0 else 0.25, "evo8_legacy_overall": 0.35, "knowledge_mean": 0.50,
                        "init_loss": 3.4, "final_loss": 1.8, "loss_slope": 1.6,
                        "world_swap_probe": {"both_correct_frac": 0.82, "unchanged_incorrect_flip_rate": 0.05},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.55}, "hop2_only_cf": {"both_correct_frac": 0.60}},
                        "reg_telemetry": {"bytes_read_per_tok": 8000.0, "pre_answer_bytes_per_pos": 7500.0},
                    },
                    "cost": {"parameters": 200_000, "total_state_floats": 256, "tokens_per_second": 80_000.0, "wave_streams": 8},
                }

            with patch.object(ex, "run_ever_evo_trial", _mock_trial_v97):
                c_out = run_continuous_campaign(
                    st_v2, cfg_c, max_rounds=2, device_str="cpu",
                    steps=60, batch_size=32, eval_n=8, dim=64, split="smoke",
                    enable_ai_review=True, force_review_every_round=True,
                    proposals_per_round=4, confirmations_per_round=0,
                    r0_screen_per_round=4, r0_screen_steps=10, r0_max_promote_per_round=1,
                    waves_per_round=2, pack_ai_trials=True, pipeline_r0_promoter=True,
                    solo_retime_every_rounds=5, enable_deepseek_mutator=True,
                    deepseek_mutator_interval_s=3600.0, deepseek_mutator_slots_per_wave=1,
                )
            self.assertEqual(len(c_out["rounds_completed"]), 2)
            # Queued deepseek_mutator proposal was consumed and executed!
            r1_jobs = st_v2.list_jobs(batch_id="explore_r001")
            self.assertTrue(any(j["payload"]["role"] == "deepseek_mutator" for j in r1_jobs))
            # Packed AI cycle completed cleanly!
            self.assertTrue(any(c["status"] in ("completed", "rejected") for c in st_v2.list_cycles()))
            dash_txt = dash.render_dashboard(Path(cfg_c.workspace_dir), journal_mode="offline_demo", use_color=False)
            self.assertIn("ds_mut(", dash_txt)
            self.assertIn("DeepSeek Mutator:", dash_txt)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_26_v98_max_nodes_48_propagation_and_gnn_surrogate_ensemble(self) -> None:
        """v9.8 regressions for (A) eliminating every hardcoded max_nodes=24 magic constant across
        compiler/executor/wave/queue/mutator/equations AND (B) Uncertainty-Aware GNN Surrogate Ensemble:

          1) A real 28-node (>24!) recurrent + external-register graph under 1M params compiles cleanly via
             `CompiledEverEvoModel`, passes `_cpu_smoke_check_graph`, renders all 28 equations in
             `_format_genome_equations`, passes real CPU `run_ever_evo_trial(..., campaign_policy=pol_48)`
             AND `EverEvoQueueRunner.process_one_job` with `cfg.campaign=pol_48`, while still being cleanly
             rejected (WITHOUT bogus `protocol_drift`) under `pol_24` (`max_nodes=24`)!
          2) `ever_evo.surrogate`: representation-invariant featurization (packed == expanded), inverse-sqrt
             family reweighting, 3-member GNN ensemble fit + predict, 20% high-certainty balance/audit floor
             in `select_surrogate_batch`, and end-to-end `evaluate_walkforward` on SQLite!
        """
        import numpy as np
        from ever_evo import executor as ex
        from ever_evo.config import CampaignPolicy, EverEvoConfig, HARDWARE_PRESETS
        from ever_evo.evolution import sample_primitive_scratch_graph
        from ever_evo.graph_ir import (
            CompiledEverEvoModel,
            EverEvoGraph,
            GraphEdgeV1,
            GraphNodeV1,
            expand_all_components,
            make_internal_register_recurrent_host,
            verify_graph_v1,
        )
        from ever_evo.researcher import _cpu_smoke_check_graph, _format_genome_equations
        from ever_evo.surrogate import (
            SurrogateEnsembleV1,
            featurize_graph_for_surrogate,
            select_surrogate_batch,
        )
        import eval_gnn_surrogate_v1 as ev_surr

        td = Path(tempfile.mkdtemp(prefix="ever_evo_v98_"))
        try:
            # 1) Build a valid 28-node (>24!) recurrent + reg_read graph at dim=64 (well under 1M params!)
            base_g = expand_all_components(make_internal_register_recurrent_host("hilbert_internal_reg", dim=64))
            old_exit = len(base_g.nodes) - 1
            extra_n = max(1, 28 - len(base_g.nodes))
            new_exit = old_exit + extra_n
            extra_nodes = [GraphNodeV1(dim=64, op=("cos" if i % 2 == 0 else "tanh"), bound="rmsnorm") for i in range(extra_n)]
            nodes_28 = list(base_g.nodes[:old_exit]) + extra_nodes + [base_g.nodes[old_exit]]
            def _rm(iv: int) -> int:
                return new_exit if iv == old_exit else iv
            edges_28 = [GraphEdgeV1(_rm(e.src), _rm(e.dst), e.delay, e.etype, e.port) for e in base_g.edges]
            # Chain the added nodes from node 1 -> ... -> new_exit
            prev_u = 1
            for k in range(extra_n):
                u = old_exit + k
                edges_28.append(GraphEdgeV1(prev_u, u, 0, "direct", 0))
                prev_u = u
            edges_28.append(GraphEdgeV1(prev_u, new_exit, 0, "scale", 0))
            g_28 = EverEvoGraph(name="test_28node_graph", nodes=tuple(nodes_28), edges=tuple(edges_28), root_founders=("test_28",))
            self.assertEqual(len(g_28.nodes), 28)

            pol_48 = CampaignPolicy(max_nodes=48, max_params=1_000_000)
            pol_24 = CampaignPolicy(max_nodes=24, max_params=1_000_000)
            self.assertTrue(verify_graph_v1(g_28, pol_48)["valid"])
            self.assertFalse(verify_graph_v1(g_28, pol_24)["valid"])
            self.assertEqual(len(_format_genome_equations(g_28.to_dict())), 28)

            # Compiler + CPU smoke check MUST succeed on >24-node graph!
            m_28 = CompiledEverEvoModel(g_28, seed=7)
            self.assertEqual(m_28.N, 28)
            ok_sm, msg_sm = _cpu_smoke_check_graph(g_28)
            self.assertTrue(ok_sm, msg=msg_sm)

            # Real CPU trial under pol_48 succeeds; under pol_24 fails cleanly WITHOUT protocol_drift!
            r_ok = ex.run_ever_evo_trial(
                g_28, seed=6101, steps=4, batch_size=32, eval_n=8,
                stream_cache_dir=td / "sc_28", split="smoke", device_str="cpu",
                exp_id="ee:g28_ok", role="candidate", eval_mode="r0_screen", campaign_policy=pol_48,
            )
            self.assertTrue(r_ok["stable"], msg=r_ok.get("abort_reason"))
            r_rej = ex.run_ever_evo_trial(
                g_28, seed=6101, steps=4, batch_size=32, eval_n=8,
                stream_cache_dir=td / "sc_28", split="smoke", device_str="cpu",
                exp_id="ee:g28_rej", role="candidate", eval_mode="r0_screen", campaign_policy=pol_24,
            )
            self.assertFalse(r_rej["stable"])
            self.assertIn("exceeds max_nodes=24", r_rej["abort_reason"])
            self.assertIn("eval_protocol_version", r_rej["protocol"])

            # EverEvoQueueRunner MUST propagate cfg.campaign (`max_nodes=48`) cleanly through job execution!
            cfg_48 = EverEvoConfig(
                workspace_dir=str(td / "ws_48"), journal_mode="offline_demo",
                campaign=pol_48, hardware=HARDWARE_PRESETS["cpu_dev"],
            )
            st_48 = EverEvoStore(cfg_48.db_path(), journal_mode="offline_demo")
            st_48.enqueue_job(
                job_id="j_g28_r0", kind="r0_screen", bucket="exploration", batch_id="b28",
                estimated_gpu_s=1.0,
                payload={
                    "exp_id": "ee:j_g28_r0", "host_id": "hilbert_internal_reg", "role": "r0_test",
                    "seed": 6101, "steps": 4, "batch_size": 32, "eval_n": 8, "split": "smoke",
                    "arena_mix": "v5_reasoning", "graph": g_28.to_dict(),
                },
            )
            qr = ex.EverEvoQueueRunner(st_48, cfg_48, worker_id="w_test", device_str="cpu")
            out_q = qr.process_one_job(kinds=("r0_screen",))
            self.assertIsNotNone(out_q)
            self.assertTrue(out_q["result"]["stable"], msg=out_q["result"].get("abort_reason"))
            self.assertNotIn("protocol_drift", out_q["result"].get("abort_reason", ""))

            # 2) GNN Surrogate Ensemble: representation invariance + anti-overfit family balance + 20% audit + walk-forward!
            g_gru_packed = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            f_pack = featurize_graph_for_surrogate(g_gru_packed)
            f_exp = featurize_graph_for_surrogate(expand_all_components(g_gru_packed))
            self.assertTrue(np.allclose(f_pack["x_nodes"], f_exp["x_nodes"]))
            self.assertTrue(np.allclose(f_pack["g_feat"], f_exp["g_feat"]))

            # Build synthetic SQLite DB with 28 distinct chronological graphs (20 GRU, 8 aliens/hilbert, 4 unstable)
            st_s = EverEvoStore(td / "ws_surr" / "ever_evo_offline_demo.sqlite", journal_mode="offline_demo")
            rng_s = random.Random(98)
            for idx_g in range(28):
                if idx_g < 18:
                    base_k = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
                    # Vary graph lightly so every hash is distinct
                    nd_e = list(base_k.nodes[:-1]) + [GraphNodeV1(dim=64, op=("silu" if idx_g % 2 == 0 else "tanh"), bound="rmsnorm" if idx_g % 3 == 0 else "none")] + [base_k.nodes[-1]]
                    ex_i = len(nd_e) - 1
                    ed_e = [GraphEdgeV1(ex_i if e.src == len(base_k.nodes) - 1 else e.src, ex_i if e.dst == len(base_k.nodes) - 1 else e.dst, e.delay, e.etype, e.port) for e in base_k.edges]
                    ed_e.append(GraphEdgeV1(idx_g % (ex_i - 1), ex_i - 1, idx_g % 2, "linear", 0))
                    ed_e.append(GraphEdgeV1(ex_i - 1, ex_i, 0, "scale", 0))
                    g_i = EverEvoGraph(name=f"gru_v{idx_g}", nodes=tuple(nd_e), edges=tuple(ed_e))
                    q_i, h2_i, st_ok = 0.36 + 0.004 * idx_g, 0.45 + 0.01 * (idx_g % 5), (idx_g % 7 != 0)
                else:
                    g_i = sample_primitive_scratch_graph(rng_s, dim=64, arm_label="primitive_scratch")
                    q_i, h2_i, st_ok = 0.34 + 0.005 * (idx_g - 18), 0.62 + 0.015 * (idx_g - 18), (idx_g != 25)
                st_s.record_experiment({
                    "row_key": f"ever_evo:ee:s_{idx_g}:s6101:dev", "exp_id": f"ee:s_{idx_g}",
                    "source_version": "ever_evo", "arch_id": f"EE_{g_i.canonical_hash[:12]}",
                    "canonical_hash": g_i.canonical_hash, "split": "dev",
                    "is_sealed_holdout": False, "is_fixture": False, "rung": 2, "seed": 6101,
                    "stable": st_ok, "quarantined": False, "abort_reason": "" if st_ok else "eval_state_blowup",
                    "origin": "struct_mut", "stage": "evolution", "gen": idx_g + 1,
                    "anatomy_class": "surr", "host_id": "surr", "mode": "surr",
                    "parent_ids": [], "root_founders": ["f0"], "genome": g_i.to_dict(),
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "split": "dev", "steps": 1800, "batch_size": 128, "eval_n": 64},
                    "metrics": {
                        "quality_q": q_i, "evo8_legacy_overall": q_i - 0.02, "knowledge_mean": 0.55,
                        "world_swap_probe": {"both_correct_frac": 0.85},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": h2_i - 0.05}, "hop2_only_cf": {"both_correct_frac": h2_i}},
                        "reg_telemetry": {"bytes_read_per_tok": 8000.0, "pre_answer_bytes_per_pos": 7500.0},
                    } if st_ok else {},
                    "cost": {"parameters": 220_000, "total_state_floats": 256, "tokens_per_second": 50_000.0},
                })
                if idx_g == 26:
                    st_s.upsert_vault_entry(
                        exp_id=f"ee:s_{idx_g}", arch_id=f"EE_{g_i.canonical_hash[:12]}",
                        canonical_hash=g_i.canonical_hash, host_id="surr", round_num=idx_g,
                        novelty_category="unusual_op_circuit", alien_property="test alien", status="confirmed",
                    )

            rep_wf = ev_surr.evaluate_walkforward(st_s.db_path, train_frac=0.70, n_members=3, epochs=8, device_str="cpu")
            self.assertGreaterEqual(rep_wf["total_unique_r2_archs"], 24)
            # Inverse-sqrt reweighting gives underrepresented alien family higher weight than dominant GRU!
            fw = rep_wf["fit_summary"]["family_weights"]
            self.assertGreater(fw.get("alien_scratch", 1.0), fw.get("gru", 1.0))
            self.assertEqual(len(rep_wf["skip_policy_audits"]), 3)
            # Verify 20% high-certainty balance + audit floor allocates slots cleanly!
            sel_chk = select_surrogate_batch(
                [{"uncertainty_score": 0.01 * i, "multi_axis_ucb": 0.5 + 0.01 * (20 - i), "family": ("gru" if i < 15 else "alien_scratch")} for i in range(20)],
                k_select=10, high_certainty_balance_frac=0.20,
            )
            self.assertEqual(len(sel_chk["selected_indices"]), 10)
            n_hi_cert = len(sel_chk["buckets"]["high_certainty_balance"]) + len(sel_chk["buckets"]["high_certainty_skip_audit"])
            self.assertEqual(n_hi_cert, 2)  # Exact 20% of 10!
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_27_v99_m7_surrogate_overpropose_and_zombie_lease_recovery(self) -> None:
        """v9.9 regressions for (A) zombie-lease cleanup on persistent close & resume --reclaim-orphans,
        (B) M7 Heterogeneous DeepGatedGNN+DAGGraphormer R0MT surrogate + invalid_graph exclusion + blowup-safe selection,
        and (C) end-to-end Overpropose-and-Filter orchestrator + live A/B Mission Control rendering."""
        import numpy as np
        from unittest.mock import patch
        from ever_evo.cli import main as cli_main
        from ever_evo.config import EVER_EVO_EVAL_PROTOCOL_VERSION, BudgetPolicy, EverEvoConfig, HARDWARE_PRESETS, ResearcherConfig
        from ever_evo.db import EverEvoStore
        from ever_evo.evolution import sample_primitive_scratch_graph
        import ever_evo.executor as ex
        from ever_evo.graph_ir import (
            EverEvoGraph,
            GraphEdgeV1,
            GraphNodeV1,
            expand_all_components,
            make_internal_register_recurrent_host,
        )
        from ever_evo.orchestrator import run_continuous_campaign, seed_initial_library
        from ever_evo.scheduler import MultiDeviceWorkerPool, WorkerSlotSpec
        from ever_evo.surrogate import (
            SurrogateEnsembleV2,
            featurize_graph_for_surrogate_v2,
            load_ever_evo_surrogate_dataset_v2,
            select_surrogate_batch_v2,
        )
        import scripts.dashboard_ever_evo as dash_mod

        td = Path(tempfile.mkdtemp(prefix="ee_v99_"))
        try:
            # --- (A) Zombie-lease cleanup on resume --reclaim-orphans & MultiDeviceWorkerPool.close() ---
            ws_z = td / "ws_zombie"
            ws_z.mkdir(parents=True, exist_ok=True)
            st_z = EverEvoStore(ws_z / "ever_evo_live.sqlite", journal_mode="live")
            st_z.enqueue_job(
                job_id="z_job_1", kind="train_eval", bucket="exploration",
                batch_id="b1", priority=50, estimated_gpu_s=10.0, payload={"x": 1},
            )
            leased_j = st_z.lease_next_job("worker_gpu4_c0", lease_ttl_seconds=1800.0)
            st_z.set_drain(True)
            self.assertIsNotNone(leased_j)
            self.assertEqual(st_z.queue_summary().get("leased", 0), 1)

            # cli resume --reclaim-orphans clears drain_requested AND reclaims orphaned leased job!
            rc_cli = cli_main(["resume", "--workspace", str(ws_z), "--journal-mode", "live", "--reclaim-orphans"])
            self.assertEqual(rc_cli, 0)
            self.assertFalse(st_z.is_draining())
            self.assertEqual(st_z.queue_summary().get("leased", 0), 0)
            self.assertEqual(st_z.queue_summary().get("pending", 0), 1)

            # Re-lease and verify MultiDeviceWorkerPool.close() reclaims leases when a persistent proc must be terminated!
            leased_j2 = st_z.lease_next_job("worker_gpu4_c0", lease_ttl_seconds=1800.0)
            self.assertIsNotNone(leased_j2)
            cfg_z = EverEvoConfig(workspace_dir=str(ws_z), journal_mode="live")
            pool_z = MultiDeviceWorkerPool(st_z, cfg_z, device_str="cpu", use_subprocesses=False)

            class _StuckProc:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    if timeout and timeout >= 9.0:
                        raise TimeoutError("stuck daemon")
                    return 0
                def terminate(self):
                    pass
                def kill(self):
                    pass

            class _DummyF:
                def close(self):
                    pass

            pool_z._persist_procs = [{
                "slots": [WorkerSlotSpec("worker_gpu4_c0", "cuda:0", 4, 0)],
                "proc": _StuckProc(),
                "out_f": _DummyF(),
                "err_f": _DummyF(),
            }]
            pool_z.close()
            self.assertEqual(st_z.queue_summary().get("leased", 0), 0)

            # --- (B) v2 Featurizer invariance, invalid_graph exclusion, M7 fit/predict & blowup-safe selection ---
            g_gru = make_internal_register_recurrent_host("gru_internal_reg", dim=64)
            f2_pack = featurize_graph_for_surrogate_v2(g_gru)
            f2_exp = featurize_graph_for_surrogate_v2(expand_all_components(g_gru))
            self.assertTrue(np.allclose(f2_pack["x_nodes"], f2_exp["x_nodes"]))
            self.assertTrue(np.allclose(f2_pack["motif_vec"], f2_exp["motif_vec"]))
            self.assertTrue(np.array_equal(f2_pack["spd_fwd"], f2_exp["spd_fwd"]))

            # Verify blowup-safe selection_v2 excludes confident predicted blowups from UCB & Uncertain!
            synth_preds = []
            for i in range(40):
                is_bl = (i >= 30)
                synth_preds.append({
                    "canonical_hash": f"h{i}",
                    "family": "gru" if i < 20 else "alien_scratch",
                    "p_stable_mu": 0.20 if is_bl else 0.95,
                    "p_grok_h2": 0.10 if is_bl else (0.1 + 0.02 * i),
                    "mu": {"q": 0.30 + 0.004 * i, "h2cf": 0.2 + 0.015 * i, "swap": 0.85, "pre_b_norm": 0.9},
                    "uncertainty_score": 0.99 if is_bl else (0.01 * (i + 1)),  # Blowups have huge raw unc!
                    "axis_ucb": {
                        "q": 0.35 + 0.005 * i,
                        "joint": 0.70 + 0.005 * i,
                        "h2": 0.30 + 0.015 * i,
                        "swap": 0.85,
                        "skip": 0.15,
                    },
                })
            sel2 = select_surrogate_batch_v2(synth_preds, k_select=20, blowup_skip_prob_thresh=0.60, seed=99)
            self.assertEqual(len(sel2["selected_indices"]), 20)
            self.assertEqual(len(sel2["buckets"]["surrogate_ab_control"]), 1)  # 5% of 20
            self.assertEqual(
                len(sel2["buckets"]["surrogate_cert_balance"]) + len(sel2["buckets"]["surrogate_skip_audit"]), 4
            )  # Exact 20% of 20
            # Zero confident blowups inside UCB or Uncertain buckets!
            for bi in sel2["buckets"]["surrogate_ucb"] + sel2["buckets"]["surrogate_uncertain"]:
                self.assertGreaterEqual(synth_preds[bi]["p_stable_mu"], 0.60)
            self.assertGreaterEqual(sel2["predicted_blowups_skipped"], 6)

            # --- (C) End-to-End M7 Overpropose-and-Filter inside run_continuous_campaign + Dashboard ---
            ws_m7 = td / "ws_m7"
            ws_m7.mkdir(parents=True, exist_ok=True)
            st_m7 = EverEvoStore(ws_m7 / "ever_evo_offline_demo.sqlite", journal_mode="offline_demo")
            seed_initial_library(st_m7, dim=64)
            rng_m = random.Random(9901)
            # Pre-populate 16 R2 records + 1 invalid_graph abort + 6 R0 records
            for i in range(17):
                g_i = sample_primitive_scratch_graph(rng_m, dim=64, arm_label="primitive_scratch")
                is_inv = (i == 16)
                is_st = (i % 5 != 0) and (not is_inv)
                st_m7.record_experiment({
                    "row_key": f"ever_evo:ee:seed_{i}:s6101:smoke", "exp_id": f"ee:seed_{i}",
                    "source_version": "ever_evo", "arch_id": f"EE_{g_i.canonical_hash[:12]}",
                    "canonical_hash": g_i.canonical_hash, "split": "smoke",
                    "is_sealed_holdout": False, "is_fixture": False, "rung": 2, "seed": 6101,
                    "stable": is_st, "quarantined": False,
                    "abort_reason": ("invalid_graph:['expanded node count 25 exceeds max_nodes=24']" if is_inv else ("" if is_st else "eval_state_blowup")),
                    "origin": "campaign_r0:primitive_scratch", "stage": "evolution", "gen": 0,
                    "anatomy_class": "m7", "host_id": "m7", "mode": "m7",
                    "parent_ids": [], "root_founders": ["f0"], "genome": g_i.to_dict(),
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION, "split": "smoke", "arena_mix": "v5_reasoning", "steps": 4, "batch_size": 32, "eval_n": 8, "optimizer": "adamw", "precision": "fp32", "world_policy": "disjoint_dev_namespaces_v1"},
                    "metrics": {
                        "quality_q": 0.30 + 0.008 * i, "evo8_legacy_overall": 0.28 + 0.006 * i, "knowledge_mean": 0.50,
                        "world_swap_probe": {"both_correct_frac": 0.80},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.40}, "hop2_only_cf": {"both_correct_frac": 0.45}},
                        "reg_telemetry": {"bytes_read_per_tok": 8000.0, "pre_answer_bytes_per_pos": 7800.0},
                    } if is_st else {},
                    "cost": {"parameters": 180_000, "total_state_floats": 256, "tokens_per_second": 40_000.0},
                })
            for i in range(6):
                g_r0 = sample_primitive_scratch_graph(rng_m, dim=64, arm_label="primitive_scratch")
                st_m7.record_experiment({
                    "row_key": f"ever_evo:ee:r0_{i}:s6101:smoke", "exp_id": f"ee:r0_{i}",
                    "source_version": "ever_evo", "arch_id": f"EE_{g_r0.canonical_hash[:12]}",
                    "canonical_hash": g_r0.canonical_hash, "split": "smoke",
                    "is_sealed_holdout": False, "is_fixture": False, "rung": 0, "seed": 6101,
                    "stable": True, "quarantined": False, "abort_reason": "",
                    "origin": "r0_screen_r0:primitive_scratch", "stage": "r0_screen", "gen": 0,
                    "anatomy_class": "m7", "host_id": "m7", "mode": "m7",
                    "parent_ids": [], "root_founders": ["f0"], "genome": g_r0.to_dict(),
                    "protocol": {"eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION},
                    "metrics": {"quality_q": 0.25 + 0.01 * i, "evo8_legacy_overall": 0.24, "knowledge_mean": 0.30},
                    "cost": {"parameters": 150_000, "total_state_floats": 256},
                })

            r2_ds, _, r0_ds = load_ever_evo_surrogate_dataset_v2(st_m7.db_path, dim=64, exclude_invalid_graph=True, include_r0=True)
            self.assertEqual(len(r2_ds), 16)  # 17th invalid_graph excluded!
            self.assertEqual(len(r0_ds), 6)

            def _fast_mock_trial(graph, **kw):
                g_d = graph.to_dict() if isinstance(graph, EverEvoGraph) else graph
                g_o = EverEvoGraph.from_dict(g_d)
                h_int = int(g_o.canonical_hash[:6], 16)
                qv = 0.34 + (h_int % 100) * 0.001
                return {
                    "exp_id": str(kw.get("exp_id", "ee:mock")),
                    "arch_id": f"EE_{g_o.canonical_hash[:12]}",
                    "canonical_hash": g_o.canonical_hash,
                    "seed": int(kw.get("seed", 6101)),
                    "stable": True,
                    "abort_reason": "",
                    "seconds": 0.2,
                    "protocol": {
                        "eval_protocol_version": EVER_EVO_EVAL_PROTOCOL_VERSION,
                        "split": str(kw.get("split", "smoke")),
                        "arena_mix": str(kw.get("arena_mix", "v5_reasoning")),
                        "steps": int(kw.get("steps", 4)),
                        "batch_size": int(kw.get("batch_size", 32)),
                        "eval_n": int(kw.get("eval_n", 8)),
                        "optimizer": "adamw",
                        "precision": "fp32",
                        "world_policy": "disjoint_dev_namespaces_v1",
                    },
                    "metrics": {
                        "quality_q": qv, "evo8_legacy_overall": qv - 0.02, "knowledge_mean": 0.55,
                        "world_swap_probe": {"both_correct_frac": 0.86},
                        "hop2_cf_probe": {"hop1_only_cf": {"both_correct_frac": 0.55}, "hop2_only_cf": {"both_correct_frac": 0.60}},
                        "reg_telemetry": {"bytes_read_per_tok": 8200.0, "pre_answer_bytes_per_pos": 7900.0},
                    },
                    "cost": {"parameters": 210_000, "total_state_floats": 256, "tokens_per_second": 45_000.0},
                }

            cfg_m7 = EverEvoConfig(
                workspace_dir=str(ws_m7),
                journal_mode="offline_demo",
                budget=BudgetPolicy(total_search_gpu_seconds=36000.0, reserve_ai_review_room=False),
                researcher=ResearcherConfig(mode="scripted"),
                hardware=HARDWARE_PRESETS["cpu_dev"],
            )
            with patch.object(ex, "run_ever_evo_trial", side_effect=_fast_mock_trial):
                run_continuous_campaign(
                    st_m7, cfg_m7, max_rounds=1, device_str="cpu",
                    steps=4, batch_size=32, eval_n=8, dim=64, split="smoke",
                    enable_ai_review=False, proposals_per_round=8, confirmations_per_round=0,
                    enable_surrogate=True, surrogate_overpropose_factor=3,
                    surrogate_retrain_every_rounds=5, surrogate_min_train_archs=14,
                    surrogate_epochs=6, use_subprocesses=False,
                )

            surr_st = st_m7.get_kv("last_surrogate_status")
            self.assertIsInstance(surr_st, dict)
            self.assertEqual(surr_st["status"], "active")
            self.assertGreaterEqual(surr_st["pool_size"], 14)
            self.assertGreaterEqual(surr_st["selected_n"], 6)
            surr_idx = st_m7.get_kv("surrogate_predictions_index")
            self.assertTrue(len(surr_idx) >= 6)

            # Render Mission Control dashboard and verify the M7 Surrogate Live A/B section prints cleanly!
            rendered = dash_mod.render_dashboard(ws_m7, journal_mode="offline_demo", use_color=False)
            self.assertIn("M7 SURROGATE OVERPROPOSE-AND-FILTER (LIVE A/B & CALIBRATION)", rendered)
            self.assertIn("Live Q MAE=", rendered)
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
