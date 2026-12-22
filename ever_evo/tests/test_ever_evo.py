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


if __name__ == "__main__":
    unittest.main(verbosity=2)
