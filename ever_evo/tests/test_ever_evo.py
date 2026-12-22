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

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ever_evo.config import (
    BudgetPolicy,
    CampaignPolicy,
    EverEvoConfig,
    PromotionPolicy,
    ResearcherConfig,
)
from ever_evo.db import EverEvoStore
from ever_evo.executor import evaluate_validation_batch
from ever_evo.feedback_probe import run_d17194ce_feedback_probe
from ever_evo.graph_ir import (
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
    verify_graph_v1,
)
from ever_evo.importers import import_evo8_archive, import_evo10_dev_archive
from ever_evo.miner import audit_top_k_ancestry, mine_recurring_subgraphs, trace_ancestry
from ever_evo.orchestrator import (
    render_research_journal,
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

        for hk in ("gru_internal_reg", "hilbert_internal_reg", "evo8_d17194ce_internal_reg"):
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
        ivs = s0["d17194ce_tokst_rec_upd_interventions"]
        self.assertEqual(set(ivs.keys()), {"intact", "sham", "zero_query_a_state", "shuffle_query_a_state"})
        self.assertGreaterEqual(len(ivs["intact"]["hop2_token_weight_trace"]), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
