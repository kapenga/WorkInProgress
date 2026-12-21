"""Lightweight CPU Unit & Regression Test Suite for Evo9 (NM Labs).

Verifies:
  1. Exact 4 MiB Toy Register geometry, oracle 100%, causality, cross-batch isolation,
     causal read-after-write scratch (`t' < t`), AND real address learning on an unseen World-Swap!
  2. Sparse Top-1 Switchboard exact output & gradient parity vs `dense_ref`, non-zero router grad
     with ZERO balancing loss, `forced_branch`, all-to-one collapse, `identity` bypass, skipped
     `reg_read` executing 0 physical reads, input route sensitivity, and gene mutation/crossover.
  3. 2-Pass Shared-Weight Feedback streaming equivalence, prefix causality, single state commit,
     both-pass register read accounting, and compute-matched `disable_fb_control=True`.
  4. 3-Tier Graph Markov zero promotion-bias guarantee, mixed-ancestry family cap, and operative
     backward feedback sensitivity.
  5. Exact Evo9 `Q` / `fitness` / `evo8_legacy_overall` math, `MAX_SAFE_STATE_V9 = 1000.0` & sticky
     NaN guards, deterministic mid-R1/mid-R2 crash-resume, and idempotent `0`-job restart!
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v8_genesis import EdgeGeneV8, NodeGeneV8
from evo_v9_genesis import (
    FeedbackGeneV9,
    GenesisGraphV9,
    SparseRegisterReadV9,
    SwitchboardGeneV9,
    analyze_anatomy_v9,
    build_evo8_reference_genomes_v9,
    build_model_v9,
    crossover_genesis_v9,
    mutate_genesis_v9,
    sample_random_genesis_v9,
)
from evo_v9_markov import _tier_weights, fit_multitier_markov_v9, sample_from_markov_tier_v9
from evo_v9_worker import (
    MAX_SAFE_STATE_V9,
    build_worker_optimizer_v9,
    compute_mixed_ce_loss_v9,
    eval_memory_interventions_v9,
    eval_world_swap_test_v9,
    evaluate_knowledge_suite_v9,
)
from evo_v9_worlds import (
    REG_RAM_SLOTS,
    REG_ROM_SLOTS,
    REG_SLOT_BYTES,
    REG_TOTAL_BYTES,
    REG_TOTAL_SLOTS,
    TOK_APPLY_ADD,
    TOK_APPLY_MAX,
    TOK_APPLY_SUB,
    TOK_PAD,
    TOK_UNK,
    _gen_knowledge_domain_batch,
    build_full_4mb_world_store,
    build_indexed_world_tensor,
    build_knowledge_suite_v9,
    build_or_load_stream_v9,
    compute_evo9_fitness,
    generate_synthetic_world,
    oracle_lookup_world,
    world_to_records,
)
from run_evo9_nmlabs import (
    _is_read_capable,
    _r1_combined_score,
    _select_r0_to_r1_v9,
    build_finalist_manifest_v9,
    select_r2_promotions_v9,
)


class Evo9NMLabsTests(unittest.TestCase):
    def test_4mb_register_spec_oracle_causality_and_address_learning(self) -> None:
        # 1) Exact 4 MiB store geometry
        self.assertEqual(REG_TOTAL_BYTES, 4 * 1024 * 1024)
        self.assertEqual(REG_TOTAL_SLOTS, 65_536)
        self.assertEqual(REG_SLOT_BYTES, 64)
        self.assertEqual(REG_ROM_SLOTS + REG_RAM_SLOTS, REG_TOTAL_SLOTS)

        store_4mb = build_full_4mb_world_store([], fill_distractors=128, seed=42)
        self.assertEqual(store_4mb.keys.shape, (1, 65_536, 16))
        self.assertEqual(store_4mb.vals.shape, (1, 65_536, 16))
        self.assertEqual(store_4mb.keys.nbytes + store_4mb.vals.nbytes, 4 * 1024 * 1024)
        self.assertEqual(store_4mb.l0_keys.shape, (1, 64, 16))
        self.assertEqual(store_4mb.l1_keys.shape, (1, 64, 32, 16))

        # 2) Knowledge suite & paired world-swap oracle verification (100% oracle!)
        suite, pack, swap_bench = build_knowledge_suite_v9(split="smoke", n_per_task=24, seed_offset=0)
        self.assertEqual(set(suite.keys()), {"know_direct", "know_assoc", "know_multihop", "know_apply", "know_conflict"})
        self.assertGreaterEqual(swap_bench["oracle_world_a_acc"], 0.999)
        self.assertGreaterEqual(swap_bench["oracle_world_b_acc"], 0.999)
        self.assertEqual(len(swap_bench["changed_tokens_a"]), len(swap_bench["changed_tokens_b"]))

        # Build tiny graph with reg_read + reg_write to verify causality, batch isolation & causal scratch!
        g_rw = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "reg_write", "none", "zeros"),
                NodeGeneV8(64, "reg_read", "none", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 1, 0, "scale", 1),
                EdgeGeneV8(0, 1, 0, "direct", 2),
                EdgeGeneV8(0, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
            ),
        )
        net_rw = build_model_v9(g_rw, seed=11, device=torch.device("cpu"))
        dev_pack = pack.to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (4, 16), dtype=torch.long)
        wids = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        # Prefix causality (changing tokens at t >= 7 cannot affect logits[:, :8]!)
        toks2 = toks.clone()
        toks2[:, 7:] = (toks2[:, 7:] + 1) % 64
        with torch.no_grad():
            la = net_rw.forward_logits(toks, world_store=dev_pack, world_ids=wids)[:, :8]
            lb = net_rw.forward_logits(toks2, world_store=dev_pack, world_ids=wids)[:, :8]
            self.assertEqual(float((la - lb).abs().max().item()), 0.0)

            # Cross-batch isolation: changing world_id of item 1 does NOT affect item 0!
            wids_alt = torch.tensor([0, 2, 0, 1], dtype=torch.long)
            l_iso_a = net_rw.forward_logits(toks, world_store=dev_pack, world_ids=wids)
            l_iso_b = net_rw.forward_logits(toks, world_store=dev_pack, world_ids=wids_alt)
            self.assertEqual(float((l_iso_a[0] - l_iso_b[0]).abs().max().item()), 0.0)
            self.assertGreater(float((l_iso_a[1] - l_iso_b[1]).abs().max().item()), 1e-6)

        # 3) REAL ADDRESS LEARNING TEST on an unseen paired World-Swap (using real CompiledGenesisV9!)
        # Train a compact 1-`reg_read` graph across 32 disjoint train worlds (non-memorizable!),
        # freeze weights, and verify it answers BOTH unseen paired worlds `(W_A, W_B)` far above disabled-reads!
        addr_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        g_addr = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "add", "rmsnorm", "zeros"),
                NodeGeneV8(64, "reg_read", "rmsnorm", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 1, 1, "linear", 0),
                EdgeGeneV8(0, 1, 2, "linear", 0),
                EdgeGeneV8(1, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
                EdgeGeneV8(1, 3, 0, "linear", 0),
            ),
        )
        net_addr = build_model_v9(g_addr, seed=101, device=addr_dev)
        tr_suite, tr_pack, _ = build_knowledge_suite_v9(split="train", n_per_task=4096, n_worlds=32, seed_offset=0)
        tr_dev = tr_pack.to_device(addr_dev)
        t2 = torch.as_tensor(tr_suite["know_direct"]["tokens"], device=addr_dev, dtype=torch.long)
        w2 = torch.as_tensor(tr_suite["know_direct"]["world_ids"], device=addr_dev, dtype=torch.long)
        # Clean store-only queries `[62, 58, e, r, 59, ans]` across 32 worlds (impossible to memorize in weights!)
        tr_toks = torch.full((len(t2), 12), 61, device=addr_dev, dtype=torch.long)
        tr_mask = torch.zeros((len(t2), 12), device=addr_dev, dtype=torch.bool)
        tr_toks[:, 0], tr_toks[:, 1], tr_toks[:, 2], tr_toks[:, 3], tr_toks[:, 4], tr_toks[:, 5] = (
            62, 58, t2[:, 7], t2[:, 8], 59, t2[:, 10]
        )
        tr_mask[:, 5] = True
        # Exclude inline-fact rows (where distractor matches queried (e, r)) so every row is strictly store-only!
        keep = (t2[:, 2] != t2[:, 7]) | (t2[:, 3] != t2[:, 8])
        tr_toks, tr_mask, tr_wids = tr_toks[keep], tr_mask[keep], w2[keep]

        opt = torch.optim.AdamW(net_addr.parameters(), lr=6e-3)
        rng_b = torch.Generator(device=addr_dev).manual_seed(101)
        for step in range(600):
            idx = torch.randint(0, len(tr_toks), (64,), generator=rng_b, device=addr_dev)
            bt, bm, bw = tr_toks[idx], tr_mask[idx], tr_wids[idx]
            opt.zero_grad(set_to_none=True)
            logits = net_addr.forward_logits(bt, world_store=tr_dev, world_ids=bw)
            loss = F.cross_entropy(logits[bm], bt[bm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_addr.parameters(), 1.0)
            opt.step()

        # Freeze and evaluate on UNSEEN paired world swap!
        _, _, unseen_swap = build_knowledge_suite_v9(split="smoke", n_per_task=32, seed_offset=777)
        ws = eval_world_swap_test_v9(net_addr, unseen_swap, addr_dev)
        self.assertGreater(ws["both_correct_frac"], ws["disabled_reads_acc"] + 0.15, msg=f"ws={ws}")
        self.assertGreater(ws["both_correct_frac"], 0.25, msg=f"ws={ws}")
        self.assertGreater(ws["unchanged_stability"], 0.50, msg=f"ws={ws}")

    def test_switchboard_sparse_dense_parity_router_grad_and_edge_cases(self) -> None:
        g_sw = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "add", "rmsnorm", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(1, 1, 1, "direct", 0),
                EdgeGeneV8(1, 2, 0, "linear", 0),
            ),
            switchboards=(SwitchboardGeneV9(1, ("identity", "swiglu", "reg_read", "bilinear"), 64),),
        )
        self.assertTrue(g_sw.has_switchboard)
        self.assertTrue(g_sw.uses_register)
        net_sp = build_model_v9(g_sw, seed=23, device=torch.device("cpu"))
        net_dn = build_model_v9(g_sw, seed=23, device=torch.device("cpu"))
        act_p, tot_p = net_sp.active_vs_total_params()
        self.assertLess(act_p, tot_p)

        _, pack, _ = build_knowledge_suite_v9(split="smoke", n_per_task=8, seed_offset=0)
        dev_pack = pack.to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (6, 12), dtype=torch.long)
        wids = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

        # Exact output AND gradient parity (sparse_mode=True vs dense_ref sparse_mode=False)
        l_sp = net_sp.forward_logits(toks, world_store=dev_pack, world_ids=wids, sparse_mode=True)
        l_dn = net_dn.forward_logits(toks, world_store=dev_pack, world_ids=wids, sparse_mode=False)
        self.assertLess(float((l_sp - l_dn).abs().max().item()), 1e-4)

        F.cross_entropy(l_sp.flatten(0, 1), toks.flatten()).backward()
        F.cross_entropy(l_dn.flatten(0, 1), toks.flatten()).backward()

        # Non-zero router gradient with ZERO balancing loss, matching dense_ref!
        r_sp = net_sp.switchboard_mods["1"].router.weight.grad
        r_dn = net_dn.switchboard_mods["1"].router.weight.grad
        self.assertIsNotNone(r_sp)
        self.assertGreater(float(r_sp.abs().max().item()), 1e-5)
        self.assertLess(float((r_sp - r_dn).abs().max().item()), 1e-4)

        # Forced branch 0 (identity bypass) -> 0 physical register reads executed!
        with torch.no_grad():
            _, diag_b0 = net_sp.forward_logits(toks, world_store=dev_pack, world_ids=wids, sparse_mode=True, forced_branch=0, return_diag=True)
            self.assertEqual(diag_b0["reg_stats"].get("physical_reads", 0), 0)
            self.assertGreater(diag_b0["reg_stats"].get("sw_bypass_toks", 0), 0)

            # Forced branch 2 (reg_read) -> all tokens routed to branch 2 (all-to-one collapse safety + physical reads > 0!)
            _, diag_b2 = net_sp.forward_logits(toks, world_store=dev_pack, world_ids=wids, sparse_mode=True, forced_branch=2, return_diag=True)
            self.assertGreater(diag_b2["reg_stats"].get("physical_reads", 0), 0)

            # Input route sensitivity: changing input changes chosen routes!
            sb_mod = net_sp.switchboard_mods["1"]
            x_a = torch.randn(32, 64)
            x_b = -x_a
            ra = sb_mod.router(x_a).argmax(dim=-1)
            rb = sb_mod.router(x_b).argmax(dim=-1)
            self.assertGreater(int((ra != rb).sum().item()), 0)

            # Streaming state continuity across chunks! (chunk 2 receives shifted prev tokens toks[:, 5:11])
            l_full = net_sp.forward_logits(toks, world_store=dev_pack, world_ids=wids, sparse_mode=True)
            l_p1, st1 = net_sp.forward_logits(toks[:, :6], world_store=dev_pack, world_ids=wids, sparse_mode=True, return_final_state=True)
            l_p2 = net_sp.forward_logits(toks[:, 5:11], init_state=st1, world_store=dev_pack, world_ids=wids, sparse_mode=True)
            self.assertLess(float((l_full - torch.cat((l_p1, l_p2), dim=1)).abs().max().item()), 1e-4)

        # Mutation & crossover preserve valid canonical graphs
        rng = random.Random(77)
        c1, _ = mutate_genesis_v9(g_sw, rng, n_muts=2, mode="structural")
        self.assertTrue(c1.is_connected)
        c2, _, _ = crossover_genesis_v9(g_sw, c1, rng)
        self.assertTrue(c2.is_connected)

    def test_two_pass_feedback_causality_streaming_and_control(self) -> None:
        g_fb = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "add", "rmsnorm", "zeros"),
                NodeGeneV8(64, "reg_read", "rmsnorm", "zeros"),
                NodeGeneV8(64, "silu", "rmsnorm", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(1, 1, 1, "direct", 0),
                EdgeGeneV8(1, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
                EdgeGeneV8(3, 4, 0, "linear", 0),
            ),
            feedback=FeedbackGeneV9(True, 1, 2, 2, 1, gated=True, disable_fb_control=False),
        )
        net_fb = build_model_v9(g_fb, seed=31, device=torch.device("cpu"))
        _, pack, _ = build_knowledge_suite_v9(split="smoke", n_per_task=8, seed_offset=0)
        dev_pack = pack.to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (4, 12), dtype=torch.long)
        wids = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        with torch.no_grad():
            # 1) Exact prefix causality
            toks2 = toks.clone()
            toks2[:, 5:] = (toks2[:, 5:] + 1) % 64
            la = net_fb.forward_logits(toks, world_store=dev_pack, world_ids=wids)[:, :6]
            lb = net_fb.forward_logits(toks2, world_store=dev_pack, world_ids=wids)[:, :6]
            self.assertEqual(float((la - lb).abs().max().item()), 0.0)

            # 2) Exact chunked streaming equivalence (single state commit per token; chunk 2 gets shifted prev toks[:, 5:11]!)
            l_full, diag_fb = net_fb.forward_logits(toks, world_store=dev_pack, world_ids=wids, return_diag=True)
            l_c1, st1 = net_fb.forward_logits(toks[:, :6], world_store=dev_pack, world_ids=wids, return_final_state=True)
            l_c2 = net_fb.forward_logits(toks[:, 5:11], init_state=st1, world_store=dev_pack, world_ids=wids)
            self.assertLess(float((l_full - torch.cat((l_c1, l_c2), dim=1)).abs().max().item()), 1e-4)

            # 3) Register reads counted on BOTH passes (2 * B * T = 96 read sites!)
            self.assertEqual(diag_fb["reg_stats"]["total_read_sites"], 2 * 4 * 12)

            # 4) Compute-matched zero-feedback control produces different logits from enabled feedback
            l_ctrl, diag_ctrl = net_fb.forward_logits(toks, world_store=dev_pack, world_ids=wids, disable_feedback=True, return_diag=True)
            self.assertEqual(diag_ctrl["reg_stats"]["total_read_sites"], 2 * 4 * 12)
            self.assertGreater(float((l_full - l_ctrl).abs().max().item()), 1e-5)

        # Gradient to fb_proj is non-zero when enabled, zero when disable_feedback=True
        net_fb.zero_grad(set_to_none=True)
        F.cross_entropy(net_fb.forward_logits(toks, world_store=dev_pack, world_ids=wids).flatten(0, 1), toks.flatten()).backward()
        self.assertIsNotNone(net_fb.fb_proj.weight.grad)
        self.assertGreater(float(net_fb.fb_proj.weight.grad.abs().max().item()), 1e-6)

        net_fb.zero_grad(set_to_none=True)
        F.cross_entropy(net_fb.forward_logits(toks, world_store=dev_pack, world_ids=wids, disable_feedback=True).flatten(0, 1), toks.flatten()).backward()
        self.assertIsNone(net_fb.fb_proj.weight.grad)

    def test_three_tier_markov_zero_bias_mixed_cap_and_bwd_sensitivity(self) -> None:
        # 1) Zero promotion-policy bias: identical flat scores on R0 + ONLY ReLU models promoted to R1 -> 0.000 lift across all 3 tiers!
        rng = random.Random(55)
        r0_rows, r1_rows = [], []
        for i in range(60):
            op = "relu" if i < 20 else ("silu" if i < 40 else "add")
            g = GenesisGraphV9(
                nodes=(NodeGeneV8(64, "input"), NodeGeneV8(64 + (i % 3) * 32, op), NodeGeneV8(64, "output")),
                edges=(EdgeGeneV8(0, 1, 0, "linear", 0), EdgeGeneV8(1, 1, 1, "direct", 0), EdgeGeneV8(1, 2, 0, "linear", 0)),
            )
            row = {
                "id": f"flat_{i}",
                "kind": "genesis_v9",
                "stable": True,
                "val_bpt": 2.50,
                "rung1_mean": 0.30,
                "rung1_know_mean": 0.25,
                "root_founders": [f"flat_{i}"],
                "genome": g.to_dict(),
            }
            r0_rows.append(row)
            if op == "relu":
                r1_rows.append(row)

        mk = fit_multitier_markov_v9(r0_rows, r1_rows, [], primitive_lib="evo9", min_triple_roots=2)
        for tname in ("broad_top25", "elite_top5", "specialist"):
            td = mk["tiers"][tname]
            # Every top transition lift must be ~0.0 because scores within each cohort are flat!
            for tr in td.get("top_learned_transitions", []):
                self.assertAlmostEqual(tr["log_lift"], 0.0, places=5)

        # 2) Operative backward feedback sensitivity: two opposing backward tables produce different sampled architectures!
        r0_bwd = []
        for i in range(40):
            g = sample_random_genesis_v9(rng, max_state=1024, primitive_lib="evo9")
            r0_bwd.append({
                "id": g.canonical_key,
                "kind": "genesis_v9",
                "stable": True,
                "val_bpt": 2.0 + 0.02 * i,
                "root_founders": [g.canonical_key],
                "genome": g.to_dict(),
            })
        mk_real = fit_multitier_markov_v9(r0_bwd, [], [], primitive_lib="evo9", min_triple_roots=2)
        t_a = json.loads(json.dumps(mk_real["tiers"]["elite_top5"]))
        t_b = json.loads(json.dumps(mk_real["tiers"]["elite_top5"]))
        # Force skeleton to always include a backward edge and inject opposing backward pair distributions
        t_a["skeleton"]["has_bwd"] = {"1": 1.0}
        t_b["skeleton"]["has_bwd"] = {"1": 1.0}
        t_a["skeleton"]["p_delay_bin"] = {"0.4": 1.0}
        t_b["skeleton"]["p_delay_bin"] = {"0.4": 1.0}
        t_a["skeleton"]["n_int"] = {"4": 1.0}
        t_b["skeleton"]["n_int"] = {"4": 1.0}
        t_a["role_ops"] = {}
        t_b["role_ops"] = {}
        t_a["pair_ops"] = {}
        t_b["pair_ops"] = {}
        t_a["triple_ops"] = {}
        t_b["triple_ops"] = {}
        t_a["tri_fanin_ops"] = {}
        t_b["tri_fanin_ops"] = {}
        all_ops = ("add", "silu", "relu", "gated_add", "bilinear", "reg_read", "cos", "max", "min", "sub", "mul", "abs", "tanh", "gelu", "convex_lerp", "linear", "rmsnorm", "exp_decay", "sin", "einstein", "square", "softsign", "sigmoid", "concat_proj", "safe_div", "dot_proj", "reg_write")
        dist_a = {op: (0.95 if op == "relu" else 0.001) for op in all_ops}
        dist_b = {op: (0.95 if op == "cos" else 0.001) for op in all_ops}
        for op_s in all_ops:
            for dbin in ("d1", "dk"):
                for role in ("self_loop", "cycle_node", "multi_in", "chain"):
                    ctx = f"{op_s}|{dbin}|bwd|{role}"
                    t_a["pair_ops"][ctx] = dist_a
                    t_b["pair_ops"][ctx] = dist_b
        diff_cnt = 0
        bwd_used = 0
        for s in range(30):
            ga, ma = sample_from_markov_tier_v9(t_a, random.Random(1000 + s), temp=0.6)
            gb, mb = sample_from_markov_tier_v9(t_b, random.Random(1000 + s), temp=0.6)
            bwd_used += ma["used_bwd_contexts"] + mb["used_bwd_contexts"]
            if ga.canonical_key != gb.canonical_key:
                diff_cnt += 1
        self.assertGreater(bwd_used, 20)
        self.assertGreaterEqual(diff_cnt, 10)

    def test_evo9_scoring_stability_guards_and_deterministic_resume(self) -> None:
        # 1) Exact Evo9 fitness math
        ax = {"reasoning": 0.40, "memory": 0.60, "adaptability": 0.50}
        kn = {"know_direct": 0.80, "know_assoc": 0.70, "know_multihop": 0.50, "know_apply": 0.60, "know_conflict": 0.40}
        res_250k = compute_evo9_fitness(ax, kn, solo_tps=250_000.0)
        exp_q = 0.35 * 0.40 + 0.20 * 0.60 + 0.20 * 0.50 + 0.04 * 0.80 + 0.04 * 0.70 + 0.07 * 0.50 + 0.06 * 0.60 + 0.04 * 0.40
        self.assertAlmostEqual(res_250k["quality_q"], exp_q, places=6)
        self.assertAlmostEqual(res_250k["speed_adj"], 0.0, places=6)
        self.assertAlmostEqual(res_250k["fitness"], exp_q, places=6)
        self.assertAlmostEqual(res_250k["evo8_legacy_overall"], (0.40 + 0.60 + 0.50) / 3.0, places=6)

        res_fast = compute_evo9_fitness(ax, kn, solo_tps=2_000_000.0)
        self.assertAlmostEqual(res_fast["speed_adj"], 0.015, places=6)
        res_slow = compute_evo9_fitness(ax, kn, solo_tps=5_000.0)
        self.assertAlmostEqual(res_slow["speed_adj"], -0.04, places=6)

        # 2) Unified stability guard: MAX_SAFE_STATE_V9 == 1000.0 + sticky NaN propagation in CompiledGenesisV9!
        self.assertEqual(MAX_SAFE_STATE_V9, 1000.0)
        g_nan = GenesisGraphV9(
            nodes=(NodeGeneV8(32, "input"), NodeGeneV8(32, "add"), NodeGeneV8(32, "output")),
            edges=(EdgeGeneV8(0, 1, 0, "linear", 0), EdgeGeneV8(1, 1, 1, "direct", 0), EdgeGeneV8(1, 2, 0, "linear", 0)),
        )
        net_nan = build_model_v9(g_nan, seed=5, device=torch.device("cpu"))
        toks_n = torch.randint(0, 64, (2, 4), dtype=torch.long)
        bad_st = (torch.full((2, net_nan.total_state_floats), float("nan")), None)
        _, diag_nan = net_nan.forward_logits(toks_n, init_state=bad_st, return_diag=True)
        self.assertFalse(bool(torch.isfinite(diag_nan["max_abs_psi"]).item()))

        # 3) Reference Evo8 genomes & 40 random graphs execute forward cleanly with ZERO partition KeyErrors!
        refs = build_evo8_reference_genomes_v9()
        self.assertEqual(set(refs.keys()), {"ref_evo8_7c608ee3", "ref_evo8_d17194ce", "ref_evo8_90224e68"})
        t_chk = torch.randint(0, 64, (2, 8), dtype=torch.long)
        for name, gr in refs.items():
            self.assertFalse(gr.uses_register, msg=name)
            self.assertTrue(gr.is_connected, msg=name)
            m_ref = build_model_v9(gr, seed=7, device=torch.device("cpu"))
            with torch.no_grad():
                out_r = m_ref.forward_logits(t_chk)
            self.assertEqual(out_r.shape, (2, 8, 64), msg=name)
        rng_chk = random.Random(999)
        for _ in range(40):
            gr = sample_random_genesis_v9(rng_chk, max_state=1024, primitive_lib="evo9")
            m_r = build_model_v9(gr, seed=3, device=torch.device("cpu"))
            with torch.no_grad():
                out_r = m_r.forward_logits(t_chk)
            self.assertEqual(out_r.shape, (2, 8, 64))

        # 4) End-to-end deterministic crash-resume + idempotent 0-job restart on tiny CPU smoke run!
        tmp = Path(tempfile.mkdtemp(prefix="evo9_test_"))
        try:
            run_a = tmp / "run_full"
            run_b = tmp / "run_resume"
            base_cmd = [
                sys.executable, str(SCRIPTS_DIR / "run_evo9_nmlabs.py"),
                "--cpu", "--n-gpus", "1", "--streams-per-worker", "1",
                "--soup-waves", "1", "--mixed-gens", "1", "--wave-size", "8",
                "--r0-steps", "4", "--r1-steps", "4", "--r2-steps", "4",
                "--batch-size", "32", "--eval-n", "8",
                "--r2-seeds", "3201", "--confirm-seeds", "3501",
                "--r2-promo-every", "1", "--r2-promo-k", "2",
                "--audit-every", "1", "--audit-per-arm", "1",
                "--final-top-k", "2", "--smoke-split", "--seed", "9123",
            ]
            # Run A straight through
            subprocess.run(base_cmd + ["--run-dir", str(run_a)], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            # Copy run_a into run_b, delete half of mixed_g000 R1 & R2 outputs + final_test to simulate mid-wave crash, and resume!
            shutil.copytree(run_a, run_b)
            # Reset run_state stage flags so orchestrator re-enters mixed & final_test
            rs = json.loads((run_b / "run_state.json").read_text(encoding="utf-8"))
            rs["mixed_done"] = False
            rs["final_done"] = False
            (run_b / "run_state.json").write_text(json.dumps(rs, indent=2), encoding="utf-8")
            gm0 = json.loads((run_b / "manifests" / "mixed_g000.json").read_text(encoding="utf-8"))
            for j in gm0["planned_r1"][::2]:
                p = run_b / "rung1" / Path(j["path"]).name
                if p.exists():
                    p.unlink()
            for j in gm0["planned_r2"][::2]:
                p = run_b / "rung2" / Path(j["path"]).name
                if p.exists():
                    p.unlink()
            for p in (run_b / "final_test").glob("*.json"):
                p.unlink()
            # Rewrite absolute paths inside manifests to point at run_b
            for mp in (run_b / "manifests").glob("*.json"):
                txt = mp.read_text(encoding="utf-8").replace(str(run_a).replace("\\", "\\\\"), str(run_b).replace("\\", "\\\\")).replace(str(run_a), str(run_b))
                mp.write_text(txt, encoding="utf-8")

            subprocess.run(base_cmd + ["--run-dir", str(run_b)], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

            # Verify EXACT identical ordered manifests & final_manifest between uninterrupted A and crash-resumed B!
            for mname in ("soup_w000.json", "mixed_g000.json"):
                ma = json.loads((run_a / "manifests" / mname).read_text(encoding="utf-8"))
                mb = json.loads((run_b / "manifests" / mname).read_text(encoding="utf-8"))
                for key in ("planned_r0", "planned_r1", "planned_r2"):
                    ids_a = [(x["canonical_key"], x["seed"], x["promo_role"]) for x in (ma.get(key) or [])]
                    ids_b = [(x["canonical_key"], x["seed"], x["promo_role"]) for x in (mb.get(key) or [])]
                    self.assertEqual(ids_a, ids_b, msg=f"Mismatch in {mname}:{key}")

            # Verify idempotent 0-job restart (mtime of final_test files unchanged!)
            mtimes_before = {p.name: p.stat().st_mtime_ns for p in (run_a / "final_test").glob("*.json")}
            subprocess.run(base_cmd + ["--run-dir", str(run_a)], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            mtimes_after = {p.name: p.stat().st_mtime_ns for p in (run_a / "final_test").glob("*.json")}
            self.assertEqual(mtimes_before, mtimes_after)

            # Verify watcher renders cleanly on Windows without killing process!
            subprocess.run([sys.executable, str(SCRIPTS_DIR / "watch_evo_v9.py"), "--run-dir", str(run_a)], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertTrue((run_a / "LIVE_EVO9.md").exists())

            # Verify strict config validation rejects modified soup_waves / eval_n / r2_promo_k on resume!
            bad_res = subprocess.run(
                base_cmd + ["--run-dir", str(run_a), "--r2-promo-k", "4"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("Resume config mismatch", bad_res.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_knowledge_world_integrity_disjoint_rom_ram_and_masked_loss(self) -> None:
        # 1) Dev suite audit: 0 stale 2-hop pointers, 0 wrong 2-hop labels, balanced conflict shortcut,
        #    independent grounded apply ops [52, 53, 54] across all worlds, 0 distractor collisions, 0 ambiguous aliases!
        dev_suite, dev_pack, _ = build_knowledge_suite_v9(split="dev", n_per_task=128, seed_offset=0)
        mh = dev_suite["know_multihop"]
        for row, wi in zip(mh["tokens"], mh["world_ids"]):
            e, r1, r2, _, ans = map(int, row[2:7])
            # Independently verify hop 1 and hop 2 strictly from the packed public store!
            v_hop1 = oracle_lookup_world(dev_pack, int(wi), e, r1)
            self.assertGreaterEqual(v_hop1, 0)
            self.assertLess(v_hop1, 16)
            v_hop2 = oracle_lookup_world(dev_pack, int(wi), v_hop1, r2)
            self.assertEqual(ans, v_hop2)

        # Deterministic fixture: authority override changes hop-1 target & missing/tied 2nd hop yields TOK_UNK!
        w_fix = generate_synthetic_world(7777)
        for (e, r1), v1 in w_fix.next_hop.items():
            # Every next_hop entry MUST equal the post-conflict resolved value (0..15)
            self.assertEqual(v1, w_fix.conflicts.get((e, r1), TOK_UNK))
            self.assertTrue(0 <= v1 < 16)

        # Conflict shortcut matches actual empirical majority class!
        cf = dev_suite["know_conflict"]
        cf_ans = [int(r[m][0]) for r, m in zip(cf["tokens"], cf["mask"])]
        from collections import Counter as _Ctr
        emp_major = max(_Ctr(cf_ans).values()) / len(cf_ans)
        self.assertAlmostEqual(cf["shortcut_acc"], emp_major, places=6)
        self.assertLessEqual(cf["shortcut_acc"], 0.60)

        # Apply ops independent per world and strictly grounded {ADD=52, SUB=53, MAX=54}!
        ap = dev_suite["know_apply"]
        for wi in range(8):
            ops_w = sorted(set(int(x) for x in ap["tokens"][ap["world_ids"] == wi, 1].tolist()))
            self.assertEqual(ops_w, [TOK_APPLY_ADD, TOK_APPLY_SUB, TOK_APPLY_MAX], msg=f"world {wi} ops={ops_w}")

        # Train batches: 0 distractor collisions, 0 ambiguous aliases, 0 multihop disagreements!
        tr_worlds = [generate_synthetic_world(10000 + i) for i in range(8)]
        rr = random.Random(77)
        td = _gen_knowledge_domain_batch("know_direct", tr_worlds, 1024, rr)["tokens"]
        coll_disagree = int(((td[:, 2] == td[:, 7]) & (td[:, 3] == td[:, 8]) & (td[:, 5] != td[:, 10])).sum())
        self.assertEqual(coll_disagree, 0)
        ta = _gen_knowledge_domain_batch("know_assoc", tr_worlds, 1024, rr)["tokens"]
        self.assertEqual(int((ta[:, 2] == ta[:, 5]).sum()), 0)
        tm = _gen_knowledge_domain_batch("know_multihop", tr_worlds, 1024, rr)
        disagree_mh = 0
        for row, wi in zip(tm["tokens"], tm["world_ids"]):
            e, r1, r2, _, ans = map(int, row[2:7])
            v1 = tr_worlds[int(wi)].conflicts.get((e, r1), TOK_UNK)
            v2 = tr_worlds[int(wi)].conflicts.get((v1, r2), TOK_UNK) if 0 <= v1 < 16 else TOK_UNK
            if ans != v2:
                disagree_mh += 1
        self.assertEqual(disagree_mh, 0)

        # 2) Disjoint ROM (super-pages 0..59) vs RAM tail (super-pages 60..63 = final 4,096 slots): 0 ROM records in RAM tail!
        full_4mb = build_full_4mb_world_store(world_to_records(tr_worlds[0]), fill_distractors=64, seed=99)
        ram_tail_nonzero = int((abs(full_4mb.keys[0, -REG_RAM_SLOTS:]).sum(axis=-1) > 0).sum())
        self.assertEqual(ram_tail_nonzero, 0)

        # 3) Masked mixed-stream CE loss ignores ALL PAD tokens on knowledge rows!
        B, T, V = 8, 16, 64
        logits = torch.randn(B, T, V, requires_grad=True)
        targets = torch.randint(0, 64, (B, T))
        wids = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3], dtype=torch.long)
        lmask = torch.zeros((B, T), dtype=torch.bool)
        lmask[:4, :] = True
        lmask[4:, 9] = True
        targets[4:, :9] = TOK_PAD
        targets[4:, 10:] = TOK_PAD
        loss_a = compute_mixed_ce_loss_v9(logits, targets, wids, lmask)
        # Mutate masked-out PAD positions on knowledge rows -> loss MUST be identical to 0.0!
        targets_mut = targets.clone()
        targets_mut[4:, 0] = 7
        targets_mut[4:, 15] = 13
        loss_b = compute_mixed_ce_loss_v9(logits, targets_mut, wids, lmask)
        self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)
        # Uniform zero logits MUST have exact CE = ln(64) (never scaled by sequence length T!)
        import math as _math
        z_logits = torch.zeros((B, T, V))
        loss_u = compute_mixed_ce_loss_v9(z_logits, targets, wids, lmask)
        self.assertAlmostEqual(float(loss_u.item()), _math.log(V), places=5)

        # 4) Stream cache returns 5-tuple with explicit loss_masks & non-empty stream_hash!
        tmp = Path(tempfile.mkdtemp(prefix="evo9_stream_"))
        try:
            batches, wids_s, lmasks_s, pack_s, shash = build_or_load_stream_v9(tmp, seed=991, steps=2, batch_size=32)
            self.assertEqual(batches.shape, (2, 32, 64))
            self.assertEqual(lmasks_s.shape, (2, 32, 64))
            self.assertTrue(len(shash) == 16)
            # Legacy rows are all-True in loss_masks; knowledge rows have strictly 1 True answer token!
            leg_sel = wids_s[0] < 0
            kn_sel = wids_s[0] >= 0
            self.assertTrue(bool(lmasks_s[0][leg_sel].all()))
            self.assertTrue(bool((lmasks_s[0][kn_sel].sum(axis=-1) == 1).all()))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_true_o1_sparse_gather_audit_and_exact_legacy_parity(self) -> None:
        from torch.utils._python_dispatch import TorchDispatchMode

        class GatherAuditMode(TorchDispatchMode):
            def __init__(self):
                self.bytes_total = 0
                self.max_elems = 0
                self.ops: list[tuple[str, tuple[int, ...]]] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                fname = str(func)
                if any(k in fname for k in ("index.Tensor", "index_select", "gather")):
                    if isinstance(out, torch.Tensor):
                        self.bytes_total += out.numel() * out.element_size()
                        self.max_elems = max(self.max_elems, out.numel())
                        self.ops.append((fname, tuple(out.shape)))
                return out

        _, pack_512, _ = build_knowledge_suite_v9(split="smoke", n_per_task=8, seed_offset=0)
        store_512 = pack_512.to_device(torch.device("cpu"))
        w0 = generate_synthetic_world(1234)
        store_4mb = build_full_4mb_world_store(world_to_records(w0), fill_distractors=32, seed=5).to_device(torch.device("cpu"))

        head = SparseRegisterReadV9(64, 64)
        head.eval()
        with torch.no_grad():
            head.skip_head.weight.zero_()
            head.skip_head.bias.fill_(5.0)
            head.val_gate.weight.zero_()
            head.val_gate.bias.fill_(5.0)

            # 1) Exact 0.0 legacy parity with vs without store!
            x_leg = torch.randn(4, 64)
            y_no_store = head.forward_read(x_leg, None, None)
            st_neg: dict = {}
            y_neg_wid = head.forward_read(x_leg, store_4mb, torch.full((4,), -1, dtype=torch.long), stats_acc=st_neg)
            self.assertEqual(float((y_no_store - y_neg_wid).abs().max().item()), 0.0)
            self.assertEqual(st_neg.get("physical_reads", 0), 0)
            self.assertEqual(st_neg.get("materialized_gather_bytes", 0), 0)

            # 2) All-skip: 0 bytes gathered!
            x_skip = torch.randn(2, 64)
            head.skip_head.bias.fill_(-5.0)
            st_skip: dict = {}
            with GatherAuditMode() as aud_skip:
                _ = head.forward_read(x_skip, store_4mb, torch.tensor([0, 0], dtype=torch.long), stats_acc=st_skip)
            self.assertEqual(st_skip.get("physical_reads", 0), 0)
            self.assertEqual(st_skip.get("materialized_gather_bytes", 0), 0)
            self.assertEqual(aud_skip.bytes_total, 0)

            # 3) Single active [1.0] vs mixed [1.0, -1.0] on 4 MiB store: ZERO full-world 65,536-slot copies & identical gather bytes!
            head.skip_head.bias.fill_(0.0)
            head.skip_head.weight.zero_()
            head.skip_head.weight[0, 0] = 5.0
            x_1 = torch.zeros(1, 64)
            x_1[0, 0] = 1.0
            x_mix = torch.zeros(2, 64)
            x_mix[0, 0] = 1.0
            x_mix[1, 0] = -1.0
            st_1_4m: dict = {}
            with GatherAuditMode() as aud_1_4m:
                _ = head.forward_read(x_1, store_4mb, torch.tensor([0], dtype=torch.long), stats_acc=st_1_4m)
            st_m_4m: dict = {}
            with GatherAuditMode() as aud_m_4m:
                _ = head.forward_read(x_mix, store_4mb, torch.tensor([0, 0], dtype=torch.long), stats_acc=st_m_4m)
            st_1_512: dict = {}
            with GatherAuditMode() as aud_1_512:
                _ = head.forward_read(x_1, store_512, torch.tensor([0], dtype=torch.long), stats_acc=st_1_512)

            # ZERO full-world allocations (must be << 100 KiB, NOT 4.26 MiB / 8.52 MiB!)
            self.assertLess(aud_1_4m.bytes_total, 40_000, msg=f"ops={aud_1_4m.ops}")
            self.assertLess(aud_m_4m.bytes_total, 40_000, msg=f"ops={aud_m_4m.ops}")
            # Single active row & mixed [1.0, -1.0] have IDENTICAL materialized bytes!
            self.assertEqual(st_1_4m["materialized_gather_bytes"], st_m_4m["materialized_gather_bytes"])
            self.assertEqual(aud_1_4m.bytes_total, aud_m_4m.bytes_total)
            # 65,536-slot gather is O(1) — stays ~14 KiB (not 128x larger than 512-slot!)
            self.assertLess(aud_1_4m.bytes_total, 20 * max(1, aud_1_512.bytes_total))

    def test_persistent_causal_scratch_gating_wraparound_and_isolation(self) -> None:
        g_rw = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "reg_write", "none", "zeros"),
                NodeGeneV8(64, "reg_read", "none", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 1, 0, "scale", 1),
                EdgeGeneV8(0, 1, 0, "direct", 2),
                EdgeGeneV8(0, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
            ),
        )
        # Writer survives pruning via causal scratch dependency!
        self.assertEqual([n.op for n in g_rw.nodes], ["input", "reg_write", "reg_read", "output"])
        net = build_model_v9(g_rw, seed=41, device=torch.device("cpu"))
        self.assertGreater(net.scratch_state_floats, 0)
        toks = torch.randint(0, 64, (2, 20), dtype=torch.long)

        with torch.no_grad():
            # 1) Exact chunked continuation over 20 steps (exercises 16-slot wraparound!)
            l_full, st_full = net.forward_logits(toks, return_final_state=True)
            l_p1, st_p1 = net.forward_logits(toks[:, :10], return_final_state=True)
            l_p2, st_p2 = net.forward_logits(toks[:, 9:19], init_state=st_p1, return_final_state=True)
            self.assertLess(float((l_full[:, :19] - torch.cat((l_p1, l_p2[:, :9]), dim=1)).abs().max().item()), 1e-4)
            # Full shifted continuation matches to < 1e-5
            l_c2 = net.forward_logits(toks[:, 9:19], init_state=st_p1)
            self.assertLess(float((l_full - torch.cat((l_p1, l_c2), dim=1)).abs().max().item()), 1e-5)

            # 2) Branch-clone isolation: continuing from st_p1 with two different suffixes does NOT mutate st_p1!
            st_p1_snap = st_p1[1]["sk"].clone()
            _ = net.forward_logits(torch.zeros((2, 4), dtype=torch.long), init_state=st_p1)
            self.assertEqual(float((st_p1[1]["sk"] - st_p1_snap).abs().max().item()), 0.0)

            # 3) Closed write gate (wg < 0.5) does NOT write or advance cursor!
            wmod = net.reg_write_mods["1"]
            wmod.g_proj.weight.zero_()
            wmod.g_proj.bias.fill_(-10.0)
            _, st_closed = net.forward_logits(toks[:, :4], return_final_state=True)
            self.assertEqual(int(st_closed[1]["s_ptr"].sum().item()), 0)
            self.assertFalse(bool(st_closed[1]["svld"].any().item()))

            # 4) Open write gate advances per-row cursor & writes nonzero keys/vals; cross-row isolated!
            wmod.g_proj.bias.fill_(10.0)
            l_open_a = net.forward_logits(toks[:, :6])
            toks_b = toks[:, :6].clone()
            toks_b[1] = (toks_b[1] + 5) % 64
            l_open_b = net.forward_logits(toks_b)
            self.assertEqual(float((l_open_a[0] - l_open_b[0]).abs().max().item()), 0.0)
            self.assertGreater(float((l_open_a[1] - l_open_b[1]).abs().max().item()), 1e-5)

            # 5) Legacy multi-branch suffix eval (`_eval_bool_fixed15` / `_eval_prog_branch`) handles scratch dict cleanly!
            from evo_v4_worker import _repeat_aux_state
            _, (_, sc_aux) = net.forward_logits(toks[:, :4], return_final_state=True)
            sc_rep = _repeat_aux_state(sc_aux, 3)
            self.assertIsInstance(sc_rep, dict)
            self.assertEqual(sc_rep["sk"].shape[0], 6)
            self.assertEqual(sc_rep["s_ptr"].shape[0], 6)

    def test_late_activating_expert_updates_under_worker_optimizer_and_exact_evo8_ref(self) -> None:
        # 1) Actual worker optimizer registers ALL trainable params & updates late-activating expert on step 1
        #    while keeping inactive branch 0 strictly untouched!
        g_sw = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "add", "rmsnorm", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(1, 2, 0, "linear", 0),
            ),
            switchboards=(SwitchboardGeneV9(1, ("silu", "silu"), 64),),
        )
        net = build_model_v9(g_sw, seed=19, device=torch.device("cpu"))
        _, opt = build_worker_optimizer_v9(net, lr=1e-2, use_graph=False, device=torch.device("cpu"))
        sw = net.switchboard_mods["1"]
        p0 = next(sw.branches[0].parameters())
        p1 = next(sw.branches[1].parameters())
        toks = torch.randint(0, 64, (4, 8), dtype=torch.long)

        # Step 0: only branch 0 active!
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net.forward_logits(toks, forced_branch=0).flatten(0, 1), toks.flatten()).backward()
        p1_before_s0 = p1.detach().clone()
        opt.step()
        self.assertEqual(float((p1.detach() - p1_before_s0).abs().max().item()), 0.0)

        # Step 1: branch 1 activates for the first time -> MUST update, while branch 0 stays untouched!
        p0_before_s1 = p0.detach().clone()
        p1_before_s1 = p1.detach().clone()
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net.forward_logits(toks, forced_branch=1).flatten(0, 1), toks.flatten()).backward()
        self.assertIsNotNone(p1.grad)
        self.assertGreater(float(p1.grad.abs().max().item()), 1e-5)
        opt.step()
        self.assertGreater(float((p1.detach() - p1_before_s1).abs().max().item()), 1e-4)
        self.assertEqual(float((p0.detach() - p0_before_s1).abs().max().item()), 0.0)

        # 2) Exact Evo8 ref_evo8_90224e68 state match (3328 floats, 20 edges)!
        refs = build_evo8_reference_genomes_v9()
        self.assertEqual(refs["ref_evo8_90224e68"].total_state_floats, 3328)
        self.assertEqual(len(refs["ref_evo8_90224e68"].edges), 20)

    def test_markov_midrank_tie_invariance_and_read_capable_routing(self) -> None:
        # 1) Equal-score ties get IDENTICAL weights regardless of ID ordering!
        scores_a = {f"g{i:02d}": float(i < 20) for i in range(40)}
        scores_b = {f"z{39 - i:02d}": float(i < 20) for i in range(40)}
        for tier in ("elite_top5", "broad_top25", "specialist"):
            wa = _tier_weights(scores_a, True, tier)
            wb = _tier_weights(scores_b, True, tier)
            self.assertAlmostEqual(wa["g00"], wa["g19"], places=12)
            self.assertAlmostEqual(wa["g20"], wa["g39"], places=12)
            self.assertGreater(wa["g00"], wa["g20"])
            self.assertAlmostEqual(wa["g00"], wb["z39"], places=12)

        # 2) Single-mix R1 score (no double-mixing) & read-capable protection excludes write-only graphs!
        r_wo = {
            "id": "write_only", "kind": "genesis_v9", "stable": True, "uses_register": True,
            "val_bpt": 2.10, "know_probe_bpt": 1.90, "slope": 0.1,
            "rung1_legacy_mean": 0.40, "rung1_know_mean": 0.10, "rung1_mean": 0.75 * 0.40 + 0.25 * 0.10,
            "anatomy": {"n_reg_reads": 0, "n_reg_writes": 1, "anatomy_class": "single_vector_recurrent"},
            "anatomy_class": "single_vector_recurrent", "root_founders": ["write_only"],
            "quality_q": 0.35, "fitness": 0.35, "evo8_legacy_overall": 0.40, "tokens_per_second": 250000.0,
            "has_switchboard": False, "has_2pass_feedback": False, "genome": {},
            "world_swap_probe": {"both_correct_frac": 0.05, "disabled_reads_acc": 0.05},
        }
        r_rd = dict(r_wo)
        r_rd.update({
            "id": "real_reader", "val_bpt": 2.40, "know_probe_bpt": 1.60,
            "rung1_legacy_mean": 0.30, "rung1_know_mean": 0.50, "rung1_mean": 0.75 * 0.30 + 0.25 * 0.50,
            "anatomy": {"n_reg_reads": 1, "n_reg_writes": 0, "anatomy_class": "single_vector_recurrent"},
            "root_founders": ["real_reader"], "quality_q": 0.32, "fitness": 0.32,
            "world_swap_probe": {
                "world_a_acc": 0.65, "world_b_acc": 0.62, "both_correct_frac": 0.60,
                "disabled_reads_acc": 0.10, "unchanged_acc_a": 0.55, "unchanged_acc_b": 0.55,
                "unchanged_stability": 0.85,
            },
        })
        self.assertFalse(_is_read_capable(r_wo))
        self.assertTrue(_is_read_capable(r_rd))
        self.assertAlmostEqual(_r1_combined_score(r_rd), 0.75 * 0.30 + 0.25 * 0.50, places=6)

        picks_r1 = _select_r0_to_r1_v9([r_wo, r_rd], random.Random(1), k_bpt=1, k_slope=0, k_div=1, k_audit=0)
        roles = {row["id"]: role for row, role in picks_r1}
        self.assertEqual(roles["real_reader"], "r0_reader_know")

        from collections import Counter as _Ctr
        picks_r2 = select_r2_promotions_v9([r_wo, r_rd], set(), _Ctr(), k_total=2, max_per_root=2)
        self.assertIn("real_reader", [row["id"] for row, _ in picks_r2])

        r_fast = dict(r_wo)
        r_fast.update({
            "id": "fast_noreg", "uses_register": False, "root_founders": ["fast_noreg"],
            "anatomy": {"n_reg_reads": 0, "n_reg_writes": 0, "anatomy_class": "single_vector_recurrent"},
            "quality_q": 0.34, "fitness": 0.36, "tokens_per_second": 900000.0,
        })
        fm = build_finalist_manifest_v9([r_wo, r_fast, r_rd], {}, {}, top_k=3, max_per_root=2)
        reg_slot = [f for f in fm["finalists"] if f["finalist_slot"] == "register_using"]
        self.assertEqual(len(reg_slot), 1)
        self.assertEqual(reg_slot[0]["id"], "real_reader")
        self.assertTrue(reg_slot[0]["demonstrated_swap_reader"])

    def test_stage_boundary_restart_determinism_and_disjoint_smoke_namespaces(self) -> None:
        from unittest.mock import patch
        import run_evo9_nmlabs as orch
        from evo_v5_reasoning_domains import build_eval_suite_v5
        from evo_v9_worker import compute_legacy_eval_offset_v9

        # 1) Stage-boundary restart (`soup_done` saved, crash right before `mixed_g000.json`) -> 0 changed positions!
        class _StopStage(BaseException):
            pass

        def _fake_dispatch(folder, phase, jobs, *args, **kw):
            if phase.startswith("mixed"):
                raise _StopStage()
            for job in jobs:
                orch.write_json(Path(job["path"]), dict(job, id=job["canonical_key"], stable=False))

        def _stop_propose(*args, **kw):
            raise _StopStage()

        def _trial(path: Path, interrupt: bool) -> list[str]:
            argv = [
                "test", "--cpu", "--smoke-split", "--run-dir", str(path),
                "--soup-waves", "1", "--mixed-gens", "1", "--wave-size", "48",
            ]

            def _run():
                with patch.object(sys, "argv", argv):
                    try:
                        orch.main()
                    except _StopStage:
                        pass

            if interrupt:
                with patch.object(orch, "propose_mixed_generation_v9", _stop_propose):
                    _run()
            _run()
            jobs = orch.read_json(path / "manifests" / "mixed_g000.json")["planned_r0"]
            return [j["canonical_key"] for j in jobs]

        tmp = Path(tempfile.mkdtemp(prefix="evo9_stage_restart_"))
        try:
            with (
                patch.object(orch, "build_or_load_stream_v9", return_value=None),
                patch.object(orch, "dispatch_workers_v9", _fake_dispatch),
            ):
                ids_clean = _trial(tmp / "clean", False)
                ids_resumed = _trial(tmp / "resumed", True)
            self.assertEqual(len(ids_clean), 57)
            self.assertEqual(ids_clean, ids_resumed)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        # 2) Smoke split uses strictly disjoint legacy & knowledge seeds from dev and arbitrary test-only offset!
        #    (Uses test-only arbitrary offset 2300456 so production holdout offset 150000 is NEVER instantiated in tests!)
        leg_smoke = build_eval_suite_v5(final=False, n_per_task=8, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v9("smoke", False, 0))
        leg_dev = build_eval_suite_v5(final=False, n_per_task=8, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v9("dev", False, 0))
        leg_test = build_eval_suite_v5(final=True, n_per_task=8, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v9("test", True, 2300456))
        know_smoke, _, _ = build_knowledge_suite_v9(split="smoke", n_per_task=8, seed_offset=0)
        know_dev, _, _ = build_knowledge_suite_v9(split="dev", n_per_task=8, seed_offset=0)
        know_test, _, _ = build_knowledge_suite_v9(split="test", n_per_task=8, seed_offset=2300456)
        first_leg_k = next(iter(leg_smoke.keys()))
        self.assertFalse(bool((leg_smoke[first_leg_k]["tokens"] == leg_dev[first_leg_k]["tokens"]).all()))
        self.assertFalse(bool((leg_smoke[first_leg_k]["tokens"] == leg_test[first_leg_k]["tokens"]).all()))
        self.assertFalse(bool((leg_dev[first_leg_k]["tokens"] == leg_test[first_leg_k]["tokens"]).all()))
        self.assertFalse(bool((know_smoke["know_direct"]["tokens"] == know_dev["know_direct"]["tokens"]).all()))
        self.assertFalse(bool((know_smoke["know_direct"]["tokens"] == know_test["know_direct"]["tokens"]).all()))
        self.assertFalse(bool((know_dev["know_direct"]["tokens"] == know_test["know_direct"]["tokens"]).all()))

    def test_scratch_gate_credit_assignment_rollover_and_routed_reader(self) -> None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Pure memory-only writer: ZERO writer-to-output shortcut, fixed key, loss ONLY on later reads!
        g_mem = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "reg_write", "none", "zeros"),
                NodeGeneV8(64, "reg_read", "none", "zeros"),
                NodeGeneV8(64, "output", "none", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 1, 0, "scale", 1),
                EdgeGeneV8(0, 1, 0, "direct", 2),
                EdgeGeneV8(0, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
            ),
        )
        self.assertEqual(g_mem.delay_state_floats, 0)
        self.assertEqual(g_mem.scratch_state_floats, 528)
        self.assertEqual(g_mem.scratch_state_bytes, 2120)
        self.assertEqual(g_mem.combined_live_state_bytes, 2120)

        for mode_name, bias_val, seq_len, exp_writes in [
            ("open_fresh", 1.0, 8, 16),
            ("closed_empty", -1.0, 8, 0),
            ("open_rollover", 1.0, 20, 40),
            ("closed_rollover", -1.0, 20, 0),
        ]:
            net = build_model_v9(g_mem, seed=11, device=dev)
            wr = net.reg_write_mods["1"]
            with torch.no_grad():
                # Fixed key (non-trainable) so gate credit MUST come from retrieved value / validity!
                wr.k_proj.weight.zero_()
                wr.k_proj.bias.fill_(1.0)
                wr.k_proj.weight.requires_grad_(False)
                wr.k_proj.bias.requires_grad_(False)
                wr.g_proj.weight.zero_()
                wr.g_proj.bias.fill_(bias_val)
            _, opt = build_worker_optimizer_v9(net, lr=1e-2, use_graph=False, device=dev)
            toks = torch.arange(2 * seq_len, device=dev).view(2, seq_len) % 64
            # Pre-seed an occupied slot for closed_rollover to test skipping an overwrite!
            init_st = None
            if mode_name == "closed_rollover":
                with torch.no_grad():
                    wr.g_proj.bias.fill_(2.0)
                    _, init_st = net.forward_logits(toks[:, :16], return_final_state=True)
                    wr.g_proj.bias.fill_(bias_val)

            net.train()
            opt.zero_grad(set_to_none=True)
            logits, st_end, diag = net.forward_logits(toks, init_state=init_st, return_diag=True, return_final_state=True)
            self.assertEqual(diag["reg_stats"].get("scratch_writes", 0), exp_writes, msg=mode_name)
            # Loss ONLY on the final read position!
            loss = F.cross_entropy(logits[:, -1], toks[:, -1])
            loss.backward()
            g_grad = wr.g_proj.weight.grad
            self.assertIsNotNone(g_grad, msg=f"{mode_name}: gate grad is None")
            self.assertTrue(bool(torch.isfinite(g_grad).all().item()), msg=mode_name)
            self.assertGreater(float(g_grad.abs().max().item()), 1e-6, msg=mode_name)
            w_before = wr.g_proj.weight.detach().clone()
            opt.step()
            self.assertGreater(float((wr.g_proj.weight.detach() - w_before).abs().max().item()), 1e-5, msg=mode_name)

        # Composition with routed Switchboard reader + exact full vs chunked equality!
        g_sw_rw = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "reg_write", "none", "zeros"),
                NodeGeneV8(64, "add", "none", "zeros"),
                NodeGeneV8(64, "output", "none", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 1, 0, "scale", 1),
                EdgeGeneV8(0, 1, 0, "direct", 2),
                EdgeGeneV8(0, 2, 0, "linear", 0),
                EdgeGeneV8(2, 3, 0, "linear", 0),
            ),
            switchboards=(SwitchboardGeneV9(2, ("identity", "reg_read"), 64),),
        )
        net_sw = build_model_v9(g_sw_rw, seed=17, device=dev)
        wr_sw = net_sw.reg_write_mods["1"]
        with torch.no_grad():
            wr_sw.g_proj.weight.zero_()
            wr_sw.g_proj.bias.fill_(1.0)
        toks_sw = torch.arange(24, device=dev).view(2, 12) % 64
        net_sw.train()
        l_sw = net_sw.forward_logits(toks_sw, forced_branch=1)
        F.cross_entropy(l_sw[:, -1], toks_sw[:, -1]).backward()
        self.assertIsNotNone(wr_sw.g_proj.weight.grad)
        self.assertGreater(float(wr_sw.g_proj.weight.grad.abs().max().item()), 1e-6)
        with torch.no_grad():
            net_sw.eval()
            l_full = net_sw.forward_logits(toks_sw, forced_branch=1)
            l_p1, st_p1 = net_sw.forward_logits(toks_sw[:, :6], forced_branch=1, return_final_state=True)
            l_p2 = net_sw.forward_logits(toks_sw[:, 5:11], init_state=st_p1, forced_branch=1)
            self.assertLess(float((l_full - torch.cat((l_p1, l_p2), dim=1)).abs().max().item()), 1e-5)

    def test_r2_promotion_budget_disjoint_overlapping_and_root_caps(self) -> None:
        from collections import Counter as _Ctr

        # 1) Astra's exact 10-candidate pool at budget 8: BOTH feedback AND rare anatomy deficit MUST be selected!
        pool_astra = []
        for i, name in enumerate(["top1", "top2", "top3", "top4", "reader", "knowledge", "noreg", "sw", "feedback", "rare"]):
            pool_astra.append({
                "id": name, "stable": True, "kind": "genesis_v9",
                "anatomy_class": "multi_vector_recurrent" if name == "rare" else "single_vector_recurrent",
                "uses_register": name == "reader", "has_switchboard": name == "sw", "has_2pass_feedback": name == "feedback",
                "anatomy": {"n_reg_reads": int(name == "reader")},
                "rung1_know_mean": 0.25 if name in ("reader", "knowledge") else 0.10,
                "rung1_legacy_mean": 0.90 - 0.06 * i,
            })
        picks8 = [r["id"] for r, _ in select_r2_promotions_v9(pool_astra, set(), _Ctr(), k_total=8)]
        self.assertEqual(len(picks8), 8)
        self.assertIn("feedback", picks8)
        self.assertIn("reader", picks8)
        self.assertIn("sw", picks8)
        self.assertIn("rare", picks8)

        # 2) Worst-case 100% disjoint specialists (top merit are write-only reg graphs): ALL 5 specialists fit in budget 8!
        pool_disj = []
        for i in range(4):
            pool_disj.append({
                "id": f"m{i}", "stable": True, "kind": "genesis_v9", "anatomy_class": "single_vector_recurrent",
                "uses_register": True, "has_switchboard": False, "has_2pass_feedback": False,
                "anatomy": {"n_reg_reads": 0}, "rung1_know_mean": 0.10, "rung1_legacy_mean": 0.90 - 0.02 * i,
            })
        for nm, ureg, nrd, sw, fb, kn in [
            ("sp_reader", True, 1, False, False, 0.20),
            ("sp_know", True, 0, False, False, 0.40),
            ("sp_noreg", False, 0, False, False, 0.10),
            ("sp_sw", True, 0, True, False, 0.10),
            ("sp_fb", True, 0, False, True, 0.10),
        ]:
            pool_disj.append({
                "id": nm, "stable": True, "kind": "genesis_v9", "anatomy_class": "single_vector_recurrent",
                "uses_register": ureg, "has_switchboard": sw, "has_2pass_feedback": fb,
                "anatomy": {"n_reg_reads": nrd}, "rung1_know_mean": kn, "rung1_legacy_mean": 0.30,
            })
        picks_disj = [r["id"] for r, _ in select_r2_promotions_v9(pool_disj, set(), _Ctr(), k_total=8)]
        self.assertEqual(len(picks_disj), 8)
        for req in ("sp_reader", "sp_know", "sp_noreg", "sp_sw", "sp_fb"):
            self.assertIn(req, picks_disj)

        # 3) Overlapping categories + shared-root cap (`max_per_root = 2`)!
        pool_ov = [
            {
                "id": "star_all", "stable": True, "kind": "genesis_v9", "anatomy_class": "single_vector_recurrent",
                "uses_register": True, "has_switchboard": True, "has_2pass_feedback": True,
                "anatomy": {"n_reg_reads": 1}, "rung1_know_mean": 0.50, "rung1_legacy_mean": 0.95,
                "root_founders": ["root_A"],
            },
        ]
        for i in range(6):
            pool_ov.append({
                "id": f"famA_{i}", "stable": True, "kind": "genesis_v9", "anatomy_class": "single_vector_recurrent",
                "uses_register": False, "has_switchboard": False, "has_2pass_feedback": False,
                "anatomy": {"n_reg_reads": 0}, "rung1_know_mean": 0.10, "rung1_legacy_mean": 0.85 - 0.01 * i,
                "root_founders": ["root_A"],
            })
        for i in range(4):
            pool_ov.append({
                "id": f"famB_{i}", "stable": True, "kind": "genesis_v9", "anatomy_class": "dual_vector_recurrent",
                "uses_register": False, "has_switchboard": False, "has_2pass_feedback": False,
                "anatomy": {"n_reg_reads": 0}, "rung1_know_mean": 0.10, "rung1_legacy_mean": 0.50 - 0.01 * i,
                "root_founders": [f"root_B{i}"],
            })
        picks_ov = select_r2_promotions_v9(pool_ov, set(), _Ctr(), k_total=6, max_per_root=2)
        root_counts = _Ctr(rf for r, _ in picks_ov for rf in (r.get("root_founders") or [r["id"]]))
        self.assertLessEqual(root_counts["root_A"], 2)
        self.assertEqual(len(picks_ov), 6)

    def test_register_cost_denominator_memory_interventions_and_disjoint_train_worlds(self) -> None:
        # 1) Register bytes/tok denominator uses total evaluated positions (scales 2x for 2 heads; per-site stays 1x;
        #    pre-answer cost separated from trailing PAD cost)!
        suite, pack, _ = build_knowledge_suite_v9(split="smoke", n_per_task=4)
        dev_pack = pack.to_device(torch.device("cpu"))
        tels = []
        for count in (1, 2):
            ns = tuple(NodeGeneV8(64, op, "none", "zeros") for op in ["input"] + ["reg_read"] * count + ["output"])
            es = tuple(e for u in range(1, count + 1) for e in (EdgeGeneV8(0, u, 0, "linear", 0), EdgeGeneV8(u, count + 1, 0, "linear", 0)))
            net = build_model_v9(GenesisGraphV9(ns, es), seed=44, device=torch.device("cpu"))
            _, tel = evaluate_knowledge_suite_v9(net, suite, dev_pack, torch.device("cpu"), tasks=("know_direct",))
            tels.append(tel)
        n_pos = suite["know_direct"]["tokens"].size
        self.assertAlmostEqual(tels[0]["bytes_read_per_tok"], tels[0]["bytes_read"] / n_pos, places=1)
        self.assertAlmostEqual(tels[1]["bytes_read_per_tok"], tels[1]["bytes_read"] / n_pos, places=1)
        self.assertAlmostEqual(tels[1]["bytes_read_per_tok"], 2.0 * tels[0]["bytes_read_per_tok"], places=1)
        self.assertAlmostEqual(tels[1]["bytes_read_per_site"], tels[0]["bytes_read_per_site"], places=1)
        self.assertGreater(tels[0]["post_answer_pad_positions"], 0)
        self.assertLess(tels[0]["pre_answer_bytes_read"], tels[0]["bytes_read"])

        # 2) Separate delay-only, scratch-only, and joint memory interventions execute cleanly on scratch-only graph!
        from evo_v5_reasoning_domains import build_eval_suite_v5
        leg_sm = build_eval_suite_v5(final=False, n_per_task=4, arena_mix="v5_reasoning", seed_offset=700000)
        g_scr = GenesisGraphV9(
            nodes=(NodeGeneV8(64, "input"), NodeGeneV8(64, "reg_write"), NodeGeneV8(64, "reg_read"), NodeGeneV8(64, "output")),
            edges=(EdgeGeneV8(0, 1, 0, "linear", 0), EdgeGeneV8(0, 1, 0, "scale", 1), EdgeGeneV8(0, 1, 0, "direct", 2), EdgeGeneV8(0, 2, 0, "linear", 0), EdgeGeneV8(2, 3, 0, "linear", 0)),
        )
        net_scr = build_model_v9(g_scr, seed=11, device=torch.device("cpu"))
        mp = eval_memory_interventions_v9(net_scr, leg_sm, torch.device("cpu"), max_rows=4)
        self.assertEqual(mp["intervention_scope"], "delay_only_plus_scratch_and_joint")
        for k_m in ("delay_swap_drop", "scratch_swap_drop", "joint_swap_drop", "delay_zero_drop", "scratch_zero_drop", "joint_zero_drop"):
            self.assertIn(k_m, mp)

        # 3) Adjacent training seeds (3201 vs 3202) use strictly disjoint 32-world seed blocks!
        tmp = Path(tempfile.mkdtemp(prefix="evo9_disj_tr_"))
        try:
            _, _, _, pk1, _ = build_or_load_stream_v9(tmp, seed=3201, steps=1, batch_size=32)
            _, _, _, pk2, _ = build_or_load_stream_v9(tmp, seed=3202, steps=1, batch_size=32)
            # Zero identical world key tensors across the 32 worlds of seed 3201 vs seed 3202!
            same_worlds = 0
            for i in range(pk1.keys.shape[0]):
                for j in range(pk2.keys.shape[0]):
                    if bool((pk1.keys[i] == pk2.keys[j]).all()):
                        same_worlds += 1
            self.assertEqual(same_worlds, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
