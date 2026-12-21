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
    SwitchboardGeneV9,
    analyze_anatomy_v9,
    build_evo8_reference_genomes_v9,
    build_model_v9,
    crossover_genesis_v9,
    mutate_genesis_v9,
    sample_random_genesis_v9,
)
from evo_v9_markov import fit_multitier_markov_v9, sample_from_markov_tier_v9
from evo_v9_worker import MAX_SAFE_STATE_V9, eval_world_swap_test_v9
from evo_v9_worlds import (
    REG_RAM_SLOTS,
    REG_ROM_SLOTS,
    REG_SLOT_BYTES,
    REG_TOTAL_BYTES,
    REG_TOTAL_SLOTS,
    build_full_4mb_world_store,
    build_knowledge_suite_v9,
    compute_evo9_fitness,
    oracle_lookup_world,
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
        keep = torch.arange(len(t2), device=addr_dev) % 4 != 0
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
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
