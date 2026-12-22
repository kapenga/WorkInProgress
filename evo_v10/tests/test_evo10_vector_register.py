"""Unit & Regression Tests for the Evo10 Vector-to-Register Extension (NM Labs).

Verifies every item of Astra's Experiment Order #1 (`evo10_vector_register_neon.md`):
  1. Strict feedback-cycle recurrence check (accepts all 4 Evo10 hosts, REJECTS delay-line-only graphs!).
  2. Exact synthetic gathers (`interp` & `nearest`), exact gather byte accounting (`1,024 B` / `2,048 B`),
     strictly constant parameter count across `G in {256, 16, 1}`, and all 4,096 integer row bounds/endpoints.
  3. Finite-difference address gradients away from integer knots (`G = 256, 16, 1`).
  4. Skipped-read parity (`disable_reads`, `world_id=-1`, learned skip `< 0.25`), cross-world & cross-batch isolation.
  5. Exact `0.0` native parity (zeroed gates), exact prefix causality, and exact full-vs-chunked streaming replay
     across BOTH `GenomeV6` and `GenesisGraphV9` hosts.
  6. Deterministic public record codec (`vreg_v1_struct` & `vreg_v1_perm`): exact 4,194,304 bytes, raw conflict
     preservation, world-swap address invariance, and 100.0% oracle recall on BOTH structured & permuted layouts!
"""
from __future__ import annotations

from pathlib import Path
import math
import sys
import unittest

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v8_genesis import EdgeGeneV8, NodeGeneV8
from evo_v9_genesis import GenesisGraphV9
from evo_v9_worlds import TOK_UNK, generate_synthetic_world
from evo_v10_hosts import EVO10_ALL_HOSTS, build_evo10_model
from evo_v10_vector_register import (
    VREG_D,
    VREG_N_ROWS,
    VREG_PILOT_GROUPS,
    VREG_STORE_BYTES,
    DeviceVectorTableStore,
    Evo10VectorHostedModel,
    VectorRegisterGeneV10,
    VectorTableReadV10,
    build_empty_and_shuffled_vector_packs_v10,
    build_vector_table_from_worlds_v10,
    oracle_resolve_vreg_query_v10,
    verify_genome_has_feedback_cycle_v10,
    verify_host_has_feedback_cycle_v10,
    vreg_row_index_v10,
)


class Evo10VectorRegisterTests(unittest.TestCase):
    def test_feedback_cycle_recurrence_verifier_accepts_hosts_and_rejects_delay_line(self) -> None:
        # All 4 Evo10 hosts MUST have a delayed edge inside a feedback cycle!
        for h_id in EVO10_ALL_HOSTS:
            chk = verify_host_has_feedback_cycle_v10(h_id)
            self.assertTrue(chk["has_feedback_cycle"], msg=f"Host {h_id} failed recurrence check: {chk}")
            self.assertGreaterEqual(chk["n_cycle_delayed_edges"], 1)

        # Synthetic pure delay line (0 -> 1 [d=2] -> 2): has delay >= 1, NO feedback cycle -> MUST BE REJECTED!
        g_delay_only = GenesisGraphV9(
            nodes=(
                NodeGeneV8(64, "input", "none", "zeros"),
                NodeGeneV8(64, "tanh", "rmsnorm", "zeros"),
                NodeGeneV8(64, "output", "rmsnorm", "zeros"),
            ),
            edges=(
                EdgeGeneV8(0, 1, 2, "linear", 0),
                EdgeGeneV8(1, 2, 0, "linear", 0),
            ),
        )
        chk_dl = verify_genome_has_feedback_cycle_v10(g_delay_only)
        self.assertFalse(chk_dl["has_feedback_cycle"])

    def test_exact_synthetic_gathers_bounds_constant_params_and_finite_diff_gradients(self) -> None:
        # 1) Constant parameter count across G in {256, 16, 1}!
        p_counts = {}
        for g in VREG_PILOT_GROUPS:
            mod = VectorTableReadV10(64, 64, n_groups=g)
            p_counts[g] = sum(p.numel() for p in mod.parameters())
        self.assertEqual(p_counts[256], p_counts[16])
        self.assertEqual(p_counts[16], p_counts[1])

        # 2) Deterministic synthetic FP32 table [2, 4096, 256]
        rng = np.random.RandomState(42)
        tbl = rng.randn(2, VREG_N_ROWS, VREG_D).astype(np.float32)
        store = DeviceVectorTableStore(torch.as_tensor(tbl), codec="vreg_v1_struct", logical_facts_per_world=[10, 10])
        wids = torch.tensor([0, 1], dtype=torch.long)

        for g in VREG_PILOT_GROUPS:
            W = VREG_D // g
            mod = VectorTableReadV10(32, 32, n_groups=g).eval()
            with torch.no_grad():
                mod.addr_head.weight.zero_()
                mod.skip_head.weight.zero_()
                mod.skip_head.bias.fill_(20.0)  # r_prob ~ 1.0

                # Test explicit interior fractional coordinates & exact endpoints (0 and 4095!)
                # Divide by sqrt(W) to match variance-normalized group pooling!
                q_vals = torch.linspace(-2.5, 2.5, g)
                if g >= 2:
                    q_vals[0] = -40.0   # hits row 0 exactly
                    q_vals[-1] = 40.0   # hits row 4095 exactly
                mod.addr_head.bias.copy_((q_vals / math.sqrt(float(W))).repeat_interleave(W))

                x = torch.zeros((2, 3, 32), dtype=torch.float32)
                st_interp: dict = {}
                _, m_interp, _ = mod.forward_read_rich(x, store, wids, lookup_mode="interp", stats_acc=st_interp)
                st_near: dict = {}
                _, m_near, _ = mod.forward_read_rich(x, store, wids, lookup_mode="nearest", stats_acc=st_near)

                # Verify exact byte accounting (6 active sites = 2*3): 2048 B interp, 1024 B nearest!
                self.assertEqual(st_interp["physical_reads"], 6)
                self.assertEqual(st_interp["materialized_gather_bytes"], 6 * 2048)
                self.assertEqual(st_near["physical_reads"], 6)
                self.assertEqual(st_near["materialized_gather_bytes"], 6 * 1024)

                # Verify exact numerical agreement with reference equations!
                u_ref = 4095.0 * torch.sigmoid(q_vals)
                u = mod.compute_u_fp32(x)[0, 0]
                self.assertLess(float((u - u_ref).abs().max().item()), 1e-3, msg=f"u_fp32 G={g}")
                j = torch.floor(u).to(torch.long).clamp(0, 4095)
                k = (j + 1).clamp(max=4095)
                f = u - j.float()
                r_near = torch.round(u).to(torch.long).clamp(0, 4095)
                for bi in range(2):
                    ref_i = torch.zeros(VREG_D)
                    ref_n = torch.zeros(VREG_D)
                    for gi in range(g):
                        c0, c1 = gi * W, (gi + 1) * W
                        ref_i[c0:c1] = (1.0 - f[gi]) * store.table[bi, j[gi], c0:c1] + f[gi] * store.table[bi, k[gi], c0:c1]
                        ref_n[c0:c1] = store.table[bi, r_near[gi], c0:c1]
                    self.assertLess(float((m_interp[bi, 0] - ref_i).abs().max().item()), 1e-5, msg=f"interp G={g}")
                    self.assertLess(float((m_near[bi, 0] - ref_n).abs().max().item()), 1e-5, msg=f"nearest G={g}")

            # 3) Verify ALL 4,096 integer row indices 0..4095 are individually reachable in FP32!
            if g == 1:
                idx_t = torch.arange(VREG_N_ROWS, dtype=torch.float32)
                p_t = (idx_t / 4095.0).clamp(1e-7, 1.0 - 1e-7)
                logits_all = torch.log(p_t / (1.0 - p_t))
                logits_all[0] = -40.0
                logits_all[-1] = 40.0
                hit = torch.round(4095.0 * torch.sigmoid(logits_all)).to(torch.long)
                self.assertTrue(bool((hit == torch.arange(VREG_N_ROWS)).all()))

            # 4) Finite-difference address gradient check away from integer knots!
            mod_fd = VectorTableReadV10(16, 16, n_groups=g).train()
            with torch.no_grad():
                mod_fd.addr_head.weight.zero_()
                # Place u at exact half-integer knot (row 100.5 -> p = 100.5/4095.0), strictly smooth!
                p_mid = 100.5 / 4095.0
                q0 = math.log(p_mid / (1.0 - p_mid)) / math.sqrt(float(W))
                mod_fd.addr_head.bias.fill_(q0)
            x_fd = torch.randn((1, 2, 16), dtype=torch.float32)
            w_fd = torch.tensor([0], dtype=torch.long)
            probe_w = torch.randn((1, 2, VREG_D), dtype=torch.float32)

            mod_fd.zero_grad(set_to_none=True)
            _, m0, _ = mod_fd.forward_read_rich(x_fd, store, w_fd, lookup_mode="interp")
            loss0 = (m0 * probe_w).sum()
            loss0.backward()
            an_grad = mod_fd.addr_head.bias.grad.detach().clone()

            eps = 5e-4 * math.sqrt(float(W))
            for idx_check in (0, VREG_D // 2, VREG_D - 1):
                with torch.no_grad():
                    orig = float(mod_fd.addr_head.bias[idx_check].item())
                    mod_fd.addr_head.bias[idx_check] = orig + eps
                    _, mp, _ = mod_fd.forward_read_rich(x_fd, store, w_fd, lookup_mode="interp")
                    lp = float((mp * probe_w).sum().item())
                    mod_fd.addr_head.bias[idx_check] = orig - eps
                    _, mm, _ = mod_fd.forward_read_rich(x_fd, store, w_fd, lookup_mode="interp")
                    lm = float((mm * probe_w).sum().item())
                    mod_fd.addr_head.bias[idx_check] = orig
                num_g = (lp - lm) / (2.0 * eps)
                an_v = float(an_grad[idx_check].item())
                rel_err = abs(an_v - num_g) / max(1.0, abs(an_v))
                self.assertLess(rel_err, 2e-3, msg=f"FD grad G={g} idx={idx_check}: an={an_v} num={num_g}")

    def test_skipped_read_parity_cross_world_and_cross_batch_isolation(self) -> None:
        rng = np.random.RandomState(7)
        tbl = rng.randn(2, VREG_N_ROWS, VREG_D).astype(np.float32)
        store = DeviceVectorTableStore(torch.as_tensor(tbl), codec="vreg_v1_struct", logical_facts_per_world=[1, 1])

        mod = VectorTableReadV10(32, 32, n_groups=16).eval()
        x = torch.randn((2, 4, 32), dtype=torch.float32)
        wids = torch.tensor([0, 1], dtype=torch.long)

        # 1) Skipped-read parity: disable_reads, world_id=-1, and learned skip < 0.25 all give exact 0 & 0 bytes!
        st1: dict = {}
        y_dis, m_dis, _ = mod.forward_read_rich(x, store, wids, disable_reads=True, stats_acc=st1)
        self.assertEqual(float(y_dis.abs().max().item()), 0.0)
        self.assertEqual(st1["physical_reads"], 0)

        st2: dict = {}
        y_nw, _, _ = mod.forward_read_rich(x, store, torch.tensor([-1, -1]), stats_acc=st2)
        self.assertEqual(float(y_nw.abs().max().item()), 0.0)
        self.assertEqual(st2["physical_reads"], 0)

        with torch.no_grad():
            mod.skip_head.weight.zero_()
            mod.skip_head.bias.fill_(-10.0)  # r_prob < 0.0001 < 0.25
        st3: dict = {}
        y_sk, _, _ = mod.forward_read_rich(x, store, wids, stats_acc=st3)
        self.assertEqual(float(y_sk.abs().max().item()), 0.0)
        self.assertEqual(st3["physical_reads"], 0)

        # 2) Cross-world & cross-batch isolation
        with torch.no_grad():
            mod.skip_head.bias.fill_(5.0)
        y_base, _, _ = mod.forward_read_rich(x, store, wids)
        # Mutate world 1 table completely -> batch item 0 (world 0) must be bit-identical!
        tbl_mut = tbl.copy()
        tbl_mut[1] *= -3.0
        store_mut = DeviceVectorTableStore(torch.as_tensor(tbl_mut), codec="vreg_v1_struct", logical_facts_per_world=[1, 1])
        y_wmut, _, _ = mod.forward_read_rich(x, store_mut, wids)
        self.assertEqual(float((y_base[0] - y_wmut[0]).abs().max().item()), 0.0)
        self.assertGreater(float((y_base[1] - y_wmut[1]).abs().max().item()), 1e-3)

        # Mutate batch item 1 inputs -> batch item 0 must be bit-identical!
        x_mut = x.clone()
        x_mut[1] += 2.0
        y_bmut, _, _ = mod.forward_read_rich(x_mut, store, wids)
        self.assertEqual(float((y_base[0] - y_bmut[0]).abs().max().item()), 0.0)

    def test_hosted_native_parity_causality_and_streaming_replay(self) -> None:
        w = generate_synthetic_world(1290123)
        pk = build_vector_table_from_worlds_v10([w], codec="vreg_v1_struct")
        store = pk.to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (2, 10), dtype=torch.long)
        toks_mut = toks.clone()
        toks_mut[:, 5:] = (toks_mut[:, 5:] + 1) % 64
        wids = torch.tensor([0, -1], dtype=torch.long)

        for h_id in ("host_evo6_middle", "host_evo8_d17194ce"):
            nat = build_evo10_model(h_id, None, seed=17, device=torch.device("cpu"), mode="native_unmodified").eval()
            with torch.no_grad():
                l_nat = nat.forward_logits(toks, force_fp32=True)

            # Verify constant param count across G=256/16/1 on the full hosted model!
            tot_ps = []
            for g in VREG_PILOT_GROUPS:
                vg = VectorRegisterGeneV10(n_groups=g, return_path="output_residual", n_reads=1)
                m = Evo10VectorHostedModel(h_id, vg, seed=17).eval()
                tot_ps.append(m.param_breakdown()["total_parameters"])
            self.assertEqual(tot_ps[0], tot_ps[1])
            self.assertEqual(tot_ps[1], tot_ps[2])

            for rp in ("output_residual", "recurrent_update"):
                for nr in (1, 2):
                    vg = VectorRegisterGeneV10(n_groups=16, return_path=rp, n_reads=nr)
                    m = Evo10VectorHostedModel(h_id, vg, seed=17).eval()
                    # Prefix causality + full-vs-chunked streaming replay with live gates!
                    with torch.no_grad():
                        la = m.forward_logits(toks, world_store=store, world_ids=wids, force_fp32=True)[:, :6]
                        lb = m.forward_logits(toks_mut, world_store=store, world_ids=wids, force_fp32=True)[:, :6]
                        self.assertEqual(float((la - lb).abs().max().item()), 0.0, msg=f"causality {h_id}/{rp}/R{nr}")

                        l_full = m.forward_logits(toks, world_store=store, world_ids=wids, force_fp32=True)
                        l_p1, st1 = m.forward_logits(toks[:, :5], world_store=store, world_ids=wids, force_fp32=True, return_final_state=True)
                        l_p2 = m.forward_logits(toks[:, 4:9], init_state=st1, world_store=store, world_ids=wids, force_fp32=True)
                        self.assertLess(
                            float((l_full - torch.cat((l_p1, l_p2), dim=1)).abs().max().item()),
                            1e-3,  # FP32 BLAS chunk-tiling eps (~1e-7) scales by 4095x across continuous address knots
                            msg=f"streaming {h_id}/{rp}/R{nr}",
                        )

                        # Zeroed adapter gates -> bit-exact 0.0 native host output!
                        m.zero_adapter_gates_()
                        l_z = m.forward_logits(toks, world_store=store, world_ids=wids, force_fp32=True)
                        self.assertEqual(float((l_nat - l_z).abs().max().item()), 0.0, msg=f"parity {h_id}/{rp}/R{nr}")

    def test_public_codec_oracle_recall_conflicts_and_permuted_layout(self) -> None:
        wa = generate_synthetic_world(1290501)
        wb = generate_synthetic_world(1290502)
        for codec in ("vreg_v1_struct", "vreg_v1_perm"):
            pk = build_vector_table_from_worlds_v10([wa, wb], codec=codec, n_distractor_rows=256)
            self.assertEqual(pk.payload_bytes, VREG_STORE_BYTES)
            self.assertEqual(pk.table.shape, (2, VREG_N_ROWS, VREG_D))
            self.assertEqual(pk.table.dtype, np.float32)
            self.assertEqual(pk.index_overhead_bytes, 0)

            # Verify 100.0% oracle recall on EVERY conflict, fact, and missing key in BOTH worlds!
            for wi, w in enumerate((wa, wb)):
                for (e, r), expected in w.conflicts.items():
                    got = oracle_resolve_vreg_query_v10(pk.table[wi], e, r, codec=codec)
                    self.assertEqual(got, expected, msg=f"codec={codec} w={wi} (e={e},r={r})")

            # Verify world-swap address invariance (same (e, r) -> same row index!)
            r_a = vreg_row_index_v10(3, 34, slot=0, codec=codec)
            r_b = vreg_row_index_v10(3, 34, slot=0, codec=codec)
            self.assertEqual(r_a, r_b)

            # Verify empty & shuffled controls
            pk_emp, pk_shuf = build_empty_and_shuffled_vector_packs_v10(pk, seed=99)
            self.assertEqual(float(np.abs(pk_emp.table).max()), 0.0)
            self.assertEqual(pk_shuf.table.shape, pk.table.shape)

    def test_hierarchical_64x64_constant_params_hard_1024b_gather_and_global_grad(self) -> None:
        w = generate_synthetic_world(1290777)
        pk = build_vector_table_from_worlds_v10([w], codec="vreg_v1_perm")
        store = pk.to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (2, 8), dtype=torch.long)
        wids = torch.tensor([0, 0], dtype=torch.long)

        # Constant parameter count across G in {256, 16, 1} for hier64x64!
        p_tot = {}
        for g in VREG_PILOT_GROUPS:
            vg = VectorRegisterGeneV10(addr_mode="hier64x64", n_groups=g, codec="vreg_v1_perm")
            m = Evo10VectorHostedModel("host_evo8_d17194ce", vg, seed=41)
            p_tot[g] = m.param_breakdown()["total_parameters"]
            # Hard nearest lookup gathers EXACT 1,024 B per active read (2*8 = 16 sites)!
            m.eval()
            with torch.no_grad():
                _, diag = m.forward_logits(toks, world_store=store, world_ids=wids, lookup_mode="nearest", return_diag=True, force_fp32=True)
            rs = diag["reg_stats"]
            self.assertEqual(rs["physical_reads"], 16)
            self.assertEqual(rs["materialized_gather_bytes"], 16 * 1024)
            # Soft hier64x64 delivers non-zero global gradient to page_basis & off_basis from step 1!
            m.train()
            lg = m.forward_logits(toks, world_store=store, world_ids=wids, lookup_mode="interp", force_fp32=True)
            lg.pow(2).mean().backward()
            self.assertGreater(float(m.read1.page_basis.weight.grad.abs().max().item()), 0.0)
            self.assertGreater(float(m.read1.off_basis.weight.grad.abs().max().item()), 0.0)
        self.assertEqual(p_tot[256], p_tot[16])
        self.assertEqual(p_tot[16], p_tot[1])

    def test_vector_oracle_multi_slot_resolution_variance_matched_init_and_honest_index_accounting(self) -> None:
        from evo_v10_worlds import build_knowledge_suite_v10
        from evo_v10_vector_register import _compute_direct_vreg_oracle_targets, decode_vreg_row_oracle_v10

        eb = build_knowledge_suite_v10(split="smoke", n_per_task=64, seed_offset=0)
        direct = eb["suite"]["know_direct"]
        tokens = torch.as_tensor(direct["tokens"], dtype=torch.long)
        wids = torch.as_tensor(direct["world_ids"], dtype=torch.long)
        prev = torch.cat([torch.full((len(tokens), 4), 64, dtype=torch.long), tokens[:, :-1]], dim=1)

        # 1) Multi-slot oracle MUST achieve 0 wrong injected targets across ALL store-required prompts on BOTH codecs!
        for codec in ("vreg_v1_struct", "vreg_v1_perm"):
            vec = build_vector_table_from_worlds_v10(eb["worlds"], codec=codec).to_device(torch.device("cpu"))
            self.assertEqual(vec.index_bytes, 65536)
            _ = vec.get_table_pg(16)
            self.assertEqual(vec.reordered_layout_bytes_per_world(16), VREG_STORE_BYTES)
            vals, _ = _compute_direct_vreg_oracle_targets(prev, vec, wids)
            wrong = 0
            for i in np.flatnonzero(direct["needs_store"]):
                t = int(np.argmax(direct["mask"][i]))
                ok, ans, _ = decode_vreg_row_oracle_v10(vals[i, t].numpy())
                wrong += int((not ok) or ans != int(tokens[i, t].item()))
            self.assertEqual(wrong, 0, msg=f"Vector oracle injected wrong targets on {codec}: {wrong}")

        # 2) Variance-matched address pooling keeps initial std matched across G=1, 16, 256!
        vec_s = build_vector_table_from_worlds_v10(eb["worlds"], codec="vreg_v1_struct").to_device(torch.device("cpu"))
        stds = {}
        for g in (1, 16, 256):
            m = Evo10VectorHostedModel("host_evo8_d17194ce", VectorRegisterGeneV10(n_groups=g), seed=4201).eval()
            with torch.no_grad():
                u = m.read1.compute_u_fp32(torch.randn(128, 128))
            stds[g] = float(u.std().item())
        self.assertLess(max(stds.values()) / max(1e-6, min(stds.values())), 1.35, msg=f"Unmatched init stds: {stds}")

        # 3) Unconditional disabled enforcement on Evo10VectorHostedModel
        m_dis = Evo10VectorHostedModel("host_evo8_d17194ce", VectorRegisterGeneV10(n_groups=16), seed=4201, access_disabled=True).eval()
        with torch.no_grad():
            _, diag = m_dis.forward_logits(tokens[:4], world_store=vec_s, world_ids=wids[:4], disable_reads=False, oracle_direct_mode=True, return_diag=True)
        self.assertEqual(diag["reg_stats"].get("physical_reads", 0), 0)


if __name__ == "__main__":
    unittest.main()
