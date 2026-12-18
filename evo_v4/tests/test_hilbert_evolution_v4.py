"""Exhaustive CPU unit tests for HilbertDelta Evolution v4 (all Astra review items & freedoms)."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evo_v4_arena as arena
import evo_v4_genome as eg
import evolve_hilbert_v4 as evo
import watch_evo_v4 as watch


class EvolutionV4Tests(unittest.TestCase):
    def test_ordered_queries_all_layers_and_ticks(self):
        """Test L=1..4, ordered slots 0..L (including q1==q2), 1/2 ticks, and independent gradient paths."""
        x = torch.randint(0, 64, (2, 6))
        for L in (1, 2, 3, 4):
            for ticks in (1, 2):
                # Same-slot Q1==Q2 (explicit Q1 then Q2) AND separated slots (0, L)
                for q1, q2 in ((0, 0), (0, L), (L, L)):
                    g = eg.GenomeV4(
                        layers=L, units=384, n_queries=2, q1_slot=q1, q2_slot=q2,
                        query_op_1="hadamard_self", query_op_2="cubic_bind", think_ticks=ticks, write_slot=L,
                    )
                    net = eg.build_model_v4(g, 2201, "cpu")
                    seen = []
                    orig = net._apply_query_op

                    def track(op, q, p, _o=orig, _s=seen):
                        r = _o(op, q, p)
                        _s.append((op, r))
                        return r

                    net._apply_query_op = track
                    with torch.no_grad():
                        p = torch.rand(2, 256)
                        _, _, _, bind, _ = net._step(p, None, torch.randn_like(p), torch.zeros_like(p))
                    # Must have executed 2*ticks queries in strict Q1 -> Q2 order every tick!
                    self.assertEqual([op for op, _ in seen], ["hadamard_self", "cubic_bind"] * ticks)
                    # Final tick's mean must equal bind!
                    u1, u2 = seen[-2][1], seen[-1][1]
                    self.assertLess(float((bind - 0.5 * (u1 + u2)).abs().max()), 1e-6)

                    # Restore and verify BOTH query projections get nonzero independent gradients!
                    net._apply_query_op = orig
                    loss = F.cross_entropy(net.forward_logits(x).flatten(0, 1), x.flatten())
                    loss.backward()
                    self.assertGreater(float(net.q_projs[0].weight.grad.abs().sum()), 0.0)
                    self.assertGreater(float(net.q_projs[1].weight.grad.abs().sum()), 0.0)

    def test_canonical_dedup_and_zero_rng_shift(self):
        base = eg.GenomeV4()
        x = torch.arange(16).reshape(2, 8)
        m0 = eg.build_model_v4(base, 2201, "cpu")
        ref_l = m0.forward_logits(x)
        F.cross_entropy(ref_l.flatten(0, 1), x.flatten()).backward()
        ref_g = {k: p.grad.clone() for k, p in m0.named_parameters() if p.grad is not None}

        ckeys = set()
        for q2, w2, prof in product(eg.QUERY_OP_CHOICES, eg.WRITE_RULE_CHOICES[:5], ("uniform", "diamond", "bottleneck")):
            alt = replace(base, query_op_2=q2, write_rule_2=w2, width_profile=prof)
            ckeys.add(alt.canonical_key)
        self.assertEqual(len(ckeys), 1)
        # Spot check bit-identical logits & gradients on a dormant variant
        alt_m = eg.build_model_v4(replace(base, query_op_2="cubic_bind", write_rule_2="ortho_rot", width_profile="bottleneck"), 2201, "cpu")
        l_alt = alt_m.forward_logits(x)
        F.cross_entropy(l_alt.flatten(0, 1), x.flatten()).backward()
        self.assertTrue(torch.equal(l_alt.detach(), ref_l.detach()))
        for k, g0 in ref_g.items():
            self.assertTrue(torch.equal(dict(alt_m.named_parameters())[k].grad, g0))

    def test_identity_preserving_write_geometry_and_orthogonal_invariance(self):
        base = eg.build_model_v4(eg.GenomeV4(), 2201, "cpu")
        with torch.no_grad():
            p0 = torch.full((2, 256), 2.0)
            z = torch.zeros_like(p0)
            # 1. Zero update / closed gate for 64 idle steps -> EXACT 0.0 drift on delta_proj & ortho_rot!
            for rule in ("delta_proj", "ortho_rot"):
                pc = p0.clone()
                for _ in range(64):
                    pc, _ = base._apply_write_rule(rule, pc, z - 100.0, z, z, z)
                self.assertAlmostEqual(float(pc[0, 0]), 2.0, places=5, msg=f"Idle drift in {rule}")

            # 2. Orthogonal component invariance under _box_project
            k_dir = torch.zeros(1, 16); k_dir[0, 0] = 1.0
            orth_dir = torch.zeros(1, 16); orth_dir[0, 1] = 1.0
            p_t = 1.5 * k_dir + 1.2 * orth_dir
            p_next, _ = eg._box_project(p_t, 5.0 * k_dir, limit=2.999, group_dim=16)
            self.assertAlmostEqual(float((p_next * orth_dir).sum()), 1.2, places=5)
            self.assertLessEqual(float(p_next.abs().max()), 2.9991)

        # 3. Near-boundary finite gradients
        p_near = torch.full((2, 16), 2.95, requires_grad=True)
        d_in = torch.full((2, 16), 0.5, requires_grad=True)
        out, _ = eg._box_project(p_near, d_in, limit=2.999, group_dim=16)
        out.sum().backward()
        self.assertTrue(torch.isfinite(p_near.grad).all() and torch.isfinite(d_in.grad).all())

    def test_active_only_gain_tiles_and_pair_modes(self):
        x = torch.randint(0, 64, (2, 8))
        for nv, vd in ((1, 256), (2, 128), (4, 128), (2, 256)):
            for sf in (0.25, 0.50, 0.75):
                for pm in ("half_roll", "matched_sf"):
                    g = eg.GenomeV4(n_vectors=nv, vec_dim=vd, slow_frac=sf, pair_mode=pm, write_gain="tile")
                    net = eg.build_model_v4(g, 2201, "cpu")
                    loss = F.cross_entropy(net.forward_logits(x).flatten(0, 1), x.flatten())
                    loss.backward()
                    grads = net.evo_gain.weight.grad.abs().sum(dim=-1)
                    self.assertEqual(len(grads), net.n_gain_tiles)
                    self.assertTrue((grads > 0).all(), f"Dead gain tile on {g}")

    def test_all_12_founders_and_new_freedoms_causality(self):
        x = torch.randint(0, 64, (4, 10))
        other = x.clone()
        other[:, 5:] = (other[:, 5:] + 1) % 64
        for idx, g in enumerate(eg.FOUNDERS_V4):
            net = eg.build_model_v4(g, 100 + idx, "cpu")
            logits, diag = net.forward_logits(x, return_diag=True)
            loss = F.cross_entropy(logits.flatten(0, 1), x.flatten())
            loss.backward()
            self.assertLessEqual(float(diag["max_abs_psi"].detach()), 3.005)
            with torch.no_grad():
                leak = float((net.forward_logits(x)[:, :6] - net.forward_logits(other)[:, :6]).abs().max())
            self.assertEqual(leak, 0.0, f"Causality leak on Founder {idx}")

        # Worst-case largest legal GenomeV4 must ALWAYS stay strictly below MAX_PARAMS_SAFETY!
        max_g = eg.GenomeV4(
            n_vectors=4, vec_dim=256, mix_mode="dense", vector_coupling="all_to_all_gate",
            stash_mode="gated_frac", d_read=160, layers=4, units=640, interaction="psimul",
            writer_in="hidden", n_queries=2, q1_slot=1, q2_slot=3, surprise_input="signed",
            write_slot=2, write_commit="immediate", writer_mode="dual_parallel", write_gain="tile",
        )
        max_net = eg.build_model_v4(max_g, 999, "cpu")
        self.assertLessEqual(sum(p.numel() for p in max_net.parameters()), eg.MAX_PARAMS_SAFETY)

    def test_arena_v4_shortcuts_and_shared_stream_cache(self):
        # Balanced opcode first-slot marginals across TRAIN / DEV / TEST
        for pairs in (arena.TRAIN_OP_PAIRS, arena.DEV_OP_PAIRS, arena.TEST_OP_PAIRS):
            self.assertEqual(sorted({a for a, _ in pairs}), [0, 1, 2, 3, 4, 5])
        self.assertTrue(set(arena.TRAIN_OP_PAIRS).isdisjoint(arena.DEV_OP_PAIRS))
        self.assertTrue(set(arena.TRAIN_OP_PAIRS).isdisjoint(arena.TEST_OP_PAIRS))

        dev = arena.build_eval_suite_v4(final=False, n_per_task=128)
        self.assertLess(dev["timeseries_v4"]["shortcut_acc"], 0.12)
        self.assertEqual(dev["prog_exec_v4"]["shortcut_acc"], 0.0)
        # Task switch v4 must NOT be locked to only 4 fixed positions!
        self.assertGreater(len(np.flatnonzero(dev["task_switch_v4"]["mask"].any(axis=0))), 10)
        # Stress tasks must be strictly diagnostic_only!
        for k in ("scope_stress", "path_stress", "regime_stress", "legacy_timeseries"):
            self.assertTrue(dev[k]["diagnostic_only"])

        # Shared read-only stream cache determinism
        with tempfile.TemporaryDirectory() as d:
            arr1, h1, p1 = arena.build_or_load_stream(Path(d), seed=2201, steps=8, batch_size=64, arena_mix="v4_extended")
            arr2, h2, p2 = arena.build_or_load_stream(Path(d), seed=2201, steps=8, batch_size=64, arena_mix="v4_extended")
            self.assertEqual(h1, h2)
            self.assertEqual(p1, p2)
            self.assertTrue(np.array_equal(arr1, arr2))
            del arr1, arr2

    def test_controller_dedup_provisional_separation_and_resume(self):
        calls = []

        seen_streams = {}

        def fake_dispatch(root, tag, jobs, n_gpus, workers_per_gpu=1, streams_per_worker=1, cpu=False):
            seen_streams[tag] = streams_per_worker
            for j in jobs:
                calls.append(j)
                g = eg.GenomeV4(**j["genome"])
                if j.get("retime_only"):
                    row = {
                        "id": g.canonical_key, "genome": g.__dict__, "canonical_spec": g.canonical_spec(),
                        "seed": j["seed"], "steps": j["steps"], "device": "cpu", "gpu_slot": "0",
                        "parameters": 360_000, "total_state_floats": g.total_state_floats,
                        "seconds": 0.1, "tokens_per_second": 210_000.0, "peak_train_bytes": 0, "stable": True, "final": True,
                    }
                    evo.write_json(Path(j["path"]), row)
                    continue
                r_s = 0.72 if g.stash_mode == "lagged_ref" else 0.56
                m_s = 0.75 if g.stash_mode == "gated_clipboard" else 0.56
                a_s = 0.78 if g.surprise_input == "signed" else 0.56
                metrics = {}
                for k, ax in (
                    ("bool_switch", "reasoning"), ("bool_majority", "reasoning"), ("bool_xor", "reasoning"),
                    ("prog_exec_v4", "reasoning"), ("timeseries_v4", "reasoning"), ("path", "reasoning"),
                    ("brackets_v4", "memory"), ("repeat_stab", "memory"), ("task_switch_v4", "memory"), ("scope", "memory"),
                    ("rule_change_v4", "adaptability"), ("contradiction", "adaptability"), ("entity_reassign", "adaptability"), ("regime", "adaptability"),
                    ("legacy_timeseries", "diagnostic"),
                ):
                    val = r_s if ax == "reasoning" else (m_s if ax == "memory" else (a_s if ax == "adaptability" else 0.60))
                    metrics[k] = {"axis": ax, "diagnostic_only": (ax == "diagnostic"), "accuracy": val, "raw64_accuracy": val * 0.95, "bpt": 0.9}
                axes = arena.score_axes_v4(metrics, arena_mix="v4_extended")
                row = {
                    **j, "id": g.canonical_key, "canonical_spec": g.canonical_spec(),
                    "arena_version": arena.ARENA_VERSION, "stable": True, "metrics": metrics, "axes": axes,
                    "raw_overall": axes["overall"], "parameters": 380_000, "main_state_dim": g.main_state_dim,
                    "total_state_floats": g.total_state_floats, "layer_widths": list(eg.compute_layer_widths(g.layers, g.units, g.width_profile)),
                    "tokens_per_second": 200_000.0, "prefix_leak": 0.0, "gradient_error": 0.0,
                    "telemetry": {"max_abs_psi": 2.4, "pre_clamp_exceedances": 0.0, "saturation_frac": 0.01, "bank_update_rms": [0.1]},
                    "max_abs_psi": 2.4, "device": "cpu", "stream_hash": f"h_{j['seed']}_{j['steps']}",
                }
                evo.write_json(Path(j["path"]), row)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(evo, "dispatch_workers", fake_dispatch),
            patch.object(
                sys, "argv",
                [
                    "evolve_hilbert_v4.py", "--out", d, "--gpus", "4", "--streams", "8", "--population", "10", "--elite", "7",
                    "--generations", "2", "--steps", "16", "--batch-size", "32", "--seeds", "2201", "2202", "--confirm", "2301",
                ],
            ),
        ):
            evo.main()
            self.assertEqual(seen_streams.get("gen0"), 8)
            self.assertEqual(seen_streams.get("retime"), 1)
            self.assertTrue((Path(d) / "confirmed.json").exists())
            self.assertTrue((Path(d) / "retimed_finalists.json").exists())
            self.assertTrue((Path(d) / "LIVE_REPORT.md").exists())
            # Exact resume executes 0 jobs!
            calls.clear()
            evo.main()
            self.assertEqual(calls, [])

            # Test --allow-worker-upgrade allows worker hash bump while rejecting genome hash bump
            cfg_path = Path(d) / "config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["source"]["evo_v4_worker.py"] = "old_worker_hash"
            cfg_path.write_text(json.dumps(cfg))
            with patch.object(
                sys, "argv",
                [
                    "evolve_hilbert_v4.py", "--out", d, "--gpus", "4", "--streams", "12", "--allow-worker-upgrade",
                    "--population", "10", "--elite", "7", "--generations", "2", "--steps", "16", "--batch-size", "32",
                    "--seeds", "2201", "2202", "--confirm", "2301",
                ],
            ):
                calls.clear()
                evo.main()
                self.assertEqual(calls, [])
            cfg = json.loads(cfg_path.read_text())
            self.assertTrue(cfg.get("worker_upgraded"))
            cfg["source"]["evo_v4_genome.py"] = "tampered_genome_hash"
            cfg_path.write_text(json.dumps(cfg))
            with patch.object(
                sys, "argv",
                [
                    "evolve_hilbert_v4.py", "--out", d, "--gpus", "4", "--streams", "12", "--allow-worker-upgrade",
                    "--population", "10", "--elite", "7", "--generations", "2", "--steps", "16", "--batch-size", "32",
                    "--seeds", "2201", "2202", "--confirm", "2301",
                ],
            ):
                with self.assertRaises(SystemExit):
                    evo.main()

            # Inject a 1-seed provisional file and confirm watch_evo_v4 separates it from complete seeds!
            sel = Path(d) / "selection"
            sample = json.loads(next(sel.glob("*.json")).read_text())
            sample["id"] = "PROVISIONAL_FAKE_ID"
            sample["seed"] = 2201
            (sel / "PROVISIONAL_FAKE_ID_2201.json").write_text(json.dumps(sample))
            rep, meta = watch.load_live_summary_v4(Path(d), top_k=10)
            self.assertEqual(meta["n_provisional"], 1)
            self.assertIn("Provisional In-Flight Rows", rep)


if __name__ == "__main__":
    unittest.main()
