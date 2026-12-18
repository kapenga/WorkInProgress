"""Exhaustive CPU unit tests for HilbertDelta Evolution v3 (Open-Topology EvoArch, Metabolic Cost, 7-Species, Deep Promotion, 4xH200 Resume)."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evo_v2_arena as arena
import evo_v3_genome as eg
import evolve_hilbert_v3 as evo


class EvolutionV3Tests(unittest.TestCase):
    def test_all_founders_and_wild_topologies(self):
        toks = torch.randint(0, arena.VOCAB_SIZE, (2, 12))
        other = toks.clone()
        other[:, 5:] = (other[:, 5:] + 1) % arena.VOCAB_SIZE
        rng = random.Random(2026)

        cands = list(eg.FOUNDERS_V3) + [eg.random_genome_v3(rng) for _ in range(10)]
        for idx, g in enumerate(cands):
            g.validate()
            net = eg.build_model_v3(g, seed=300 + idx, device="cpu")
            logits, mpsi = net.forward_logits(toks, return_max_psi=True)
            loss = F.cross_entropy(logits.flatten(0, 1), toks.flatten())
            loss.backward()
            params = [p for p in net.parameters() if p.grad is not None]
            self.assertGreater(len(params), 0)
            self.assertLessEqual(sum(p.numel() for p in params), eg.MAX_PARAMS_SAFETY)
            self.assertLessEqual(float(mpsi.item()), 3.005)
            with torch.no_grad():
                leak = float((net.forward_logits(toks)[:, :6] - net.forward_logits(other)[:, :6]).abs().max().item())
            self.assertEqual(leak, 0.0)

    def test_width_profiles(self):
        fw = eg.compute_layer_widths(3, 384, "front_heavy")
        bw = eg.compute_layer_widths(3, 384, "back_heavy")
        dm = eg.compute_layer_widths(3, 384, "diamond")
        bt = eg.compute_layer_widths(3, 384, "bottleneck")
        self.assertGreater(fw[0], fw[-1])
        self.assertGreater(bw[-1], bw[0])
        self.assertGreater(dm[1], dm[0])
        self.assertLess(bt[1], bt[0])

    def test_metabolic_cost_formula(self):
        # Baseline reference -> 0 penalty
        fit0, pen0 = evo.compute_metabolic_fitness(0.60, 350_000, 256, 200_000, 350_000, 256, 200_000)
        self.assertAlmostEqual(pen0, 0.0, places=6)
        self.assertAlmostEqual(fit0, 0.60, places=6)

        # 2x params + 2x state + 0.5x speed -> exact +0.015 + 0.015 + 0.025 = +0.055 penalty!
        fit_big, pen_big = evo.compute_metabolic_fitness(0.66, 700_000, 512, 100_000, 350_000, 256, 200_000)
        self.assertAlmostEqual(pen_big, 0.055, places=6)
        self.assertAlmostEqual(fit_big, 0.605, places=6)  # +6 pp raw gain beats +5.5 pp cost!

        # Tiny ultra-fast dumb model capped at -0.025 bonus (cannot hijack fitness!)
        fit_tiny, pen_tiny = evo.compute_metabolic_fitness(0.25, 10_000, 128, 2_000_000, 350_000, 256, 200_000)
        self.assertAlmostEqual(pen_tiny, -0.025, places=6)
        self.assertAlmostEqual(fit_tiny, 0.275, places=6)

    def test_seven_species_archive_and_novelty(self):
        def mk(g, r, m, a, params, tps):
            raw = (r + m + a) / 3.0
            fit, pen = evo.compute_metabolic_fitness(raw, params, g.total_state_floats, tps, 357_506, 256, 200_000)
            return {
                "genome": g.__dict__,
                "id": g.key,
                "stable": True,
                "fitness": fit,
                "metabolic_penalty": pen,
                "raw_overall": raw,
                "worst_seed": fit,
                "axes": {"bool_mean": r, "reasoning": r, "memory": m, "adaptability": a, "overall": raw},
                "parameters": params,
                "main_state_dim": g.main_state_dim,
                "total_state_floats": g.total_state_floats,
                "layer_widths": [192, 192],
                "tokens_per_second": tps,
                "max_abs_psi": 2.4,
                "task_accuracy": {},
            }

        g_base = eg.FOUNDERS_V3[0]       # generalist winner (balanced)
        g_heavy = eg.FOUNDERS_V3[8]      # raw_iq winner (heavy 2x256 + think_ticks=2 -> penalized in fitness, wins raw_iq!)
        g_reas = eg.FOUNDERS_V3[7]       # reasoning winner
        g_mem = eg.FOUNDERS_V3[4]        # memory winner (gated_clipboard)
        g_adapt = eg.FOUNDERS_V3[5]      # adaptability winner (shadow_undo)
        g_fast = eg.FOUNDERS_V3[1]       # speed winner (competent 1x128)
        g_novel = eg.FOUNDERS_V3[9]      # distant radical explorer

        cands = [
            mk(g_base, 0.70, 0.70, 0.70, 357_506, 200_000),
            mk(g_heavy, 0.74, 0.74, 0.74, 870_000, 110_000),  # raw=0.74 > 0.70, but heavy metabolic cost!
            mk(g_reas, 0.85, 0.60, 0.60, 480_000, 175_000),
            mk(g_mem, 0.60, 0.86, 0.60, 407_000, 185_000),
            mk(g_adapt, 0.60, 0.60, 0.87, 432_000, 180_000),
            mk(g_fast, 0.66, 0.66, 0.66, 147_000, 380_000),   # 0.66 >= 0.88 * 0.74 = 0.6512!
            mk(g_novel, 0.67, 0.67, 0.67, 364_000, 190_000),
        ]
        archive = evo.update_species_archive({}, cands)
        self.assertEqual(set(archive.keys()), set(evo.SPECIES_NICHES))
        self.assertEqual(archive["generalist"]["id"], g_base.key)
        self.assertEqual(archive["raw_iq"]["id"], g_heavy.key)
        self.assertEqual(archive["reasoning"]["id"], g_reas.key)
        self.assertEqual(archive["memory"]["id"], g_mem.key)
        self.assertEqual(archive["adaptability"]["id"], g_adapt.key)
        self.assertEqual(archive["speed"]["id"], g_fast.key)
        self.assertGreaterEqual(eg.genome_distance(g_base, eg.GenomeV3(**archive["novelty"]["genome"])), 4)

        elites = evo.select_elites(cands, archive, n_elite=7)
        self.assertEqual(len(elites), 7)

    def test_controller_deep_promotion_resume_and_4gpu(self):
        calls = []

        def fake_dispatch(root, tag, jobs, n_gpus, workers_per_gpu=1, cpu=False):
            for j in jobs:
                calls.append(j)
                g = eg.GenomeV3(**j["genome"])
                r_sc = 0.72 if g.n_queries == 2 else 0.58
                m_sc = 0.76 if g.stash_mode == "gated_clipboard" else 0.58
                a_sc = 0.78 if g.stash_mode == "shadow_undo" else 0.58
                metrics = {}
                for k in arena.AXES["reasoning"]:
                    metrics[k] = {"axis": "reasoning", "accuracy": r_sc}
                for k in arena.AXES["memory"]:
                    metrics[k] = {"axis": "memory", "accuracy": m_sc}
                for k in arena.AXES["adaptability"]:
                    metrics[k] = {"axis": "adaptability", "accuracy": a_sc}
                axes = arena.score_axes(metrics)
                row = {
                    **j,
                    "id": g.key,
                    "stable": True,
                    "metrics": metrics,
                    "axes": axes,
                    "raw_overall": axes["overall"],
                    "parameters": 360_000 if g.n_vectors == 1 else 520_000,
                    "main_state_dim": g.main_state_dim,
                    "total_state_floats": g.total_state_floats,
                    "layer_widths": eg.compute_layer_widths(g.layers, g.units, g.width_profile),
                    "tokens_per_second": 320_000.0 if g.layers == 1 else 200_000.0,
                    "prefix_leak": 0.0,
                    "gradient_error": 0.0,
                    "max_abs_psi": 2.5,
                    "stream_hash": f"h_{j['seed']}_{j['steps']}",
                }
                evo.write_json(Path(j["path"]), row)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(evo, "dispatch_workers", fake_dispatch),
            patch.object(
                sys,
                "argv",
                [
                    "evolve_hilbert_v3.py",
                    "--out", d,
                    "--gpus", "4",
                    "--population", "10",
                    "--elite", "7",
                    "--generations", "2",
                    "--steps", "20",
                    "--deep-steps", "40",
                    "--seeds", "2201",
                    "--confirm", "2301",
                ],
            ),
        ):
            evo.main()
            self.assertTrue((Path(d) / "deep_promoted.json").exists())
            self.assertTrue((Path(d) / "confirmed.json").exists())
            self.assertTrue((Path(d) / "species_archive_deep.json").exists())
            # Exact resume executes 0 jobs!
            calls.clear()
            evo.main()
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
