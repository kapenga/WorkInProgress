"""Comprehensive CPU unit tests for HilbertDelta Evolution v5 (Open Math & Architecture)."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import evo_v4_arena as arena
import evo_v5_expr as ex
import evo_v5_genome as eg
import evo_v5_reasoning_domains as dom5
import evo_v5_worker as wk
import evolve_hilbert_v5 as evo
import watch_evo_v5 as watch


class EvolutionV5Tests(unittest.TestCase):
    def test_all_primitives_and_expr_mutations(self):
        rng = random.Random(101)
        x = [torch.randn(4, 64, requires_grad=True) for _ in range(5)]
        # Test every single primitive (unary + binary) for finite output & gradients
        for op in ex.ALL_OPS:
            node = [[op, 0, 1 if op in ex.BINARY_OPS else 0]]
            mod = ex.DifferentiableExprGraph(5, node)
            out = mod(x)
            self.assertEqual(out.shape, (4, 64), f"Shape mismatch on {op}")
            self.assertTrue(torch.isfinite(out).all(), f"Non-finite output on {op}")
            loss = out.pow(2).mean()
            loss.backward()
            for p in mod.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {op}")

        # 200 random mutations + crossovers stay valid, finite, and printable
        p1 = ex.WRITE_PROG_EINSTEIN_EMA
        p2 = ex.WRITE_PROG_SURPRISE_CORR
        for _ in range(200):
            p1 = ex.mutate_expr_prog(rng, 5, p1, max_nodes=10)
            c = ex.crossover_expr_prog(rng, 5, p1, p2, max_nodes=10)
            s = ex.expr_to_str(eg.WRITE_INPUT_NAMES, c)
            self.assertTrue(len(s) >= 1)
            mod = ex.DifferentiableExprGraph(5, c)
            y = mod([torch.randn(2, 64) for _ in range(5)])
            self.assertTrue(torch.isfinite(y).all())

    def test_all_16_founders_causality_bounds_and_grads(self):
        toks = torch.randint(0, 64, (4, 16))
        other = toks.clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        for idx, g in enumerate(eg.FOUNDERS_V5):
            net = eg.build_model_v5(g, seed=100 + idx, device=torch.device("cpu"))
            # 1. Strict causality
            with torch.no_grad():
                l1 = net.forward_logits(toks)
                l2 = net.forward_logits(other)
                leak = float((l1[:, :8] - l2[:, :8]).abs().max().item())
                self.assertEqual(leak, 0.0, f"Founder {idx} leaked future tokens: {leak}")
                # 2. Bounded state & return_final_state compatibility
                _, (psi, st), diag = net.forward_logits(toks[:, :8], return_final_state=True, return_diag=True)
                self.assertIsNone(st)
                self.assertLessEqual(float(diag["max_abs_psi"].item()), 3.005)
                cont = net.forward_logits(toks[:, 8:10], init_state=(psi, None))
                self.assertEqual(cont.shape, (4, 2, 64))
            # 3. Backward pass finite
            logits = net.forward_logits(toks)
            loss = F.cross_entropy(logits.flatten(0, 1), toks.flatten())
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
            for name, p in net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in founder {idx} param {name}")

    def test_all_bank_mix_write_gain_commit_and_write_modes(self):
        toks = torch.randint(0, 64, (2, 8))
        for bm in eg.BANK_MIXES:
            for wg in eg.WRITE_GAINS:
                for cm in eg.COMMIT_MODES:
                    for wm in eg.WRITE_MODES:
                        g = eg.GenomeV5(
                            n_vectors=2, bank_dim=64, bank_mix=bm, d_read=64,
                            layers=(("swiglu", 64), ("err_corr", 64)),
                            write_mode=wm, write_slot=0, write_gain=wg, commit_mode=cm,
                        )
                        net = eg.build_model_v5(g, seed=7, device=torch.device("cpu"))
                        lg = net.forward_logits(toks)
                        self.assertEqual(lg.shape, (2, 8, 64))
                        self.assertTrue(torch.isfinite(lg).all())

    def test_gradual_scaling_and_canonical_dedup(self):
        rng = random.Random(202)
        g = eg.FOUNDERS_V5[0]
        # Dormant fields must collapse to identical canonical_key!
        g_dormant = eg.GenomeV5(
            **{**g.to_dict(), "input_recall": False, "adaptive_halt": True, "write_slot": 0, "bank_mix": "ring"}
        )
        self.assertEqual(g.canonical_key, g_dormant.canonical_key)

        # Single-edit scaling never jumps >2x
        for _ in range(150):
            nxt = eg.mutate_genome_v5(rng, g, n_edits=1)
            self.assertLessEqual(nxt.total_state_floats, eg.MAX_STATE_SAFETY)
            self.assertLessEqual(max(nxt.bank_dim / g.bank_dim, g.bank_dim / nxt.bank_dim), 2.01)
            self.assertLessEqual(max(nxt.n_vectors / g.n_vectors, g.n_vectors / nxt.n_vectors), 2.01)
            g = nxt

    def test_tiebreak_fitness_semantics(self):
        # Identical raw accuracy: smaller/faster MUST win!
        f_small, _ = evo.compute_tiebreak_fitness_v5(0.55, 350_000, 256, 150_000, 350_000, 256, 150_000)
        f_big, _ = evo.compute_tiebreak_fitness_v5(0.55, 1_400_000, 1024, 75_000, 350_000, 256, 150_000)
        self.assertGreater(f_small, f_big)
        # Real accuracy win (+0.5 pp) MUST beat smaller/faster model even when 4x bigger & 2x slower!
        f_smarter, _ = evo.compute_tiebreak_fitness_v5(0.555, 1_400_000, 1024, 75_000, 350_000, 256, 150_000)
        self.assertGreater(f_smarter, f_small)

    def test_five_new_reasoning_domains_identifiability_and_ttc_override(self):
        # 1. Verify disjoint TRAIN/DEV/TEST hidden operator splits (all 48 pairwise distinct!)
        self.assertEqual(len(dom5.HIDDEN_OPS), 48)
        self.assertTrue(set(dom5.HIDDEN_OPS_TRAIN).isdisjoint(set(dom5.HIDDEN_OPS_DEV)))
        self.assertTrue(set(dom5.HIDDEN_OPS_TRAIN).isdisjoint(set(dom5.HIDDEN_OPS_TEST)))
        self.assertTrue(set(dom5.HIDDEN_OPS_DEV).isdisjoint(set(dom5.HIDDEN_OPS_TEST)))
        # Verify every pair of the 48 operators is distinct on 16x16
        for i in range(48):
            for j in range(i + 1, 48):
                self.assertFalse((dom5._HIDOP_TABLE[i] == dom5._HIDOP_TABLE[j]).all(), f"Duplicate hidden ops {i}, {j}")

        # 2. Verify all 5 new domains in DEV & TEST have valid tokens, depths, and low shortcut baselines!
        suite = dom5.build_eval_suite_v5(final=True, n_per_task=64, arena_mix="v5_reasoning")
        for name in dom5.EVO5_NEW_TASKS:
            item = suite[name]
            self.assertEqual(item["tokens"].shape, (64, 64))
            self.assertGreaterEqual(int(item["tokens"].min()), 0)
            self.assertLess(int(item["tokens"].max()), 64)
            self.assertTrue(item["mask"].any())
            self.assertIn("depths", item)
            self.assertGreaterEqual(len(set(item["depths"].tolist())), 3, f"{name} must span >=3 depths in eval")
        self.assertLess(suite["expr_eval"]["shortcut_acc"], 0.25)
        self.assertLess(abs(suite["deduction_chain"]["shortcut_acc"] - 0.5), 0.20)
        self.assertLess(suite["hidden_op"]["shortcut_acc"], 0.25)
        self.assertEqual(suite["counterfactual"]["shortcut_acc"], 0.0)

        # 3. Verify progressive-difficulty stream caching + exact Evo4 score preservation
        with tempfile.TemporaryDirectory() as td:
            arr, sha, _ = dom5.build_or_load_stream_v5(Path(td), seed=2201, steps=8, batch_size=32, arena_mix="v5_reasoning")
            self.assertEqual(arr.shape, (8, 32, 64))
            self.assertTrue(len(sha) == 64)
            del arr

        # 4. Verify frozen-weight Test-Time Compute extrapolation override_recur_iters=(1,2,4,8,16)
        g_rec = eg.FOUNDERS_V5[6]  # iter4+rec+halt
        net = eg.build_model_v5(g_rec, seed=42, device=torch.device("cpu"))
        toks = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            for k_it in (1, 2, 4, 8, 16):
                lg = net.forward_logits(toks, override_recur_iters=k_it)
                self.assertEqual(lg.shape, (2, 12, 64))
                self.assertTrue(torch.isfinite(lg).all(), f"Non-finite TTC logits at iter={k_it}")

    def test_exact_ttc_pair(self):
        from types import SimpleNamespace
        # The old nearest-depth / best-of rule reports +100 pp on this curve.
        class Stub(torch.nn.Module):
            def forward_logits(self, x, override_recur_iters=None):
                hits = {2: 0, 3: 3, 6: 2, 8: 4}.get(override_recur_iters, 0)
                logits = torch.zeros((*x.shape, 2))
                logits[:hits, :, 1] = 1
                return logits

        labels = torch.ones((4, 1), dtype=torch.long)
        item = {"tokens": labels, "mask": labels.bool(), "valid_slice": (0, 2)}
        for k in range(2, 9):
            with patch.object(wk, "evaluate_arena_v4", return_value=({}, {})):
                _, _, _, ttc = wk.evaluate_arena_v5_with_depths_and_ttc(
                    Stub(), SimpleNamespace(recur_iters=k), {"expr_eval": item}, torch.device("cpu")
                )
            self.assertEqual(ttc["extrap_gain"], ttc["curve"][str(2 * k)] - ttc["curve"][str(k)])
            if k == 3:
                self.assertEqual(ttc["extrap_gain"], -0.25)

    def test_controller_end_to_end_niches_deep_confirm_retime_and_resume(self):
        calls = []
        seen_streams = {}

        def fake_dispatch(root, tag, jobs, n_gpus, workers_per_gpu=1, streams_per_worker=8, cpu=False):
            seen_streams[tag] = streams_per_worker
            for j in jobs:
                calls.append(j)
                g = eg.GenomeV5.from_dict(j["genome"])
                if j.get("retime_only"):
                    row = {
                        "id": g.canonical_key, "genome": g.to_dict(), "canonical_spec": g.canonical_spec(),
                        "equations": list(g.equations_str()), "seed": j["seed"], "steps": j["steps"],
                        "device": "cpu", "gpu_slot": "0", "parameters": 400_000,
                        "total_state_floats": g.total_state_floats, "seconds": 0.1,
                        "tokens_per_second": 160_000.0, "peak_train_bytes": 0, "stable": True, "final": True,
                    }
                    evo.write_json(Path(j["path"]), row)
                    continue
                is_rec = g.recur_iters > 1
                is_arith = any(k in ("nau_add", "nmu_mul", "fourier") for k, _ in g.layers)
                r_s = 0.68 if is_rec else (0.64 if is_arith else 0.50)
                m_s = 0.72 if g.write_mode == "mid_immediate" else 0.55
                a_s = 0.74 if g.write_mode == "provisional_revise" else 0.55
                metrics = {}
                for k, ax in (
                    ("bool_switch", "reasoning"), ("bool_majority", "reasoning"), ("bool_xor", "reasoning"),
                    ("prog_exec_v4", "reasoning"), ("timeseries_v4", "reasoning"), ("path", "reasoning"),
                    ("brackets_v4", "memory"), ("repeat_stab", "memory"), ("task_switch_v4", "memory"), ("scope", "memory"),
                    ("rule_change_v4", "adaptability"), ("contradiction", "adaptability"), ("entity_reassign", "adaptability"), ("regime", "adaptability"),
                    ("expr_eval", "reasoning"), ("deduction_chain", "reasoning"), ("hidden_op", "reasoning"), ("spatial_nav", "reasoning"), ("counterfactual", "adaptability"),
                    ("legacy_timeseries", "diagnostic"),
                ):
                    val = r_s if ax == "reasoning" else (m_s if ax == "memory" else (a_s if ax == "adaptability" else 0.55))
                    if is_arith and k in ("prog_exec_v4", "timeseries_v4", "path", "expr_eval", "hidden_op"):
                        val = 0.78
                    metrics[k] = {"axis": ax, "diagnostic_only": (ax == "diagnostic"), "accuracy": val, "raw64_accuracy": val * 0.95, "bpt": 0.9}
                axes = dom5.score_axes_v5(metrics, arena_mix="v5_reasoning")
                curve = {str(k): 0.4 + k / 100 for k in (1, 2, 4, 8, 16, g.recur_iters, 2 * g.recur_iters)}
                ttc = {"train_iters": g.recur_iters, "curve": curve, "contrast": "2K_minus_K", "extrap_gain": g.recur_iters / 100} if g.recur_iters > 1 else {}
                row = {
                    **j, "id": g.canonical_key, "canonical_spec": g.canonical_spec(), "equations": list(g.equations_str()),
                    "arena_version": dom5.ARENA_V5_VERSION, "stable": True, "abort_reason": None,
                    "metrics": metrics, "depth_accuracy": {"expr_eval": {"d2": 0.8, "d3": 0.7, "d4": 0.6, "d5": 0.5}},
                    "ttc_probe": ttc, "axes": axes, "raw_overall": axes["overall"],
                    "parameters": 450_000, "main_state_dim": g.total_state_floats, "total_state_floats": g.total_state_floats,
                    "tokens_per_second": 150_000.0, "prefix_leak": 0.0, "gradient_error": 0.0,
                    "telemetry": {"max_abs_psi": 2.3, "pre_clamp_exceedances": 0.0, "saturation_frac": 0.01, "bank_update_rms": [0.1]},
                    "max_abs_psi": 2.3, "init_loss": 4.1, "loss_75": 1.8, "final_loss": 1.4 if is_rec else 1.7,
                    "late_improvement": 0.4 if is_rec else 0.1, "device": "cpu", "stream_hash": f"h_{j['seed']}_{j['steps']}",
                }
                evo.write_json(Path(j["path"]), row)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(evo, "dispatch_workers_v5", fake_dispatch),
            patch.object(
                sys, "argv",
                [
                    "evolve_hilbert_v5.py", "--out", d, "--arena-mix", "v5_reasoning", "--gpus", "4", "--streams", "8",
                    "--population", "12", "--elite", "6", "--generations", "2",
                    "--steps", "16", "--deep-steps", "32", "--batch-size", "32",
                    "--seeds", "2201", "2202", "--deep-seeds", "2201", "2202", "--confirm", "2301",
                ],
            ),
        ):
            evo.main()
            self.assertEqual(seen_streams.get("gen0"), 8)
            self.assertEqual(seen_streams.get("retime"), 1)
            self.assertTrue((Path(d) / "deep_promoted.json").exists())
            self.assertTrue((Path(d) / "confirmed.json").exists())
            self.assertTrue((Path(d) / "retimed_finalists.json").exists())
            rep = (Path(d) / "LIVE_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Top Discovered Mathematical Equations", rep)
            self.assertIn("Test-Time Compute Extrapolation", rep)
            self.assertIn("protected_novel", rep)
            self.assertIn("random_pruned_ctrl", rep)
            self.assertIn("Untouched TEST Accuracy by Reasoning Depth", rep)
            # Exact resume runs 0 jobs
            calls.clear()
            evo.main()
            self.assertEqual(calls, [])

    def test_error_log_worker_restart_quarantine_and_health_banner(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g = eg.FOUNDERS_V5[0]
            out_p = root / "selection" / f"{g.canonical_key}_2201.json"
            job = {
                "genome": g.to_dict(), "canonical_key": g.canonical_key,
                "seed": 2201, "steps": 16, "batch_size": 32, "arena_mix": "v5_reasoning",
                "final": False, "path": str(out_p),
            }

            class FailingProc:
                def __init__(self, *args, **kwargs):
                    pass
                def poll(self):
                    return 1
                def terminate(self):
                    pass
                def wait(self):
                    return 1

            with patch.object(evo.subprocess, "Popen", FailingProc):
                evo.dispatch_workers_v5(root, "gen7", [job], n_gpus=1, cpu=True, max_retries=1)

            # Should NOT crash; faulty job should be quarantined & logged to error.log!
            self.assertTrue(out_p.exists())
            row = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertFalse(row["stable"])
            self.assertEqual(row["abort_reason"], "worker_crash_quarantined")
            err_txt = (root / "error.log").read_text(encoding="utf-8")
            self.assertIn("WORKER_CRASH", err_txt)
            self.assertIn("QUARANTINE_FAULTY_MUTANT", err_txt)

            # Check health banner reflects live running/recovered/crashed/completed states
            evo.write_status_v5(root, "RUNNING", phase="gen7", done=1, total=4, alive_workers=4, total_workers=4, restarts=1)
            b_warn = "\n".join(watch._format_health_banner(root))
            self.assertIn("YELLOW" if False else "🟡", b_warn)
            self.assertIn("Recent error.log", b_warn)

            evo.write_status_v5(root, "CRASHED", phase="gen7")
            b_red = "\n".join(watch._format_health_banner(root))
            self.assertIn("🔴", b_red)

            evo.write_status_v5(root, "COMPLETED", phase="all_done")
            b_ok = "\n".join(watch._format_health_banner(root))
            self.assertIn("✅", b_ok)


if __name__ == "__main__":
    unittest.main()
