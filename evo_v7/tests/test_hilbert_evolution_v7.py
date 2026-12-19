"""Unit & end-to-end tests for Evo7 — Neural Genesis v2 (Zero-Template Temporal Computational Graphs)."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evo_v7_genesis import (  # noqa: E402
    ALL_OPS_V7,
    BINARY_OPS_V7,
    INIT_MODES_V7,
    MAX_STATE_V7,
    EdgeGene,
    GenesisGraphV7,
    NodeGene,
    analyze_anatomy_v7,
    build_model_v7,
    crossover_genesis_v7,
    graph_diagram_v7,
    mutate_genesis_v7,
    partition_graph_v7,
    sample_random_genesis_v7,
)
from run_evo7_genesis import build_reference_yardsticks_v7, dispatch_workers_v7, write_status_v7  # noqa: E402
from watch_evo_v7 import _aggregate_complete_seeds, _aggregate_rung2_v7, _format_health_banner, _pid_alive, write_live_genesis_v7  # noqa: E402
from evo_v7_worker import eval_functional_memory_probes_v7  # noqa: E402
from evo_v5_reasoning_domains import build_eval_suite_v5  # noqa: E402


class EvolutionV7GenesisTests(unittest.TestCase):
    def _assert_causality_and_streaming_equivalence(self, g: GenesisGraphV7, label: str) -> None:
        net = build_model_v7(g, seed=42, device=torch.device("cpu"))
        net.eval()
        tokens = torch.randint(0, 64, (3, 14), dtype=torch.long)
        other = tokens.clone()
        other[:, 6:] = (other[:, 6:] + 1) % 64

        with torch.no_grad():
            la = net.forward_logits(tokens)
            lb = net.forward_logits(other)
            leak = float((la[:, :7] - lb[:, :7]).abs().max().item())
            self.assertEqual(leak, 0.0, f"Causality leak {leak} on {label}")

            # Exact streaming equivalence:
            # Chunk 1 consumes [BOS, t0..t6] -> predicts t0..t7; Chunk 2 consumes [t7..t12] -> predicts t8..t13!
            full_logits = net.forward_logits(tokens)
            c1_logits, st1 = net.forward_logits(tokens[:, :8], return_final_state=True)
            c2_logits = net.forward_logits(tokens[:, 7:13], init_state=st1)

            diff_c1 = float((full_logits[:, :8] - c1_logits).abs().max().item())
            diff_c2 = float((full_logits[:, 8:14] - c2_logits).abs().max().item())
            self.assertLess(diff_c1, 1e-4, f"Chunk-1 streaming mismatch {diff_c1} on {label}")
            self.assertLess(diff_c2, 1e-4, f"Chunk-2 streaming mismatch {diff_c2} on {label}")

        net.train()
        net.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
        self.assertTrue(bool(torch.isfinite(loss).item()), f"Non-finite loss on {label}")
        loss.backward()
        n_grads = 0
        for pname, p in net.named_parameters():
            if p.grad is not None:
                n_grads += 1
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad {pname} on {label}")
        self.assertGreater(n_grads, 0, f"Zero grads on {label}")

    def test_zero_template_anatomies_fir_iir_compiler_and_streaming(self) -> None:
        # 1. Pure feedforward
        g_ff = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(128, "linear", "rmsnorm"), NodeGene(128, "silu"), NodeGene(64, "output", "rmsnorm")),
            edges=(EdgeGene(0, 1, 0, "linear"), EdgeGene(1, 2, 0, "direct"), EdgeGene(2, 3, 0, "linear")),
        )
        self.assertEqual(partition_graph_v7(g_ff)["core_order"], [])
        self.assertEqual(g_ff.total_state_floats, 0)
        self.assertEqual(analyze_anatomy_v7(g_ff)["anatomy_class"], "pure_feedforward")
        self._assert_causality_and_streaming_equivalence(g_ff, "pure_feedforward")

        # 2. Finite-delay FIR (zero core loop!)
        g_fir = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(96, "tanh"), NodeGene(96, "concat_proj", "rmsnorm"), NodeGene(64, "output", "rmsnorm")),
            edges=(EdgeGene(0, 1, 0, "linear"), EdgeGene(1, 2, 0, "direct"), EdgeGene(1, 2, 1, "direct"), EdgeGene(1, 2, 4, "direct"), EdgeGene(2, 3, 0, "linear")),
        )
        self.assertEqual(partition_graph_v7(g_fir)["core_order"], [])
        self.assertEqual(g_fir.total_state_floats, 4 * 96)
        self.assertEqual(analyze_anatomy_v7(g_fir)["anatomy_class"], "finite_delay_fir")
        self.assertEqual(analyze_anatomy_v7(g_fir)["state_concentration"], 0.0)  # strictly cyclic concentration!
        self._assert_causality_and_streaming_equivalence(g_fir, "finite_delay_fir")

        # 3. Single-vector multi-hop feedback loop (Astra Bug 2: must be single_vector_recurrent, NOT tangled!)
        g_mhop = GenesisGraphV7(
            nodes=(
                NodeGene(64, "input"),
                NodeGene(128, "sub", "rmsnorm"),
                NodeGene(128, "tanh", "none"),
                NodeGene(128, "linear", "tanh_clamp", "learned_vec"),
                NodeGene(64, "output", "rmsnorm"),
            ),
            edges=(
                EdgeGene(0, 1, 0, "linear", 0),
                EdgeGene(3, 1, 1, "direct", 1),
                EdgeGene(1, 2, 0, "direct"),
                EdgeGene(2, 3, 0, "direct"),
                EdgeGene(3, 4, 0, "linear"),
            ),
        )
        an_mh = analyze_anatomy_v7(g_mhop)
        self.assertEqual(an_mh["anatomy_class"], "single_vector_recurrent")
        self.assertEqual(an_mh["n_cycle_delayed_sources"], 1)
        self.assertTrue(an_mh["has_multi_hop_feedback"])
        self.assertTrue(an_mh["has_sub_in_cycle"])
        self.assertEqual(an_mh["state_concentration"], 1.0)
        self._assert_causality_and_streaming_equivalence(g_mhop, "single_vector_multihop")

        # 4. Downstream-only mul must NOT trigger has_mul_in_cycle (Astra Bug 2!)
        g_down = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "add"), NodeGene(64, "mul"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 0, "direct"), EdgeGene(1, 1, 1, "direct"), EdgeGene(1, 2, 0, "direct"), EdgeGene(0, 2, 0, "direct"), EdgeGene(2, 3, 0, "direct")),
        )
        an_d = analyze_anatomy_v7(g_down)
        self.assertFalse(an_d["has_mul_in_cycle"])
        self.assertTrue(an_d["has_mul_readout"])

    def test_astra_audit_fixes_arity_aliases_init_modes_and_complete_seeds(self) -> None:
        # Bug 1: Strict <= 2 arity on all binary ops + active feedback gradient!
        tokens = torch.arange(16).reshape(2, 8)
        for op in BINARY_OPS_V7:
            # Give 3 edges (two delay=0 + one delay=1 in port 1) -> arity enforces <= 2 & keeps port 1 delayed edge!
            g = GenesisGraphV7(
                nodes=(NodeGene(64, "input"), NodeGene(64, "tanh"), NodeGene(64, op), NodeGene(64, "output")),
                edges=(
                    EdgeGene(0, 1, 0, "direct", 0),
                    EdgeGene(0, 2, 0, "direct", 0),
                    EdgeGene(1, 2, 0, "direct", 0),
                    EdgeGene(2, 2, 1, "linear", 1),
                    EdgeGene(2, 3, 0, "direct", 0),
                ),
            )
            in_cnt = sum(1 for e in g.edges if e.dst == len(g.nodes) - 2)
            self.assertLessEqual(in_cnt, 2, f"Binary op {op} exceeded arity 2")
            net = build_model_v7(g, 2201, torch.device("cpu"))
            y0 = net.forward_logits(tokens, init_state=(torch.zeros(2, 64), None))
            y1 = net.forward_logits(tokens, init_state=(torch.randn(2, 64), None))
            self.assertGreater(float((y1 - y0).abs().max().item()), 1e-4, f"{op} ignored delayed state!")
            y1.square().mean().backward()
            # Every edge adapter in the compiled node must receive a real non-None gradient!
            for em in net.node_mods[str(len(g.nodes) - 2)].edge_mods:
                if em.proj is not None:
                    self.assertIsNotNone(em.proj.weight.grad, f"{op} had dead edge gradient!")

        # Zero excess operands across 1,000 freshly sampled random graphs!
        rng = random.Random(7001)
        for _ in range(1000):
            g = sample_random_genesis_v7(rng, max_state=2048)
            inc = Counter(e.dst for e in g.edges)
            for idx, nd in enumerate(g.nodes):
                if nd.op in BINARY_OPS_V7:
                    self.assertLessEqual(inc[idx], 2, f"Over-arity on {nd.op}: {inc[idx]}")

        # Alias canonicalization: unequal-width scale vs direct share exact canonical_key!
        ga = GenesisGraphV7((NodeGene(64, "input"), NodeGene(128, "add"), NodeGene(64, "output")), (EdgeGene(0, 1, 0, "scale"), EdgeGene(1, 2, 0, "direct")))
        gb = GenesisGraphV7((NodeGene(64, "input"), NodeGene(128, "add"), NodeGene(64, "output")), (EdgeGene(0, 1, 0, "direct"), EdgeGene(1, 2, 0, "direct")))
        self.assertEqual(ga.canonical_key, gb.canonical_key)

        # Evolvable init_mode unlocks multiplicative self-loop (Psi_t = x_t * Psi_{t-1})!
        for im in INIT_MODES_V7:
            gm = GenesisGraphV7(
                nodes=(NodeGene(64, "input"), NodeGene(64, "mul", "tanh_clamp", im), NodeGene(64, "output")),
                edges=(EdgeGene(0, 1, 0, "direct"), EdgeGene(1, 1, 1, "direct"), EdgeGene(1, 2, 0, "direct")),
            )
            self._assert_causality_and_streaming_equivalence(gm, f"mul_init:{im}")
            if im != "zeros":
                net = build_model_v7(gm, 2201, torch.device("cpu"))
                y, (st, _) = net.forward_logits(tokens, return_final_state=True)
                self.assertGreater(float(st.abs().max().item()), 1e-4, f"Multiplicative self-loop dead for init={im}")
                self.assertGreater(float((y[0] - y[1]).abs().max().item()), 1e-4)

        # Bug 4: Complete-seed enforcement prevents a crashed seed from boosting leaderboard rank!
        g1 = sample_random_genesis_v7(rng, max_state=512)
        g2 = sample_random_genesis_v7(rng, max_state=512)
        rows = [
            {"id": g1.canonical_key, "genome": g1.to_dict(), "kind": "genesis_v7", "stable": True, "seed": 2201, "raw_overall": 0.60},
            {"id": g1.canonical_key, "genome": g1.to_dict(), "kind": "genesis_v7", "stable": False, "seed": 2202, "raw_overall": 0.0},
            {"id": g2.canonical_key, "genome": g2.to_dict(), "kind": "genesis_v7", "stable": True, "seed": 2201, "raw_overall": 0.54},
            {"id": g2.canonical_key, "genome": g2.to_dict(), "kind": "genesis_v7", "stable": True, "seed": 2202, "raw_overall": 0.56},
        ]
        conf, prov = _aggregate_rung2_v7(rows, req_seeds=[2201, 2202])
        self.assertEqual([r["id"] for r in conf], [g2.canonical_key])
        self.assertEqual([r["id"] for r in prov], [g1.canonical_key])
        self.assertEqual(prov[0]["n_failed"], 1)

    def test_astra_v2_audit_fixes_cyclic_storage_ports_final_seeds_and_retention_curve(self) -> None:
        # 1. Within-SCC cyclic storage (64-dim self-loop + 8-step output tap => total=512, cyclic=64, strict_1v=False!)
        g_tap = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "add"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 0, "direct"), EdgeGene(1, 1, 1, "direct"), EdgeGene(1, 2, 8, "direct")),
        )
        an_tap = analyze_anatomy_v7(g_tap)
        self.assertEqual(g_tap.total_state_floats, 512)
        self.assertEqual(an_tap["cyclic_state_floats"], 64)
        self.assertFalse(an_tap["is_strict_single_vector"])

        # Strict single vector: 1 feedback source, 1 total delayed slot!
        g_strict = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "add"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 0, "direct"), EdgeGene(1, 1, 1, "direct"), EdgeGene(1, 2, 0, "direct")),
        )
        self.assertTrue(analyze_anatomy_v7(g_strict)["is_strict_single_vector"])

        # 2. Unary mul/complex_mul (in-degree 1) must NOT count as multi-signal mul!
        g_umul = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "add"), NodeGene(64, "complex_mul"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 0, "direct"), EdgeGene(2, 1, 1, "direct"), EdgeGene(1, 2, 0, "direct"), EdgeGene(2, 3, 0, "direct")),
        )
        self.assertFalse(analyze_anatomy_v7(g_umul)["has_mul_in_cycle"])

        # 3. Ordered-port deduplication preserves distinct adapters on ports 0 & 1 from same (src, delay)!
        g_ports = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "safe_div"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 0, "direct", 0), EdgeGene(0, 1, 0, "linear", 1), EdgeGene(1, 2, 0, "direct", 0)),
        )
        self.assertEqual(sum(1 for e in g_ports.edges if e.dst == 1), 2)

        # 4. Final TEST complete-seed validation ignores stale 3rd seed & quarantines failed 2nd seed!
        ft_rows = [
            {"id": "M_A", "kind": "genesis_v7", "final": True, "stable": True, "seed": 2301, "raw_overall": 0.60, "genome": g_strict.to_dict()},
            {"id": "M_A", "kind": "genesis_v7", "final": True, "stable": False, "seed": 2302, "raw_overall": 0.0, "genome": g_strict.to_dict()},
            {"id": "M_B", "kind": "genesis_v7", "final": True, "stable": True, "seed": 2301, "raw_overall": 0.54, "genome": g_strict.to_dict()},
            {"id": "M_B", "kind": "genesis_v7", "final": True, "stable": True, "seed": 2302, "raw_overall": 0.56, "genome": g_strict.to_dict()},
            {"id": "M_B", "kind": "genesis_v7", "final": True, "stable": True, "seed": 2399, "raw_overall": 0.99, "genome": g_strict.to_dict()},
        ]
        fc, fp = _aggregate_complete_seeds(ft_rows, req_seeds=[2301, 2302], allowed_ids={"M_A", "M_B"}, require_final=True)
        self.assertEqual([r["id"] for r in fc], ["M_B"])
        self.assertAlmostEqual(fc[0]["raw_overall"], 0.55, places=4)  # stale seed 2399 strictly ignored!
        self.assertEqual([r["id"] for r in fp], ["M_A"])

        # 5. Distance-resolved retention curve: 1-step FIR has EXACTLY 0.0 persistent swap drop at d9..32!
        g_fir1 = GenesisGraphV7(
            nodes=(NodeGene(64, "input"), NodeGene(64, "linear"), NodeGene(64, "output")),
            edges=(EdgeGene(0, 1, 1, "linear"), EdgeGene(1, 2, 0, "linear")),
        )
        net_fir1 = build_model_v7(g_fir1, seed=11, device=torch.device("cpu"))
        suite = build_eval_suite_v5(final=False, n_per_task=8, arena_mix="v5_reasoning")
        mp = eval_functional_memory_probes_v7(net_fir1, suite, device=torch.device("cpu"), max_rows=8)
        self.assertIn("by_distance", mp)
        self.assertIn("per_task", mp)
        self.assertEqual(mp["persist_d9_32_swap_drop"], 0.0)
        self.assertFalse(mp["uses_persistent_memory"])

    def test_all_25_raw_ops_and_mutations_and_crossover(self) -> None:
        rng = random.Random(7002)
        for op in ALL_OPS_V7:
            g = GenesisGraphV7(
                nodes=(
                    NodeGene(64, "input"),
                    NodeGene(96, "linear"),
                    NodeGene(128, op, rng.choice(("none", "rmsnorm", "tanh_clamp")), rng.choice(INIT_MODES_V7)),
                    NodeGene(64, "output", "rmsnorm"),
                ),
                edges=(
                    EdgeGene(0, 1, 0, "linear", 0),
                    EdgeGene(1, 2, 0, "direct", 0),
                    EdgeGene(2, 2, 1, "scale", 1),
                    EdgeGene(2, 3, 0, "linear", 0),
                ),
            )
            self._assert_causality_and_streaming_equivalence(g, f"op:{op}")

        pop = [sample_random_genesis_v7(rng, max_state=1024) for _ in range(20)]
        for i in range(40):
            child = mutate_genesis_v7(pop[i % len(pop)], rng, n_muts=rng.choice((1, 2, 3)), max_state=2048)
            self.assertTrue(child.is_connected)
            self.assertLessEqual(child.total_state_floats, MAX_STATE_V7)
        for i in range(15):
            child = crossover_genesis_v7(pop[i], pop[(i + 7) % len(pop)], rng, max_state=2048)
            self.assertTrue(child.is_connected)
            self.assertLessEqual(child.total_state_floats, MAX_STATE_V7)

        self.assertIn("yardstick_evo6_middle", build_reference_yardsticks_v7())

    def test_worker_crash_quarantine_and_windows_safe_banner(self) -> None:
        self.assertTrue(_pid_alive(os.getpid()))
        self.assertFalse(_pid_alive(99999999))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = random.Random(77)
            g = sample_random_genesis_v7(rng, max_state=512)
            bad_path = root / "rung0" / f"r0_{g.canonical_key}_s1.json"
            bad_job = {
                "kind": "genesis_v7",
                "genome": g.to_dict(),
                "canonical_key": g.canonical_key,
                "rung": 0,
                "seed": 1,
                "steps": 4,
                "batch_size": 32,
                "arena_mix": "NOT_A_REAL_MIX",
                "stream_cache_dir": str(root / "stream_cache"),
                "path": str(bad_path),
            }
            dispatch_workers_v7(root, "crash_v7", [bad_job], n_gpus=1, cpu=True, max_retries=1)
            self.assertTrue(bad_path.exists())
            row = json.loads(bad_path.read_text(encoding="utf-8"))
            self.assertFalse(row["stable"])
            self.assertIn("crash", row["abort_reason"])
            self.assertTrue((root / "error.log").exists())

            write_status_v7(root, "RUNNING", phase="soup_w0_r0", done=2, total=8, alive_workers=1, total_workers=1, restarts=1)
            self.assertIn("RECOVERED", "\n".join(_format_health_banner(root)))

            st = json.loads((root / "status.json").read_text(encoding="utf-8"))
            st["pid"] = 99999999
            (root / "status.json").write_text(json.dumps(st), encoding="utf-8")
            self.assertIn("STOPPED / CRASHED", "\n".join(_format_health_banner(root)))

    def test_end_to_end_stage_a_soup_stage_b_evo_and_untouched_final_test_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "genesis_v2_smoke"
            cmd = [
                sys.executable,
                str(SCRIPTS / "run_evo7_genesis.py"),
                "--out", str(out_dir),
                "--cpu",
                "--gpus", "1",
                "--soup-waves", "1",
                "--wave-size", "6",
                "--evo-gens", "1",
                "--evo-pop", "6",
                "--r0-steps", "4",
                "--r1-steps", "4",
                "--r2-steps", "4",
                "--r2-seeds", "2201",
                "--confirm-top", "2",
                "--confirm-seeds", "2301",
                "--batch-size", "32",
                "--eval-n", "8",
                "--r2-every-waves", "1",
                "--r2-every-gens", "1",
                "--r2-batch", "2",
                "--max-soup-state", "512",
                "--max-evo-state", "512",
                "--hours", "0",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertIn("ALL DONE", res.stdout)

            # Untouched final_test files created (`final=True`)!
            ft_files = list((out_dir / "final_test").glob("*.json"))
            self.assertGreaterEqual(len(ft_files), 4)
            ft_rows = [json.loads(p.read_text(encoding="utf-8")) for p in ft_files]
            self.assertTrue(all(r.get("final") is True for r in ft_rows))
            # Functional memory probe populated on R2 / final_test rows!
            self.assertTrue(any(isinstance(r.get("memory_probe"), dict) and "swap_drop" in r["memory_probe"] for r in ft_rows))

            md = write_live_genesis_v7(out_dir)
            self.assertIn("COMPLETED", md)
            self.assertIn("CONFIRMED Alien Circuits", md)
            self.assertIn("Untouched Final Confirmation TEST", md)
            self.assertTrue((out_dir / "final_manifest.json").exists())
            self.assertTrue((out_dir / "run_state.json").exists())

            # Idempotent restart: re-running a completed run must dispatch ZERO jobs!
            before_files = set(out_dir.rglob("*.json"))
            res2 = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(res2.returncode, 0)
            self.assertIn("dispatching 0 jobs", res2.stdout)
            after_files = set(out_dir.rglob("*.json"))
            self.assertEqual(before_files, after_files)


if __name__ == "__main__":
    unittest.main()
