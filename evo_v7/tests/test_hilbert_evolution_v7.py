"""Unit & end-to-end tests for Evo7 — Neural Genesis (Zero-Template Temporal Computational Graphs)."""
from __future__ import annotations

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
from watch_evo_v7 import _format_health_banner, _pid_alive, write_live_genesis_v7  # noqa: E402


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

            # Exact chunked streaming equivalence:
            # Full forward on tokens[0..13] predicts tokens[0..13] from [BOS, t0..t12].
            # Chunk 1: forward(tokens[:, :8]) uses [BOS, t0..t6] -> predicts t0..t7 and leaves state after t6!
            # Chunk 2: forward(tokens[:, 7:13], init_state=state) uses [t7..t12] -> predicts t8..t13!
            full_logits = net.forward_logits(tokens)
            c1_logits, st1 = net.forward_logits(tokens[:, :8], return_final_state=True)
            c2_logits = net.forward_logits(tokens[:, 7:13], init_state=st1)

            diff_c1 = float((full_logits[:, :8] - c1_logits).abs().max().item())
            diff_c2 = float((full_logits[:, 8:14] - c2_logits).abs().max().item())
            self.assertLess(diff_c1, 1e-4, f"Chunk-1 streaming mismatch {diff_c1} on {label}")
            self.assertLess(diff_c2, 1e-4, f"Chunk-2 streaming mismatch {diff_c2} on {label}")

        # Backward finite check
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
        # 1. Pure feedforward (0 memory, 0 core loop!)
        g_ff = GenesisGraphV7(
            nodes=(NodeGene(64, "input", "none"), NodeGene(128, "linear", "rmsnorm"), NodeGene(128, "silu", "none"), NodeGene(64, "output", "rmsnorm")),
            edges=(EdgeGene(0, 1, 0, "linear"), EdgeGene(1, 2, 0, "direct"), EdgeGene(2, 3, 0, "linear")),
        )
        p_ff = partition_graph_v7(g_ff)
        self.assertEqual(p_ff["core_order"], [])
        self.assertEqual(g_ff.total_state_floats, 0)
        self.assertEqual(analyze_anatomy_v7(g_ff)["anatomy_class"], "pure_feedforward")
        self._assert_causality_and_streaming_equivalence(g_ff, "pure_feedforward")

        # 2. Finite-delay FIR (delay=1 & delay=4, ZERO cycles -> STILL compiles with core_order == []!)
        g_fir = GenesisGraphV7(
            nodes=(
                NodeGene(64, "input", "none"),
                NodeGene(96, "tanh", "none"),
                NodeGene(96, "concat_proj", "rmsnorm"),
                NodeGene(64, "output", "rmsnorm"),
            ),
            edges=(
                EdgeGene(0, 1, 0, "linear"),
                EdgeGene(1, 2, 0, "direct"),
                EdgeGene(1, 2, 1, "direct"),
                EdgeGene(1, 2, 4, "direct"),
                EdgeGene(2, 3, 0, "linear"),
            ),
        )
        p_fir = partition_graph_v7(g_fir)
        self.assertEqual(p_fir["core_order"], [])
        self.assertEqual(g_fir.total_state_floats, 4 * 96)
        self.assertEqual(analyze_anatomy_v7(g_fir)["anatomy_class"], "finite_delay_fir")
        self._assert_causality_and_streaming_equivalence(g_fir, "finite_delay_fir")

        # 3. Single-hub recurrent sandwich (pre-parallel -> single self-loop hub -> post-parallel!)
        g_hub = GenesisGraphV7(
            nodes=(
                NodeGene(64, "input", "none"),
                NodeGene(128, "sin", "none"),          # pre-parallel
                NodeGene(256, "einstein", "tanh_clamp"),  # recurrent hub (self-loop t-1)
                NodeGene(128, "mul", "rmsnorm"),       # post-parallel multiplicative readout
                NodeGene(64, "output", "rmsnorm"),
            ),
            edges=(
                EdgeGene(0, 1, 0, "linear"),
                EdgeGene(1, 2, 0, "linear"),
                EdgeGene(2, 2, 1, "scale"),
                EdgeGene(2, 3, 0, "linear"),
                EdgeGene(1, 3, 0, "direct"),
                EdgeGene(3, 4, 0, "linear"),
            ),
        )
        p_hub = partition_graph_v7(g_hub)
        self.assertEqual(p_hub["pre_order"], [1])
        self.assertEqual(p_hub["core_order"], [2])
        self.assertEqual(p_hub["post_order"], [3, 4])
        an_hub = analyze_anatomy_v7(g_hub)
        self.assertEqual(an_hub["anatomy_class"], "single_hub_recurrent")
        self.assertEqual(an_hub["state_concentration"], 1.0)
        self.assertTrue(an_hub["has_mul_on_recurrent"])
        self._assert_causality_and_streaming_equivalence(g_hub, "single_hub_sandwich")

        # 4. Tangled multi-delay backward feedback (3 -> 1 [t-2], 2 -> 2 [t-1], plus post-delay 3 -> 4 [t-3]!)
        g_tang = GenesisGraphV7(
            nodes=(
                NodeGene(64, "input", "none"),
                NodeGene(96, "sub", "rmsnorm"),
                NodeGene(96, "complex_mul", "tanh_clamp"),
                NodeGene(128, "bilinear", "rmsnorm"),
                NodeGene(64, "output", "rmsnorm"),
            ),
            edges=(
                EdgeGene(0, 1, 0, "linear"),
                EdgeGene(3, 1, 2, "linear"),
                EdgeGene(1, 2, 0, "direct"),
                EdgeGene(2, 2, 1, "scale"),
                EdgeGene(2, 3, 0, "linear"),
                EdgeGene(3, 4, 0, "linear"),
                EdgeGene(3, 4, 3, "linear"),
            ),
        )
        an_tang = analyze_anatomy_v7(g_tang)
        self.assertEqual(an_tang["anatomy_class"], "tangled_feedback")
        self.assertTrue(an_tang["has_sub_on_recurrent"])
        self._assert_causality_and_streaming_equivalence(g_tang, "tangled_multi_delay")

    def test_all_25_raw_ops_and_mutations_and_crossover(self) -> None:
        rng = random.Random(7001)
        # Every raw op in ALL_OPS_V7 exercised with 2 incoming edges and mixed dims
        for op in ALL_OPS_V7:
            g = GenesisGraphV7(
                nodes=(
                    NodeGene(64, "input", "none"),
                    NodeGene(96, "linear", "none"),
                    NodeGene(128, op, rng.choice(("none", "rmsnorm", "tanh_clamp"))),
                    NodeGene(64, "output", "rmsnorm"),
                ),
                edges=(
                    EdgeGene(0, 1, 0, "linear"),
                    EdgeGene(0, 2, 0, "linear"),
                    EdgeGene(1, 2, 0, "direct"),
                    EdgeGene(2, 2, 1, "scale"),
                    EdgeGene(2, 3, 0, "linear"),
                ),
            )
            self._assert_causality_and_streaming_equivalence(g, f"op:{op}")

        # Stress random sampling, NEAT mutations, and subgraph crossover
        pop = [sample_random_genesis_v7(rng, max_state=1024) for _ in range(25)]
        for g in pop:
            self.assertTrue(g.is_connected)
            self.assertLessEqual(g.total_state_floats, 1024)
            self.assertEqual(g.canonical_key, GenesisGraphV7.from_dict(g.to_dict()).canonical_key)
            self.assertTrue(len(graph_diagram_v7(g)) > 5)

        for i in range(40):
            child = mutate_genesis_v7(pop[i % len(pop)], rng, n_muts=rng.choice((1, 2, 3)), max_state=2048)
            self.assertTrue(child.is_connected)
            self.assertLessEqual(child.total_state_floats, MAX_STATE_V7)
        for i in range(15):
            child = crossover_genesis_v7(pop[i], pop[(i + 7) % len(pop)], rng, max_state=2048)
            self.assertTrue(child.is_connected)
            self.assertLessEqual(child.total_state_floats, MAX_STATE_V7)

        # Reference yardsticks include Evo6 middle winner
        ys = build_reference_yardsticks_v7()
        self.assertIn("yardstick_evo6_middle", ys)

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
            b_txt = "\n".join(_format_health_banner(root))
            self.assertIn("RECOVERED", b_txt)

            st = json.loads((root / "status.json").read_text(encoding="utf-8"))
            st["pid"] = 99999999
            (root / "status.json").write_text(json.dumps(st), encoding="utf-8")
            self.assertIn("STOPPED / CRASHED", "\n".join(_format_health_banner(root)))

    def test_end_to_end_stage_a_soup_and_stage_b_evo_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "genesis_smoke"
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
                "--batch-size", "32",
                "--eval-n", "8",
                "--r2-every-waves", "1",
                "--r2-every-gens", "1",
                "--r2-batch", "2",
                "--max-soup-state", "512",
                "--max-evo-state", "512",
                "--hours", "0",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertIn("ALL DONE", res.stdout)

            # All 3 read-only yardsticks ran
            self.assertGreaterEqual(len(list((out_dir / "yardsticks").glob("*.json"))), 9)

            # Census contains BOTH Stage A soup AND Stage B evo, across Rungs 0, 1, 2
            rows = [json.loads(ln) for ln in (out_dir / "genesis_census.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            stages = {r.get("stage") for r in rows}
            rungs = {int(r.get("rung", -1)) for r in rows}
            self.assertIn("soup", stages)
            self.assertIn("evo", stages)
            self.assertEqual(rungs, {0, 1, 2})

            # Live Observatory rendered with all sections
            md = write_live_genesis_v7(out_dir)
            self.assertIn("COMPLETED", md)
            self.assertIn("Emergent Anatomy Atlas", md)
            self.assertIn("Emergent Motif Tracker", md)
            self.assertIn("yardstick_evo6_middle", md)


if __name__ == "__main__":
    unittest.main()
