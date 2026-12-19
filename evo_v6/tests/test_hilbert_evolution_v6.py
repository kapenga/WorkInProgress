"""Unit & end-to-end tests for HilbertDelta Evolution v6 (Zero-Prior Primordial Soup)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evo_v6_topology import (  # noqa: E402
    TOPOLOGY_FAMILIES,
    GenomeV6,
    ascii_wiring_v6,
    build_model_v6,
    build_yardsticks_v6,
    classify_topology_v6,
    extract_learned_coefficients_v6,
    sample_primordial_genome_v6,
)
from run_evo6_soup import compute_learned_priors_v6, dispatch_workers_v6, write_status_v6  # noqa: E402
from watch_evo_v6 import _format_health_banner, _pid_alive, write_live_atlas_v6  # noqa: E402


class EvolutionV6Tests(unittest.TestCase):
    def test_all_nine_topologies_and_yardsticks_causality_bounds_and_grads(self) -> None:
        rng = random.Random(6001)
        by_topo: dict[str, GenomeV6] = {}
        # Force-sample every single topology family via peaked prior
        for topo in TOPOLOGY_FAMILIES:
            g = sample_primordial_genome_v6(rng, priors={"topology_family": {topo: 1.0}}, max_soup_state=512)
            by_topo[topo] = g

        # Also test both read-only reference yardsticks
        cases: list[tuple[str, GenomeV6]] = list(by_topo.items()) + list(build_yardsticks_v6().items())
        self.assertGreaterEqual(len(cases), len(TOPOLOGY_FAMILIES) + 2)

        tokens = torch.randint(0, 64, (4, 12), dtype=torch.long)
        other = tokens.clone()
        other[:, 5:] = (other[:, 5:] + 1) % 64

        for name, g in cases:
            # Round-trip serialization + canonical key stability
            g2 = GenomeV6.from_dict(g.to_dict())
            self.assertEqual(g.canonical_key, g2.canonical_key, f"Canonical mismatch on {name}")
            self.assertTrue(len(ascii_wiring_v6(g)) > 5)

            net = build_model_v6(g, seed=101, device=torch.device("cpu"))
            # 1. Strict causality (0.0 future leakage)
            with torch.no_grad():
                logits_a = net.forward_logits(tokens)
                logits_b = net.forward_logits(other)
                leak = float((logits_a[:, :6] - logits_b[:, :6]).abs().max().item())
                self.assertEqual(leak, 0.0, f"Causality leak {leak} on {name} ({classify_topology_v6(g)})")

                # 2. State bound & return_final_state / init_state compatibility
                logits_s, state = net.forward_logits(tokens, return_final_state=True)
                self.assertEqual(tuple(logits_s.shape), (4, 12, 64))
                self.assertIsInstance(state, tuple)
                self.assertEqual(state[0].shape, (4, g.total_state_floats))
                self.assertLessEqual(float(state[0].abs().max().item()), 3.005, f"State bound violated on {name}")

                # Continuation with init_state matches finite logits
                logits_cont = net.forward_logits(tokens[:, :4], init_state=state)
                self.assertTrue(bool(torch.isfinite(logits_cont).all().item()))

                # 3. override_recur_iters support (for exact 2K - K TTC!)
                for k_ov in (1, 2):
                    lo_k = net.forward_logits(tokens[:, :6], override_recur_iters=k_ov)
                    self.assertTrue(bool(torch.isfinite(lo_k).all().item()))

            # 4. Backward gradients finite
            net.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net.forward_logits(tokens).flatten(0, 1), tokens.flatten())
            self.assertTrue(bool(torch.isfinite(loss).item()), f"Non-finite loss on {name}")
            loss.backward()
            grads_seen = 0
            for pname, p in net.named_parameters():
                if p.grad is not None:
                    grads_seen += 1
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad {pname} on {name}")
            self.assertGreater(grads_seen, 0)

            # 5. Learned coefficients JSON-serializable
            coeffs = extract_learned_coefficients_v6(net)
            self.assertEqual(len(coeffs), len(g.banks))
            json.dumps(coeffs, allow_nan=False)

    def test_parallel_pre_post_memory_fast_path_detection(self) -> None:
        rng = random.Random(6002)
        g_mid = sample_primordial_genome_v6(rng, priors={"topology_family": {"middle": 1.0}}, max_soup_state=512)
        g_late = sample_primordial_genome_v6(rng, priors={"topology_family": {"late": 1.0}}, max_soup_state=512)
        self.assertGreater(g_mid.first_mem_slot, 0)
        self.assertGreater(g_late.first_mem_slot, 0)

        # Verify zero leakage with batched parallel pre/post layers
        tokens = torch.randint(0, 64, (3, 10), dtype=torch.long)
        other = tokens.clone()
        other[:, 4:] = (other[:, 4:] + 1) % 64
        for g in (g_mid, g_late):
            net = build_model_v6(g, seed=7, device=torch.device("cpu"))
            with torch.no_grad():
                leak = float((net.forward_logits(tokens)[:, :5] - net.forward_logits(other)[:, :5]).abs().max().item())
                self.assertEqual(leak, 0.0)

    def test_end_to_end_primordial_soup_cpu_and_priors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "soup_smoke"
            cmd = [
                sys.executable,
                str(SCRIPTS / "run_evo6_soup.py"),
                "--out", str(out_dir),
                "--cpu",
                "--gpus", "1",
                "--wave-size", "6",
                "--waves", "1",
                "--r0-steps", "4",
                "--r1-steps", "4",
                "--r2-steps", "4",
                "--r2-seeds", "2201",
                "--batch-size", "32",
                "--eval-n", "8",
                "--r2-every-waves", "1",
                "--r2-batch", "2",
                "--max-soup-state", "256",
                "--hours", "0",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertIn("ALL DONE", res.stdout)

            # Yardsticks evaluated separately
            y_files = list((out_dir / "yardsticks").glob("*.json"))
            self.assertGreaterEqual(len(y_files), 6)

            # Census written with Rung 0, Rung 1, and Rung 2
            census_p = out_dir / "primordial_census.jsonl"
            self.assertTrue(census_p.exists())
            rows = [json.loads(ln) for ln in census_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rungs_seen = {int(r["rung"]) for r in rows}
            self.assertIn(0, rungs_seen)
            self.assertIn(1, rungs_seen)
            self.assertIn(2, rungs_seen)

            # Empirical priors computed and valid probability distributions
            priors_p = out_dir / "learned_priors.json"
            self.assertTrue(priors_p.exists())
            priors = json.loads(priors_p.read_text(encoding="utf-8"))
            for axis in ("topology_family", "layer_kind", "commit_mode", "write_gain", "feedback_mode"):
                dist = priors[axis]
                self.assertAlmostEqual(sum(dist.values()), 1.0, places=3, msg=f"Bad sum for {axis}: {dist}")
                self.assertTrue(all(v > 0.0 for v in dist.values()))

            # Can sample fresh genomes directly from learned_priors!
            rng = random.Random(999)
            g_prior = sample_primordial_genome_v6(rng, priors=priors, max_soup_state=256)
            self.assertIsInstance(g_prior, GenomeV6)

            # Live Atlas rendered cleanly with completed badge
            atlas_p = out_dir / "LIVE_ATLAS.md"
            self.assertTrue(atlas_p.exists())
            md = write_live_atlas_v6(out_dir)
            self.assertIn("COMPLETED", md)
            self.assertIn("Topology Survival Atlas", md)
            self.assertIn("Read-Only Reference Yardsticks", md)
            self.assertIn("Empirical Priors", md)

    def test_worker_crash_quarantine_and_windows_safe_banner(self) -> None:
        self.assertTrue(_pid_alive(os.getpid()))
        self.assertFalse(_pid_alive(99999999))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = random.Random(123)
            g = sample_primordial_genome_v6(rng, max_soup_state=256)
            bad_path = root / "rung0" / f"r0_{g.canonical_key}_s1.json"
            # Intentionally corrupt job so worker exits non-zero -> orchestrator retries & quarantines!
            bad_job = {
                "genome": g.to_dict(),
                "canonical_key": g.canonical_key,
                "rung": 0,
                "seed": 1,
                "steps": 4,
                "batch_size": 8,
                "arena_mix": "NOT_A_REAL_ARENA_MIX",
                "stream_cache_dir": str(root / "stream_cache"),
                "path": str(bad_path),
            }
            dispatch_workers_v6(root, "crash_test", [bad_job], n_gpus=1, cpu=True, max_retries=1)

            self.assertTrue(bad_path.exists())
            row = json.loads(bad_path.read_text(encoding="utf-8"))
            self.assertFalse(row["stable"])
            self.assertIn("crash", row["abort_reason"])
            self.assertTrue((root / "error.log").exists())

            # Health banner reflects healthy / recovered / crashed states safely
            write_status_v6(root, "RUNNING", phase="w0_r0", done=3, total=10, alive_workers=1, total_workers=1, restarts=1)
            banner_txt = "\n".join(_format_health_banner(root))
            self.assertIn("RECOVERED", banner_txt)
            self.assertIn("error.log", banner_txt)

            # Dead PID shows 🔴 STOPPED / CRASHED
            st = json.loads((root / "status.json").read_text(encoding="utf-8"))
            st["pid"] = 99999999
            (root / "status.json").write_text(json.dumps(st), encoding="utf-8")
            dead_banner = "\n".join(_format_health_banner(root))
            self.assertIn("STOPPED / CRASHED", dead_banner)


if __name__ == "__main__":
    unittest.main()
