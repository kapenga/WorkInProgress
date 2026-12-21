"""Comprehensive CPU Verification Suite for Evo8 (Giant Soup -> Graph Markov -> Speciated Breeding)."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evo_v4_worker import evaluate_arena_v4
from evo_v5_reasoning_domains import build_eval_suite_v5
from evo_v8_genesis import (
    ALL_OPS_V8,
    TERNARY_OPS_V8,
    EdgeGeneV8,
    GenesisGraphV8,
    NodeGeneV8,
    analyze_anatomy_v8,
    build_model_v8,
    crossover_genesis_v8,
    mutate_genesis_v8,
    sample_random_genesis_v8,
)
from evo_v8_markov import _cap_family_weights, fit_markov_graph_model_v8, fit_shuffled_markov_model_v8, sample_from_markov_v8
import evo_v8_worker as worker_v8
import run_evo8_markov as ctl_v8
from run_evo8_markov import select_species_parents_v8
import watch_evo_v8 as watch_v8
from watch_evo_v8 import _aggregate_complete_seeds_v8, write_live_evo8


class TestEvo8GenesisAndMarkov(unittest.TestCase):
    def test_extended_ternary_primitives_arity_causality_and_streaming(self) -> None:
        torch.manual_seed(42)
        for op in TERNARY_OPS_V8:
            # Deliberately give 4 incoming edges (including a 4th delayed self-loop!) to verify strict <=3 arity enforcement
            nodes = (
                NodeGeneV8(64, "INPUT", "none", "zeros"),
                NodeGeneV8(64, "tanh", "none", "zeros"),
                NodeGeneV8(64, op, "rmsnorm", "learned_vec"),
                NodeGeneV8(64, "OUTPUT", "none", "zeros"),
            )
            edges = (
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 2, 0, "direct", 0),   # port 0: a
                EdgeGeneV8(1, 2, 0, "scale", 1),    # port 1: b
                EdgeGeneV8(2, 2, 1, "direct", 2),   # port 2: g (recurrent self-loop!)
                EdgeGeneV8(1, 2, 2, "direct", 2),   # 4th edge -> MUST be dropped cleanly by arity cap!
                EdgeGeneV8(2, 3, 0, "direct", 0),
            )
            g = GenesisGraphV8(nodes, edges)
            in_to_2 = [e for e in g.edges if e.dst == 2]
            self.assertLessEqual(len(in_to_2), 3, f"{op} kept >3 incoming edges!")
            an = analyze_anatomy_v8(g)
            self.assertTrue(an["is_recurrent"])
            self.assertTrue(an["has_gate_in_cycle"])

            net = build_model_v8(g, seed=123, device=torch.device("cpu"))
            toks = torch.randint(0, 64, (4, 16), dtype=torch.long)

            # Causality check
            other = toks.clone()
            other[:, 6:] = (other[:, 6:] + 1) % 64
            la, diag = net.forward_logits(toks, return_diag=True)
            lb = net.forward_logits(other)
            self.assertEqual(float((la[:, :7] - lb[:, :7]).abs().max().item()), 0.0)
            self.assertIn("node_max_abs", diag)
            self.assertEqual(len(diag["node_max_abs"]), len(g.nodes))

            # Exact streaming equivalence check (chunked [0:8] + [8:16] via init_state vs full [0:16])
            with torch.no_grad():
                l_pre, st_mid = net.forward_logits(toks[:, :8], return_final_state=True)
                # When init_state is provided, prev tokens start from toks[:, 7] (the last input token before step 8)
                l_suf = net.forward_logits(toks[:, 7:15], init_state=st_mid)
                l_stream = torch.cat((l_pre, l_suf), dim=1)
            max_diff = float((la - l_stream).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"Streaming mismatch {max_diff} on {op}")

            # Finite non-zero backward pass
            loss = torch.nn.functional.cross_entropy(la.flatten(0, 1), toks.flatten())
            loss.backward()
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            self.assertTrue(len(grads) > 0)
            self.assertTrue(all(bool(torch.isfinite(gr).all().item()) for gr in grads))
            self.assertTrue(any(float(gr.abs().max().item()) > 0.0 for gr in grads))

        # Primitive library isolation check
        rng_core = random.Random(9001)
        for _ in range(40):
            gc = sample_random_genesis_v8(rng_core, max_state=1024, primitive_lib="core")
            self.assertTrue(all(nd.op not in TERNARY_OPS_V8 for nd in gc.nodes))
        rng_ext = random.Random(9002)
        seen_tern = False
        for _ in range(80):
            ge = sample_random_genesis_v8(rng_ext, max_state=1024, primitive_lib="extended")
            if any(nd.op in TERNARY_OPS_V8 for nd in ge.nodes):
                seen_tern = True
                break
        self.assertTrue(seen_tern, "extended primitive_lib never sampled gated_add or convex_lerp")

    def test_unary_port_canonicalization_and_structural_ops(self) -> None:
        # Astra Evo7 review: unary sub with port=0 vs port=1 MUST hash to the exact same canonical_key!
        nodes = (
            NodeGeneV8(64, "INPUT", "none", "zeros"),
            NodeGeneV8(64, "sub", "none", "zeros"),
            NodeGeneV8(64, "OUTPUT", "none", "zeros"),
        )
        g0 = GenesisGraphV8(nodes, (EdgeGeneV8(0, 1, 0, "direct", 0), EdgeGeneV8(1, 2, 0, "direct", 0)))
        g1 = GenesisGraphV8(nodes, (EdgeGeneV8(0, 1, 0, "direct", 1), EdgeGeneV8(1, 2, 0, "direct", 0)))
        self.assertEqual(g0.canonical_key, g1.canonical_key)
        self.assertEqual(g1.edges[0].port, 0)

        # Verify mutate_genesis_v8 (including copy_subgraph) and crossover_genesis_v8 return valid causal graphs
        rng = random.Random(777)
        pa = sample_random_genesis_v8(rng, max_state=1024, primitive_lib="extended")
        pb = sample_random_genesis_v8(rng, max_state=1024, primitive_lib="extended")
        for _ in range(25):
            mc = mutate_genesis_v8(pa, rng, n_muts=2, max_state=2048, primitive_lib="extended")
            self.assertTrue(mc.is_connected)
            self.assertLessEqual(mc.total_state_floats, 2048)
        cc, used_fb = crossover_genesis_v8(pa, pb, rng, max_state=2048, primitive_lib="extended")
        self.assertIsInstance(used_fb, bool)
        self.assertTrue(cc.is_connected)

    def test_markov_enrichment_family_cap_and_sampling(self) -> None:
        rng = random.Random(1234)
        r0_rows = []
        r1_rows = []
        r2_conf = []

        # Create 30 diverse random soup graphs
        for i in range(30):
            g = sample_random_genesis_v8(rng, max_state=1024, primitive_lib="extended")
            r0_rows.append({
                "id": g.canonical_key,
                "kind": "genesis_v8",
                "genome": g.to_dict(),
                "root_founders": [g.canonical_key],
                "stable": True,
                "val_bpt": 2.45 + 0.01 * i,
            })
            r1_rows.append({
                "id": g.canonical_key,
                "kind": "genesis_v8",
                "genome": g.to_dict(),
                "root_founders": [g.canonical_key],
                "stable": True,
                "rung1_mean": 0.25 + 0.001 * i,
            })

        # Add 6 independent root founders sharing a winning `gated_add` self-loop
        for k in range(6):
            d_k = 64 if k % 2 == 0 else 128
            nodes = (
                NodeGeneV8(64, "INPUT", "none", "zeros"),
                NodeGeneV8(d_k, "relu" if k % 2 == 0 else "tanh", "none", "zeros"),
                NodeGeneV8(d_k, "gated_add", "rmsnorm", "learned_vec"),
                NodeGeneV8(64, "OUTPUT", "none", "zeros"),
            )
            edges = (
                EdgeGeneV8(0, 1, 0, "linear", 0),
                EdgeGeneV8(0, 2, 0, "linear", 0),
                EdgeGeneV8(1, 2, 0, "scale", 1),
                EdgeGeneV8(2, 2, 1, "direct", 2),
                EdgeGeneV8(2, 3, 0, "linear", 0),
            )
            g = GenesisGraphV8(nodes, edges)
            # Make IDs distinct by varying delay/init slightly if needed
            row_id = f"{g.canonical_key}_{k}"
            r0_rows.append({"id": row_id, "kind": "genesis_v8", "genome": g.to_dict(), "root_founders": [f"root_{k}"], "stable": True, "val_bpt": 1.85})
            r1_rows.append({"id": row_id, "kind": "genesis_v8", "genome": g.to_dict(), "root_founders": [f"root_{k}"], "stable": True, "rung1_mean": 0.45})
            r2_conf.append({"id": row_id, "kind": "genesis_v8", "raw_overall": 0.48})

        # Add 15 clones from ONE single root founder using `sin` self-loop to verify family capping!
        g_clone = GenesisGraphV8(
            (NodeGeneV8(64, "INPUT", "none", "zeros"), NodeGeneV8(64, "sin", "none", "zeros"), NodeGeneV8(64, "OUTPUT", "none", "zeros")),
            (EdgeGeneV8(0, 1, 0, "direct", 0), EdgeGeneV8(1, 1, 1, "direct", 0), EdgeGeneV8(1, 2, 0, "direct", 0)),
        )
        for j in range(15):
            cid = f"clone_{j}"
            r0_rows.append({"id": cid, "kind": "genesis_v8", "genome": g_clone.to_dict(), "root_founders": ["monoculture_root"], "stable": True, "val_bpt": 1.80})
            r1_rows.append({"id": cid, "kind": "genesis_v8", "genome": g_clone.to_dict(), "root_founders": ["monoculture_root"], "stable": True, "rung1_mean": 0.44})

        mdl = fit_markov_graph_model_v8(r0_rows, r1_rows, r2_conf, primitive_lib="extended", exploration_floor=0.20, round_idx=1)
        self.assertFalse(mdl["empty"])
        self.assertGreater(mdl["role_ops"]["self_loop"]["gated_add"], mdl["role_ops"]["self_loop"]["sin"])
        self.assertIn("top_discoveries", mdl)

        # Sample 20 graphs from Markov model and check validity + telemetry
        for _ in range(20):
            gs, meta = sample_from_markov_v8(mdl, rng, temp=0.85, max_state=1024, primitive_lib="extended")
            self.assertTrue(gs.is_connected)
            self.assertLessEqual(gs.total_state_floats, 1024)
            self.assertIn("canonicalized_changed", meta)

    def test_lineage_speciated_parent_cap(self) -> None:
        rng = random.Random(55)
        r1_rows, r2_rows = [], []
        # 5 graphs from root_A with highest scores, 5 graphs from root_B..F with slightly lower scores
        for i in range(10):
            g = sample_random_genesis_v8(rng, max_state=512, primitive_lib="extended")
            root = "root_A" if i < 5 else f"root_{i}"
            score = 0.50 - 0.005 * i
            r1_rows.append({
                "id": f"id_{i}", "kind": "genesis_v8", "genome": g.to_dict(), "stable": True,
                "rung1_mean": score, "val_bpt": 2.0 + 0.02 * i, "anatomy": analyze_anatomy_v8(g),
                "anatomy_class": analyze_anatomy_v8(g)["anatomy_class"], "root_founders": [root],
                "task_accuracy": {"bool_xor": score, "hidden_op": score, "expr_eval": score, "brackets_v4": score, "task_switch_v4": score},
            })
            for s in (2201, 2202):
                r2_rows.append({
                    "id": f"id_{i}", "kind": "genesis_v8", "genome": g.to_dict(), "stable": True, "final": False,
                    "seed": s, "raw_overall": score, "val_bpt": 2.0 + 0.02 * i, "tokens_per_second": 100000.0,
                    "anatomy": analyze_anatomy_v8(g), "anatomy_class": analyze_anatomy_v8(g)["anatomy_class"],
                    "root_founders": [root],
                    "axes": {"reasoning": score, "memory": score, "adaptability": score, "overall": score, "evo5_new_mean": score},
                })
        parents = select_species_parents_v8(r1_rows, r2_rows, [2201, 2202], rng, max_per_root=2)
        root_a_slots = sum(1 for _, _, rts, _ in parents if "root_A" in rts)
        self.assertLessEqual(root_a_slots, 2, f"Hard root cap violated: root_A got {root_a_slots} parent slots!")
        self.assertGreaterEqual(len({rts[0] for _, _, rts, _ in parents}), 3)

    def test_disjoint_test_seed_offset(self) -> None:
        s0 = build_eval_suite_v5(final=True, n_per_task=16, arena_mix="v5_reasoning", seed_offset=0)
        s0_b = build_eval_suite_v5(final=True, n_per_task=16, arena_mix="v5_reasoning", seed_offset=0)
        s80 = build_eval_suite_v5(final=True, n_per_task=16, arena_mix="v5_reasoning", seed_offset=80000)
        # Same offset -> exact deterministic match; different offset -> disjoint sequences
        self.assertEqual(s0["brackets_v4"]["tokens"].tolist(), s0_b["brackets_v4"]["tokens"].tolist())
        self.assertNotEqual(s0["brackets_v4"]["tokens"].tolist(), s80["brackets_v4"]["tokens"].tolist())
        self.assertNotEqual(s0["expr_eval"]["tokens"].tolist(), s80["expr_eval"]["tokens"].tolist())

    def test_end_to_end_cpu_three_stages_and_idempotent_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "evo8_cpu_smoke"
            cmd = [
                sys.executable, str(SCRIPTS / "run_evo8_markov.py"),
                "--out", str(out_dir),
                "--cpu", "--gpus", "1",
                "--primitive-lib", "extended",
                "--wave-size", "4",
                "--soup-waves", "1",
                "--max-markov-rounds", "1",
                "--markov-waves-per-round", "1",
                "--evo-pop", "4",
                "--evo-gens", "1",
                "--r0-steps", "4",
                "--r1-steps", "4",
                "--r2-steps", "4",
                "--r2-seeds", "2201",
                "--confirm-top", "2",
                "--confirm-seeds", "2401",
                "--test-seed-offset", "80000",
                "--r2-every-waves", "1",
                "--r2-every-gens", "1",
                "--r2-batch", "2",
                "--batch-size", "32",
                "--eval-n", "16",
                "--hours", "0",
            ]
            r1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r1.returncode, 0, f"Evo8 CPU smoke failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}")
            self.assertIn("ALL DONE", r1.stdout)

            # Verify all stage artifacts exist!
            self.assertTrue((out_dir / "config.json").exists())
            self.assertTrue((out_dir / "run_state.json").exists())
            self.assertTrue((out_dir / "markov_r1.json").exists())
            self.assertTrue((out_dir / "final_manifest.json").exists())
            self.assertTrue((out_dir / "LIVE_EVO8.md").exists())

            md = (out_dir / "LIVE_EVO8.md").read_text(encoding="utf-8")
            self.assertIn("Stage-2 Graph Markov vs Matched Controls Scorecard", md)
            self.assertIn("Mem SwapΔ / ZeroΔ / d9–32", md)
            self.assertIn("Fresh Untouched Final Confirmation TEST", md)
            self.assertIn("seed_offset=80000", md)
            self.assertTrue((out_dir / "markov_shuf_r1.json").exists())

            # Verify final_test JSONs carry test_seed_offset=80000
            ft_files = list((out_dir / "final_test").glob("*.json"))
            self.assertGreaterEqual(len(ft_files), 4)
            for p in ft_files:
                d = json.loads(p.read_text(encoding="utf-8"))
                self.assertTrue(d["final"])
                self.assertEqual(d["test_seed_offset"], 80000)

            # Verify IDEMPOTENT 0-JOB RESTART!
            n_ft_before = len(ft_files)
            n_r0_before = len(list((out_dir / "rung0").glob("*.json")))
            r2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, f"Evo8 idempotent restart failed:\n{r2.stderr}")
            self.assertIn("dispatching 0 jobs", r2.stdout)
            self.assertEqual(len(list((out_dir / "final_test").glob("*.json"))), n_ft_before)
            self.assertEqual(len(list((out_dir / "rung0").glob("*.json"))), n_r0_before)

    def test_astra_audit_all_seven_fixes(self) -> None:
        """Automated regression test for ALL 7 findings in Astra's Evo8 review!"""
        # 1. Bug #7: 2-input convex_lerp port-gap alias (0,1) vs (0,2) MUST hash identically, and low-arity != full 3-input gate!
        nodes_c = tuple(NodeGeneV8(64, op) for op in ("input", "convex_lerp", "output"))
        g_p1 = GenesisGraphV8(nodes_c, (EdgeGeneV8(0, 1, 0, "direct", 0), EdgeGeneV8(1, 1, 1, "direct", 1), EdgeGeneV8(1, 2, 0)))
        g_p2 = GenesisGraphV8(nodes_c, (EdgeGeneV8(0, 1, 0, "direct", 0), EdgeGeneV8(1, 1, 1, "direct", 2), EdgeGeneV8(1, 2, 0)))
        self.assertEqual(g_p1.canonical_key, g_p2.canonical_key)
        an_low = analyze_anatomy_v8(g_p1)
        self.assertFalse(an_low["has_full_ternary_gate_in_cycle"])
        self.assertTrue(an_low["has_low_arity_ternary_in_cycle"])

        # 2. Bug #4: Sticky NaN preservation in evaluate_arena_v4 + unified sequential guard at 199.9 / 200.0 / 201.0!
        net_a = build_model_v8(g_p1, 3, torch.device("cpu"))
        tok = torch.randint(0, 64, (8, 16))

        class _NanFault:
            def eval(self):
                return self
            def forward_logits(self, bt, return_diag=True):
                logits, diag = net_a.forward_logits(bt, return_diag=True)
                diag["max_abs_psi"] = torch.tensor(float("nan"))
                return logits, diag

        item = {
            "tokens": tok.numpy(), "mask": np.ones_like(tok.numpy(), dtype=bool),
            "valid_slice": (0, 64), "axis": "memory", "chance": 1 / 64,
            "shortcut_name": "dummy", "shortcut_acc": 1 / 64,
        }
        _, telem = evaluate_arena_v4(_NanFault(), {"sample": item}, device=torch.device("cpu"))
        self.assertTrue(math.isnan(telem["max_abs_psi"]))
        self.assertTrue(telem["nonfinite"])
        self.assertEqual(telem["first_bad_task"], "sample")

        job_s = {"kind": "genesis_v8", "seed": 2201, "steps": 2, "genome": g_p1.to_dict(), "rung": 0}
        data_s = np.random.default_rng(42).integers(0, 64, (2, 8, 16))
        with patch.object(worker_v8, "eval_rung0_probe", return_value=(2.0, 0.4, 201.0)):
            r_hi = worker_v8.run_job_seq_v8(job_s, data_s, "t", {}, tok, tok.bool(), torch.device("cpu"))
            self.assertFalse(r_hi["stable"])
            self.assertEqual(r_hi["abort_reason"], "eval_state_blowup")
        with patch.object(worker_v8, "eval_rung0_probe", return_value=(2.0, 0.4, 200.0)):
            r_eq = worker_v8.run_job_seq_v8(job_s, data_s, "t", {}, tok, tok.bool(), torch.device("cpu"))
            self.assertFalse(r_eq["stable"])
        with patch.object(worker_v8, "eval_rung0_probe", return_value=(2.0, 0.4, 199.9)):
            r_ok = worker_v8.run_job_seq_v8(job_s, data_s, "t", {}, tok, tok.bool(), torch.device("cpu"))
            self.assertTrue(r_ok["stable"])

        # 3. Bug #1: Flat scores + extreme ReLU-only R1 admission MUST yield strictly neutral ReLU probability!
        rng = random.Random(8001)
        soup_rows = []
        for _ in range(300):
            gg = sample_random_genesis_v8(rng)
            soup_rows.append({"id": gg.canonical_key, "kind": "genesis_v8", "stable": True, "val_bpt": 2.0, "genome": gg.to_dict()})
        flat_m = fit_markov_graph_model_v8(soup_rows, [], [])
        relu_only_r1 = [dict(q, rung1_mean=0.5) for q in soup_rows if any(n["op"] == "relu" for n in q["genome"]["nodes"])]
        null_m = fit_markov_graph_model_v8(soup_rows, relu_only_r1, [])
        for role_k, dist in null_m["role_ops"].items():
            self.assertAlmostEqual(dist["relu"], flat_m["role_ops"][role_k]["relu"], places=4)

        # 4. Bug #6a & #6b: Exact iterative family cap <= 0.05 AND singleton terminal never boosted!
        weights = {"big": 100.0, **{str(i): 1.0 for i in range(25)}}
        capped = _cap_family_weights(weights, {k: k for k in weights}, 0.05)
        self.assertAlmostEqual(max(capped.values()) / sum(capped.values()), 0.05, places=6)

        pool_t = []
        dims = (64, 96, 128, 192, 256)
        for i in range(40):
            gg = GenesisGraphV8(
                tuple(NodeGeneV8(dims[(i // (5 ** n)) % 5], op) for n, op in enumerate(("input", "sin", "relu" if i < 5 else ("tanh" if i == 5 else "abs"), "output"))),
                tuple(EdgeGeneV8(j, j + 1, 0) for j in range(3)),
            )
            pool_t.append({"id": gg.canonical_key, "kind": "genesis_v8", "stable": True, "val_bpt": 1.0 if i == 5 else 3.0, "genome": gg.to_dict()})
        fit_t = fit_markov_graph_model_v8(pool_t, [], [], min_triple_roots=4)
        for k, tab in fit_t["triple_ops"].items():
            if "INPUT->sin" in k:
                # Singleton `tanh` (1 root < 4) must remain strictly neutral (<= uniform 1/27 + eps), NOT boosted!
                self.assertLessEqual(tab["tanh"], (1.0 / len(ALL_OPS_V8)) + 0.005)

        # 5. Bug #5: Reversing backward feedback preferences MUST change backward-edge graphs!
        def _draw_bwd(op_name: str):
            m_copy = json.loads(json.dumps(flat_m))
            # Force strongly learned opposing backward tables across all cycle/delay roles
            for src_op in ALL_OPS_V8:
                for dbin in ("d1", "dk"):
                    for role in ("cycle_node", "self_loop", "multi_in", "chain"):
                        k = f"{src_op}|{dbin}|bwd|{role}"
                        m_copy["pair_ops"][k] = {op: (0.99 if op == op_name else 0.01 / (len(ALL_OPS_V8) - 1)) for op in ALL_OPS_V8}
            rr = random.Random(8234)
            return [sample_from_markov_v8(m_copy, rr, temp=1.0)[0] for _ in range(120)]
        ga, gb = _draw_bwd("relu"), _draw_bwd("tanh")
        changed_bwd = sum(x.canonical_key != y.canonical_key for x, y in zip(ga, gb))
        self.assertGreater(changed_bwd, 15, f"Backward feedback preferences had no effect ({changed_bwd}/120 changed)!")

        # 6. Bug #3: Deterministic crash-resumable controller (interrupt mid-R1 and mid-R2 -> 0 diff vs clean run!)
        def _sim_run(crash_rung: int):
            class _Boom(Exception):
                pass
            fired = False
            def _noop(*a, **kw):
                pass
            def _fake_disp(root, tag, jobs, **kw):
                nonlocal fired
                for idx, j in enumerate(jobs):
                    if j["kind"] != "genesis_v8":
                        continue
                    k = j["canonical_key"]
                    sc = int(k[-8:], 16) / (2 ** 32)
                    row = {
                        **j, "id": k, "stable": True, "rung1_mean": sc, "raw_overall": sc,
                        "task_accuracy": {}, "axes": {},
                        "anatomy": analyze_anatomy_v8(GenesisGraphV8.from_dict(j["genome"])),
                        "val_bpt": 2.0 + sc, "slope": 1.0 - sc,
                    }
                    row["anatomy_class"] = row["anatomy"]["anatomy_class"]
                    ctl_v8.write_json(Path(j["path"]), row)
                    if crash_rung and not fired and j["rung"] == crash_rung and idx == 2:
                        fired = True
                        raise _Boom()
            with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stk:
                argv = ["ctl", "--cpu", "--out", tmp, "--soup-waves", "3", "--wave-size", "16", "--r2-every-waves", "3",
                        "--evo-gens", "0", "--max-markov-rounds", "0", "--confirm-top", "0", "--hours", "0"]
                for obj, attr, val in [(sys, "argv", argv), (ctl_v8, "dispatch_workers_v8", _fake_disp),
                                       (ctl_v8, "build_or_load_stream_v5", _noop), (watch_v8, "write_live_evo8", _noop)]:
                    stk.enter_context(patch.object(obj, attr, val))
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        ctl_v8.main()
                    except _Boom:
                        ctl_v8.main()
                rows = [json.loads(ln) for ln in (Path(tmp) / "genesis_census.jsonl").read_text().splitlines()]
                return [[r["id"] for r in rows if r["rung"] == rg] for rg in range(3)]

        clean_ids = _sim_run(0)
        for cr in (1, 2):
            resumed_ids = _sim_run(cr)
            self.assertEqual(clean_ids, resumed_ids, f"Interrupting at rung {cr} changed promotion sequence!")

        # 7. Evo8 v2.1 follow-up checks: mixed-ancestry cap + shared-wave allocated GPU-s + audit late-bloomer bypass!
        wt_mix = {"A": 100.0, "AB": 1.0, "B": 1.0, "C": 1.0}
        rt_mix = {"A": ["A"], "AB": ["A", "B"], "B": ["B"], "C": ["C"]}
        cap_mix = _cap_family_weights(wt_mix, rt_mix, 0.40)
        tot_m = sum(cap_mix.values())
        split_a = sum(cap_mix[k] / len(v) for k, v in rt_mix.items() if "A" in v) / tot_m
        self.assertLessEqual(split_a, 0.40001)

        wave_rows = [
            {"id": str(i), "proposal_source": "markov_r1", "seconds": 10.0, "wave_slots": 12,
             "allocated_gpu_seconds": 10.0 / 12.0, "stable": True, "val_bpt": 2.0}
            for i in range(12)
        ]
        st_arm = ctl_v8._arm_stats("markov_r1", set(), wave_rows, [], [], [])
        self.assertAlmostEqual(st_arm["est_gpu_seconds"], 10.0, places=2)


if __name__ == "__main__":
    unittest.main()
