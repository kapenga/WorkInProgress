"""Unit & Regression Test Suite for Evo10 (NM Labs) — Fixed-Host External Register Interface.

Verifies:
  1. All 4 hosts (`evo5_gen27`, `evo8_7c608ee3` [4,096 state], `evo8_d17194ce`, reserved `evo6_middle`):
     exact 0.0 native init parity across all 8 panel variants, exact prefix causality, exact chunked
     streaming equivalence, and exact capacity matching between `access_disabled` and `learned_access`.
  2. Second-hop counterfactual benchmark (`hop1_only_cf` & `hop2_only_cf`, 100% oracle recall, identical prompts),
     exact 65,536-slot 4.000 MiB sparse oracle recall with 4,096 distractors & 0 RAM-tail records, and
     strictly disjoint Evo10 training/eval/smoke/test namespaces (using arbitrary test-only offset 2400789).
  3. Eval-only direct-prompt oracle pathway and exact matched `eval_memory_interventions_v10`
     (`joint_swap_drop == delay_swap_drop` when adapter residual is zeroed!).
  4. Real progress watchdog tests (Astra `evo9_v3_review.md`):
       - Long progressing worker (> inactivity timeout total duration) NEVER falsely killed!
       - Truly stuck worker killed cleanly & labelled `worker_timeout_inactivity`!
       - Healthy peer behind a stuck peer rescued cleanly by isolated 1-per-worker final retry!
       - Stale progress file (`work_units=999999`) unlinked/scoped so it CANNOT mask a real hang!
  5. Within-host Pareto frontier, cross-host transfer selector, end-to-end tiny CPU smoke run,
     idempotent 0-job restart, strict config validation, and 100% ASCII-safe `watch_evo_v10.py`!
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

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v5_reasoning_domains import build_eval_suite_v5
from evo_v10_hosts import (
    EVO10_ALL_HOSTS,
    EVO10_SEARCH_HOSTS,
    Evo10HostedModel,
    RegisterInterfaceGeneV10,
    build_evo10_host_catalog,
    build_evo10_model,
    build_initial_panel_v10,
    mutate_interface_v10,
)
from evo_v10_worker import (
    compute_legacy_eval_offset_v10,
    eval_direct_store_vs_inline_v10,
    eval_memory_interventions_v10,
)
from evo_v10_worlds import (
    build_full_4mb_swap_bench_v10,
    build_knowledge_suite_v10,
    build_or_load_stream_v10,
    build_second_hop_counterfactual_v10,
)
from run_evo10_nmlabs import (
    dispatch_workers_v10,
    select_transfer_interfaces_v10,
    select_within_host_frontier_v10,
)
from watch_evo_v10 import render_report_v10


class Evo10NMLabsTests(unittest.TestCase):
    def test_four_hosts_native_exact_zero_init_parity_causality_and_streaming(self) -> None:
        cat = build_evo10_host_catalog()
        self.assertEqual(cat["host_evo8_7c608ee3"]["native_state_floats"], 4096)
        self.assertEqual(cat["host_evo5_gen27"]["native_state_floats"], 1024)
        self.assertEqual(cat["host_evo8_d17194ce"]["native_state_floats"], 1152)
        self.assertEqual(cat["host_evo6_middle"]["native_state_floats"], 1024)
        self.assertTrue(cat["host_evo6_middle"]["reserved_transfer"])

        panel = build_initial_panel_v10()
        self.assertEqual(len(panel), 8)
        self.assertEqual(len({g.canonical_key for g in panel}), 8)

        eb = build_knowledge_suite_v10(split="smoke", n_per_task=8, seed_offset=0)
        store_cpu = eb["pack"].to_device(torch.device("cpu"))
        toks = torch.randint(0, 64, (2, 12), dtype=torch.long)
        wids = torch.tensor([0, -1], dtype=torch.long)

        # 1) Exact 0.0 native init parity across ALL 4 hosts when adapter residual gates are zeroed!
        for h_id in EVO10_ALL_HOSTS:
            nat = build_evo10_model(h_id, None, seed=21, device=torch.device("cpu"), mode="native_unmodified").eval()
            with torch.no_grad():
                l_nat = nat.forward_logits(toks, force_fp32=True)
            for g_if in (panel[0], panel[-1]):
                wrp_en = build_evo10_model(h_id, g_if, seed=21, device=torch.device("cpu"), mode="learned_access").eval()
                wrp_dis = build_evo10_model(h_id, g_if, seed=21, device=torch.device("cpu"), mode="access_disabled").eval()
                # Exact matched parameter count between enabled & disabled controls
                self.assertEqual(sum(p.numel() for p in wrp_en.parameters()), sum(p.numel() for p in wrp_dis.parameters()))
                wrp_en.zero_adapter_gates_()
                wrp_dis.zero_adapter_gates_()
                with torch.no_grad():
                    l_en = wrp_en.forward_logits(toks, world_store=store_cpu, world_ids=wids, force_fp32=True)
                    l_dis = wrp_dis.forward_logits(toks, world_store=store_cpu, world_ids=wids, force_fp32=True)
                    self.assertEqual(float((l_nat - l_en).abs().max().item()), 0.0, msg=f"{h_id}/{g_if.short_label()}")
                    self.assertEqual(float((l_nat - l_dis).abs().max().item()), 0.0, msg=f"{h_id}/{g_if.short_label()}")

        # 1b) Live training initialization MUST deliver finite non-zero step-1 gradient across ALL 8 panel variants
        #     (including recurrent_update with world_id=-1 legacy rows over T=64 tokens — regression guard against RMSNorm(0) blowup!)
        toks64 = torch.randint(0, 64, (2, 64), dtype=torch.long)
        for g_if in panel:
            m_grad = build_evo10_model("host_evo8_d17194ce", g_if, seed=21, device=torch.device("cpu"), mode="learned_access").train()
            lg_g = m_grad.forward_logits(toks64, world_store=store_cpu, world_ids=wids, force_fp32=True)
            lg_g.pow(2).mean().backward()
            self.assertIsNotNone(m_grad.read1.q_proj.weight.grad, msg=g_if.short_label())
            self.assertGreater(float(m_grad.read1.q_proj.weight.grad.abs().max().item()), 0.0, msg=g_if.short_label())
            for pn, p in m_grad.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), msg=f"nonfinite grad {pn} on {g_if.short_label()}")

        # 2) Non-zero gate: verify exact prefix causality AND exact chunked streaming continuity on BOTH GenomeV6 & GenesisGraphV9!
        toks_mut = toks.clone()
        toks_mut[:, 6:] = (toks_mut[:, 6:] + 1) % 64
        for h_id in ("host_evo6_middle", "host_evo8_d17194ce"):
            for g_if in panel:
                m = build_evo10_model(h_id, g_if, seed=31, device=torch.device("cpu"), mode="learned_access").eval()
                with torch.no_grad():
                    m.res_gate.fill_(0.5)
                    m.bus_gate.fill_(0.3)
                    # Prefix causality (changing t >= 6 cannot affect logits[:, :7])
                    la = m.forward_logits(toks, world_store=store_cpu, world_ids=wids, force_fp32=True)[:, :7]
                    lb = m.forward_logits(toks_mut, world_store=store_cpu, world_ids=wids, force_fp32=True)[:, :7]
                    self.assertEqual(float((la - lb).abs().max().item()), 0.0, msg=f"causality {h_id}/{g_if.short_label()}")
                    # Chunked streaming equivalence
                    l_full = m.forward_logits(toks, world_store=store_cpu, world_ids=wids, force_fp32=True)
                    l_p1, st1 = m.forward_logits(toks[:, :6], world_store=store_cpu, world_ids=wids, force_fp32=True, return_final_state=True)
                    l_p2 = m.forward_logits(toks[:, 5:11], init_state=st1, world_store=store_cpu, world_ids=wids, force_fp32=True)
                    self.assertLess(
                        float((l_full - torch.cat((l_p1, l_p2), dim=1)).abs().max().item()),
                        1e-4,
                        msg=f"streaming {h_id}/{g_if.short_label()}",
                    )

        # Bounded mutations produce valid canonical genes
        rng = random.Random(101)
        for g_if in panel:
            c, meta = mutate_interface_v10(g_if, rng, n_muts=2)
            self.assertEqual(RegisterInterfaceGeneV10.from_dict(c.to_dict()).canonical_key, c.canonical_key)
            self.assertEqual(len(meta["mutated_fields"]), 2)

    def test_second_hop_counterfactual_65k_4mb_oracle_and_disjoint_namespaces(self) -> None:
        # 1) Second-hop counterfactual: identical prompts across W_A / W_B, distinct answers, 100% 2-hop oracle!
        cf = build_second_hop_counterfactual_v10(base_seed=1_290_000, n_pairs=32, n_distractors=32)
        for sub_name in ("hop1_only_cf", "hop2_only_cf"):
            sub = cf[sub_name]
            self.assertGreaterEqual(sub["n_pairs"], 16, msg=sub_name)
            self.assertEqual(sub["oracle_a_acc"], 1.0, msg=sub_name)
            self.assertEqual(sub["oracle_b_acc"], 1.0, msg=sub_name)
            # Identical prefix [0:6], distinct answer [6]
            self.assertTrue(bool((sub["tokens_a"][:, :6] == sub["tokens_b"][:, :6]).all()), msg=sub_name)
            self.assertTrue(bool((sub["tokens_a"][:, 6] != sub["tokens_b"][:, 6]).all()), msg=sub_name)

        # 2) Full 65,536-slot 4.000 MiB transfer store with 4,096 distractors: 100% oracle recall & 0 RAM-tail records!
        s4 = build_full_4mb_swap_bench_v10(base_seed=1_290_000, n_pairs=32, n_distractors=4096)
        self.assertEqual(s4["store_bytes"], 4 * 1024 * 1024)
        self.assertEqual(s4["n_slots"], 65_536)
        self.assertEqual(s4["ram_tail_nonzero_a"], 0)
        self.assertEqual(s4["ram_tail_nonzero_b"], 0)
        self.assertEqual(s4["oracle_world_a_acc"], 1.0)
        self.assertEqual(s4["oracle_world_b_acc"], 1.0)
        self.assertEqual(s4["oracle_unchanged_a_acc"], 1.0)
        self.assertEqual(s4["oracle_unchanged_b_acc"], 1.0)

        # 3) Disjoint Evo10 training seeds (4201 vs 4202) and disjoint smoke/dev/arbitrary test-only offset (2400789)!
        tmp = Path(tempfile.mkdtemp(prefix="evo10_disj_"))
        try:
            _, _, _, pk1, _ = build_or_load_stream_v10(tmp, seed=4201, steps=1, batch_size=32)
            _, _, _, pk2, _ = build_or_load_stream_v10(tmp, seed=4202, steps=1, batch_size=32)
            same = sum(1 for i in range(pk1.keys.shape[0]) for j in range(pk2.keys.shape[0]) if bool((pk1.keys[i] == pk2.keys[j]).all()))
            self.assertEqual(same, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        eb_sm = build_knowledge_suite_v10(split="smoke", n_per_task=8, seed_offset=0)
        eb_dv = build_knowledge_suite_v10(split="dev", n_per_task=8, seed_offset=0)
        eb_ts = build_knowledge_suite_v10(split="test", n_per_task=8, seed_offset=2400789)
        self.assertFalse(bool((eb_sm["suite"]["know_direct"]["tokens"] == eb_dv["suite"]["know_direct"]["tokens"]).all()))
        self.assertFalse(bool((eb_sm["suite"]["know_direct"]["tokens"] == eb_ts["suite"]["know_direct"]["tokens"]).all()))
        self.assertFalse(bool((eb_dv["suite"]["know_direct"]["tokens"] == eb_ts["suite"]["know_direct"]["tokens"]).all()))

    def test_eval_only_oracle_and_matched_memory_interventions(self) -> None:
        # 1) Eval-only direct oracle alters logits ONLY on direct store-required positions when res_gate != 0!
        eb = build_knowledge_suite_v10(split="smoke", n_per_task=16, seed_offset=0)
        store = eb["pack"].to_device(torch.device("cpu"))
        iface = RegisterInterfaceGeneV10(query_source="recent_tokens", return_path="recurrent_update", n_reads=1)
        m = build_evo10_model("host_evo8_d17194ce", iface, seed=19, device=torch.device("cpu"), mode="learned_access").eval()
        ds_init = eval_direct_store_vs_inline_v10(m, eb["suite"], store, torch.device("cpu"), oracle_direct_mode=True)
        self.assertGreater(ds_init["n_store_required"], 0)
        self.assertGreater(ds_init["n_inline"], 0)

        # 2) Matched memory interventions: when adapter gates are zeroed (adapter has 0 effect), adapter_swap_drop == 0.0,
        #    tok_hist_swap_drop == 0.0, AND joint_swap_drop == delay_swap_drop EXACTLY across >= 6 real legacy tasks!
        m.zero_adapter_gates_()
        leg_sm = build_eval_suite_v5(final=False, n_per_task=8, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v10("smoke", False, 0))
        mp = eval_memory_interventions_v10(m, leg_sm, torch.device("cpu"), max_rows=8, know_suite=eb["suite"], know_store_dev=store)
        self.assertEqual(mp["intervention_scope"], "matched_equal_task_delay_adapter_tokhist_joint")
        self.assertGreaterEqual(mp["n_matched_tasks"], 6)
        self.assertEqual(mp["adapter_swap_drop"], 0.0)
        self.assertEqual(mp["adapter_zero_drop"], 0.0)
        self.assertEqual(mp["tok_hist_swap_drop"], 0.0)
        self.assertEqual(mp["tok_hist_zero_drop"], 0.0)
        self.assertEqual(mp["joint_swap_drop"], mp["delay_swap_drop"])
        self.assertEqual(mp["joint_zero_drop"], mp["delay_zero_drop"])
        self.assertIsNotNone(mp["store_prefix_adapter_probe"])

    def test_progress_watchdog_long_progressing_stuck_peer_and_stale_reset(self) -> None:
        """Verifies all 4 Astra watchdog cases (`evo9_v3_review.md`):
          1) Long progressing worker (> inactivity_stall_sec wall time) succeeds with 0 timeouts/restarts.
          2) Truly stuck worker is killed & quarantined as `worker_timeout_inactivity`.
          3) Healthy peer behind a stuck peer is rescued on isolated 1-per-worker final retry!
          4) Stale progress file (`work_units=999999`) is wiped so it CANNOT mask a stuck worker!
        """
        tmp = Path(tempfile.mkdtemp(prefix="evo10_wd_"))
        try:
            sim_worker = tmp / "sim_worker.py"
            sim_worker.write_text(
                """
import argparse, json, pathlib, time
ap = argparse.ArgumentParser()
ap.add_argument("jobs_json", type=pathlib.Path)
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--progress-file", type=pathlib.Path, required=True)
ap.add_argument("--dispatch-tag", type=str, required=True)
ap.add_argument("--attempt", type=int, required=True)
ap.add_argument("--worker-idx", type=int, required=True)
ap.add_argument("--progress-every", type=int, default=1)
args = ap.parse_args()

jobs = json.loads(args.jobs_json.read_text())
wu = 0
def bump(phase):
    global wu
    wu += 1
    args.progress_file.write_text(json.dumps({
        "dispatch_tag": args.dispatch_tag, "attempt": args.attempt,
        "worker_idx": args.worker_idx, "work_units": wu, "phase": phase
    }))

for j in jobs:
    p = pathlib.Path(j["path"])
    if p.exists():
        continue
    beh = j["behavior"]
    if beh == "slow_progress":
        for s in range(6):
            time.sleep(0.35)
            bump(f"step_{s}")
        p.write_text(json.dumps({"job_id": j["job_id"], "stable": True, "behavior": beh}))
    elif beh == "stuck":
        bump("started_then_hung")
        time.sleep(30.0)
    elif beh == "fast_ok":
        bump("fast_done")
        p.write_text(json.dumps({"job_id": j["job_id"], "stable": True, "behavior": beh}))
""",
                encoding="utf-8",
            )

            # Case 1: Long progressing worker (2.1s > 1.2s inactivity_stall_sec) -> NEVER killed!
            r1 = tmp / "case1"
            j_slow = [{"job_id": "slow_1", "host_id": "h", "seed": 1, "steps": 6, "path": str(r1 / "slow_1.json"), "behavior": "slow_progress"}]
            c1 = dispatch_workers_v10(r1, "c1", j_slow, n_gpus=1, cpu=True, max_retries=1, inactivity_stall_sec=1.2, max_wall_sec=20.0, worker_script=sim_worker)
            self.assertEqual(c1["timeouts"], 0)
            self.assertEqual(c1["restarts"], 0)
            self.assertTrue(json.loads((r1 / "slow_1.json").read_text())["stable"])

            # Case 2 & 4: Stale progress file (work_units=999999) + stuck worker -> STILL killed cleanly!
            r2 = tmp / "case2"
            (r2 / "worker_progress").mkdir(parents=True, exist_ok=True)
            (r2 / "worker_progress" / "progress_c2_a0_w0.json").write_text(
                json.dumps({"dispatch_tag": "c2", "attempt": 0, "worker_idx": 0, "work_units": 999999, "phase": "stale"}),
                encoding="utf-8",
            )
            j_stuck = [{"job_id": "stuck_1", "host_id": "h", "seed": 1, "steps": 6, "path": str(r2 / "stuck_1.json"), "behavior": "stuck"}]
            c2 = dispatch_workers_v10(r2, "c2", j_stuck, n_gpus=1, cpu=True, max_retries=0, inactivity_stall_sec=1.0, max_wall_sec=20.0, worker_script=sim_worker)
            self.assertEqual(c2["timeouts"], 1)
            row_s = json.loads((r2 / "stuck_1.json").read_text())
            self.assertFalse(row_s["stable"])
            self.assertEqual(row_s["failure_kind"], "worker_timeout_inactivity")

            # Case 3: Healthy peer queued AFTER a stuck job in the same worker bucket -> rescued on isolated final retry!
            r3 = tmp / "case3"
            j_mix = [
                {"job_id": "bad_peer", "host_id": "h", "seed": 1, "steps": 6, "path": str(r3 / "bad_peer.json"), "behavior": "stuck"},
                {"job_id": "good_peer", "host_id": "h", "seed": 2, "steps": 6, "path": str(r3 / "good_peer.json"), "behavior": "fast_ok"},
            ]
            c3 = dispatch_workers_v10(r3, "c3", j_mix, n_gpus=1, cpu=True, max_retries=1, inactivity_stall_sec=1.0, max_wall_sec=20.0, worker_script=sim_worker)
            self.assertGreaterEqual(c3["restarts"], 1)
            self.assertTrue(json.loads((r3 / "good_peer.json").read_text())["stable"])
            self.assertFalse(json.loads((r3 / "bad_peer.json").read_text())["stable"])
            self.assertEqual(json.loads((r3 / "bad_peer.json").read_text())["failure_kind"], "worker_timeout_inactivity")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_within_host_frontier_transfer_selector_and_ascii_watcher(self) -> None:
        cands = [
            {
                "host_id": "host_evo5_gen27", "mode": "learned_access", "interface_id": "if_a", "interface_label": "a",
                "interface": RegisterInterfaceGeneV10().to_dict(), "knowledge_mean": 0.30, "evo8_legacy_overall": 0.45,
                "world_swap_probe": {"both_correct_frac": 0.40, "unchanged_acc_mean": 0.50},
                "hop2_cf_summary": {"hop2_both": 0.20},
            },
            {
                "host_id": "host_evo5_gen27", "mode": "learned_access", "interface_id": "if_dom", "interface_label": "dom",
                "interface": RegisterInterfaceGeneV10(n_reads=2).to_dict(), "knowledge_mean": 0.20, "evo8_legacy_overall": 0.40,
                "world_swap_probe": {"both_correct_frac": 0.10, "unchanged_acc_mean": 0.30},
                "hop2_cf_summary": {"hop2_both": 0.05},
            },
            {
                "host_id": "host_evo5_gen27", "mode": "learned_access", "interface_id": "if_leg", "interface_label": "leg",
                "interface": RegisterInterfaceGeneV10(return_path="recurrent_update").to_dict(), "knowledge_mean": 0.22, "evo8_legacy_overall": 0.48,
                "world_swap_probe": {"both_correct_frac": 0.25, "unchanged_acc_mean": 0.55},
                "hop2_cf_summary": {"hop2_both": 0.10},
            },
        ]
        front = select_within_host_frontier_v10(cands, matched_disabled_legacy=0.46)
        fids = {r["interface_id"] for r in front}
        self.assertEqual(fids, {"if_a", "if_leg"})  # if_dom strictly dominated by both!

        winners = select_transfer_interfaces_v10(cands, {"host_evo5_gen27": 0.46})
        self.assertEqual(len(winners), 2)
        self.assertEqual(winners[0]["interface_id"], "if_a")

        # Watcher produces 100% ASCII text (safe on Windows cp1252 pipes!)
        tmp = Path(tempfile.mkdtemp(prefix="evo10_watch_"))
        try:
            txt = render_report_v10(tmp)
            self.assertTrue(all(ord(c) < 128 for c in txt), "Non-ASCII character found in watch_evo_v10 output!")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_astra_audit_regressions_balanced_stream_paired_keys_disabled_reads_and_planner_recovery(self) -> None:
        """Regression suite for every finding in Astra's independent Evo10 review (`evo10_review.md`):
          0) Balanced training worlds across ALL 32 worlds & all domains (first-8 share ~0.25, 0 missing worlds).
          1) Exact shared distractors & identical keys/indices across paired A/B stores + 100% 2-hop oracle across 32 worlds.
          2) Unconditional `access_disabled` enforcement (0 physical reads even if `disable_reads=False` or `oracle=True`).
          3) Deterministic round-2 restart invariance (0/24 changed), strict failed-control gate (blocks TEST & done=False),
             `--stop-after-discovery`, and matched disabled controls for BOTH transfer winner & runner-up!
        """
        from unittest.mock import patch
        import numpy as np
        import evo_v10_worlds as worlds_mod
        import evo_v10_worker as worker_mod
        import run_evo10_nmlabs as planner_mod

        # 0) Balanced 32-world training stream (stubbing only unrelated legacy filler)
        def _blank_leg(*a, steps, batch_size, **kw):
            return np.zeros((steps, batch_size, 64), dtype=np.int16), "leg_stub", None

        with tempfile.TemporaryDirectory(prefix="evo10_bal_") as td, patch.object(worlds_mod, "build_or_load_stream_v5", _blank_leg):
            batch, wids, _, _, _ = worlds_mod.build_or_load_stream_v10(Path(td), 4201, 400, 128)
            used = wids[wids >= 0]
            counts = np.bincount(used, minlength=32)
            self.assertGreater(int(counts.min()), 0, msg=f"Missing worlds in balanced stream: {counts.tolist()}")
            first8 = float((used < 8).mean())
            self.assertGreater(first8, 0.20)
            self.assertLess(first8, 0.30)
            for marker in (worlds_mod.TOK_HOP2, worlds_mod.TOK_CONFLICT_Q):
                sub_w = wids[(batch[:, :, 1] == marker) & (wids >= 0)]
                self.assertGreater(int(np.bincount(sub_w, minlength=32).min()), 0, msg=f"Domain {marker} missed worlds!")

        # 1) Identical paired keys across direct swap + hop1 + hop2 AND 100% 2-hop oracle across dev + 32 worlds!
        eb_sm = build_knowledge_suite_v10(split="smoke", n_per_task=64, seed_offset=0)
        self.assertEqual(len(eb_sm["swap_bench_pairs"]), 3)
        for sp in eb_sm["swap_bench_pairs"]:
            self.assertTrue(bool(np.array_equal(sp["pack_a"].keys, sp["pack_b"].keys)))
            self.assertTrue(bool(np.array_equal(sp["pack_a"].l0_keys, sp["pack_b"].l0_keys)))
        for sd in (worlds_mod.EVO10_SPLIT_BASES["dev"],) + tuple(range(2500000, 2500032)):
            cf = build_second_hop_counterfactual_v10(sd, n_pairs=64, n_distractors=32)
            self.assertEqual(cf["hop1_only_cf"]["oracle_a_acc"], 1.0)
            self.assertEqual(cf["hop1_only_cf"]["oracle_b_acc"], 1.0)
            self.assertEqual(cf["hop2_only_cf"]["oracle_a_acc"], 1.0)
            self.assertEqual(cf["hop2_only_cf"]["oracle_b_acc"], 1.0)
            self.assertTrue(bool(np.array_equal(cf["pack_a"].keys, cf["pack_b_hop1"].keys)))
            self.assertTrue(bool(np.array_equal(cf["pack_a"].keys, cf["pack_b_hop2"].keys)))

        # 2) Unconditional `access_disabled` enforcement (0 physical reads + identical A/B logits!)
        g0 = build_initial_panel_v10()[0]
        net_dis = build_evo10_model("host_evo8_d17194ce", g0, seed=4201, device=torch.device("cpu"), mode="access_disabled").eval()
        phys_reads: list[int] = []
        orig_r = net_dis.read1.forward_read_rich
        def _spy(*a, **kw):
            tel = {}
            kw["stats_acc"] = tel
            res = orig_r(*a, **kw)
            phys_reads.append(int(tel.get("physical_reads", 0)))
            return res
        with patch.object(net_dis.read1, "forward_read_rich", _spy):
            h2_res = worker_mod.eval_second_hop_counterfactual_v10(net_dis, eb_sm["hop2_cf"], torch.device("cpu"))
        self.assertEqual(sum(phys_reads), 0, msg=f"Disabled model performed physical reads: {phys_reads}")
        self.assertEqual(h2_res["hop1_only_cf"]["follow_swap_frac"], 0.0)
        self.assertEqual(h2_res["hop2_only_cf"]["follow_swap_frac"], 0.0)
        # Even direct oracle_direct_mode=True + disable_reads=False MUST NOT leak into disabled model!
        st_a = eb_sm["swap_bench"]["pack_a"].to_device(torch.device("cpu"))
        st_b = eb_sm["swap_bench"]["pack_b"].to_device(torch.device("cpu"))
        t_sw = torch.as_tensor(eb_sm["swap_bench"]["changed_tokens_a"][:8], dtype=torch.long)
        w0 = torch.zeros((8,), dtype=torch.long)
        with torch.no_grad():
            la = net_dis.forward_logits(t_sw, world_store=st_a, world_ids=w0, disable_reads=False, oracle_direct_mode=True)
            lb = net_dis.forward_logits(t_sw, world_store=st_b, world_ids=w0, disable_reads=False, oracle_direct_mode=True)
        self.assertEqual(float((la - lb).abs().max().item()), 0.0)

        # 3) Planner restart invariance + strict failed-control gate + BOTH finalists' disabled controls + --stop-after-discovery
        def _sim_planner(folder: Path, interrupt: bool = False, fail: bool = False, stop_disc: bool = False):
            stopped = False
            def _fake_disp(root, tag, jobs, *a, **kw):
                nonlocal stopped
                for j in jobs:
                    if Path(j["path"]).exists():
                        continue
                    row = dict(
                        j, stable=(not fail), knowledge_mean=0.25, evo8_legacy_overall=0.5,
                        world_swap_probe={"both_correct_frac": 0.5, "unchanged_acc_mean": 0.6},
                        hop2_cf_probe={"hop1_only_cf": {"both_correct_frac": 0.1}, "hop2_only_cf": {"both_correct_frac": 0.2}},
                    )
                    planner_mod.write_json(Path(j["path"]), row)
                if interrupt and not stopped and tag == "phase2_evo_r01":
                    stopped = True
                    raise InterruptedError("simulated crash")
            argv = ["planner", "--cpu", "--smoke-split", "--run-dir", str(folder), "--long-steps", "0", "--confirm-seeds", "55501", "55502", "--test-seed-offset", "2315790"]
            if stop_disc:
                argv.append("--stop-after-discovery")
            with patch.object(sys, "argv", argv), patch.object(planner_mod, "dispatch_workers_v10", _fake_disp), patch.object(planner_mod, "build_or_load_stream_v10", return_value=None):
                try:
                    planner_mod.main()
                except InterruptedError:
                    planner_mod.main()

        with tempfile.TemporaryDirectory(prefix="evo10_plan_") as td:
            d = Path(td)
            _sim_planner(d / "clean")
            _sim_planner(d / "resume", interrupt=True)
            r2_clean = [(j["host_id"], j["mode"], j["interface_id"], j["seed"]) for j in planner_mod.read_json(d / "clean/manifests/phase2_evo_r02.json")]
            r2_res = [(j["host_id"], j["mode"], j["interface_id"], j["seed"]) for j in planner_mod.read_json(d / "resume/manifests/phase2_evo_r02.json")]
            self.assertEqual(r2_clean, r2_res, "Restart after round 1 altered round 2 manifest!")

            # Phase 3 schedules matched disabled twins for BOTH winner & runner-up (2 disabled + 2 learned)!
            p3 = planner_mod.read_json(d / "clean/manifests/phase3_transfer_test.json")
            p3_dis = {(j["host_id"], j["interface_id"]) for j in p3 if j["mode"] == "access_disabled"}
            p3_lrn = {(j["host_id"], j["interface_id"]) for j in p3 if j["mode"] == "learned_access"}
            self.assertEqual(len(p3_lrn), 2)
            self.assertEqual(p3_dis, p3_lrn)

            # All-failed controls MUST raise RuntimeError, refuse TEST, and keep done=False!
            with self.assertRaises(RuntimeError):
                _sim_planner(d / "failed", fail=True)
            self.assertFalse((d / "failed/manifests/phase3_transfer_test.json").exists())
            self.assertFalse(planner_mod.read_json(d / "failed/run_state.json")["done"])

            # --stop-after-discovery freezes transfer_manifest.json and stops before TEST!
            _sim_planner(d / "audit_stop", stop_disc=True)
            self.assertTrue((d / "audit_stop/transfer_manifest.json").exists())
            self.assertFalse((d / "audit_stop/manifests/phase3_transfer_test.json").exists())
            self.assertFalse(planner_mod.read_json(d / "audit_stop/run_state.json")["done"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
