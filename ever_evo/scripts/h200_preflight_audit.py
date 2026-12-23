#!/usr/bin/env python3
"""Independent H200 Preflight Self-Audit for NM Labs Ever_Evo (v9).

Runs completely in a fresh temporary workspace (zero edits to production runs, Evo3-Evo10 archives,
or sealed holdouts) and independently verifies:
  1. Real H200 Evo8 + Evo10 dev archive import integrity (0 conflicts, 0 schema/seed issues, holdouts sealed)
  2. Real GPU external-retrieval learnability & causal controls:
       - DirectRegisterReader (`direct`), GatedRegisterReader (`gated`), and matched `access_disabled` control
       - Proves genuine world-swap retrieval (`swap_both` high vs ~0% on `access_disabled`)
       - Proves exact 0.0 causality, streaming parity (`tok_hist`), episode isolation, and DirectReader state isolation
       - Reports live H200 `tok/s`, `useful_tok/s`, and optional matched `c=1 vs c=2` GPU throughput benchmark
  3. Full live 2-pass DeepSeek Neural Mechanic review (Proposer -> Fresh-Context Critic -> Production Validator)
       - Verifies real `model_id`, `finish_reason='stop'`, real token accounting, `validation['valid']==True`,
         and valid compiled candidate + matched control graphs!

Usage (from WorkInProgress/ever_evo on H200 server, single GPU 4):
  CUDA_VISIBLE_DEVICES=4 ../.venv/bin/python -u scripts/h200_preflight_audit.py \
    --evo8-dir ../evo_v8/runs/h200_evo8_v2_1 \
    --evo10-dir ../evo_v10/runs/h200_evo10_interface_v3 \
    --base-url http://localhost:8001/v1 \
    --steps 1200 --batch-size 128 --eval-n 64 --dim 128 --bench-concurrency
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ever_evo.config import EverEvoConfig, ResearcherConfig, extract_hop2_cf_scores
from ever_evo.db import EverEvoStore
from ever_evo.executor import benchmark_gpu_concurrency, run_ever_evo_trial
from ever_evo.graph_ir import (
    CompiledEverEvoModel,
    InternalRegReadNodeV1,
    has_delayed_query_dependency,
    make_internal_register_recurrent_host,
    verify_compiled_model_v1,
    verify_graph_v1,
)
from ever_evo.importers import import_evo8_archive, import_evo10_dev_archive
from ever_evo.orchestrator import run_research_cycle, seed_initial_library
from ever_evo.researcher import LiveDeepSeekClient
from evo_v9_worlds import generate_synthetic_world
from evo_v10_worlds import _pack_single_world_compact


@torch.no_grad()
def _measure_query_state_sensitivity(graph, device: torch.device) -> float:
    m = CompiledEverEvoModel(graph, seed=53).to(device).eval()
    readers = [nd for nd in m.node_mods if isinstance(nd, InternalRegReadNodeV1)]
    if len(readers) != 1:
        raise AssertionError(f"Expected 1 InternalRegReadNodeV1, found {len(readers)}")
    readers[0].reader.skip_head.weight.zero_()
    readers[0].reader.skip_head.bias.fill_(20.0)
    captured: list[torch.Tensor] = []
    readers[0].reader.q_proj.register_forward_hook(
        lambda _mod, _inp, y: captured.append(torch.nn.functional.normalize(y.float(), dim=-1, eps=1e-6))
    )
    ws = _pack_single_world_compact(generate_synthetic_world(123), 123).to_device(device)
    toks = torch.tensor([[56, 4, 21, 59], [56, 4, 21, 59]], device=device, dtype=torch.long)
    st_in = torch.zeros((2, m.total_state_floats), device=device, dtype=torch.float32)
    torch.manual_seed(9)
    st_in[1] = torch.randn_like(st_in[1])
    m.forward_logits(toks, init_state=(st_in, None), world_store=ws, world_ids=torch.zeros(2, device=device, dtype=torch.long), force_fp32=True)
    return float((captured[-1][0] - captured[-1][1]).abs().max().item())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evo8-dir", type=Path, required=True)
    ap.add_argument("--evo10-dir", type=Path, required=True)
    ap.add_argument("--base-url", type=str, default="http://localhost:8001/v1")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--host", type=str, default="gru_internal_reg")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bench-concurrency", action="store_true", help="Also run matched c=1 vs c=2 GPU benchmark")
    ap.add_argument("--bench-steps", type=int, default=200)
    ap.add_argument("--skip-gpu-train", action="store_true", help="Skip GPU training gate (archive + DeepSeek only)")
    ap.add_argument("--skip-deepseek", action="store_true", help="Skip live DeepSeek 2-pass cycle")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    td = Path(tempfile.mkdtemp(prefix="ever_evo_h200_audit_"))
    report: dict[str, Any] = {"checks": {}, "passed": True}

    def _record(name: str, ok: bool, details: dict[str, Any]) -> None:
        report["checks"][name] = {"ok": bool(ok), **details}
        if not ok:
            report["passed"] = False
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {json.dumps(details, sort_keys=True)}")

    try:
        ws = td / "audit_ws"
        cfg = EverEvoConfig(
            workspace_dir=str(ws),
            journal_mode="live",
            researcher=ResearcherConfig(mode="live_local", base_url=args.base_url),
        )
        st = EverEvoStore(cfg.db_path(), journal_mode="live")
        seed_initial_library(st, dim=args.dim)

        # 1) Archive integrity gate (read-only on real H200 Evo8 + Evo10 dev dirs)
        print("\n=== AUDIT 1: REAL ARCHIVE INTEGRITY (READ-ONLY) ===")
        r8 = import_evo8_archive(st, args.evo8_dir, rungs=(2,))
        r10 = import_evo10_dev_archive(st, args.evo10_dir)
        ok_arc = (
            bool(r8.get("available"))
            and bool(r10.get("available"))
            and int(r10.get("conflicting_duplicate_keys", 1)) == 0
            and int(r10.get("hop2_cf_schema_issues", 1)) == 0
            and int(r10.get("seed_integrity_issues", 1)) == 0
            and int(r10.get("unexpected_observations", 1)) == 0
            and int(r10.get("recovered_direct_specialists", 0)) >= 1
            and int(r10.get("recovered_multihop_specialists", 0)) >= 1
        )
        _record("archive_integrity", ok_arc, {
            "evo8_r2_complete": r8.get("r2_complete_both_2201_2202_stable"),
            "evo8_sealed_excluded": r8.get("sealed_final_test_files_excluded"),
            "evo10_inserted": r10.get("inserted"),
            "evo10_conflicts": r10.get("conflicting_duplicate_keys"),
            "evo10_seed_issues": r10.get("seed_integrity_issues"),
            "evo10_schema_issues": r10.get("hop2_cf_schema_issues"),
            "evo10_direct_specialists": r10.get("recovered_direct_specialists"),
            "evo10_multihop_specialists": r10.get("recovered_multihop_specialists"),
        })

        # 2) Real GPU external-retrieval learnability & causal invariants
        if not args.skip_gpu_train:
            print("\n=== AUDIT 2: REAL GPU EXTERNAL RETRIEVAL & CAUSAL INVARIANTS ===")
            dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
            g_dir = make_internal_register_recurrent_host(args.host, dim=args.dim, reader_mode="direct")
            g_gat = make_internal_register_recurrent_host(args.host, dim=args.dim, reader_mode="gated")
            g_dis = make_internal_register_recurrent_host(args.host, dim=args.dim, reader_mode="direct", access_disabled=True)

            # Structural & runtime behavioral checks
            ws_chk = _pack_single_world_compact(generate_synthetic_world(77), 77).to_device(dev)
            cv_dir = verify_compiled_model_v1(CompiledEverEvoModel(g_dir, seed=7).to(dev), world_store=ws_chk, device=dev)
            cv_gat = verify_compiled_model_v1(CompiledEverEvoModel(g_gat, seed=7).to(dev), world_store=ws_chk, device=dev)
            q_sens_dir = _measure_query_state_sensitivity(g_dir, dev)
            q_sens_gat = _measure_query_state_sensitivity(g_gat, dev)
            dep_dir = has_delayed_query_dependency(g_dir)["has_delayed_dependency"]
            ok_struct = (
                bool(cv_dir["valid"])
                and bool(cv_gat["valid"])
                and (not dep_dir)
                and (q_sens_dir < 1e-6)
                and (q_sens_gat > 1e-4)
            )
            _record("streaming_and_direct_isolation", ok_struct, {
                "direct_stream_diff": cv_dir["streaming_max_diff"],
                "gated_stream_diff": cv_gat["streaming_max_diff"],
                "direct_delayed_dep": dep_dir,
                "direct_q_state_diff": round(q_sens_dir, 8),
                "gated_q_state_diff": round(q_sens_gat, 6),
            })

            # Train matched trio on identical disposable smoke stream & seed!
            sc_dir = td / "stream_cache"
            trio: dict[str, dict[str, Any]] = {}
            for lbl, g_obj in (("direct", g_dir), ("gated", g_gat), ("access_disabled", g_dis)):
                t0 = time.monotonic()
                res = run_ever_evo_trial(
                    g_obj,
                    seed=6101,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    eval_n=args.eval_n,
                    stream_cache_dir=sc_dir,
                    split="smoke",
                    device_str=str(dev),
                    exp_id=f"audit_{lbl}",
                    role="candidate" if lbl != "access_disabled" else "disabled_control",
                )
                m = res.get("metrics") or {}
                c = res.get("cost") or {}
                sw = m.get("world_swap_probe") or {}
                ex_h = extract_hop2_cf_scores(m.get("hop2_cf_probe"))
                rt = m.get("reg_telemetry") or {}
                trio[lbl] = {
                    "stable": bool(res.get("stable")),
                    "abort_reason": res.get("abort_reason", ""),
                    "wall_s": round(time.monotonic() - t0, 1),
                    "tps": c.get("tokens_per_second"),
                    "useful_tps": c.get("useful_tokens_per_second"),
                    "quality_q": m.get("quality_q"),
                    "legacy": m.get("evo8_legacy_overall"),
                    "knowledge": m.get("knowledge_mean"),
                    "swap_both": sw.get("both_correct_frac"),
                    "unch_acc": sw.get("unchanged_acc_mean", sw.get("unchanged_acc")),
                    "unch_flip": sw.get("unchanged_incorrect_flip_rate"),
                    "hop1_cf": ex_h["hop1_cf_both"],
                    "hop2_cf": ex_h["hop2_cf_both"],
                    "bytes_per_tok": rt.get("bytes_read_per_tok"),
                }
                print(f"  [TRAIN {lbl}] {json.dumps(trio[lbl], sort_keys=True)}")

            sw_dir = float(trio["direct"]["swap_both"] or 0.0)
            sw_gat = float(trio["gated"]["swap_both"] or 0.0)
            sw_dis = float(trio["access_disabled"]["swap_both"] or 0.0)
            ok_ret = (
                trio["direct"]["stable"]
                and trio["gated"]["stable"]
                and trio["access_disabled"]["stable"]
                and (sw_dir >= 0.40)
                and ((sw_dir - sw_dis) >= 0.35)
                and (sw_dis <= 0.15)
            )
            _record("external_retrieval_learnability", ok_ret, {
                "direct_swap_both": sw_dir,
                "gated_swap_both": sw_gat,
                "disabled_swap_both": sw_dis,
                "delta_direct_vs_disabled": round(sw_dir - sw_dis, 4),
                "direct_tps": trio["direct"]["tps"],
                "gated_tps": trio["gated"]["tps"],
                "direct_wall_s": trio["direct"]["wall_s"],
            })

            if args.bench_concurrency and dev.type == "cuda":
                print("\n=== AUDIT 2b: MATCHED GPU CONCURRENCY BENCHMARK (c=1 vs c=2) ===")
                b_res = benchmark_gpu_concurrency(
                    concurrencies=(1, 2),
                    jobs_per_level=4,
                    steps=args.bench_steps,
                    batch_size=args.batch_size,
                    eval_n=32,
                    dim=args.dim,
                    device_str=str(dev),
                )
                lvls = {int(x["concurrency"]): x for x in (b_res.get("levels") or [])}
                c1_tps = float((lvls.get(1) or {}).get("est_aggregate_useful_tps", 0.0))
                c2_tps = float((lvls.get(2) or {}).get("est_aggregate_useful_tps", 0.0))
                c1_jph = float((lvls.get(1) or {}).get("completed_jobs_per_hour", 0.0))
                c2_jph = float((lvls.get(2) or {}).get("completed_jobs_per_hour", 0.0))
                speedup = round(c2_tps / max(1e-6, c1_tps), 3) if c1_tps > 0 else 0.0
                _record("matched_gpu_concurrency_c1_vs_c2", c1_tps > 0 and c2_tps > 0, {
                    "c1_agg_useful_tps": round(c1_tps, 1),
                    "c2_agg_useful_tps": round(c2_tps, 1),
                    "c1_jobs_per_hr": round(c1_jph, 2),
                    "c2_jobs_per_hr": round(c2_jph, 2),
                    "c2_over_c1_ratio": speedup,
                    "c2_peak_cuda_mb": (lvls.get(2) or {}).get("peak_cuda_mb_per_worker"),
                    "solo_retime": b_res.get("solo_retime"),
                })

        # 3) Full live 2-pass DeepSeek-V4.1-Flash review gate
        if not args.skip_deepseek:
            print("\n=== AUDIT 3: LIVE 2-PASS DEEPSEEK NEURAL MECHANIC CYCLE ===")
            client = LiveDeepSeekClient(cfg.researcher)
            pr = client.probe_endpoint()
            ok_probe = bool(pr.get("reachable")) and bool(pr.get("json_mode_ok"))
            _record("deepseek_probe", ok_probe, {
                "model_id": pr.get("model_id"),
                "json_mode_ok": pr.get("json_mode_ok"),
                "latency_ms": pr.get("latency_ms"),
                "error": pr.get("error"),
            })
            if ok_probe:
                cy = run_research_cycle(
                    st,
                    cfg,
                    client,
                    cycle_index=1,
                    source_version="auto",
                    steps=1800,
                    batch_size=128,
                    eval_n=64,
                    target_dim=args.dim,
                    split="dev",
                    device_str=args.device,
                    estimated_job_gpu_s=90.0,
                    stop_after_stage="validated",
                )
                tc = cy.get("token_cost") or {}
                val = cy.get("validation") or {}
                prop = cy.get("proposal") or {}
                crit = cy.get("critique") or {}
                passes = tc.get("passes") or []
                all_stop = bool(passes) and all((p.get("usage") or {}).get("finish_reason") == "stop" for p in passes)
                ok_ds = (
                    cy.get("status") == "validated"
                    and cy.get("model_id") not in ("", "local_deepseek")
                    and int(tc.get("total_tokens", 0)) > 0
                    and int(tc.get("total_tokens", 0)) <= int(cfg.budget.max_ai_tokens_per_review)
                    and all_stop
                    and bool(val.get("valid"))
                    and len(val.get("errors") or []) == 0
                )
                _record("deepseek_two_pass_review", ok_ds, {
                    "status": cy.get("status"),
                    "model_id": cy.get("model_id"),
                    "n_passes": tc.get("n_passes"),
                    "total_tokens": tc.get("total_tokens"),
                    "token_cap": cfg.budget.max_ai_tokens_per_review,
                    "finish_reasons": [(p.get("role"), (p.get("usage") or {}).get("finish_reason")) for p in passes],
                    "action": prop.get("action"),
                    "proposal_name": prop.get("proposal_name"),
                    "target_host": prop.get("target_host"),
                    "reuse_blueprint_id": prop.get("reuse_blueprint_id"),
                    "critic_verdict": crit.get("verdict"),
                    "validation_errors": val.get("errors"),
                })

        print("\n=== OVERALL H200 PREFLIGHT VERDICT ===")
        print("VERDICT:", "GO (ALL AUDITS PASSED)" if report["passed"] else "HOLD (SEE FAILED CHECKS ABOVE)")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
            print(f"Saved report to {args.out_json}")
        return 0 if report["passed"] else 1
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
