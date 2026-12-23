"""Unified CLI for NM Labs Ever_Evo Permanent Evolutionary Research Infrastructure (v2).

Commands:
  - `import-archive` : Read-only verified import of Evo8 census (+ optional Evo10 dev records)
  - `mine`           : Mine recurring connected motifs, ancestry, and confounders (`auto` | `ever_evo` | `evo8`)
  - `demo-offline`   : Single-command offline CPU plumbing check (temp DB, real sample, 2 cycles + resume + fixture)
  - `probe-feedback` : Concrete first scientific test on Evo10 `d17194ce` a_state-to-query feedback
  - `probe-endpoint` : Self-test local DeepSeek endpoint (`GET /v1/models` + structured JSON probe)
  - `bench-gpu`      : Disposable 1-vs-N concurrent jobs/GPU throughput & memory benchmark
  - `run`            : Persistent (`--rounds 0`) or bounded (`--rounds N`) asynchronous multi-GPU campaign
  - `status`         : Inspect DB counts, queue, budget ledger, and control flags
  - `drain`          : Request graceful worker drain (finish in-flight, lease no new jobs)
  - `pause` / `resume`: Pause or resume worker leasing safely
  - `journal`        : Render ASCII Markdown `RESEARCH_JOURNAL_{LIVE|OFFLINE_DEMO}.md`
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

from ever_evo.config import BudgetPolicy, EverEvoConfig, HARDWARE_PRESETS, ResearcherConfig, build_eval_protocol_contract
from ever_evo.db import EverEvoStore
from ever_evo.executor import benchmark_gpu_concurrency
from ever_evo.feedback_probe import run_d17194ce_feedback_probe
from ever_evo.importers import import_evo8_archive, import_evo10_dev_archive
from ever_evo.miner import mine_recurring_subgraphs
from ever_evo.orchestrator import (
    render_research_journal,
    run_continuous_campaign,
    run_offline_plumbing_demo,
    seed_initial_library,
    verify_seed_library_dim_compatible,
)
from ever_evo.researcher import LiveDeepSeekClient


def _open_store(workspace: Path, journal_mode: str = "live") -> EverEvoStore:
    cfg = EverEvoConfig(workspace_dir=str(workspace), journal_mode=journal_mode)
    return EverEvoStore(cfg.db_path(), journal_mode=journal_mode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ever_evo", description="NM Labs Ever_Evo Research Infrastructure CLI (v2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. import-archive
    p_imp = sub.add_parser("import-archive", help="Import historical Evo8 (+ optional Evo10 dev) archive records")
    p_imp.add_argument("--workspace", type=Path, required=True)
    p_imp.add_argument("--evo8-dir", type=Path, required=True)
    p_imp.add_argument("--evo10-dir", type=Path, default=None)
    p_imp.add_argument("--dim", type=int, default=None, help="Optional explicit seed library width (deferred to `run` if omitted)")
    p_imp.add_argument("--journal-mode", choices=("offline_demo", "live"), default="live")

    # 2. mine
    p_mine = sub.add_parser("mine", help="Mine recurring connected subgraphs, ancestry, and confounders")
    p_mine.add_argument("--workspace", type=Path, required=True)
    p_mine.add_argument("--source-version", default="auto")
    p_mine.add_argument("--top-k", type=int, default=8)
    p_mine.add_argument("--journal-mode", choices=("offline_demo", "live"), default="live")

    # 3. demo-offline
    p_demo = sub.add_parser("demo-offline", help="Single-command offline CPU plumbing check (temp DB, real Evo8 dev sample, 2 cycles + resume + fixture)")
    p_demo.add_argument("--evo8-dir", type=Path, required=True)
    p_demo.add_argument("--evo10-dir", type=Path, default=None)
    p_demo.add_argument("--workspace", type=Path, default=None, help="Optional persistent output directory (defaults to temporary directory)")
    p_demo.add_argument("--steps", type=int, default=4)
    p_demo.add_argument("--batch-size", type=int, default=32)
    p_demo.add_argument("--eval-n", type=int, default=8)
    p_demo.add_argument("--seeds", type=int, nargs="+", default=[6101, 6102])
    p_demo.add_argument("--dim", type=int, default=64)

    # 4. probe-feedback
    p_fb = sub.add_parser("probe-feedback", help="Run concrete Evo10 d17194ce query-a_state causal intervention & in-eval BSP trace")
    p_fb.add_argument("--seeds", type=int, nargs="+", default=[6301])
    p_fb.add_argument("--steps", type=int, default=120)
    p_fb.add_argument("--batch-size", type=int, default=32)
    p_fb.add_argument("--eval-n", type=int, default=32)
    p_fb.add_argument("--split", choices=("smoke", "dev"), default="smoke")
    p_fb.add_argument("--device", default="cpu")
    p_fb.add_argument("--no-transplant", action="store_true")
    p_fb.add_argument("--out-json", type=Path, default=None)

    # 5. probe-endpoint
    p_ep = sub.add_parser("probe-endpoint", help="Self-test local DeepSeek endpoint (GET /v1/models + structured JSON check)")
    p_ep.add_argument("--base-url", default="http://localhost:8001/v1")
    p_ep.add_argument("--model-id", default=None)
    p_ep.add_argument("--timeout", type=float, default=20.0)

    # 6. bench-gpu
    p_bg = sub.add_parser("bench-gpu", help="Benchmark 1 vs N concurrent jobs/GPU on disposable workloads")
    p_bg.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2])
    p_bg.add_argument("--jobs-per-level", type=int, default=4)
    p_bg.add_argument("--steps", type=int, default=120)
    p_bg.add_argument("--batch-size", type=int, default=64)
    p_bg.add_argument("--eval-n", type=int, default=16)
    p_bg.add_argument("--dim", type=int, default=64)
    p_bg.add_argument("--device", default="cuda")
    p_bg.add_argument("--out-json", type=Path, default=None)

    # 7. run (0 = persistent continuous mode; N > 0 = bounded N rounds on the exact same worker pool!)
    p_run = sub.add_parser("run", help="Run persistent (--rounds 0) or bounded (--rounds N) multi-GPU Ever_Evo campaign")
    p_run.add_argument("--workspace", type=Path, required=True)
    p_run.add_argument("--journal-mode", choices=("offline_demo", "live"), default="live")
    p_run.add_argument("--researcher-mode", choices=("scripted", "live_local"), default="live_local")
    p_run.add_argument("--base-url", default="http://localhost:8001/v1")
    p_run.add_argument("--model-id", default=None)
    p_run.add_argument("--hardware", choices=tuple(HARDWARE_PRESETS.keys()), default="cpu_dev")
    p_run.add_argument("--concurrency", type=int, default=None, help="Override calibrated concurrent_jobs_per_gpu")
    p_run.add_argument("--rounds", type=int, default=0, help="0 = continuous persistent scheduler until drain/pause/budget; >0 = bounded rounds")
    p_run.add_argument("--proposals-per-round", type=int, default=None)
    p_run.add_argument("--confirmations-per-round", type=int, default=None, help="Override multi-seed confirmation slots per round (default auto-scales to 3 on 16 lanes, 1 on 8 lanes)")
    p_run.add_argument("--r0-screen-per-round", type=int, default=0, help="Optional fast Rung-0 multi-stream screening batch per round (0=disabled; e.g. 32 or 64 for high-speed alien screening)")
    p_run.add_argument("--r0-screen-steps", type=int, default=250, help="Training steps for R0 fast screening (default 250)")
    p_run.add_argument("--r0-max-promote", type=int, default=2, help="Max R0 candidates DeepSeek may promote to Full R2 per round")
    p_run.add_argument("--steps", type=int, default=1800)
    p_run.add_argument("--batch-size", type=int, default=128)
    p_run.add_argument("--eval-n", type=int, default=32)
    p_run.add_argument("--dim", type=int, default=128)
    p_run.add_argument("--split", choices=("smoke", "dev"), default="smoke")
    p_run.add_argument("--device", default="cpu")
    p_run.add_argument("--budget-gpu-seconds", type=float, default=36_000.0, help="Rolling search budget in worker-lane-seconds")
    p_run.add_argument("--budget-window-seconds", type=float, default=86_400.0, help="Rolling wall-clock window in seconds")
    p_run.add_argument("--review-every-evals", type=int, default=24, help="Trigger automatic Neural Mechanic review every N new evals")
    p_run.add_argument("--review-every-hours", type=float, default=6.0, help="Trigger automatic Neural Mechanic review every H wall hours")
    p_run.add_argument("--max-ai-tokens-per-review", type=int, default=384_000, help="Cumulative DeepSeek token allowance per review cycle")
    p_run.add_argument("--enable-alien-scout", action="store_true", help="Enable per-round Anti-Conventionality Alien Mechanism Scout & Vault on local GPUs 0-3")
    p_run.add_argument("--ai-tournament-candidates", type=int, default=1, help="Number of CPU-prevalidated competing hypotheses per DeepSeek review (1=classic, 3=tournament)")
    p_run.add_argument("--enable-postmortem", action="store_true", help="Enable automatic DeepSeek post-mortem lessons after completed AI trials")
    p_run.add_argument("--ai-trial-frac", type=float, default=0.10, help="Max fraction of rolling budget reserved/capped for AI trials")
    p_run.add_argument("--exploration-floor-frac", type=float, default=0.15, help="Protected minimum fraction for independent exploration")
    p_run.add_argument("--no-ai-review", action="store_true")

    # 8. status / drain / pause / resume / journal
    for cname in ("status", "drain", "pause", "resume", "journal"):
        pc = sub.add_parser(cname, help=f"Operational command: {cname}")
        pc.add_argument("--workspace", type=Path, required=True)
        pc.add_argument("--journal-mode", choices=("offline_demo", "live"), default="live")

    args = ap.parse_args(argv)

    if args.cmd == "import-archive":
        st = _open_store(args.workspace, args.journal_mode)
        # Defer seed library initialization until `run` knows its target `--dim` (unless explicitly requested
        # via `--dim`) so `import-archive` followed by `run --dim 128` never collides on width!
        if args.dim is not None:
            seed_initial_library(st, dim=int(args.dim))
        r8 = import_evo8_archive(st, args.evo8_dir)
        r10 = import_evo10_dev_archive(st, args.evo10_dir)
        print(json.dumps({"evo8": r8, "evo10": r10}, indent=2))
        return 0

    if args.cmd == "mine":
        st = _open_store(args.workspace, args.journal_mode)
        sv = args.source_version
        if sv == "auto":
            from ever_evo.researcher import ResearchToolbox
            sv = ResearchToolbox(st)._resolve_source_version("auto")
        res = mine_recurring_subgraphs(st, source_version=sv, top_k=args.top_k)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "demo-offline":
        ws = args.workspace if args.workspace is not None else Path(tempfile.mkdtemp(prefix="ever_evo_offline_demo_"))
        res = run_offline_plumbing_demo(
            evo8_dir=args.evo8_dir,
            evo10_dir=args.evo10_dir,
            workspace_dir=ws,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_n=args.eval_n,
            seeds=tuple(args.seeds),
            target_dim=args.dim,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "probe-feedback":
        res = run_d17194ce_feedback_probe(
            seeds=tuple(args.seeds),
            steps=args.steps,
            batch_size=args.batch_size,
            eval_n=args.eval_n,
            split=args.split,
            device_str=args.device,
            include_transplant_host=None if args.no_transplant else "host_evo8_7c608ee3",
            out_json=args.out_json,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "probe-endpoint":
        cli = LiveDeepSeekClient(ResearcherConfig(mode="live_local", base_url=args.base_url, model_id=args.model_id, timeout_seconds=args.timeout))
        res = cli.probe_endpoint()
        print(json.dumps(res, indent=2))
        return 0 if res.get("reachable") else 2

    if args.cmd == "bench-gpu":
        res = benchmark_gpu_concurrency(
            concurrencies=tuple(args.concurrencies),
            jobs_per_level=args.jobs_per_level,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_n=args.eval_n,
            dim=args.dim,
            device_str=args.device,
            out_json=args.out_json,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "run":
        hw = HARDWARE_PRESETS[args.hardware]
        if args.concurrency is not None:
            hw = replace(hw, concurrent_jobs_per_gpu=max(1, int(args.concurrency)))
        bpol = BudgetPolicy(
            total_search_gpu_seconds=float(args.budget_gpu_seconds),
            budget_window_seconds=float(args.budget_window_seconds),
            min_exploration_gpu_frac=float(args.exploration_floor_frac),
            max_ai_trial_gpu_frac=float(args.ai_trial_frac),
            reserve_ai_review_room=(not bool(args.no_ai_review)),
            review_trigger_new_evals=max(1, int(args.review_every_evals)),
            review_trigger_hours=max(0.05, float(args.review_every_hours)),
            max_ai_tokens_per_review=max(1024, int(args.max_ai_tokens_per_review)),
        )
        cfg = EverEvoConfig(
            workspace_dir=str(args.workspace),
            journal_mode=args.journal_mode,
            budget=bpol,
            researcher=ResearcherConfig(
                mode=args.researcher_mode,
                base_url=args.base_url,
                model_id=args.model_id,
                enable_alien_scout=bool(args.enable_alien_scout),
                tournament_candidates=max(1, min(3, int(args.ai_tournament_candidates))),
                enable_postmortem_lessons=bool(args.enable_postmortem),
            ),
            hardware=hw,
            default_steps=args.steps,
            default_batch_size=args.batch_size,
        )
        # Validate mode, seed library width, immutable policy, AND discovery evaluation contract
        # BEFORE overwriting config on disk or mutating any DB state!
        cfg.validate_mode_compatibility()
        st = EverEvoStore(cfg.db_path(), journal_mode=args.journal_mode)
        verify_seed_library_dim_compatible(st, dim=int(args.dim))
        eval_contract = build_eval_protocol_contract(
            split=args.split,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_n=args.eval_n,
            arena_mix=cfg.arena_mix,
            precision="bf16_amp" if str(args.device).startswith("cuda") else "fp32",
        )
        st.verify_or_bind_eval_contract(eval_contract)
        st.verify_or_bind_config_hash(cfg.immutable_policy_sha256())
        cfg.save()
        res = run_continuous_campaign(
            st, cfg, max_rounds=args.rounds, device_str=args.device,
            steps=args.steps, batch_size=args.batch_size, eval_n=args.eval_n, dim=args.dim, split=args.split,
            enable_ai_review=(not args.no_ai_review),
            proposals_per_round=args.proposals_per_round,
            confirmations_per_round=args.confirmations_per_round,
            r0_screen_per_round=max(0, int(args.r0_screen_per_round)),
            r0_screen_steps=max(8, int(args.r0_screen_steps)),
            r0_max_promote_per_round=max(0, int(args.r0_max_promote)),
        )
        print(json.dumps(res, indent=2))
        return 0

    cfg_ops = EverEvoConfig(workspace_dir=str(args.workspace), journal_mode=args.journal_mode)
    st = EverEvoStore(cfg_ops.db_path(), journal_mode=args.journal_mode)
    if args.cmd == "drain":
        st.set_drain(True)
        print(json.dumps({"drain_requested": True, "queue": st.queue_summary()}, indent=2))
    elif args.cmd == "pause":
        st.set_paused(True)
        print(json.dumps({"paused": True, "queue": st.queue_summary()}, indent=2))
    elif args.cmd == "resume":
        st.set_drain(False)
        st.set_paused(False)
        print(json.dumps({"paused": False, "drain_requested": False, "queue": st.queue_summary()}, indent=2))
    elif args.cmd == "status":
        print(json.dumps({
            "workspace": str(args.workspace),
            "journal_mode": st.get_kv("journal_mode"),
            "paused": st.is_paused(),
            "drain_requested": st.is_draining(),
            "experiments": st.count_experiments(),
            "blueprints": len(st.list_blueprints()),
            "cycles": len(st.list_cycles()),
            "proposal_source_counts": st.get_kv("proposal_source_counts", {}),
            "queue": st.queue_summary(),
            "budget": st.budget_summary(),
        }, indent=2))
    elif args.cmd == "journal":
        txt = render_research_journal(st)
        out_p = cfg_ops.journal_path()
        out_p.write_text(txt, encoding="utf-8")
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
