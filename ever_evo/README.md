# NM Labs Ever_Evo -- Permanent Compositional Evolutionary Research Infrastructure (v9.5)

Standalone deployment package for **Ever_Evo** (`schema_version = ever_evo_v1`, v9.5 H200 `CUDAGraph`-accelerated), built for long-lived, crash-safe, asynchronous neural architecture & mechanism discovery with:

- **Unified Versioned Blueprint Graph IR** (`ever_evo/graph_ir.py`): primitives (including experimental evolvable `state_query_gate` with `scalar`/`vector` modes, `both`/`token`/`state`/`external` gate sources, and evolvable `gate_bias_init`), reusable subgraphs, intact recurrent cells (`GRU`, Evo5 Gen27 `HilbertDelta` cell, Evo8 `gated_add+bilinear` & `min/max` branches, Evo8 `d17194ce` cell), three independently identifiable Evo10 register reader blueprints (`DirectRegisterReader`, `RecurrentRegisterReader`, `GatedRegisterReader` -- design provenance cleanly separated from DB trial `evidence_ids`, all kept `experimental` until validated, applied via 1-reader `replace_register_adapter` preserving zero recurrent query input on direct mode), separate experimental grouped vector-register backend, lossless component expansion (`0.0` output/state diff), lowered `executable_hash` canonical identity, compositional edits, and **internal external-register access (`reg_read`) anywhere in the graph**.
- **Verified Archive Importers & Connected Motif Miner** (`ever_evo/importers.py`, `ever_evo/miner.py`): identity-reconciled import of Evo8 (`25,380` rows / `413` complete dev R2; `final_test/` strictly sealed) and optional Evo10 dev records (`transfer_test/` strictly sealed; pre-insert & reimport scientific-payload conflict detection collapsing equivalent copies idempotently and excluding conflicting duplicates and zero-planned-seed groups order-independently from primary rankings while retaining diagnostics; shared protocol-separated, seed-deduplicated `aggregate_evo10_dev_records` & `recompute_evo10_dev_summaries` using validated `extract_hop2_cf_scores` over the real nested `hop1_only_cf`/`hop2_only_cf` schema while separating `long_retrain_observations`), strict per-protocol grouping, full-hash + `arch_id` ancestry DAG reconstruction, synergy scoring, and automated confounder flagging.
- **Genuine Continuous Evolution & Matched Controls** (`ever_evo/evolution.py`): breeding eligibility isolated from AI trials/controls (including validated register `adapter` blueprints via 1-reader replacement), terminal failure preservation, strict every-founder ancestry caps, extended non-lexicographic quality-diversity niches (`overall`, `direct_retrieval`, `multihop_retrieval`, `knowledge_generalist`, positive-traffic world-dependent `memory_efficiency`, `fast`, `compact_state`, per-host specialists) with an atomic persistent `confirm_niche_cursor` ring preventing specialist starvation even with a 1-slot confirmation budget, optional `mutate_state_query_gate` (preserving ungated & token-only controls), unweighted `primitive_scratch` arm alongside matched-cost conditional pair-transition `markov_guided` and `shuffled_prior_ctrl` arms, and unrelated crossover.
- **Local Neural Mechanic** (`ever_evo/researcher.py`): two-pass Proposer + Fresh-Context Critic over bounded read-only SQLite tools (`ever_evo_packet_v3` deduplicated for prompt efficiency while preserving exact complete-seed Evo10 aggregates, direct-vs-multihop trade-offs, validated nested H1CF/H2CF scores, explicitly labeled `unmeasured`/`measured` query-state causal probes, register traffic/read frequency, specialist niches, and mechanisms overlooked by generalist ranking), explicit `ablation_kind` schema supporting `disable_reads`, `bypass_node`, `zero_query_state`, and `shuffle_query_state` (with frozen-weight dev causal interventions on intact controls), `192,000`-token per-review allowance with preserved `10%` AI experimental compute cap, strict pre-conversion field/packet/graph validator, revision-aware cumulative outage resume, local-only DeepSeek client (`GET http://localhost:8001/v1/models`, zero silent cloud fallback), and identical-schema offline scripted double.
- **Crash-Safe WAL SQLite Memory, Bounded Subprocess Pool & Async Queue** (`ever_evo/db.py`, `ever_evo/executor.py`, `ever_evo/scheduler.py`, `ever_evo/orchestrator.py`): frozen workspace evaluation contracts, raw worker protocol & per-job/within-pair `seed_offset` verification, atomic round-bound review plans (`round_review_plan_r{N}` + atomic `serviced`/`review_state`/`last_reconciled_round` commits), unified rolling-window budget accounting (`settled_epoch` + active unsettled reservations + aged dispatch revalidation), protected >=15% exploration floor AND 10% AI review room (`worker_lane_seconds` + `physical_gpu_seconds`), fenced leases with bounded subprocess timeout & lease reclamation, checkpoint-based solo finalist re-timing (`c=1`, no retraining), graceful `drain`/`pause`/`resume`, separate `offline_demo` vs `live` journals, and isolated deterministic promotion fixtures.
- **Concrete First Scientific Experiment** (`ever_evo/feedback_probe.py`): causal query-only `a_state` intervention (`intact`, `sham`, `zero_query_a_state`, `shuffle_query_a_state`) and true in-evaluation BSP record-weight trace on Evo10 `host_evo8_d17194ce`.

---

## Quick Commands

### 1. Run Full Test Suite (Positive + All 8 Negative Tests)
```bash
python -u -m unittest tests/test_ever_evo.py -v
```

### 2. Single-Command Offline CPU Plumbing Check (Temp DB, Real Evo8 Dev Sample, 2 Cycles + Resume + Fixture)
```bash
python -u scripts/run_ever_evo.py demo-offline \
  --evo8-dir ../evo_v8/runs/evo8_astra \
  --steps 2 --batch-size 32 --eval-n 8 --seeds 6101 6102 --dim 64
```

### 3. Import Historical Archive (Read-Only, Holdouts Strictly Sealed)
```bash
python -u scripts/run_ever_evo.py import-archive \
  --workspace runs/ever_evo_live \
  --evo8-dir ../evo_v8/runs/evo8_astra \
  --journal-mode live
```

### 4. Mine Recurring Connected Subgraphs & Ancestry Confounders
```bash
python -u scripts/run_ever_evo.py mine \
  --workspace runs/ever_evo_live \
  --source-version evo8 --top-k 8 --journal-mode live
```

### 5. Concrete First Scientific Question (`d17194ce` Query-Only `a_state` Feedback Causal Probe)
```bash
python -u scripts/run_ever_evo.py probe-feedback \
  --seeds 6301 6302 --steps 1800 --batch-size 128 --eval-n 64 --split smoke --device cuda --no-transplant \
  --out-json runs/feedback_probe.json
```

### 6. Disposable 1-vs-N Concurrent Jobs/GPU Benchmark
```bash
python -u scripts/run_ever_evo.py bench-gpu \
  --concurrencies 1 2 3 --jobs-per-level 6 --steps 100 --batch-size 64 --eval-n 16 --dim 64 --device cuda \
  --out-json runs/bench_gpu.json
```

### 7. Self-Test Local DeepSeek Endpoint (Run on H200 Host)
```bash
bash probe_endpoint.sh http://localhost:8001/v1
```

### 8. Continuous Operation, Status, Drain, Pause & Resume (**HOLD Until Astra's Independent Review Clears!**)
```bash
# Persistent multi-GPU launch (ROUNDS=0 runs continuously until drain/pause/budget; GPUs locked to 4,5,6,7):
# Optional env vars: BUDGET_LANE_S=1400000 REVIEW_EVALS=16 MAX_AI_TOKENS=384000 ENABLE_ALIEN_SCOUT=1 AI_TOURNAMENT_CANDIDATES=3 ENABLE_POSTMORTEM=1
CUDA_VISIBLE_DEVICES=4,5,6,7 bash start_ever_evo.sh runs/ever_evo_live 0 live_local http://localhost:8001/v1 4

# Disposable 2-minute H200 Mayhem speed benchmark (eager vs torch.compile + in-process multi-stream CUDA):
CUDA_VISIBLE_DEVICES=4 ../.venv/bin/python -u scripts/bench_h200_mayhem.py --out-json runs/bench_h200_mayhem.json

# Bounded multi-GPU run using the exact same worker pool (e.g. 2 rounds):
CUDA_VISIBLE_DEVICES=4,5,6,7 bash start_ever_evo.sh runs/ever_evo_live 2 live_local http://localhost:8001/v1 2

# Status & render RESEARCH_JOURNAL_LIVE.md:
bash watch_ever_evo.sh runs/ever_evo_live live

# Graceful drain / pause / resume:
bash drain_ever_evo.sh runs/ever_evo_live live
python -u scripts/run_ever_evo.py pause --workspace runs/ever_evo_live --journal-mode live
python -u scripts/run_ever_evo.py resume --workspace runs/ever_evo_live --journal-mode live
```

See full architecture notes, migration guide, offline demo journal, and RTX 5000 Ada experimental evidence in `docs/`.
