# NM Labs Ever_Evo -- Permanent Compositional Evolutionary Research Infrastructure (v3)

Standalone deployment package for **Ever_Evo** (`schema_version = ever_evo_v1`, v3 launch-hardened), built for long-lived, crash-safe, asynchronous neural architecture & mechanism discovery with:

- **Unified Versioned Blueprint Graph IR** (`ever_evo/graph_ir.py`): primitives, reusable subgraphs, intact recurrent cells (`GRU`, Evo5 Gen27 `HilbertDelta` cell, Evo8 `gated_add+bilinear` & `min/max` branches, Evo10 associative reader, and separate experimental grouped vector-register backend), lossless component expansion (`0.0` output/state diff), lowered `executable_hash` canonical identity (equivalent wrapped/expanded/renamed graphs share one hash while retaining `representation_hash` provenance), compositional edits (`insert`, `duplicate`, `replace`, `bypass`, `rewire`, `expand`), and **internal external-register access (`reg_read`) anywhere in the graph**.
- **Verified Archive Importers & Connected Motif Miner** (`ever_evo/importers.py`, `ever_evo/miner.py`): identity-reconciled import of Evo8 (`25,380` rows / `413` complete dev R2; `final_test/` strictly sealed) and optional Evo10 dev records (`transfer_test/` strictly sealed), strict per-protocol grouping, full-hash + `arch_id` ancestry DAG reconstruction (catching Evo8 top-10 shared-crossover lineage inflation), synergy scoring, and automated confounder flagging.
- **Genuine Continuous Evolution & Matched Controls** (`ever_evo/evolution.py`): breeding eligibility isolated from AI trials/controls, terminal failure preservation (failed leaders demoted cleanly), strict every-founder ancestry caps with guaranteed per-niche slots (`overall`, `fast`, `compact_state`, `retrieval`), unweighted `primitive_scratch` arm alongside matched-cost conditional pair-transition `markov_guided` and `shuffled_prior_ctrl` arms, unrelated crossover with donor/recipient tracking, and comparable multi-seed confirmation bound to each graph's discovery protocol.
- **Local Neural Mechanic** (`ever_evo/researcher.py`): two-pass Proposer + Fresh-Context Critic over bounded read-only SQLite tools, strict pre-conversion field/packet/graph validator (durably rejecting malformed replies), cumulative outage resume without re-calling Proposer, local-only DeepSeek client (`GET http://localhost:8001/v1/models`, zero silent cloud fallback), and identical-schema offline scripted double.
- **Crash-Safe WAL SQLite Memory, Bounded Subprocess Pool & Async Queue** (`ever_evo/db.py`, `ever_evo/executor.py`, `ever_evo/scheduler.py`, `ever_evo/orchestrator.py`): frozen workspace evaluation contracts, atomic single-transaction round & cycle commits, protected >=15% exploration floor AND 10% AI review room (`worker_lane_seconds` + `physical_gpu_seconds` accounting, retry-cap enforcement), fenced leases with bounded subprocess timeout & lease reclamation, checkpoint-based solo finalist re-timing (`c=1`, no retraining), graceful `drain`/`pause`/`resume`, separate `offline_demo` vs `live` journals, and isolated deterministic promotion fixtures.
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
# Optional env vars: BUDGET_LANE_S=36000 REVIEW_EVALS=24 REVIEW_HOURS=6.0
CUDA_VISIBLE_DEVICES=4,5,6,7 bash start_ever_evo.sh runs/ever_evo_live 0 live_local http://localhost:8001/v1 2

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
