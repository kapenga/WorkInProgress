# NM Labs Ever_Evo -- Permanent Compositional Evolutionary Research Infrastructure

Standalone deployment package for **Ever_Evo** (`schema_version = ever_evo_v1`), built for long-lived, crash-safe, asynchronous neural architecture & mechanism discovery with:

- **Unified Versioned Blueprint Graph IR** (`ever_evo/graph_ir.py`): primitives, reusable subgraphs, intact recurrent cells (`GRU`, Evo5 Gen27 `HilbertDelta` cell, Evo8 `gated_add+bilinear` & `min/max` branches, Evo10 associative reader, and separate experimental grouped vector-register backend), lossless component expansion (`0.0` output/state diff), compositional edits (`insert`, `duplicate`, `replace`, `bypass`, `rewire`, `expand`), and **internal external-register access (`reg_read`) anywhere in the graph**.
- **Verified Archive Importers & Connected Motif Miner** (`ever_evo/importers.py`, `ever_evo/miner.py`): identity-reconciled import of Evo8 (`25,380` rows / `413` complete dev R2; `final_test/` strictly sealed) and optional Evo10 dev records (`transfer_test/` strictly sealed), full ancestry DAG reconstruction (catching Evo8 top-10 shared-crossover lineage inflation), synergy scoring, and automated confounder flagging.
- **Local Neural Mechanic** (`ever_evo/researcher.py`): two-pass Proposer + Fresh-Context Critic over bounded read-only SQLite tools (`search_experiments`, `trace_ancestry`, `compare_architectures`, `find_recurring_subgraphs`, `inspect_equations`, `review_previous_hypotheses`), strict deterministic validator (rejecting fabricated/sealed citations, defective graphs, duplicates, and over-budget requests), local-only DeepSeek V4.1 Flash 1214 client (`GET http://localhost:8001/v1/models`, zero silent cloud fallback), and identical-schema offline scripted double.
- **Crash-Safe WAL SQLite Memory & Async Queue** (`ever_evo/db.py`, `ever_evo/executor.py`, `ever_evo/orchestrator.py`): idempotent proposals, budget reservations/settlements (15% exploration floor, 10% AI trial cap charging controls & retries), lease-based worker recovery, graceful `drain`/`pause`/`resume`, separate `offline_demo` vs `live` journals, and isolated deterministic promotion fixtures.
- **Concrete First Scientific Experiment** (`ever_evo/feedback_probe.py`): causal query-only `a_state` intervention (`intact`, `sham`, `zero_query_a_state`, `shuffle_query_a_state`) and per-token BSP record-weight trace on Evo10 `host_evo8_d17194ce`.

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
