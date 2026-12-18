# HilbertDelta — H200 Server Staging (`WorkInProgress`)

Private transfer repository for preparing and scaling HilbertDelta experiments on the `4× H200` server.

## 1. Quickstart (Zero Root Required)

```bash
git clone https://github.com/kapenga/WorkInProgress.git
cd WorkInProgress

# Optional: set proxy / HF token if behind corporate firewall or shared NAT
# export HTTPS_PROXY=http://proxy.corp:8080
# export HF_TOKEN=hf_...

# Create venv, install deps, and run a zero-byte pre-flight check:
bash scripts/setup_h200.sh /data/hilbert_corpus pilot 6
```

## 2. Multi-Tier Resumable Corpus Download

All tiers write into the **same directory structure** and lock all HuggingFace / Xet / temp caches strictly inside `<root>/_hf_cache`, so you can start small (`pilot`) and expand seamlessly to `stage1` or `all` without re-downloading existing files.

| `--stage` | Approx. Compressed Size | Approx. Raw Text | Contents |
|---|---:|---:|---|
| `pilot` | `~49.5 GB` | `~150 GB` | All 5 domains (Math, ArXiv/Lean/Coq, Full-Text Code, Reasoning CoT, Wikipedia EN) for immediate H200 scaling tests |
| `reasoning` | `~117.5 GB` | `~360 GB` | Full verified Reasoning, Math & Code CoT suite (`OpenMathReasoning`, `OpenCodeReasoning`, `SYNTHETIC-1`, `OpenThoughts`, `NuminaMath`, `Codeforces-CoTs`, etc.) |
| `stage1` | `~600 GB` | `~1.9 TB` | Full `reasoning` + `stackv2_edu`, `opc-code`, `finemath`, `proof-pile-2`, `stackexchange`, `wikipedia_en` |
| `stage2` | `~792 GB` | `~2.5 TB` | `peS2o v3`, `Cosmopedia-v2`, `FineWeb-Edu-Dedup` |
| `all` | `~1.39 TB` | `~4.4 TB` | Complete `stage1 + stage2` full-text flagship corpus (20 public repos, zero gated/blob-ID stubs) |

### Launch Commands

```bash
source .venv/bin/activate

# Start with the fast 5-domain pilot (~49.5 GB):
nohup python -u scripts/download_training_data.py \
  --root /data/hilbert_corpus --stage pilot --workers 6 --continue-on-error \
  > download_pilot.log 2>&1 < /dev/null &

# Later, expand seamlessly to Stage 1 (~600 GB) with a 100 GB free-space safety guard:
nohup python -u scripts/download_training_data.py \
  --root /data/hilbert_corpus --stage stage1 --workers 8 --min-free-gb 100 --continue-on-error --clean-cache \
  > download_stage1.log 2>&1 < /dev/null &

# Audit downloaded files & refresh manifest.json anytime:
python scripts/download_training_data.py --root /data/hilbert_corpus --stage all --verify
```

## 3. Shared `8× H200` Node Isolation (Locked to GPUs `4,5,6,7`)

`scripts/setup_h200.sh` automatically locks `CUDA_VISIBLE_DEVICES=4,5,6,7` both during setup and permanently inside `.venv/bin/activate`, so every future SSH session that activates `.venv` is restricted to GPUs `4,5,6,7` (never touching GPUs `0,1,2,3`).

```bash
source .venv/bin/activate
echo "$CUDA_VISIBLE_DEVICES"  # -> 4,5,6,7

# Optional power cap on GPUs 4,5,6,7 (~75-80% TDP -> ~92% throughput, -25% heat/power):
# sudo nvidia-smi -i 4,5,6,7 -pl 540
```

## 4. Open-Topology Evolution v3 (`evo_v3/` — 4× H200, GPUs `4,5,6,7`)

Zero-dependency standalone evolutionary architecture search (`>10^11` pure-`O(1)` topologies: multi-vector banks, temporary copy/clipboard/shadow-undo, 1–2 multi-hop queries, 1–2 heterogeneous writers, asymmetric layer widths, internal micro-pondering, auto-calibrated metabolic fitness, 7 protected species niches, and Stage-2 deep promotion).

### Launch on 4× H200 (`1 worker/GPU = 4 concurrent CUDA-Graph workers`, locked to `GPUs 4,5,6,7`)
```bash
cd evo_v3
bash start_evo.sh
# (Pass a 3rd arg of 2 later if you want 2 workers/GPU: bash start_evo.sh runs/h200_evoarch_v3 evolution 2)
```

### Live Insight & All-Time Top-10 Dashboard (Works Mid-Generation!)
```bash
cd evo_v3
bash watch_evo.sh

# Or print the auto-updated markdown report anytime:
cat runs/h200_evoarch_v3/LIVE_REPORT.md
```

*(Everything is 100% resumable: if interrupted, re-run the exact same command and completed trials are reused automatically. To run a matched-budget random-search scientific control, pass `random` instead of `evolution`.)*

## 5. Evolution v4 (`evo_v4/` — Isolated Successor, 4× H200, Default `3` Workers/GPU = 12 Workers)

Strictly isolated from `evo_v3/` — resolves all Evo3 review diagnostics (ordered Q1/Q2 queries, canonical active dedup, identity-preserving directional box projection, active-only gain tiles, shortcut-free prime noisy `timeseries_v4`, balanced `prog_exec_v4`, dual-task `task_switch_v4`, Astra's `scope`/`path`/`regime` domains, shared mmap stream cache, and isolated finalist re-timing).

### Launch on 4× H200 (`3 workers/GPU = 12 concurrent CUDA-Graph workers`, locked to `GPUs 4,5,6,7`)
```bash
cd ~/WorkInProgress
git pull
cd evo_v4
bash start_evo_v4.sh                                           # 3 workers/GPU (12 total, ~1.1h full run!)
# Optional: bump to 4 workers/GPU (16 total):
# bash start_evo_v4.sh runs/h200_evo4 evolution 4 v4_extended
```

### Live Complete-Seed Top-10 Dashboard
```bash
cd ~/WorkInProgress/evo_v4
bash watch_evo_v4.sh
```
