#!/usr/bin/env bash
# 4x H200 Evolution v6 Primordial Soup Runner (strictly locked to GPUs 4,5,6,7 on shared 8x H200 node)
# Stage 1 Zero-Prior Open-Topology Discovery:
#   - 100% blank-slate randomized open-wired architectures (zero breeding bias)
#   - Read-only yardsticks (v30-RTW + Evo5 Gen-27) measured once as reference lines
#   - 3-Rung Early-Cutoff Funnel (R0=150st + step-50 kill -> R1=500st -> R2=2000st x2)
#   - Continuously exports primordial_census.jsonl + learned_priors.json + LIVE_ATLAS.md
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  for cand in "$(pwd)/../.venv/bin/python" "$(pwd)/.venv/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      if "$cand" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        PY_BIN="$cand"
        break
      fi
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

OUT_DIR="${1:-runs/h200_evo6_soup}"
HOURS="${2:-12.0}"
R0_STREAMS="${3:-12}"
R1_STREAMS="${4:-8}"
WAVE_SIZE="${5:-48}"

echo "[EVO-V6] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | hours=$HOURS | r0_streams=$R0_STREAMS | r1_streams=$R1_STREAMS | wave=$WAVE_SIZE"
"$PY_BIN" -m unittest \
  tests.test_hilbert_evolution_v6.EvolutionV6Tests.test_all_nine_topologies_and_yardsticks_causality_bounds_and_grads \
  tests.test_hilbert_evolution_v6.EvolutionV6Tests.test_parallel_pre_post_memory_fast_path_detection \
  tests.test_hilbert_evolution_v6.EvolutionV6Tests.test_worker_crash_quarantine_and_windows_safe_banner -v

"$PY_BIN" -u scripts/run_evo6_soup.py \
  --out "$OUT_DIR" \
  --arena-mix v5_reasoning \
  --gpus 4 \
  --r0-streams "$R0_STREAMS" \
  --r1-streams "$R1_STREAMS" \
  --wave-size "$WAVE_SIZE" \
  --waves 400 \
  --hours "$HOURS" \
  --r0-steps 150 \
  --r1-steps 500 \
  --r2-steps 2000 \
  --r0-keep-frac 0.20 \
  --r2-every-waves 4 \
  --r2-batch 6 \
  --max-soup-state 2048 \
  --batch-size 128 \
  --r0-seed 2201 \
  --r1-seed 2201 \
  --r2-seeds 2201 2202
