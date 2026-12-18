#!/usr/bin/env bash
# 4x H200 Evolution v5 Overnight Runner (strictly locked to GPUs 4,5,6,7 on shared 8x H200 node)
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

OUT_DIR="${1:-runs/h200_evo5}"
HOURS="${2:-9.5}"
STREAMS="${3:-8}"
MODE="${4:-evolution}"

echo "[EVO-V5] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | hours=$HOURS | streams=${STREAMS}/gpu | mode=$MODE"
"$PY_BIN" -m unittest tests/test_hilbert_evolution_v5.py -v

"$PY_BIN" -u scripts/evolve_hilbert_v5.py \
  --out "$OUT_DIR" \
  --mode "$MODE" \
  --arena-mix v5_reasoning \
  --gpus 4 \
  --workers-per-gpu 1 \
  --streams "$STREAMS" \
  --population 16 \
  --elite 8 \
  --generations 60 \
  --hours "$HOURS" \
  --steps 2000 \
  --deep-steps 4000 \
  --batch-size 128 \
  --w-tie 0.0008 \
  --seeds 2201 2202 \
  --deep-seeds 2201 2202 2203 \
  --confirm 2301 2302 2303 2304
