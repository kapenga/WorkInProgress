#!/usr/bin/env bash
# 4x H200 Evolution v4 Runner (strictly locked to GPUs 4,5,6,7 on shared 8x H200 node)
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

OUT_DIR="${1:-runs/h200_evo4}"
MODE="${2:-evolution}"
WORKERS_PER_GPU="${3:-1}"
STREAMS_PER_WORKER="${4:-12}"
ARENA_MIX="${5:-v4_extended}"

EXTRA_ARGS=()
if [ "${ALLOW_UPGRADE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--allow-worker-upgrade)
fi

echo "[EVO-V4] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | mode=$MODE | mix=$ARENA_MIX | workers=4x${WORKERS_PER_GPU} | streams=${STREAMS_PER_WORKER}/gpu"
"$PY_BIN" -m unittest tests/test_hilbert_evolution_v4.py -v

"$PY_BIN" -u scripts/evolve_hilbert_v4.py \
  --out "$OUT_DIR" \
  --mode "$MODE" \
  --arena-mix "$ARENA_MIX" \
  --gpus 4 \
  --workers-per-gpu "$WORKERS_PER_GPU" \
  --streams "$STREAMS_PER_WORKER" \
  "${EXTRA_ARGS[@]}" \
  --population 16 \
  --elite 7 \
  --generations 10 \
  --steps 2000 \
  --deep-steps 4000 \
  --batch-size 128 \
  --seeds 2201 2202 2203 \
  --confirm 2301 2302 2303 2304
