#!/usr/bin/env bash
# 4x H200 Open-Topology EvoArch v3 Launcher (strictly locked to GPUs 4,5,6,7 on shared 8x H200 node)
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Auto-pick whichever Python has CUDA-enabled PyTorch (works inside or outside WorkInProgress/.venv)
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

OUT_DIR="${1:-runs/h200_evoarch_v3}"
MODE="${2:-evolution}"
WORKERS_PER_GPU="${3:-1}"   # 1 worker/GPU x 4 H200s = 4 concurrent CUDA-Graph workers (pass 2 to double concurrency)

echo "[EVO-V3] PY=$PY_BIN | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | mode=$MODE | workers=4x${WORKERS_PER_GPU}"
"$PY_BIN" -m unittest tests/test_hilbert_evolution_v3.py -v

"$PY_BIN" -u scripts/evolve_hilbert_v3.py \
  --out "$OUT_DIR" \
  --mode "$MODE" \
  --gpus 4 \
  --workers-per-gpu "$WORKERS_PER_GPU" \
  --population 16 \
  --elite 7 \
  --generations 10 \
  --steps 2000 \
  --deep-steps 4000 \
  --batch-size 128 \
  --seeds 2201 2202 2203 \
  --confirm 2301 2302 2303 2304
