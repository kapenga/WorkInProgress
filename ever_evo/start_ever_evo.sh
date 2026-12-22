#!/usr/bin/env bash
# Start NM Labs Ever_Evo continuous / bounded loop (GPUs strictly locked to 4,5,6,7 on shared 8-GPU node).
# HOLD PRODUCTION LAUNCH UNTIL ASTRA'S INDEPENDENT REVIEW CLEARS!
# Usage:
#   bash start_ever_evo.sh runs/ever_evo_live 2 live_local http://localhost:8001/v1
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
if command -v nvidia-smi >/dev/null 2>&1; then
  N_PHYS_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
  if [ "${N_PHYS_GPUS:-0}" -ge 8 ]; then
    IFS=',' read -ra _SLOTS <<< "$CUDA_VISIBLE_DEVICES"
    for _g in "${_SLOTS[@]}"; do
      _g_trim="${_g//[[:space:]]/}"
      if [[ "$_g_trim" =~ ^[0-3]$ ]]; then
        echo "[ERROR] Refusing to launch on reserved GPUs 0-3 on 8-GPU node (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)." >&2
        exit 1
      fi
    done
  fi
fi

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  for cand in "$(pwd)/../.venv/bin/python" "$(pwd)/.venv/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PY_BIN="$cand"
      break
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

WORKSPACE="${1:-runs/ever_evo_live}"
ROUNDS="${2:-1}"
R_MODE="${3:-live_local}"
BASE_URL="${4:-http://localhost:8001/v1}"
LOG_FILE="${5:-ever_evo.log}"

nohup "$PY_BIN" -u scripts/run_ever_evo.py run \
  --workspace "$WORKSPACE" \
  --journal-mode live \
  --researcher-mode "$R_MODE" \
  --base-url "$BASE_URL" \
  --hardware h200_4gpu_shared \
  --rounds "$ROUNDS" \
  --steps 1800 \
  --batch-size 128 \
  --eval-n 64 \
  --dim 128 \
  --split dev \
  --device cuda > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1
echo "[EVER_EVO STARTED] PID=$PID | workspace=$WORKSPACE | rounds=$ROUNDS | researcher=$R_MODE | GPUs=$CUDA_VISIBLE_DEVICES"
echo "[STATUS] bash watch_ever_evo.sh $WORKSPACE"
echo "[DRAIN]  bash drain_ever_evo.sh $WORKSPACE"
