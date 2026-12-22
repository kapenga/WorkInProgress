#!/usr/bin/env bash
# 4x H200 Evolution v10 (NM Labs) -- Fixed-Host External Register Interface Discovery & Portability Transfer
# Strictly locked to GPUs 4,5,6,7 on shared 8x H200 node.
#   - Phase 0 (Controls):     Native unmodified baselines + matched access_disabled controls + pos_ctrl
#   - Phase 1 (24-Panel):     8 structured interface variants (2 query x 2 return x 2 reads) x 3 search hosts
#                             (host_evo5_gen27, host_evo8_7c608ee3 [4096 state!], host_evo8_d17194ce)
#   - Phase 2 (Evolve):       Bounded within-host Pareto mutations (equal budget/host) + 3,600-step continuation
#   - Phase 3 (Transfer):     Frozen winner + runner-up retrained on RESERVED host_evo6_middle + 65,536-slot 4 MiB TEST
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
# Validate physical GPU slots on shared 8-GPU H200 node (never touch reserved GPUs 0,1,2,3!)
if command -v nvidia-smi >/dev/null 2>&1; then
  N_PHYS_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
  if [ "${N_PHYS_GPUS:-0}" -ge 8 ]; then
    IFS=',' read -ra _SLOTS <<< "$CUDA_VISIBLE_DEVICES"
    for _g in "${_SLOTS[@]}"; do
      _g_trim="${_g//[[:space:]]/}"
      if [[ "$_g_trim" =~ ^[0-3]$ ]]; then
        echo "[ERROR] Refusing to run on reserved GPUs 0-3 on 8-GPU node (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES). Set CUDA_VISIBLE_DEVICES=4,5,6,7." >&2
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
      if "$cand" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        PY_BIN="$cand"
        break
      fi
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

OUT_DIR="${1:-runs/h200_evo10_interface}"
STEPS="${2:-1800}"
LONG_STEPS="${3:-3600}"
EVO_ROUNDS="${4:-2}"
RUN_MODE="${5:-discovery}"

MODE_ARGS=()
case "$RUN_MODE" in
  discovery)
    MODE_ARGS=(--mode discovery)
    ;;
  transfer)
    MODE_ARGS=(--mode transfer --release-transfer)
    ;;
  transfer_allow_flagged)
    MODE_ARGS=(--mode transfer --release-transfer --allow-flagged-transfer)
    ;;
  *)
    echo "[ERROR] Invalid RUN_MODE='$RUN_MODE' (expected: discovery | transfer | transfer_allow_flagged)." >&2
    exit 1
    ;;
esac

echo "[EVO-V10] PY=$PY_BIN | mode=$RUN_MODE | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | steps=$STEPS | long=$LONG_STEPS | evo_rounds=$EVO_ROUNDS"

# Fast preflight checks (4-host parity, recurrence cycles, 2-hop CF, 65k 4MiB oracle, vector-register & watchdog)
"$PY_BIN" -u -m unittest tests/test_hilbert_evolution_v10.py tests/test_evo10_vector_register.py -v

"$PY_BIN" -u scripts/run_evo10_nmlabs.py \
  --run-dir "$OUT_DIR" \
  --n-gpus 4 \
  --steps "$STEPS" \
  --long-steps "$LONG_STEPS" \
  --batch-size 128 \
  --seeds 4201 4202 \
  --confirm-seeds 4701 4702 \
  --test-seed-offset 180000 \
  --evo-rounds "$EVO_ROUNDS" \
  --muts-per-host 4 \
  --arena-mix v5_reasoning \
  --inactivity-stall-sec 300 \
  --max-wall-sec 3600 \
  --progress-every 25 \
  --seed 10001 \
  "${MODE_ARGS[@]}"
