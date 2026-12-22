#!/usr/bin/env bash
# Start Evo10 (NM Labs) in background on 4x H200 (GPUs 4,5,6,7).
# DEFAULTS TO DISCOVERY-ONLY (freezes transfer_manifest.json and pauses BEFORE reserved TEST!).
# Usage:
#   bash start_evo_v10.sh                                                    # discovery only (default!)
#   bash start_evo_v10.sh runs/h200_evo10_interface 1800 3600 2 discovery    # explicit discovery / safe restart
#   bash start_evo_v10.sh runs/h200_evo10_interface 1800 3600 2 transfer     # EXPLICIT verified transfer release!
# Resume: re-run the EXACT same command after any stop/crash (deterministic manifest resume!).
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

OUT_DIR="${1:-runs/h200_evo10_interface}"
STEPS="${2:-1800}"
LONG_STEPS="${3:-3600}"
EVO_ROUNDS="${4:-2}"
RUN_MODE="${5:-discovery}"
LOG_FILE="${6:-evo_v10.log}"

case "$RUN_MODE" in
  discovery|transfer|transfer_allow_flagged) ;;
  *)
    echo "[ERROR] Invalid RUN_MODE='$RUN_MODE' (expected: discovery | transfer | transfer_allow_flagged)." >&2
    exit 1
    ;;
esac

if pgrep -f "run_evo10_nmlabs.py.*--run-dir $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v10 is ALREADY running for --run-dir $OUT_DIR:"
  pgrep -af "run_evo10_nmlabs.py.*--run-dir $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v10.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v10.sh "$OUT_DIR" "$STEPS" "$LONG_STEPS" "$EVO_ROUNDS" "$RUN_MODE" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | mode=$RUN_MODE | GPUs=$CUDA_VISIBLE_DEVICES | steps=$STEPS | long=$LONG_STEPS | evo_rounds=$EVO_ROUNDS | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v10.sh $OUT_DIR"
