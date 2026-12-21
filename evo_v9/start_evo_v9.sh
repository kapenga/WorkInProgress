#!/usr/bin/env bash
# Start Evo9 (NM Labs) in background on 4x H200 (GPUs 4,5,6,7, 1 shared population).
# Usage:
#   bash start_evo_v9.sh                                             # default 16h (40 soup + 60 mixed gens, evo9 lib)
#   bash start_evo_v9.sh runs/h200_evo9_nmlabs 24.0 40 80 evo9 8     # 24h deep run
#   bash start_evo_v9.sh runs/h200_evo9_noreg 16.0 40 60 extended 8  # zero-register control
# Resume: re-run the EXACT same command after any stop/crash (deterministic manifest resume!).
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo9_nmlabs}"
HOURS="${2:-16.0}"
SOUP_WAVES="${3:-40}"
MIXED_GENS="${4:-60}"
PRIM_LIB="${5:-evo9}"
STREAMS="${6:-8}"
LOG_FILE="${7:-evo_v9.log}"

if pgrep -f "run_evo9_nmlabs.py.*--run-dir $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v9 is ALREADY running for --run-dir $OUT_DIR:"
  pgrep -af "run_evo9_nmlabs.py.*--run-dir $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v9.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v9.sh "$OUT_DIR" "$HOURS" "$SOUP_WAVES" "$MIXED_GENS" "$PRIM_LIB" "$STREAMS" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | soup=$SOUP_WAVES | mixed=$MIXED_GENS | lib=$PRIM_LIB | streams=${STREAMS}/gpu | hours=$HOURS | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v9.sh $OUT_DIR"
