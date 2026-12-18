#!/usr/bin/env bash
# Start HilbertDelta Evolution v5 overnight in background (4x H200, 1 process/GPU x 8 concurrent CUDA-Graph streams).
# Usage:
#   bash start_evo_v5.sh                                     # default 9.5h overnight run -> runs/h200_evo5
#   bash start_evo_v5.sh runs/h200_evo5 10.0 8               # custom dir, hours, streams/GPU
#   bash start_evo_v5.sh runs/h200_evo5 0 8                  # run all 60 generations with no hour cap
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo5}"
HOURS="${2:-9.5}"
STREAMS="${3:-8}"
MODE="${4:-evolution}"
LOG_FILE="${5:-evo_v5.log}"

if pgrep -f "evolve_hilbert_v5.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v5 is ALREADY running for --out $OUT_DIR:"
  pgrep -af "evolve_hilbert_v5.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v5.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v5.sh "$OUT_DIR" "$HOURS" "$STREAMS" "$MODE" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | workers=4x1 | streams=${STREAMS}/gpu | hours=$HOURS | mode=$MODE | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v5.sh $OUT_DIR"
