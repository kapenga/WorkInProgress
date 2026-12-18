#!/usr/bin/env bash
# Start HilbertDelta Evolution v4 in background (default 3 workers/GPU = 12 workers across GPUs 4,5,6,7).
# Usage:
#   bash start_evo_v4.sh                                           # default v4_extended, evolution, 3 workers/GPU
#   bash start_evo_v4.sh runs/h200_evo4 evolution 4 v4_extended    # 4 workers/GPU (16 total)
#   bash start_evo_v4.sh runs/h200_evo4_rand random 3 v4_extended  # matched-budget random control
#   bash start_evo_v4.sh runs/h200_evo4_legacy evolution 3 legacy  # legacy 9-task mix control
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo4}"
MODE="${2:-evolution}"
WORKERS_PER_GPU="${3:-3}"
ARENA_MIX="${4:-v4_extended}"
LOG_FILE="${5:-evo_v4.log}"

if pgrep -f "evolve_hilbert_v4.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v4 is ALREADY running for --out $OUT_DIR:"
  pgrep -af "evolve_hilbert_v4.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v4.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v4.sh "$OUT_DIR" "$MODE" "$WORKERS_PER_GPU" "$ARENA_MIX" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | workers=4x${WORKERS_PER_GPU} | mode=$MODE | mix=$ARENA_MIX | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v4.sh $OUT_DIR"
