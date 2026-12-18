#!/usr/bin/env bash
# Start HilbertDelta Evolution v3 in the background (1 worker/GPU across GPUs 4,5,6,7).
# Usage:
#   bash start_evo.sh                                      # defaults: runs/h200_evoarch_v3, evolution, 1 worker/GPU
#   bash start_evo.sh runs/h200_evoarch_v3 evolution 2     # bump to 2 workers/GPU if desired
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evoarch_v3}"
MODE="${2:-evolution}"
WORKERS_PER_GPU="${3:-1}"
LOG_FILE="${4:-evo_v3.log}"

if pgrep -f "evolve_hilbert_v3.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v3 is ALREADY running for --out $OUT_DIR:"
  pgrep -af "evolve_hilbert_v3.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo.sh $OUT_DIR' to monitor progress."
  exit 0
fi

nohup bash scripts/run_h200_evo_v3.sh "$OUT_DIR" "$MODE" "$WORKERS_PER_GPU" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | workers=4x${WORKERS_PER_GPU} | mode=$MODE | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo.sh $OUT_DIR"
