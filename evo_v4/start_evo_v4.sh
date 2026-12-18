#!/usr/bin/env bash
# Start HilbertDelta Evolution v4 in background (1 process/GPU x 12 concurrent CUDA-Graph streams = 48 models/wave on 4x H200).
# Usage:
#   bash start_evo_v4.sh                                               # default v4_extended, evolution, 1 worker/GPU, 12 streams/GPU
#   ALLOW_UPGRADE=1 bash start_evo_v4.sh runs/h200_evo4                # resume existing Evo4 dir with the new multi-stream worker
#   bash start_evo_v4.sh runs/h200_evo4_fast evolution 1 12 v4_extended
#   bash start_evo_v4.sh runs/h200_evo4_rand random 1 12 v4_extended
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo4}"
MODE="${2:-evolution}"
WORKERS_PER_GPU="${3:-1}"
STREAMS_PER_WORKER="${4:-12}"
ARENA_MIX="${5:-v4_extended}"
LOG_FILE="${6:-evo_v4.log}"

if pgrep -f "evolve_hilbert_v4.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v4 is ALREADY running for --out $OUT_DIR:"
  pgrep -af "evolve_hilbert_v4.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v4.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v4.sh "$OUT_DIR" "$MODE" "$WORKERS_PER_GPU" "$STREAMS_PER_WORKER" "$ARENA_MIX" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | workers=4x${WORKERS_PER_GPU} | streams=${STREAMS_PER_WORKER}/gpu | mode=$MODE | mix=$ARENA_MIX | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v4.sh $OUT_DIR"
