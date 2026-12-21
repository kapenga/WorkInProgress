#!/usr/bin/env bash
# Start Evo8 (Giant Soup -> Graph Markov -> Speciated Breeding) in background on 4x H200.
# Usage:
#   bash start_evo_v8.sh                                                 # default 16h (104 soup waves -> Markov -> Breeding, extended lib)
#   bash start_evo_v8.sh runs/h200_evo8_core 16.0 104 core 12 8          # matched 25-op core control run
#   bash start_evo_v8.sh runs/h200_evo8_markov 24.0 104 extended 12 8    # 24h deep run
#   bash start_evo_v8.sh runs/h200_evo8_markov 0 104 extended 12 8       # unbounded (run all stages completely)
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo8_markov}"
HOURS="${2:-16.0}"
SOUP_WAVES="${3:-104}"
PRIM_LIB="${4:-extended}"
R0_STREAMS="${5:-12}"
R1_STREAMS="${6:-8}"
LOG_FILE="${7:-evo_v8.log}"

if pgrep -f "run_evo8_markov.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v8 is ALREADY running for --out $OUT_DIR:"
  pgrep -af "run_evo8_markov.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v8.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v8.sh "$OUT_DIR" "$HOURS" "$SOUP_WAVES" "$PRIM_LIB" "$R0_STREAMS" "$R1_STREAMS" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | soup_waves=$SOUP_WAVES | lib=$PRIM_LIB | R0=${R0_STREAMS}s/gpu | R1/R2=${R1_STREAMS}s/gpu | hours=$HOURS | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v8.sh $OUT_DIR"
