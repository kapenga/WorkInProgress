#!/usr/bin/env bash
# Start Evo7 â€” Neural Genesis (Zero-Template Alien Temporal Graph Discovery) in background on 4x H200.
# Usage:
#   bash start_evo_v7.sh                                        # default 14h (20 soup waves -> NEAT evolution)
#   bash start_evo_v7.sh runs/h200_evo7_genesis 24.0 30 12 8    # 24h deep run (30 soup waves -> NEAT evolution)
#   bash start_evo_v7.sh runs/h200_evo7_genesis 0 20 12 8       # unbounded (all 20 soup waves + 80 evo gens)
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo7_genesis}"
HOURS="${2:-14.0}"
SOUP_WAVES="${3:-20}"
R0_STREAMS="${4:-12}"
R1_STREAMS="${5:-8}"
LOG_FILE="${6:-evo_v7.log}"

if pgrep -f "run_evo7_genesis.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v7 Neural Genesis is ALREADY running for --out $OUT_DIR:"
  pgrep -af "run_evo7_genesis.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v7.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v7.sh "$OUT_DIR" "$HOURS" "$SOUP_WAVES" "$R0_STREAMS" "$R1_STREAMS" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | soup_waves=$SOUP_WAVES | R0=${R0_STREAMS}s/gpu | R1/R2=${R1_STREAMS}s/gpu | hours=$HOURS | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v7.sh $OUT_DIR"
