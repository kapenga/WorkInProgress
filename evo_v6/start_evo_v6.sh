#!/usr/bin/env bash
# Start HilbertDelta Evolution v6 (Primordial Soup â€” Stage 1 Zero-Prior Discovery) in background on 4x H200.
# Usage:
#   bash start_evo_v6.sh                                      # default 12h Primordial Soup -> runs/h200_evo6_soup
#   bash start_evo_v6.sh runs/h200_evo6_soup 24.0 12 8 48     # 24h deep soup census
#   bash start_evo_v6.sh runs/h200_evo6_soup 0 12 8 48        # unbounded (all 400 waves)
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evo6_soup}"
HOURS="${2:-12.0}"
R0_STREAMS="${3:-12}"
R1_STREAMS="${4:-8}"
WAVE_SIZE="${5:-48}"
LOG_FILE="${6:-evo_v6.log}"

if pgrep -f "run_evo6_soup.py.*--out $OUT_DIR" >/dev/null 2>&1; then
  echo "[START] Evolution v6 Primordial Soup is ALREADY running for --out $OUT_DIR:"
  pgrep -af "run_evo6_soup.py.*--out $OUT_DIR"
  echo "[START] Use 'bash watch_evo_v6.sh $OUT_DIR' to monitor."
  exit 0
fi

nohup bash scripts/run_h200_evo_v6.sh "$OUT_DIR" "$HOURS" "$R0_STREAMS" "$R1_STREAMS" "$WAVE_SIZE" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1

echo "[STARTED] PID=$PID | GPUs=$CUDA_VISIBLE_DEVICES | R0=${R0_STREAMS}s/gpu | R1/R2=${R1_STREAMS}s/gpu | wave=${WAVE_SIZE} | hours=$HOURS | out=$OUT_DIR"
echo "[LOG]     tail -f $LOG_FILE"
echo "[WATCH]   bash watch_evo_v6.sh $OUT_DIR"
