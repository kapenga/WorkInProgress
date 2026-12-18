#!/usr/bin/env bash
# Live Top-10 Discovery Dashboard for HilbertDelta Evolution v3 (refreshes every 30s).
# Usage:
#   bash watch_evo.sh                          # default: runs/h200_evoarch_v3, refresh 30s, top 10
#   bash watch_evo.sh runs/h200_evoarch_v3 15  # custom refresh interval (seconds)
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

OUT_DIR="${1:-runs/h200_evoarch_v3}"
INTERVAL="${2:-30}"
TOP_K="${3:-10}"

PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  for cand in "$(pwd)/../.venv/bin/python" "$(pwd)/.venv/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      if "$cand" -c "import torch" 2>/dev/null; then
        PY_BIN="$cand"
        break
      fi
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

exec "$PY_BIN" scripts/watch_evo_v3.py "$OUT_DIR" --watch "$INTERVAL" --top "$TOP_K"
