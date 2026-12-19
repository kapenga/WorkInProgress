#!/usr/bin/env bash
# Live Primordial Atlas dashboard for HilbertDelta Evolution v6 (refreshes every 20s).
set -euo pipefail

cd "$(dirname "$0")"
OUT_DIR="${1:-runs/h200_evo6_soup}"
INTERVAL="${2:-20}"

PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  for cand in "$(pwd)/../.venv/bin/python" "$(pwd)/.venv/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PY_BIN="$cand"
      break
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

exec "$PY_BIN" -u scripts/watch_evo_v6.py "$OUT_DIR" --top 15 --watch "$INTERVAL"
