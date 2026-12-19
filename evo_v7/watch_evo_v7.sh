#!/usr/bin/env bash
# Live Neural Genesis Observatory dashboard for Evolution v7 (refreshes every 20s).
set -euo pipefail

cd "$(dirname "$0")"
OUT_DIR="${1:-runs/h200_evo7_genesis}"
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

exec "$PY_BIN" -u scripts/watch_evo_v7.py "$OUT_DIR" --top 15 --watch "$INTERVAL"
