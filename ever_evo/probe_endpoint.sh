#!/usr/bin/env bash
# Self-test local DeepSeek V4.1 Flash 1214 endpoint on the H200 host (GET /v1/models + JSON probe).
set -euo pipefail
cd "$(dirname "$0")"
BASE_URL="${1:-http://localhost:8001/v1}"
PY_BIN="${PY_BIN:-$(pwd)/../.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || echo python)"
"$PY_BIN" -u scripts/run_ever_evo.py probe-endpoint --base-url "$BASE_URL"
