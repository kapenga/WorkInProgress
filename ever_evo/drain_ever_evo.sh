#!/usr/bin/env bash
# Request graceful drain on a running Ever_Evo workspace (in-flight jobs finish, no new leases granted).
set -euo pipefail
cd "$(dirname "$0")"
WORKSPACE="${1:-runs/ever_evo_live}"
JMODE="${2:-live}"
PY_BIN="${PY_BIN:-$(pwd)/../.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || echo python)"
"$PY_BIN" -u scripts/run_ever_evo.py drain --workspace "$WORKSPACE" --journal-mode "$JMODE"
