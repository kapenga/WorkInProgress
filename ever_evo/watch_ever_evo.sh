#!/usr/bin/env bash
# Inspect live status & render ASCII RESEARCH_JOURNAL.md for an Ever_Evo workspace.
set -euo pipefail
cd "$(dirname "$0")"
WORKSPACE="${1:-runs/ever_evo_live}"
JMODE="${2:-live}"
PY_BIN="${PY_BIN:-$(pwd)/../.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || echo python)"
"$PY_BIN" -u scripts/run_ever_evo.py status --workspace "$WORKSPACE" --journal-mode "$JMODE"
"$PY_BIN" -u scripts/run_ever_evo.py journal --workspace "$WORKSPACE" --journal-mode "$JMODE" >/dev/null
echo "[JOURNAL] Updated $WORKSPACE/RESEARCH_JOURNAL.md"
