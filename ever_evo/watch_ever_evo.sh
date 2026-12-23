#!/usr/bin/env bash
# Live Mission-Control dashboard & ASCII RESEARCH_JOURNAL updater for an Ever_Evo workspace.
# Usage:
#   bash watch_ever_evo.sh runs/ever_evo_prod_v1 live       # single snapshot + refresh RESEARCH_JOURNAL_LIVE.md
#   bash watch_ever_evo.sh runs/ever_evo_prod_v1 live 15    # auto-refreshing live dashboard every 15s (Ctrl+C to quit)
#   bash watch_ever_evo.sh runs/ever_evo_prod_v1 live json  # raw JSON status output
set -euo pipefail
cd "$(dirname "$0")"
WORKSPACE="${1:-runs/ever_evo_live}"
JMODE="${2:-live}"
REFRESH="${3:-0}"
PY_BIN="${PY_BIN:-$(pwd)/../.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || echo python)"

if [ "$REFRESH" = "json" ]; then
  "$PY_BIN" -u scripts/run_ever_evo.py status --workspace "$WORKSPACE" --journal-mode "$JMODE"
  "$PY_BIN" -u scripts/run_ever_evo.py journal --workspace "$WORKSPACE" --journal-mode "$JMODE" >/dev/null
  echo "[JOURNAL] Updated $WORKSPACE/RESEARCH_JOURNAL_${JMODE^^}.md"
  exit 0
fi

if [ "$REFRESH" != "0" ]; then
  exec "$PY_BIN" -u scripts/dashboard_ever_evo.py "$WORKSPACE" --journal-mode "$JMODE" --interval "$REFRESH"
fi

"$PY_BIN" -u scripts/dashboard_ever_evo.py "$WORKSPACE" --journal-mode "$JMODE"
"$PY_BIN" -u scripts/run_ever_evo.py journal --workspace "$WORKSPACE" --journal-mode "$JMODE" >/dev/null
