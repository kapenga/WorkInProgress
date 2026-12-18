#!/usr/bin/env bash
# Zero-root bootstrap for preparing the H200 server environment and starting a corpus download.
set -euo pipefail

DATA_ROOT="${1:-/data/hilbert_corpus}"
STAGE="${2:-pilot}"
WORKERS="${3:-6}"

echo "[SETUP] Preparing Python venv and checking GPU / NVMe storage..."
nvidia-smi --query-gpu=index,name,memory.total,temperature.gpu --format=csv,noheader || true
df -h "$(dirname "$DATA_ROOT")" 2>/dev/null || df -h /

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "[SETUP] Running pre-flight connectivity & disk-space audit for stage=$STAGE -> $DATA_ROOT ..."
python -u scripts/download_training_data.py --root "$DATA_ROOT" --stage "$STAGE" --check

echo ""
echo "[READY] To start downloading in the background (resumable, safe over SSH drops):"
echo "  source .venv/bin/activate"
echo "  nohup python -u scripts/download_training_data.py --root \"$DATA_ROOT\" --stage \"$STAGE\" --workers $WORKERS --continue-on-error > \"download_${STAGE}.log\" 2>&1 < /dev/null &"
echo "  tail -f \"download_${STAGE}.log\""
