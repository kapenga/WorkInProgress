#!/usr/bin/env bash
# Zero-root bootstrap for preparing the shared 8x H200 server (locked to GPUs 4,5,6,7)
# and pre-flight checking the training corpus download.
set -euo pipefail

# Lock this workspace strictly to GPUs 4,5,6,7 on the shared 8x H200 node.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

DATA_ROOT="${1:-/data/hilbert_corpus}"
STAGE="${2:-pilot}"
WORKERS="${3:-6}"

echo "[SETUP] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (locked to GPUs 4,5,6,7)"
echo "[SETUP] Checking assigned GPUs and NVMe storage..."
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader || true
df -h "$(dirname "$DATA_ROOT")" 2>/dev/null || df -h /

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

# Persist CUDA_VISIBLE_DEVICES=4,5,6,7 inside the venv activate script so future SSH sessions inherit it automatically.
if ! grep -q "HILBERT_CUDA_LOCK" .venv/bin/activate; then
  cat >> .venv/bin/activate << 'EOF'

# HILBERT_CUDA_LOCK: restrict training/testing strictly to GPUs 4,5,6,7 on shared 8x H200 node
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
EOF
fi

source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "[SETUP] Running pre-flight connectivity & disk-space audit for stage=$STAGE -> $DATA_ROOT ..."
python -u scripts/download_training_data.py --root "$DATA_ROOT" --stage "$STAGE" --check

echo ""
echo "[READY] Venv activates with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES automatically."
echo "[READY] To start downloading in the background (resumable, safe over SSH drops):"
echo "  source .venv/bin/activate"
echo "  nohup python -u scripts/download_training_data.py --root \"$DATA_ROOT\" --stage \"$STAGE\" --workers $WORKERS --continue-on-error > \"download_${STAGE}.log\" 2>&1 < /dev/null &"
echo "  tail -f \"download_${STAGE}.log\""
