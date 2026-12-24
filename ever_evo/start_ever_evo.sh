#!/usr/bin/env bash
# Start NM Labs Ever_Evo continuous / bounded loop (GPUs strictly locked to 4,5,6,7 on shared 8-GPU node).
# HOLD PRODUCTION LAUNCH UNTIL ASTRA'S INDEPENDENT REVIEW CLEARS!
# Usage:
#   bash start_ever_evo.sh runs/ever_evo_live 0 live_local http://localhost:8001/v1 2
#   (ROUNDS=0 runs the persistent continuous multi-GPU scheduler until drain/pause/budget; ROUNDS>0 runs bounded rounds)
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
if command -v nvidia-smi >/dev/null 2>&1; then
  N_PHYS_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
  if [ "${N_PHYS_GPUS:-0}" -ge 8 ]; then
    IFS=',' read -ra _SLOTS <<< "$CUDA_VISIBLE_DEVICES"
    for _g in "${_SLOTS[@]}"; do
      _g_trim="${_g//[[:space:]]/}"
      if [[ "$_g_trim" =~ ^[0-3]$ ]]; then
        echo "[ERROR] Refusing to launch on reserved GPUs 0-3 on 8-GPU node (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)." >&2
        exit 1
      fi
    done
  fi
fi

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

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

WORKSPACE="${1:-runs/ever_evo_live}"
ROUNDS="${2:-0}"
R_MODE="${3:-live_local}"
BASE_URL="${4:-http://localhost:8001/v1}"
CONCURRENCY="${5:-2}"
LOG_FILE="${6:-ever_evo.log}"
BUDGET_LANE_S="${BUDGET_LANE_S:-36000}"
REVIEW_EVALS="${REVIEW_EVALS:-16}"
REVIEW_HOURS="${REVIEW_HOURS:-6.0}"
MAX_AI_TOKENS="${MAX_AI_TOKENS:-384000}"
CONFIRMATIONS_PER_ROUND="${CONFIRMATIONS_PER_ROUND:-}"
ENABLE_ALIEN_SCOUT="${ENABLE_ALIEN_SCOUT:-1}"
AI_TOURNAMENT_CANDIDATES="${AI_TOURNAMENT_CANDIDATES:-3}"
ENABLE_POSTMORTEM="${ENABLE_POSTMORTEM:-1}"
R0_SCREEN_PER_ROUND="${R0_SCREEN_PER_ROUND:-0}"
R0_SCREEN_STEPS="${R0_SCREEN_STEPS:-250}"
R0_MAX_PROMOTE="${R0_MAX_PROMOTE:-2}"
MAX_NODES="${MAX_NODES:-24}"
MAX_PARAMS="${MAX_PARAMS:-25000000}"
WAVES_PER_ROUND="${WAVES_PER_ROUND:-1}"
PACK_AI_TRIALS="${PACK_AI_TRIALS:-1}"
PIPELINE_R0="${PIPELINE_R0:-1}"
SOLO_RETIME_EVERY="${SOLO_RETIME_EVERY:-5}"
ENABLE_DEEPSEEK_MUTATOR="${ENABLE_DEEPSEEK_MUTATOR:-1}"
DEEPSEEK_MUTATOR_INTERVAL_S="${DEEPSEEK_MUTATOR_INTERVAL_S:-120}"
DEEPSEEK_MUTATOR_SLOTS_PER_WAVE="${DEEPSEEK_MUTATOR_SLOTS_PER_WAVE:-2}"
ENABLE_SURROGATE="${ENABLE_SURROGATE:-0}"
SURROGATE_OVERPROPOSE_FACTOR="${SURROGATE_OVERPROPOSE_FACTOR:-3}"
SURROGATE_RETRAIN_EVERY="${SURROGATE_RETRAIN_EVERY:-5}"
SURROGATE_MIN_TRAIN_ARCHS="${SURROGATE_MIN_TRAIN_ARCHS:-120}"
SURROGATE_BLOWUP_THRESH="${SURROGATE_BLOWUP_THRESH:-0.60}"
AUTO_RESUME="${AUTO_RESUME:-1}"

if [ "$R_MODE" = "scripted" ]; then
  echo "[ERROR] Refusing scripted researcher mode on live journal workspace!" >&2
  exit 1
fi

# Guard against duplicate launch on the same workspace; if NO live run exists and AUTO_RESUME=1,
# automatically clear stale drain_requested=true and reclaim any dead-worker orphaned leases!
if pgrep -f "run_ever_evo\.py run .*--workspace ${WORKSPACE}([[:space:]]|$)" >/dev/null 2>&1; then
  echo "[ERROR] Ever_Evo is already running for workspace '${WORKSPACE}'. Drain or stop it first." >&2
  exit 1
fi
if [ "$AUTO_RESUME" = "1" ] && [ -f "${WORKSPACE}/ever_evo_live.sqlite" ]; then
  echo "[AUTO-RESUME] Clearing any stale drain/pause flags and reclaiming dead-worker orphan leases..."
  "$PY_BIN" -u scripts/run_ever_evo.py resume --workspace "$WORKSPACE" --journal-mode live --reclaim-orphans || true
fi

EXTRA_ARGS=()
if [ -n "$CONFIRMATIONS_PER_ROUND" ]; then
  EXTRA_ARGS+=(--confirmations-per-round "$CONFIRMATIONS_PER_ROUND")
fi
if [ "$ENABLE_ALIEN_SCOUT" = "1" ]; then
  EXTRA_ARGS+=(--enable-alien-scout)
fi
if [ "${AI_TOURNAMENT_CANDIDATES:-1}" -gt 1 ]; then
  EXTRA_ARGS+=(--ai-tournament-candidates "$AI_TOURNAMENT_CANDIDATES")
fi
if [ "$ENABLE_POSTMORTEM" = "1" ]; then
  EXTRA_ARGS+=(--enable-postmortem)
fi
if [ "${R0_SCREEN_PER_ROUND:-0}" -gt 0 ]; then
  EXTRA_ARGS+=(--r0-screen-per-round "$R0_SCREEN_PER_ROUND" --r0-screen-steps "$R0_SCREEN_STEPS" --r0-max-promote "$R0_MAX_PROMOTE")
fi
EXTRA_ARGS+=(--max-nodes "$MAX_NODES" --max-params "$MAX_PARAMS" --waves-per-round "$WAVES_PER_ROUND" --solo-retime-every-rounds "$SOLO_RETIME_EVERY")
if [ "$PACK_AI_TRIALS" = "1" ]; then
  EXTRA_ARGS+=(--pack-ai-trials)
fi
if [ "$PIPELINE_R0" = "1" ]; then
  EXTRA_ARGS+=(--pipeline-r0)
fi
if [ "$ENABLE_DEEPSEEK_MUTATOR" = "1" ]; then
  EXTRA_ARGS+=(--enable-deepseek-mutator --deepseek-mutator-interval-s "$DEEPSEEK_MUTATOR_INTERVAL_S" --deepseek-mutator-slots-per-wave "$DEEPSEEK_MUTATOR_SLOTS_PER_WAVE")
fi
if [ "$ENABLE_SURROGATE" = "1" ]; then
  EXTRA_ARGS+=(--enable-surrogate --surrogate-overpropose-factor "$SURROGATE_OVERPROPOSE_FACTOR" --surrogate-retrain-every-rounds "$SURROGATE_RETRAIN_EVERY" --surrogate-min-train-archs "$SURROGATE_MIN_TRAIN_ARCHS" --surrogate-blowup-thresh "$SURROGATE_BLOWUP_THRESH")
fi

nohup "$PY_BIN" -u scripts/run_ever_evo.py run \
  --workspace "$WORKSPACE" \
  --journal-mode live \
  --researcher-mode "$R_MODE" \
  --base-url "$BASE_URL" \
  --hardware h200_4gpu_shared \
  --concurrency "$CONCURRENCY" \
  --rounds "$ROUNDS" \
  --steps 1800 \
  --batch-size 128 \
  --eval-n 64 \
  --dim 128 \
  --split dev \
  --budget-gpu-seconds "$BUDGET_LANE_S" \
  --review-every-evals "$REVIEW_EVALS" \
  --review-every-hours "$REVIEW_HOURS" \
  --max-ai-tokens-per-review "$MAX_AI_TOKENS" \
  "${EXTRA_ARGS[@]}" \
  --device cuda > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
sleep 1
echo "[EVER_EVO STARTED] PID=$PID | workspace=$WORKSPACE | rounds=$ROUNDS | conc=$CONCURRENCY | researcher=$R_MODE | GPUs=$CUDA_VISIBLE_DEVICES"
echo "[STATUS] bash watch_ever_evo.sh $WORKSPACE live"
echo "[DRAIN]  bash drain_ever_evo.sh $WORKSPACE live"
