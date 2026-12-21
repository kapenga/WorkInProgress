#!/usr/bin/env bash
# 4x H200 Evolution v9 (NM Labs) -- Open Evolution + 4 MiB Toy Register + 2-Pass Feedback + Sparse Switchboard
# Strictly locked to GPUs 4,5,6,7 on shared 8x H200 node (1 shared population across 4 GPUs).
#   - Phase 0 (Read-Only Refs):   6 reference yardsticks (3 v6 + 3 Evo8 open graphs), ZERO register, never bred/fit
#   - Stage 1 (Initial Soup):     40 waves x 48 = 1,920 blank-slate open graphs (~65% reg-capable, ~35% zero-reg)
#   - Stage 2 (Continuous Mixed): 60 gens x 48 (16 3-tier Markov / 8 random / 8 crossover / 8 local / 4 struct / 4 novelty)
#                                 + matched 3-arm audit panels (Learned Markov vs Shuffled Ctrl vs Random Ctrl)
#   - Stage 3 (Untouched TEST):   Frozen diverse final_manifest.json on disjoint final=True test split (offset=150000)
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  for cand in "$(pwd)/../.venv/bin/python" "$(pwd)/.venv/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      if "$cand" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        PY_BIN="$cand"
        break
      fi
    fi
  done
fi
PY_BIN="${PY_BIN:-python3}"

OUT_DIR="${1:-runs/h200_evo9_nmlabs}"
HOURS="${2:-16.0}"
SOUP_WAVES="${3:-40}"
MIXED_GENS="${4:-60}"
PRIM_LIB="${5:-evo9}"
STREAMS="${6:-8}"

echo "[EVO-V9] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | hours=$HOURS | soup=$SOUP_WAVES | mixed=$MIXED_GENS | lib=$PRIM_LIB | streams=$STREAMS"

# Fast preflight sanity checks (world integrity, O(1) sparse gather, scratch gate credit, promo budget, late expert, Markov ties, parity)
"$PY_BIN" -m unittest \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_knowledge_world_integrity_disjoint_rom_ram_and_masked_loss \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_true_o1_sparse_gather_audit_and_exact_legacy_parity \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_persistent_causal_scratch_gating_wraparound_and_isolation \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_scratch_gate_credit_assignment_rollover_and_routed_reader \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_r2_promotion_budget_disjoint_overlapping_and_root_caps \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_register_cost_denominator_memory_interventions_and_disjoint_train_worlds \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_late_activating_expert_updates_under_worker_optimizer_and_exact_evo8_ref \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_markov_midrank_tie_invariance_and_read_capable_routing \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_switchboard_sparse_dense_parity_router_grad_and_edge_cases \
  tests.test_hilbert_evolution_v9.Evo9NMLabsTests.test_two_pass_feedback_causality_streaming_and_control -v

"$PY_BIN" -u scripts/run_evo9_nmlabs.py \
  --run-dir "$OUT_DIR" \
  --n-gpus 4 \
  --streams-per-worker "$STREAMS" \
  --max-hours "$HOURS" \
  --soup-waves "$SOUP_WAVES" \
  --mixed-gens "$MIXED_GENS" \
  --wave-size 48 \
  --r0-steps 150 \
  --r1-steps 550 \
  --r2-steps 1800 \
  --batch-size 128 \
  --r0-seed 3101 \
  --r1-seed 3101 \
  --r2-seeds 3201 3202 \
  --confirm-seeds 3701 3702 \
  --test-seed-offset 150000 \
  --max-state 2048 \
  --primitive-lib "$PRIM_LIB" \
  --arena-mix v5_reasoning \
  --markov-refit-every 4 \
  --r2-promo-every 2 \
  --r2-promo-k 8 \
  --audit-every 4 \
  --audit-per-arm 3 \
  --max-per-root 2 \
  --final-top-k 8 \
  --seed 9001
