#!/usr/bin/env bash
# 4x H200 Evolution v8 -- Giant Primordial Soup -> Iterated Graph Markov -> Speciated Breeding
# Strictly locked to GPUs 4,5,6,7 on shared 8x H200 node.
#   - Stage 1 (Giant Pure Soup):  104 waves x 48 = 4,992 blank-slate graphs (3-point early cutoff)
#   - Stage 2 (Graph Markov):     Up to 4 rounds x 24 waves (80% Markov / 20% random control), auto-advances on plateau
#   - Stage 3 (Speciated Breed):  40 gens x 48 offspring with hard root-founder cap (<=2 niches/root) + copy_subgraph
#   - Stage 4 (Untouched TEST):   Frozen manifest on fresh disjoint TEST split (test_seed_offset=80000, seeds 2401/2402)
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

OUT_DIR="${1:-runs/h200_evo8_markov}"
HOURS="${2:-16.0}"
SOUP_WAVES="${3:-104}"
PRIM_LIB="${4:-extended}"
R0_STREAMS="${5:-12}"
R1_STREAMS="${6:-8}"

echo "[EVO-V8] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | hours=$HOURS | soup_waves=$SOUP_WAVES | lib=$PRIM_LIB | r0_s=$R0_STREAMS | r1_s=$R1_STREAMS"
"$PY_BIN" -m unittest \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_astra_audit_all_seven_fixes \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_extended_ternary_primitives_arity_causality_and_streaming \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_unary_port_canonicalization_and_structural_ops \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_markov_enrichment_family_cap_and_sampling \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_lineage_speciated_parent_cap \
  tests.test_hilbert_evolution_v8.TestEvo8GenesisAndMarkov.test_disjoint_test_seed_offset -v

"$PY_BIN" -u scripts/run_evo8_markov.py \
  --out "$OUT_DIR" \
  --primitive-lib "$PRIM_LIB" \
  --arena-mix v5_reasoning \
  --gpus 4 \
  --r0-streams "$R0_STREAMS" \
  --r1-streams "$R1_STREAMS" \
  --soup-waves "$SOUP_WAVES" \
  --wave-size 48 \
  --max-markov-rounds 4 \
  --markov-waves-per-round 24 \
  --markov-patience 2 \
  --markov-floor 0.20 \
  --audit-per-arm 6 \
  --evo-gens 40 \
  --evo-pop 48 \
  --max-per-root 2 \
  --hours "$HOURS" \
  --r0-steps 150 \
  --r1-steps 500 \
  --r2-steps 2000 \
  --r0-keep-frac 0.20 \
  --r2-every-waves 8 \
  --r2-every-gens 3 \
  --r2-batch 6 \
  --confirm-top 10 \
  --confirm-seeds 2401 2402 \
  --test-seed-offset 80000 \
  --worker-stall-sec 900 \
  --max-soup-state 2048 \
  --max-evo-state 4096 \
  --batch-size 128 \
  --r0-seed 2201 \
  --r1-seed 2201 \
  --r2-seeds 2201 2202
