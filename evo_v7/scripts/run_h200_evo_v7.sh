#!/usr/bin/env bash
# 4x H200 Evolution v7 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Neural Genesis (strictly locked to GPUs 4,5,6,7 on shared 8x H200 node)
# ZERO architectural templates. ZERO built-in Hilbert memory. ZERO human founders in the gene pool.
#   - Stage A (Pure Alien Graph Soup): 20 waves x 48 = 960 completely random temporal computational graphs
#   - Stage B (Open NEAT Structural Evolution): breeds strictly from Stage A's alien survivors across 9 niches
#   - Read-only yardsticks (v30-RTW, Evo5 Gen-27, Evo6 Middle ff9741ab) run once strictly as reference lines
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

OUT_DIR="${1:-runs/h200_evo7_genesis}"
HOURS="${2:-14.0}"
SOUP_WAVES="${3:-20}"
R0_STREAMS="${4:-12}"
R1_STREAMS="${5:-8}"

echo "[EVO-V7] PY=$PY_BIN | GPUs=$CUDA_VISIBLE_DEVICES | out=$OUT_DIR | hours=$HOURS | soup_waves=$SOUP_WAVES | r0_s=$R0_STREAMS | r1_s=$R1_STREAMS"
"$PY_BIN" -m unittest \
  tests.test_hilbert_evolution_v7.EvolutionV7GenesisTests.test_zero_template_anatomies_fir_iir_compiler_and_streaming \
  tests.test_hilbert_evolution_v7.EvolutionV7GenesisTests.test_astra_audit_fixes_arity_aliases_init_modes_and_complete_seeds \
  tests.test_hilbert_evolution_v7.EvolutionV7GenesisTests.test_astra_v2_audit_fixes_cyclic_storage_ports_final_seeds_and_retention_curve \
  tests.test_hilbert_evolution_v7.EvolutionV7GenesisTests.test_all_25_raw_ops_and_mutations_and_crossover \
  tests.test_hilbert_evolution_v7.EvolutionV7GenesisTests.test_worker_crash_quarantine_and_windows_safe_banner -v

"$PY_BIN" -u scripts/run_evo7_genesis.py \
  --out "$OUT_DIR" \
  --arena-mix v5_reasoning \
  --gpus 4 \
  --r0-streams "$R0_STREAMS" \
  --r1-streams "$R1_STREAMS" \
  --soup-waves "$SOUP_WAVES" \
  --wave-size 48 \
  --evo-gens 80 \
  --evo-pop 48 \
  --hours "$HOURS" \
  --r0-steps 150 \
  --r1-steps 500 \
  --r2-steps 2000 \
  --r0-keep-frac 0.20 \
  --r2-every-waves 5 \
  --r2-every-gens 3 \
  --r2-batch 6 \
  --confirm-top 10 \
  --confirm-seeds 2301 2302 \
  --max-soup-state 2048 \
  --max-evo-state 4096 \
  --batch-size 128 \
  --r0-seed 2201 \
  --r1-seed 2201 \
  --r2-seeds 2201 2202
