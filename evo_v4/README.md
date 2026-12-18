# HilbertDelta Evolution v4 — Compatibility Report, Architecture Spec & H200 Resource Estimate

Isolated successor to Evo3 built directly against Astra's review (`C:/Code/Multi/igma-mechanisms/docs/hilbert_evo3_gemini.md`, commit `dd45247`). Leaves all Evo3 sources, manifests, checkpoints, and the live H200 Evo3 experiment completely untouched.

---

## 1. Reproduced Evo3 Diagnostics & Exact Evo4 Fixes

Every finding from `check_evo3_review.py` was reproduced locally and verified fixed in `tests/test_hilbert_evolution_v4.py` (7/7 CPU tests + 27-run Ubuntu RTX 5000 Ada CUDA-Graph verification):

| # | Astra Evo3 Diagnostic (Reproduced) | Evo4 Fix & Verification |
|---|---|---|
| 1 | **Query ordering bug:** Founder 7 executed `cubic_bind` (Q2) before `hadamard_self` (Q1) and overwrote direct `p_elem_bind` with Q1 (`max_err = 0.5287` vs mean). | Ordered query slots `0 <= q1_slot <= q2_slot <= L` (explicit Q1→Q2 when sharing a slot); resets per-tick accumulator and feeds final tick's exact mean to `p_elem_bind` (`err = 0.0`, tested across `L=1..4`, `1..2` ticks, independent gradient paths). |
| 2 | **Dormant-gene duplicate IDs:** 75 distinct v3 IDs produced bit-identical CPU logits & gradients; live H200 Gen-4 report showed 3 identical `shadow_undo` rows in Top 10 (#6, #8, #9). | `GenomeV4.canonical_spec()` strips all dormant genes (folds `width_profile` into rounded `layer_widths`, drops `query_op_2`/`write_rule_2`/`write_gain`/`coupling`/`mix_mode`/`pair_mode` when inactive). Model builds strictly from `canonical_spec()` → all 75 collapse to **1 canonical key** with zero RNG shift. Retries the same mutation/crossover operator 16× on collision before falling back to immigration; logs `aliases.json`. |
| 3 | **Idle write-geometry decay:** Closed `delta_proj` squashed `2.0 → 1.748` (1 step) → `0.446` (64 steps); idle binders re-squashed via `3*tanh(x/3)`. | Directional box projection `_box_project(p, d)` scales displacement `d` by largest common $\lambda \in [0,1]$ keeping coords in `[-2.999, +2.999]` → **exact `[2.0, 2.0]`** after 64 idle steps, exact direction & orthogonal invariance, finite near-boundary gradients. Legacy `*_legacy` variants retained as controls. Logs `pre_clamp_exceedances`, `saturation_frac`, and `bank_update_rms`. |
| 4 | **Dead gain tiles & Slow/Fast pairing:** `D=256` allocated 4 tile outputs with 2 zero-gradient outputs; 25/75 splits rolled equal halves. | Allocates strictly `K * ceil(d_bind / 64)` active gain outputs (`2` for `D=256`, both nonzero grad verified across all `n_vectors × vec_dim × slow_frac`). Explicit `pair_mode in {'half_roll', 'matched_sf'}`. |
| 5 | **Selection & dashboard hardening:** Partial seeds could mix into rankings; `speed`/`novelty` weren't recomputed over all completed candidates when thresholds moved. | `watch_evo_v4.py` strictly separates COMPLETE seed sets (`n_seeds == len(seeds)`) from PROVISIONAL in-flight rows; `update_species_archive_v4()` recomputes all 7 niches over the full completed pool; `metabolic_ref.json` records device, `workers_per_gpu`, steps, and paired per-seed deltas; `--confirm` runs an isolated shuffled finalist re-timing pass (`retimed_finalists.json`) and logs the Speed/Quality Pareto frontier. |
| 6 | **Arena shortcuts:** Mod-32 `timeseries` had 100% lag-12 shortcut (`(M^12-I)^2 ≡ 0 mod 32`); `prog_exec` had `25.94%` copy-last shortcut & skewed first-slot ops (`TRAIN={2..5}`, `DEV={0,1}`); `task_switch` scored only 4 fixed positions. | `timeseries_v4` uses prime moduli `(23, 29, 31)` + 15% ±1 process noise (`85%` Bayes ceiling; `lag12 = 3.5%`, `lag24 = 3.4%`, best TRAIN-frozen lag baseline `3.4%` DEV / `3.7%` TEST) + 4-step free-running rollout; keeps `legacy_timeseries` as a diagnostic column. `prog_exec_v4` splits by nonzero `(b-a) mod 6` (balanced `[0..5]` in every split), scores changed-since-last-report (`0.0%` copy-last) + pre-reveal independent 3-register branching. `task_switch_v4` suspends BOTH tasks across 34 randomized positions; `brackets_v4` randomizes depth & push/pop; `rule_change_v4` mixes visible `SHIFT`, unannounced, and no-change controls. |
| 7 | **Three complementary domains (`evo_v4_extra_domains.py`):** Astra's `scope`, `path`, and `regime`. | Integrated with independent deterministic RNG streams per task/split (`4` rows/task in `B=128` replacing 12 proportionally rotated base rows in `arena_mix=v4_extended`; `--arena-mix legacy` preserved as matched control). Scores paired both-twins accuracy (`scope`, `path`) and conditional NLL / Brier calibration vs Bayesian filter & rolling majority (`regime`). `deep=True` stress suites are strictly `diagnostic_only=True`. |

---

## 2. New Evo4 Architectural Freedoms (`GenomeV4`, Main State up to `1,024` Floats)

All 12 founding architectures include Astra's requested equivalence & mechanistic controls:
1. **Interior Write Timing & Re-Reading:** `write_slot in 0..L` with `write_commit in {'immediate', 'delayed'}` (keeping far-side `write_slot=L` unchanged; immediate re-read feeds provisional delta into later blocks while delayed control keeps old state).
2. **Previous-Step Retention Controls:** `stash_mode in {'none', 'prev_pos', 'prev_delta', 'lagged_ref', 'gated_clipboard', 'gated_frac', 'shadow_undo'}` plus main width cap lifted to `1,024` floats (explicit `4×128 prev_delta` vs `4×128 prev_pos` and `1×512 none` equivalence controls in founders!).
3. **Restricted Cross-Bank Mixing:** `mix_mode in {'dense', 'grouped', 'shared_banks'}` with bank-local entrance/write projections, optional low-rank rank-16 entrance mixer, and bank-specific learnable timescale biases.
4. **Unexpected Evidence Gate:** `surprise_input in {'none', 'mag', 'signed', 'shuffled'}` computing causal discrepancy $e_t - \hat{e}_t(\Psi_{t-1})$ plus a batch-shuffled causal control.

---

## 3. Verified Speed, Parity & H200 Resource Estimate

Measured on Ubuntu RTX 5000 Ada (`B=128, T=64`, `v4_extended` 18-task eval suite):
- **BF16 CUDA Graph vs Eager FP32 3-step AdamW parity:** `loss_bf = 3.84743` vs `loss_fp = 3.84768` (`Δloss = 0.00025`, `max_logit_diff = 0.0812`).
- **On-device static-mask GPU eval (all 18 tasks, `N=256`, including rollouts & branching):** **`1.47 seconds`** (`pre_ex = 0.0`, `sat = 0.0`).
- **Shared read-only mmap stream cache (`build_or_load_stream`):** Built once per `(seed, steps, mix)`, shared read-only across all GPU workers.
- **Measured training throughput (RTX 5000 Ada, 1 worker/GPU):** `113k–184k tok/s` (`~150k tok/s` median across the 12 Evo4 founders). Note: on your 4× H200 Evo3 run, `v30-RTW` measured `155.9k tok/s` at `B=128` (small-batch launch-latency bound on Hopper, ~2 GB VRAM/worker).

### Estimated Budget for a Full 4× H200 Evo4 Run (1 worker/GPU across `GPUs 4,5,6,7`)

Using `--population 16 --elite 7 --generations 10 --steps 2000 --deep-steps 4000 --seeds 2201 2202 2203 --confirm 2301 2302 2303 2304`:
- **Selection:** `16 + 9 × 9 = 97` canonical architectures × `3` seeds = **`291` runs** × `2,000` steps (`16.38M` tok each)
  - At `~145k tok/s` per worker (`~113s` train + `2s` eval = `~115s`/run), 4 parallel workers deliver **`~125` seed runs/hour** → **`~2.3 hours`** wall time (`~9.3` GPU-hours).
- **Stage-2 Deep Promotion (`4,000` steps):** up to `8` unique champions × `3` seeds = **`24` runs** (`~230s`/run) → **`~23 minutes`** (`~1.5` GPU-hours).
- **Untouched TEST Confirmation (`4,000` steps) + Isolated Re-Timing:** up to `8` finalists × `4` fresh seeds = **`32` runs** + `8` short re-timings → **`~32 minutes`** (`~2.1` GPU-hours).
- **Total End-to-End 4× H200 Budget (1 worker/GPU):** **`~3.2 hours` wall clock (`~12.9` GPU-hours total; `~1.7 hours` if bumped to `2` workers/GPU)**.
- **Matched-Budget Random Control (`--mode random`):** Same `~3.2 hours` wall clock (`~12.9` GPU-hours).

---

## 4. Launch Commands (Hold Until Evo3 Finishes & Wybren Approves!)

Extract `artifacts/hilbert_evolution_v4.zip` into a clean directory (e.g. `~/WorkInProgress/evo_v4` — strictly isolated from `evo_v3`!):

```bash
cd evo_v4
export CUDA_VISIBLE_DEVICES=4,5,6,7

# 1. Verify all 7 unit tests (CPU, ~15s)
python3 -m unittest tests/test_hilbert_evolution_v4.py -v

# 2. Launch Evo4 (v4_extended 12-task arena, 1 worker/GPU across GPUs 4,5,6,7)
bash start_evo_v4.sh runs/h200_evo4 evolution 1 v4_extended

# 3. Live complete-seed Top-10 dashboard (refreshes every 30s)
bash watch_evo_v4.sh runs/h200_evo4

# Optional matched controls (separate output directories):
# bash start_evo_v4.sh runs/h200_evo4_random random 1 v4_extended
# bash start_evo_v4.sh runs/h200_evo4_legacy evolution 1 legacy
```
