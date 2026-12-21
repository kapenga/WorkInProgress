# NM Labs Evo9 — Implementation Notes & Review Handoff for Astra

## 1. Architecture & Core Design Decisions

Evo9 preserves full zero-template architectural freedom (from Evo7/Evo8) while opening four optional, independently evolvable mechanisms:

1. **4.000 MiB External Toy Register (`scripts/evo_v9_worlds.py`, `SparseRegisterReadV9`, `SparseRegisterWriteV9`)**
   - Exact geometry: `4,194,304 B = 65,536 slots × 64 B` (`16 fp16 key + 16 fp16 val`), split cleanly into `61,440` ROM slots (`3.75 MiB`) and `4,096` RAM slots (`0.25 MiB`), plus a tiny per-episode causal `16`-slot writable scratch buffer (`t' < t`, zero 4 MiB copy per batch item or step).
   - **3-Level Binary Space Partitioning (BSP) Sparse B-Tree (key discovery during testing):**
     - Our initial random-centroid IVF (`c0_ref`, `c1_ref`) suffered ~29% oracle drift and misaligned L0/L1 gradients. Switching to exact BSP hyperplane routing (`k[0:b0]` for L0, `k[b0:b0+b1]` for L1, exact 16-D `k` for Leaf) achieved **100.0% exact oracle recall** and geometric alignment across all three levels.
     - Active training/eval worlds pack ~224 facts + 32 distractors into a compact `4 × 4 × 32` (`512`-slot) BSP store (`n_train_worlds = 32` disjoint worlds so weight memorization is impossible), while full 4.000 MiB stores use `64 × 32 × 32` (`65,536` slots) with strict `k0 = 4, k1 = 4` (`128 / 65,536 = 0.195%` slots, `14,336 B = 0.342%` of 4 MiB per read).
   - **Precision & Cold-Start Fixes (caught by address-learning tests):**
     - *Occupancy masking:* Empty zero-slots are masked to `-1e4` before every softmax so empty slots never absorb attention mass.
     - *FP16 store & FP32 register head:* Keeping `WorldStorePack.to_device(cuda)` in `torch.float16` (10-bit mantissa, exact 4 MiB wire format) instead of `bfloat16` (7-bit) and running the tiny 16-D `SparseRegisterReadV9` head under `autocast(enabled=False)` prevented small initial addressing gradients from quantizing to zero.
     - *No dead-read trap during training:* During training `r_prob` acts as a smooth differentiable gate (never hard-skipping to 0 gradient when noisy early reads push `skip_head` down); at eval time `r_prob < 0.25` executes a true physical skip (`0` bytes read), tracked separately from `value_gated_reads`.
     - *Public token/value bus alphabet:* Fixed, world-independent public bus tables (`PUBLIC_ENT_KEY_BASIS`, `PUBLIC_REL_KEY_BASIS`, `PUBLIC_VAL_BASIS`) are exposed uniformly to all Evo9 graphs (both register-using and register-free receive identical input embeddings) — zero world info, zero prompt parsing hacks.
     - *Zero-sync hot loop:* Removed `.item()` host sync from `SparseRegisterReadV9` when telemetry is not requested.

2. **Optional 2-Pass Shared-Weight Hidden-Subgraph Feedback (`FeedbackGeneV9`)**
   - Default remains 1-pass; ~12% of random graphs and `toggle_feedback` mutations enable 2-pass feedback on a connected subgraph `[start..end]`.
   - Holds token input `x_t` and `t-1..t-8` histories fixed across Pass 1 and Pass 2; runs downstream core nodes (`u > end`) ONCE using Pass 2 activations; commits persistent state and scratch writes ONCE per token; counts register reads on both passes.
   - Includes a compute-matched zero-feedback control (`disable_fb_control=True` / `disable_feedback=True`).

3. **Optional Real Sparse Top-1 Switchboard (`SwitchboardGeneV9`, `SwitchboardModuleV9`)**
   - `2` or `4` heterogeneous branches (`identity`, `swiglu`, `bilinear`, `fourier`, `reg_read`), with **zero load-balancing loss**.
   - Multiplies selected branch output by **unnormalized** `top1_p` so router weights receive exact task-loss gradients (fixing the `hilbert_moe` renormalization gradient-kill pitfall).
   - `sparse_mode=True` executes strictly dynamic per-branch gather/scatter with **zero dropped tokens** and **zero skipped-branch compute/reads**, verified to `2.68e-7` max FP32 difference on CUDA against `sparse_mode=False` (`dense_ref`).
   - Switchboard and register graphs run on dynamic-sparse CUDA streams (no CUDA Graph `.tolist()` host-sync traps), while plain register-free graphs retain multi-stream CUDA Graphs.

4. **Continuous Mixed-Source Evolution + 3-Tier Quality Markov (`scripts/evo_v9_markov.py`, `scripts/run_evo9_nmlabs.py`)**
   - Exact agreed scoring:
     - `Q = 0.35*R + 0.20*M + 0.20*A + 0.04*know_direct + 0.04*know_assoc + 0.07*know_multihop + 0.06*know_apply + 0.04*know_conflict`
     - `fitness = Q + clip(0.01 * log2(v / 250000), -0.04, +0.015)`
     - `evo8_legacy_overall = (R + M + A) / 3` preserved separately with zero external answers.
   - Neon's Evo8-backed additions: `MAX_SAFE_STATE_V9 = 1000.0` (Evo8's `200.0` cap rejected healthy `1.63–1.65` BPT models peaking at `211–216`), strict sticky NaN/Inf guards, shared-ancestry `--max-per-root 2` cap on both parents AND frozen `final_manifest.json` finalists, and 6 read-only zero-register references (`v30_rtw`, `evo5_gen27`, `evo6_middle`, `ref_evo8_7c608ee3`, `ref_evo8_d17194ce`, `ref_evo8_90224e68`).
   - Every continuous mixed generation proposes all 6 sources simultaneously (per 48: `16` 3-tier Markov [`6` `elite_top5`, `5` `broad_top25`, `5` `specialist`] + `8` random + `8` crossover + `8` local_mut + `4` struct_mut + `4` structural novelty) alongside preselected, late-bloomer-safe **3-arm matched audit panels** (`learned_markov` vs `shuffled_ctrl` vs `random_ctrl`).
   - Full-edge graph partitioning fix (`partition_graph_v9`): caught during live Ubuntu GPU smoke testing when `ref_evo8_7c608ee3` / `ref_evo8_90224e68` threw `KeyError: 4` on delayed cross-core edges; fixed with exact full-edge forward/backward convex closure matching `partition_graph_v8`.

## 2. Verification & Evidence Artifacts

All raw evidence is archived under `docs/evo9_evidence/`:
- `docs/evo9_evidence/LIVE_EVO9_smoke_rtx5000.md` — full RTX 5000 Ada live smoke report (`STATUS: COMPLETED`, `error.log: 0 entries`, `Restarts: 0`, idempotent 0-job restart verified, all 6 references 2/2 OK, 3-arm audit scorecard populated).
- `docs/evo9_evidence/gpu_controls_rtx5000.json` — Switchboard vs Dense (active- & param-matched), 1-pass vs 2-pass vs 2-pass zero-feedback control, and full 4.000 MiB (`4,194,304 B`) GPU timing + simulated storage latency ceilings.
- `docs/evo9_evidence/sample_reg_read_genome.json`, `sample_zero_reg_genome.json`, `sample_switchboard_genome.json`, `sample_final_manifest.json`.

## 3. Known Limitations & Items for Astra's Review

1. **Cold-start addressing horizon vs R0 step budget (`150` steps):** Our address-learning probe on a 4-node `CompiledGenesisV9` model required ~400–600 steps on pure 32-world direct lookup to cross the addressing phase transition (`BOTH = 48.4%–73.4%` vs `dis = 3.1%–6.2%`). On a mixed 75%/25% stream with only `150` R0 steps (only ~38 effective knowledge steps!), register-using graphs will not yet show strong World-Swap accuracy at R0 — they rely on the `r0_reg` diversity promotion slot (and `r2_top_know` / `r2_top_switch` / `r2_top_2pass` slots) to survive into R1 (`550` steps) and R2 (`1,800` steps). Please review whether R0->R1 register protection quotas are generous enough.
2. **2-Pass Feedback throughput overhead when wrapping `reg_read`:** Placing a `reg_read` inside a `t=0..63` 2-pass loop drops training throughput from ~225k tok/s (`fb_1pass`, where `reg_read` runs vectorized in `post_order`) to ~15.4k tok/s (`fb_2pass_enabled`) / ~21.3k tok/s (`fb_2pass_zero_ctrl`) on RTX 5000 Ada because per-token Python loop dispatch runs `2 * 64 = 128` sparse tree gathers. On H200 with 8 streams this is higher, and the soft speed penalty is capped at `-4.0 pp` (so raw quality `Q` still protects 2-pass winners), but Astra may want to inspect whether `fb_2pass` graphs with `reg_read` inside the loop should stay as-is or be compiled/fused later.
3. **Register flag granularity (`reg_write` without `reg_read`):** A graph with `reg_write` but no `reg_read` has `uses_register=True` (`Flags = R--`) while reporting `0%/0%/0B` physical reads. This is factually honest, though Astra may want to check whether `register_using` finalist selection should require `n_reg_reads > 0` so a write-only graph doesn't occupy the `register_using` finalist slot.
4. **Zero-shot 4 MiB scaling vs active-world training:** Compact training worlds use `4 × 4 × 32 = 512` slots (`k0=4, k1=16` during training, `k1=4` during eval) while the exact 4.000 MiB hardware benchmark uses `64 × 32 × 32 = 65,536` slots (`k0=4, k1=4`, `14,336 B = 0.342%` of 4 MiB). We verified 100% oracle recall on 65,536 slots and `534k` / `160k` tok/s batched GPU inference (`0.12 ms/tok` batch-1), and verified `68.8%–73.4%` unseen World-Swap `BOTH` on 512-slot worlds, while zero-shot 65,536-slot + 10k-distractor retrieval on `CompiledGenesisV9` after 600 steps remains to be stress-tested at full 1,800-step R2 convergence.
5. **Production 4× H200 launch NOT started:** Left completely untouched pending Astra's independent re-review.

## 4. Evo9 v2 Pre-Launch Review Corrections (Addressing Astra's `evo9_review.md`)

All findings from Astra's independent pre-launch review (`docs/evo9_review.md`) were reproduced verbatim using her unchanged `scripts/check_evo9_review.py`, fixed across the codebase, and verified with 11 automated regression tests + RTX 5000 Ada GPU benchmarks:

1. **Knowledge World Integrity, Shortcuts, Disjoint ROM/RAM & Masked Loss (`evo_v9_worlds.py`, `evo_v9_worker.py`):**
   - `ARENA_V9_VERSION = "evo9_nmlabs_worlds_v2_audited"` with versioned stream cache (`v92masked_...`) and `stream_hash` hashing version + legacy hash + tokens + world IDs + explicit `loss_masks`.
   - `know_multihop`: derives `next_hop` strictly after authority overrides and tie conflicts (`0/128` stale pointers, `0/128` wrong dev labels, `0/1024` train disagreements).
   - `know_conflict`: balanced 25% clean / 25% override / 25% missing / 25% tie-conflict with exact empirical `shortcut_acc = max(Counter(ans).values()) / N` (`0.46875 == 0.46875`).
   - `know_apply`: grounded compositions of demonstrated primitives `{ADD=52, SUB=53, MAX=54}` drawn independently per row across all worlds (`[52, 53, 54]` on all 8 worlds; zero ungrounded `XOR 55` and zero world-op coupling); dev/test holds out unseen cross-op pairs `op1 != op2`.
   - `know_direct` / `know_assoc`: randomized inline rate (`rng.random() < 0.25`), `0` distractor collisions, `0` ambiguous aliases, 50/50 alias order.
   - Disjoint 4.000 MiB ROM/RAM: ROM records confined strictly to super-pages `0..59` (`61,440` slots), leaving `0` ROM records in the final `4,096`-slot RAM tail (`super-pages 60..63`).
   - Explicit masked mixed-stream CE (`compute_mixed_ce_loss_v9`): separately normalizes 75% legacy full-sequence CE and 25% knowledge answer-only CE (`loss_mask` ignores all 52–58 PAD tokens on knowledge rows).
   - **Matched production mixed-stream retrieval proof (RTX 5000 Ada, `lr=1.2e-3`, `batch=128`, exact 75/25 masked stream, disposable `smoke` worlds):**
     - Step `150`: `loss=2.686`, `know=5.9%`, `World-A=4.7%`, `World-B=9.4%`, `BOTH=0.0%`, `disabled=9.4%`, `unchanged_acc=7.8%`
     - Step `550`: `loss=2.470`, `know=12.5%`, `World-A=6.2%`, `World-B=7.8%`, `BOTH=0.0%`, `disabled=7.8%`, `unchanged_acc=4.7%`
     - Step `1,800`: `loss=2.400`, `know=26.2%`, `know_direct=28.1%`, **`World-A=43.8%`**, **`World-B=42.2%`**, **`BOTH=25.0%`**, **`follow_swap=82.8%`**, **`unchanged_acc=43.8%/45.3%`** (`unchanged_stability=54.7%`) vs `empty=10.9%`, `shuffled=6.2%`, `disabled=7.8%`.

2. **True `O(1)` Sparse Register Gather, Persistent Causal Scratch & Exact Legacy Parity (`evo_v9_genesis.py`, `evo_v4_worker.py`):**
   - `SparseRegisterReadV9` compacts ONLY active non-skipped positions BEFORE indexing the store and directly slices `l0_keys[w_act]`, `l1_keys[w_act[:, None], top0_i]`, and zero-copy paged leaf views (`0` bytes via full-world `index_select`; exact `14,336 B/read` logical == materialized on 4.000 MiB store; `0 B` on all-skip; identical `1.10 ms` batch-1 decode latency on 65,536 slots vs `1.11 ms` on 512 slots!).
   - Legacy rows (`world_id < 0`) strictly zero out register output (`0.0` exact max diff vs `store=None`).
   - Fixed upper BSP temperatures (`t0_const=4.0, t1_const=4.0`), removing dead zero-grad `log_t0`/`log_t1` params.
   - Persistent causal scratch `(sk, sv, svld, s_ptr)` survives pruning via backward write->read reachability (keeping `['input', 'reg_write', 'reg_read', 'output']`), persists across chunk boundaries (`4.47e-8` continuation error), respects closed write gates (`wg < 0.5`), isolates batch rows and cloned branches, and is cleanly supported in multi-branch legacy suffix evaluation (`_repeat_aux_state` in `evo_v4_worker.py`).
   - Device-guarded `_is_cuda_capturing(device)` makes every module 100% CPU-portable without mocking CUDA.

3. **Worker Optimizer, Reference Fidelity, Compute-Matched Feedback & Latency Reporting (`evo_v9_worker.py`, `evo_v9_genesis.py`, `watch_evo_v9.py`):**
   - `build_worker_optimizer_v9` registers ALL trainable parameters on eager dynamic-sparse paths (all switchboards/registers/CPU) with `opt.zero_grad(set_to_none=True)` so late-activating experts update immediately while inactive experts remain untouched.
   - `ref_evo8_90224e68` replaced verbatim from `evo8_astra/genesis_census.jsonl` (`total_state_floats == 3328`, exact 20-edge match; all 3 Evo8 refs match census `1152/3328/4096` with 0 removed/added edges) and labelled `Evo9-bus` in `watch_evo_v9.py`.
   - 2-Pass zero-feedback control executes BOTH `fb_proj(src_act)` and `fb_gate(...)` before zeroing (`fb_2pass_enabled = 1.75 ms/tok` vs `fb_2pass_zero_ctrl = 2.18 ms/tok`).
   - True stateful batch-1 single-token decode (`1.10 ms/tok` on 4 MiB) reported separately from 16-token prefill (`0.12 ms/tok`), alongside `useful_tokens_per_second`, materialized gather bytes, and updated 500 ns (`1.10 ms`, `907 tok/s`), 5 µs (`1.12 ms`, `896 tok/s`), and 50 µs (`1.25 ms`, `799 tok/s`) storage latency ceilings.

4. **Markov Midrank Ties, Read-Capable Route Protection, Stage-Boundary Restart & Fresh Production Holdout (`evo_v9_markov.py`, `run_evo9_nmlabs.py`):**
   - `_tier_weights` uses exact tie-invariant midranks (`0.03192754999624374 == 0.03192754999624374` on Astra's 20-way tie test).
   - Single-mix R1 score (`0.75 * rung1_legacy_mean + 0.25 * rung1_know_mean`, zero double-mixing) and explicit read-capable (`n_reg_reads > 0`, excluding write-only) protection across R0->R1 (`r0_reader_know` ranked by `know_probe_bpt`), R1->R2 (`r2_top_reader`), and `final_manifest.json` (`register_using` preferring demonstrated World-Swap lift).
   - `post_soup_rng` persisted atomically in `run_state.json` (Astra's `soup_done -> mixed_g000` restart: `57 == 57`, `0` changed positions, `57` IDs in common; live GPU smoke restart: `11 == 11`, `0` changed positions, `0` errors).
   - Expanded strict `config.json` resume validation (`eval_n`, `soup_waves`, `mixed_gens`, `markov_refit_every`, `r2_promo_every`, `r2_promo_k`, `audit_every`, `audit_per_arm`, `max_per_root`, `final_top_k`).
   - Separated disposable `smoke` namespace for BOTH legacy (`700000`/`750000`) and knowledge suites, and rotated default production holdout to `--confirm-seeds 3601 3602 --test-seed-offset 120000`.

5. **Updated Evidence Artifacts (`docs/evo9_evidence/`):**
   - `docs/evo9_evidence/check_evo9_review_v2_after.txt` — exact output of Astra's unchanged `check_evo9_review.py` on standalone `WorkInProgress/evo_v9`.
   - `docs/evo9_evidence/gpu_controls_v2_rtx5000.json` — RTX 5000 Ada 150/550/1,800-step mixed-stream retrieval curve, Switchboard/Feedback controls, and 4.000 MiB vs 512-slot gather & decode benchmarks.
   - `docs/evo9_evidence/gpu_smoke_v2_LIVE_EVO9.md` — RTX 5000 Ada `gpu_smoke_v9_v2` live report (`0` errors, `0` restarts, verified stage-boundary & 0-job restart).

## 5. Evo9 v3 Final Pre-Launch Review Corrections (Addressing Astra's `evo9_v2_review.md`)

All follow-up findings in `docs/evo9_v2_review.md` were reproduced with Astra's unchanged `scripts/check_evo9_v2_review.py` and resolved while keeping the agreed `Q`, speed target, 3-tier Markov mixture, and open graph freedom unchanged:

1. **Differentiable Scratch-Write Gate Credit Assignment (`evo_v9_genesis.py`):**
   - Preserves exact hard forward decisions (`do_w = (wg >= 0.5)`) and exact per-row causal cursor `s_ptr` (`0.0` full-vs-chunked error; `128/128` random replay match), while routing straight-through `w_st = do_w.float() + (wg - wg.detach())` into `(sk, sv, svld)` AND adding an exact-0.0-forward closed-slot surrogate `closed_st_val` + bias-free linear read path `F.linear(feat, W, None)` for inactive rows.
   - Both **open** writes (including rollover overwrites) and **closed** writes (including skipping an overwrite and opening from an empty buffer) receive finite nonzero gradients on `g_proj.weight.grad` even with fixed keys and no writer-to-output shortcut (`g_proj.weight.grad = 6.74e-4` in Astra's probe; exact `0.023018` open/closed logit delta preserved).
   - **RTX 5000 Ada GPU learning proof (`docs/evo9_evidence/gpu_v3_scratch_and_promo_rtx5000.json`):** On a pure memory-only delayed-copy task (`delay_state_floats = 0`, fixed non-trainable key, loss ONLY at token 11):
     - Starting **open** (`bias = +0.6`): learned to close its gate on all `11/12` redundant tokens and write **only once per episode** (`64` writes across `64 × 12` tokens), reaching **`100.0%` accuracy (`loss = 0.0001`)** with `full_vs_chunk_max_err = 0.0`.
     - Starting **closed** (`bias = -0.6`, `0` writes initially): received `step0_gate_grad_max = 0.00592`, learned to open selectively (`25` writes), and jumped from `6.25%` chance to **`51.56%`** in 120 steps (`full_vs_chunk_max_err = 0.0`).

2. **Coverage-Aware 8-Slot R2 Promotion Budget (`run_evo9_nmlabs.py`):**
   - `select_r2_promotions_v9` counts specialist predicates (`reader`, `knowledge`, `zero_register`, `switchboard`, `2pass_feedback`) already covered by picked winners and dynamically reserves slots for all remaining uncovered specialists before filling remaining budget with anatomy deficit & merit picks.
   - At production budget `k_total = 8`, Astra's 10-candidate pool now promotes **both `feedback` AND `rare` anatomy deficit** alongside `top1..top4`, `reader`, and `sw`; worst-case 100% disjoint specialists still fit all 5 specialists inside budget `8`, and shared-root caps (`max_per_root = 2`) are strictly enforced.

3. **Measurement, State Accounting, Swap Ranking & Holdout Hygiene (`evo_v9_worker.py`, `evo_v9_worlds.py`, `watch_evo_v9.py`, `eval_evo9_controls.py`):**
   - **Register cost denominator:** `bytes_read_per_tok` and `materialized_gather_bytes_per_tok` now divide by `total_eval_positions` (`1` head = `8,832 B/tok`, `2` heads = `17,664 B/tok`), keeping `bytes_read_per_site` separately and explicitly separating pre-answer active cost (`pre_answer_bytes_per_pos`) from post-answer trailing PAD cost (`post_answer_pad_bytes_per_pos`).
   - **Separate scratch & delay state + interventions:** Logs `delay_state_floats` (`max_state = 2048` delay-history budget), `scratch_state_floats` (`528` FP32 elements), `scratch_state_bytes` (`2,120 B` incl. int64 cursor), and `combined_live_state_bytes`. Adds `eval_memory_interventions_v9` reporting separate `delay_swap_drop`, `scratch_swap_drop`, and `joint_swap_drop` (plus zero-drops).
   - **Swap comparisons & `unchanged_acc_a/b`:** Preserves `unchanged_acc_a/b` through aggregation, reports matched `enabled_a_minus_disabled_a` separately from paired `both_correct_frac`, and ranks readers on `BOTH`, `unchanged_acc`, `unchanged_stability`, and matched `ΔA`.
   - **Forward-matched feedback control:** Explicitly labelled `fb_2pass_fwd_matched_zero_ctrl` (computes forward `fb_proj` + `fb_gate` before `.detach() * 0.0`, saving backward work).
   - **Holdout hygiene & disjoint training worlds:** Unit tests now use arbitrary test-only offset `2300456`; fresh never-instantiated production holdout rotated to `--confirm-seeds 3701 3702 --test-seed-offset 150000`; training stream world seeds use disjoint 64-world blocks (`200_000 + (seed % 10_000) * 64`, `0/32` overlap across adjacent seeds `3201`/`3202`, cache tag `v93masked_...`).
   - **Evidence artifacts (`docs/evo9_evidence/`):** `check_evo9_review_v3_after.txt`, `check_evo9_v2_review_v3_after.txt`, `gpu_v3_scratch_and_promo_rtx5000.json`.
