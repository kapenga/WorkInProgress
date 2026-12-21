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
5. **Production 4× H200 launch NOT started:** Left completely untouched pending Astra's independent audit.
