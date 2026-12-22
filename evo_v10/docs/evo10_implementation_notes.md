# NM Labs Evo10 — Implementation Notes, Gate 0 Proof & Vector-to-Register Pilot

**Status:** Implemented, unit-tested (`11/11` passing), GPU-verified on Ubuntu RTX 5000 Ada, and packaged in `WorkInProgress/evo_v10/`. **Production 4x H200 launch is held pending Astra's independent review.** Existing Evo8/Evo9 runs and `igma-mechanisms/` are untouched.

---

## 1. Architecture & Scope Implemented

### A. Fixed Recurrent Hosts + Uniform External Register Interface (`scripts/evo_v10_hosts.py`)
- **Mandatory feedback-cycle recurrence (`verify_host_has_feedback_cycle_v10`):** Enforced at construction on BOTH `Evo10HostedModel` and `Evo10VectorHostedModel` and at startup in `run_evo10_nmlabs.py`. Verifies at least one delayed edge (`delay >= 1`) lies inside a live directed feedback cycle (explicitly rejects pure feedforward delay lines).
- **3 Search Hosts (strictly equal search budget per host; never ranked together during discovery):**
  1. `host_evo5_gen27` (`GenomeV6`, 2x512 banks, `1,024` native state floats, `2.38M` host params, `force_fp32=True`, `lr_peak=1.0e-3`)
  2. `host_evo8_7c608ee3` (`GenesisGraphV9`, **full `4,096` native state floats preserved**, `1.86M` host params, `lr_peak=1.2e-3`)
  3. `host_evo8_d17194ce` (`GenesisGraphV9`, `1,152` native state floats, `0.30M` host params, `lr_peak=1.2e-3`)
- **1 Reserved Portability Transfer Host (strictly untouched during discovery):**
  4. `host_evo6_middle` (`GenomeV6`, 1x1024 bank middle placement, `1,024` native state floats, `1.90M` host params)
- **Positive Control:** `pos_ctrl_prod_mixed_reader` (`G9_single_R_N5_S448_19b54183`, exact archived Evo9 reader).
- **Uniform Adapter Design & Init Parity:**
  - Exposes identical world-independent `pub_tok_bus` features (`PUBLIC_ENT_KEY_BASIS`, `PUBLIC_REL_KEY_BASIS`) and causal token window across both `GenomeV6` and `GenesisGraphV9` hosts, and identically across `learned_access` and matched `access_disabled` controls (exact equal parameter count).
  - Direct 1-hop `q_tok_proj` (`Linear -> RMSNorm`), direct 1-hop `read_out_head` (`Linear(..., std=0.04)`), live `res_gate=1.0`, `bus_gate=0.25`, `skip_bias=2.0`, `val_gate_bias=1.0` for full step-1 gradients into `read1.q_proj`.
  - Calling `net.zero_adapter_gates_()` sets `res_gate=0, bus_gate=0` and produces **bit-exact `0.0e+00`** max logit difference vs unmodified native hosts across all 4 hosts.
  - `recurrent_update` uses `nn.RMSNorm(D_a, eps=1.0)` (Lipschitz `<= 1.0` at `x=0`) to prevent 64-step backward gradient blowup on legacy rows (`world_id=-1`, `r_t=0`).
  - Native host state (`native_state_floats`) and adapter state (`adapter_state_floats`) are accounted separately.
- **Initial 8-Variant Structured Panel per Host (`24` total):** `query_source` (`recent_tokens` vs `recent_tokens_plus_state`) x `return_path` (`output_residual` vs `recurrent_update`) x `n_reads` (`1` vs `2` sequential reads where Read 2 consumes Read 1's output + decoded value bus). Bounded mutations apply only after the panel.

### B. Disjoint Worlds, 2-Hop Counterfactuals & 65,536-Slot 4.000 MiB Transfer (`scripts/evo_v10_worlds.py`)
- Fresh Evo10 seed/world namespaces (`train_base = 400_000 + (seed % 10_000) * 64`; eval `train=1_200_000`, `dev=1_230_000`, `test=1_260_000 + offset`, `smoke=1_290_000`), completely disjoint from Evo9.
- `build_second_hop_counterfactual_v10`: paired worlds `(W_A, W_B)` with identical 2-hop prompts where ONLY hop-1 (`hop1_only_cf`) or ONLY hop-2 (`hop2_only_cf`) changes the final answer (`100.0%` 2-hop oracle recall verified).
- `build_full_4mb_swap_bench_v10`: exact `4,194,304 B` (`65,536 x 64 B`, `4,096` distractors, `0` ROM records in the `4,096`-slot RAM tail, `100.0%` 3-level sparse oracle recall verified before model scoring).

### C. Reliability, Progress Watchdog & Matched Interventions (`scripts/evo_v10_worker.py`, `scripts/run_evo10_nmlabs.py`, `scripts/watch_evo_v10.py`)
- `ProgressReporterV10` writes atomic monotonic `work_units` post-CUDA sync every `N` optimizer steps and at every evaluation phase transition.
- `dispatch_workers_v10` resets inactivity deadline **only** on strict `work_units` increase or completed output JSON, enforces separate `--inactivity-stall-sec` and `--max-wall-sec`, unlinks stale progress files before launch, isolates remaining timed-out jobs 1-per-worker on final retry on the exact same GPU path, tracks cumulative restarts/timeouts, and classifies failures (`worker_timeout_inactivity`, `worker_timeout_wall`, `worker_exit_nonzero`, `build_error`, `model_unstable`).
- `eval_memory_interventions_v10` runs `delay_only`, `adapter_only`, and `joint_all_state` over identical task lists, prefix states, suffix masks, row permutations, and equal per-task averaging (`joint == delay` exactly when adapter gates are zeroed).
- `watch_evo_v10.py` is 100% ASCII-safe (`all(ord(c) < 128)`) and uses `OpenProcess` on Windows (never `os.kill(pid, 0)`).

### D. Isolated Vector-to-Register Extension (`scripts/evo_v10_vector_register.py`, `scripts/run_evo10_vreg_pilot.py`)
- Implements Wybren & Astra's `evo10_vector_register_neon.md` extension in isolation alongside the BSP baseline:
  - Common read-only FP32 table `R[W_worlds, 4096, 256]` = exact `4,194,304 B` (`2^20` FP32 scalars, `0` learned parameters in `R`).
  - Supports all power-of-2 group counts `G in {1, 2, 4, 8, 16, 32, 64, 128, 256}` (`W = 256 // G`), starting with `G in {256, 16, 1}`.
  - Strictly constant parameter count across `G in {256, 16, 1}` via shared 256-wide address head pooled within groups (`[B, T, G, W].mean(dim=-1)`).
  - Strict FP32 address arithmetic even under BF16 training (`u = 4095 * sigmoid(q[g])`, `j = floor(u)`, `k = min(j+1, 4095)`, `f = u - j`), true sparse `[G, W]` slice gather via zero-copy `R.view(W_worlds, 4096, G, W)` (`1,024 B` nearest / `2,048 B` interp per active read; zero full-row replication), plus nearest-row `round(u)` evaluation on the exact same trained weights.
  - Deterministic public record codecs `vreg_v1_struct` and bijectively permuted `vreg_v1_perm` built from the exact same `SyntheticWorld.raw_records` (preserving raw conflicting records & authority metadata with zero precomputed answers; `100.0%` oracle recall verified on both layouts).
  - Includes Astra's prescribed hierarchical 64-page x 64-offset sparse address head (`addr_mode="hier64x64"`, no dense 4,096 softmax, constant parameters across `G in {256, 16, 1}`, exact `1,024 B` hard nearest lookup).

---

## 2. Gate 0 GPU Proof — All 3 Search Hosts + Positive Control (RTX 5000 Ada, 1,800 Steps, Disjoint `smoke` Worlds)

Evidence files: [gate0_v2_rtx5000.json](evo10_evidence/gate0_v2_rtx5000.json), [gate0_evo5_fp32_rtx5000.json](evo10_evidence/gate0_evo5_fp32_rtx5000.json).

- **4-Host Native Init Parity (`zero_adapter_gates_()`):** `0.0e+00` on all 4 hosts (`host_evo5_gen27` `S=1024`, `host_evo8_7c608ee3` `S=4096`, `host_evo8_d17194ce` `S=1152`, reserved `host_evo6_middle` `S=1024`).
- **65,536-Slot 4.000 MiB Oracle Pre-Check (`4,096` distractors):** `store_bytes=4,194,304`, `ram_tail_nonzero_a=0`, `ram_tail_nonzero_b=0`, `oracle_world_a_acc=1.0`, `oracle_world_b_acc=1.0`.

| Host / Arm | Q | Legacy (dDis) | Know | Dir (St/Inl) | App / Cnf / MH | Compact Swap (A / B / **BOTH**) | Ctrl (E / Sh / Dis) | Unch (Acc / Stab / BadFlip) | **65k 4MiB BOTH** | EvalOracleSt | B/tok | b1 ms | tok/s |
|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---:|
| `pos_ctrl` (`19b54183`) | 27.15% | 25.88% | 32.0% | 93.3 / 5.3 | 17.2 / 73.4 / 15.6 | 79.7 / 75.0 / **67.2%** | 1.6 / 6.2 / 1.6 | 82.0 / 81.2 / 18.8% | **37.5%** | — | 8,680 | 1.28 | 371k |
| `host_evo5_gen27` `disabled` (FP32) | 37.08% | 47.15% | 17.9% | 8.9 / 100.0 | 9.4 / 43.8 / 3.1 | 12.5 / 0.0 / **0.0%** | 12.5 / 12.5 / 12.5 | 6.2 / 100.0 / 0.0% | 0.0% | 0.0% | 0 | 2.21 | 27.9k |
| **`host_evo5_gen27` `learned` (FP32)** | **42.01%** | 46.85% (-0.30) | **37.8%** | **82.2 / 84.2** | 17.2 / **89.1** / 14.1 | 84.4 / 87.5 / **81.2%** | 1.6 / 7.8 / 6.2 | **91.4 / 92.2 / 7.8%** | **60.9%** | **97.8%** | 8,832 | 2.88 | 27.4k |
| `host_evo8_7c608ee3` `disabled` (S=4096) | 33.73% | 42.19% | 15.5% | 2.2 / 100.0 | 7.8 / 43.8 / 3.1 | 3.1 / 3.1 / **0.0%** | 3.1 / 3.1 / 3.1 | 9.4 / 100.0 / 0.0% | 0.0% | 0.0% | 0 | 1.54 | 53.8k |
| **`host_evo8_7c608ee3` `learned` (S=4096)** | **38.98%** | **42.40% (+0.21)** | **36.9%** | **82.2 / 84.2** | **20.3** / **87.5** / 12.5 | 87.5 / 90.6 / **84.4%** | 4.7 / 6.2 / 3.1 | **93.0 / 95.3 / 4.7%** | **62.5%** | **97.8%** | 8,832 | 2.28 | 53.3k |
| `host_evo8_d17194ce` `disabled` (fast) | 28.54% | 34.81% | 15.6% | 2.2 / 100.0 | 6.2 / 43.8 / 3.1 | 7.8 / 0.0 / **0.0%** | 7.8 / 7.8 / 7.8 | 4.7 / 100.0 / 0.0% | 0.0% | 0.0% | 0 | 0.74 | 237k |
| **`host_evo8_d17194ce` `learned` (fast)** | **31.91%** | 33.11% (-1.70) | **32.9%** | **82.2 / 10.5** | **20.3** / **85.9** / 10.9 | 87.5 / 90.6 / **87.5%** | 1.6 / 6.2 / 7.8 | **95.3 / 95.3 / 4.7%** | **56.2%** | **100.0%** | 8,832 | 1.43 | 212k |

**Key Gate 0 Takeaways:**
1. **All 3 search hosts beat `pos_ctrl`** on Compact BOTH (`81.2%–87.5%` vs `67.2%`), Unchanged Acc (`91.4%–95.3%` vs `82.0%`), Unchanged Stability (`92.2%–95.3%` vs `81.2%`), Conflict Resolution (`85.9%–89.1%` vs `73.4%`), AND **Zero-Shot 65,536-Slot 4.000 MiB Transfer with 4,096 Distractors (`56.2%–62.5%` vs `37.5%`)**.
2. **`host_evo5_gen27` BF16 -> FP32 finding:** In BF16, `host_evo5_gen27`'s nested Einstein writes suffered precision loss (`loss=3.048` at step 400 and repeated NaN grads). Enabling `force_fp32=True` uniformly across all `host_evo5_gen27` arms yielded **0 nonfinite grad skips**, `loss=2.524` at step 400, and **`42.01% Q`** (`81.2%` BOTH, `60.9%` 4 MiB 65k BOTH, `-0.30 pp` legacy delta).
3. **2-Hop Counterfactual motivation:** With `n_reads=1` in Gate 0, `H2CF` (`hop1_only_cf` / `hop2_only_cf`) stayed at `0.0%–1.6%` across all hosts — confirming why Evo10's 24-variant panel explicitly explores `n_reads=2` and `recurrent_update`.

---

## 3. Vector-to-Register Pilot Results on `host_evo8_d17194ce` (RTX 5000 Ada, 1,800 Steps, Identical Streams/Worlds)

Evidence files: [vreg_pilot_d17194ce_rtx5000.json](evo10_evidence/vreg_pilot_d17194ce_rtx5000.json) (`scalar_interp`), [vreg_pilot_hier64x64_d17194ce_rtx5000.json](evo10_evidence/vreg_pilot_hier64x64_d17194ce_rtx5000.json) (`hier64x64`).

| Backend / Arm | Params (Addr) | Q (interp / near) | Legacy | BOTH (interp / near) | DirSt | OraSt | B/tok (interp / near) | b1 ms (i / n) | tok/s |
|---|---:|---|---:|---|---:|---:|---|---|---:|
| `bsp:access_disabled` | 420K | 28.54% | 34.81% | 0.0% | 2.2% | 0.0% | 0 | 0.74 | 247k |
| **`bsp:learned_access`** | **420K** | **31.91%** | 33.11% | **87.5%** | **82.2%** | **100.0%** | **8,832** | 1.43 | 221k |
| `vreg(scalar) struct:disabled` | 442,996 (33,024) | 28.54% / 28.54% | 34.81% | 0.0% / 0.0% | 2.2% | 0.0% | 0 / 0 | 0.72 / 0.73 | 246k |
| `vreg(scalar) struct:G256` | 442,996 (33,024) | 28.20% / 28.20% | 34.15% | 0.0% / 0.0% | 2.2% | 2.2% | 1,894 / **947** | 1.01 / 0.82 | 236k |
| `vreg(scalar) struct:G16` | 442,996 (33,024) | 29.36% / 29.36% | 35.63% | 0.0% / 0.0% | 2.2% | 2.2% | 1,855 / **928** | 1.03 / 0.84 | 239k |
| `vreg(scalar) struct:G1` | 442,996 (33,024) | 28.62% / 28.62% | 34.06% | 0.0% / 0.0% | 2.2% | 2.2% | 1,935 / **968** | 0.83 / 0.83 | 228k |
| `vreg(scalar) perm:G256/16/1` | 442,996 (33,024) | 28.26–29.29% | 34.4–35.7% | 0.0% / 0.0% | 2.2% | 2.2% | 1,849–1,945 / **924–972** | 0.83–1.02 | 233–239k |
| `vreg(hier64x64) struct:G256` | 577,142 (167,170) | 27.95% / 28.14% | 34.78% | 0.0% / 0.0% | 4.4% | 6.7% | 196,608 / **1,024** | 1.22 / 1.07 | 86k |
| `vreg(hier64x64) struct:G16` | 577,142 (167,170) | 28.44% / 28.29% | 34.46% | 0.0% / 0.0% | 2.2% | 4.4% | 196,608 / **1,024** | 1.19 / 1.06 | 204k |
| `vreg(hier64x64) struct:G1` | 577,142 (167,170) | 28.84% / 28.61% | 35.02% | 0.0% / 0.0% | 4.4% | 6.7% | 196,608 / **1,024** | 1.21 / 1.05 | 212k |
| `vreg(hier64x64) perm:G256/16/1` | 577,142 (167,170) | 27.23–28.12% | 33.5–34.6% | 0.0% / 0.0% | 2.2–4.4% | 6.7–17.8% | 196,608 / **1,024** | 1.20–1.22 | 86–212k |

*(An additional 2-level exact probability partition follow-up for `hier64x64` G=1 on `struct`/`perm` also remained at `0.0% BOTH`, `2.2%–4.4% OraSt`, `180k tok/s` within 1,800 steps.)*

**Diagnosis & Recommendation for Astra:**
1. **Systems win of direct vector addressing is real:** Hard nearest-row lookup gathers **924–1,024 B/tok** (**~8.6x less bandwidth** than BSP's `8,832 B/tok`) at **`228k–239k tok/s`** (`0.82–0.84 ms` batch-1 decode vs BSP's `1.43 ms`).
2. **Learning bottleneck cleanly isolated:** Even BSP stayed at `0.0% BOTH` through step 550 (`curve: step 150=0%, step 550=0%, step 1800=87.5%`) before breaking the `address <-> out_proj` cold-start saddle around step ~700 via its shared 16-d content-key inner product. Without content-key matching, both `scalar_interp` (local zero-gradient gaps) and blind `hier64x64` (512 independent `(page, offset)` targets) fail to break that saddle within 1,800 mixed-CE steps (`OraSt = 2.2%–17.8%`, `BOTH = 0.0%`).
3. **Recommended path forward:**
   - **Immediate H200 Evo10 Interface Search & Evo6 Transfer:** Proceed with the **proven BSP associative interface** (`81.2%–87.5%` compact BOTH, `56.2%–62.5%` zero-shot 65k 4 MiB BOTH across all 3 search hosts).
   - **Follow-up to unlock Vector-to-Register (`G=256/16/1`) retrieval:** Test (a) Astra's declared matched **direct-retrieval warmup** (strictly separated from architecture comparisons) so `out_proj` learns the public value bus first and breaks the saddle, and/or (b) longer horizon (`3,600–7,200` steps), or (c) content-key-seeded coarse addressing + learned `G`-group offset refinement.

---

## 4. Automated Test & End-to-End Smoke Verification

- **Unit & Regression Tests (`11/11 OK` in `12.6s` on Ubuntu):**
  - `tests/test_hilbert_evolution_v10.py` (`5/5 OK`): 4-host exact `0.0` init parity, all-8-panel `T=64` finite-grad check, causality & streaming, 2-hop counterfactual + 65k 4 MiB oracle + disjoint namespaces (test-only offset `2400789`), matched memory interventions (`joint == delay`), all 4 Astra watchdog scenarios (long progressing worker, stuck worker, peer rescue on isolated 1-per-worker retry, stale `work_units=999999` reset), within-host Pareto frontier & ASCII watcher.
  - `tests/test_evo10_vector_register.py` (`6/6 OK`): feedback-cycle recurrence verifier (accepts all 4 hosts, rejects pure delay line), exact synthetic gathers (`< 1e-5`), exact `1,024 B`/`2,048 B` gather bytes, constant parameter count across `G in {256, 16, 1}`, all 4,096 integer row bounds, finite-difference address gradients, skipped-read parity, cross-world/cross-batch isolation, 100% oracle recall on `struct` & `perm`, and `hier64x64` hard `1,024 B` gather + global step-1 gradients.
- **Full 4-Phase GPU Smoke Run (`runs/smoke_e2e_v2_rtx5000`, [LIVE_EVO10_smoke_rtx5000.md](evo10_evidence/LIVE_EVO10_smoke_rtx5000.md)):**
  - Exercised Phase 0 (`controls`) -> Phase 1 (`24-panel` across all 3 hosts) -> Phase 2 (`evolve`) -> Phase 3 (`transfer_manifest.json` -> reserved `host_evo6_middle` + 65,536-slot 4 MiB test) -> idempotent 0-job restart -> ASCII `watch_evo_v10.py`.
  - Result: **`39/39` jobs `OK`, `0` errors in `error.log`, `0` restarts, `0` timeouts**.

---

## 5. Standalone 4x H200 Package (Held Pending Astra's Review)

Package location: `WorkInProgress/evo_v10/` (30 `.py` scripts + 2 test suites, SHA-256 verified `DIFFS=0` vs `igma`, LF-normalized launchers, GPUs strictly locked to `CUDA_VISIBLE_DEVICES=4,5,6,7`):
- Launch (after Astra approval): `bash start_evo_v10.sh runs/h200_evo10_interface 1800 3600 2`
- Watch: `bash watch_evo_v10.sh runs/h200_evo10_interface 30`
