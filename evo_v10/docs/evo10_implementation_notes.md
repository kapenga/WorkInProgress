# NM Labs Evo10 (v3 — Launch-Readiness Revision) — Implementation Notes, Balanced Gate 0 Proof & Vector Decomposition

**Status:** All findings from Astra's independent v1 audit (`igma-mechanisms/docs/evo10_review.md`) **and** v2 launch review (`igma-mechanisms/docs/evo10_v2_review.md`) reproduced, fixed, regression-tested (`16/16 OK`), verified via Astra's unchanged `check_evo10_v2_review.py`, and validated with a real disposable end-to-end discovery-freeze-transfer smoke run. **Production 4× H200 launch and reserved Evo6 production TEST remain held pending Astra's final re-review.** All archived Gate 0 and vector-register evidence JSONs are preserved untouched in `docs/evo10_evidence/`.

---

## 0. Astra v2 Launch-Review Fixes (v3 Production Hardening)

Verified directly by running Astra's unchanged `python scripts/check_evo10_v2_review.py ../WorkInProgress/evo_v10`:

| v2 Launch-Review Finding (`evo10_v2_review.md`) | Before (v2 `86387aa`) | After (v3) | Code Location |
|---|---|---|---|
| **1. Canonical 3-pair world-swap scoring & selection** | Top-level `world_swap_probe` copied pair 0; planner averaged pair 0 (`pos_ctrl` `70.31%` vs `78.12%`; Candidate A beat B on `(0,1,2)` and lost on `(1,0,2)`) | `canonicalize_world_swap_probe_v10` stores complete per-pair observations across 3 distinct pairs & populates canonical top-level means; `extract_canonical_world_swap_v10` validates 3 distinct `pair_id`s, averages within seed then equally across complete seeds, **rejects incomplete observations**, recovers archived Gate 0 3-pair means (`78.12%`, `83.33%`, `86.46%`, `88.02%`), and selects B (`0.75 > 0.6875`) identically across all 6 pair permutations; interim telemetry explicitly labeled `pair0_interim_only` | `evo_v10_worker.py`, `run_evo10_nmlabs.py`, `watch_evo_v10.py` |
| **2. Independent discovery / freeze / verified transfer release** | Shared `.sh` launcher auto-ran Phase 3; `stop_after_discovery` stored in immutable `config.json` (plain restart threw `Resume config mismatch`); zero-retrieval mock auto-ran 10 transfer rows & set `done=True` | Shared launchers (`start_evo_v10.sh`, `run_h200_evo_v10.sh`) and `run_evo10_nmlabs.py` default to `--mode discovery` (always freezing `transfer_manifest.json` with `manifest_sha256`, `config_sha256`, `matched_controls`, and explicit `review_flags`); run mode is completely excluded from immutable `config.json`; plain restart preserves pause with `0` jobs; explicit `--release-transfer` (`RUN_MODE=transfer`) strictly verifies manifest digest, config binding, interface IDs, host, seeds, split, controls, and flags (blocking flagged finalists unless `--allow-flagged-transfer`); supports interrupted transfer resume & zero-job completed restart | `run_evo10_nmlabs.py`, `start_evo_v10.sh`, `scripts/run_h200_evo_v10.sh`, `watch_evo_v10.py` |
| **3. Occupancy-preserving factual ROM payload shuffling** | Shuffled all slots including padding/RAM (`121/179`, `108/177`, `117/178` compact live keys emptied; `3,968/4,243` emptied + `271` RAM payloads on 65k 4 MiB) | `_build_factual_shuffled_store_v10` permutes strictly among occupied factual ROM slots while preserving keys, indices, distractors, padding, 4,096-slot RAM tail (`0` RAM payloads), and exact factual value multiset (`0` empty live keys, `0` values without keys across all 3 compact pairs & 65k 4 MiB store; logs `n_queried_changed` / `queried_changed_frac`). Archived Gate 0 `shuffled_store_acc` is treated as a corruption control. | `evo_v10_worlds.py`, `evo_v10_worker.py` |

Note on legacy `check_evo10_review.py` (v1): all `probe()` and `train_hist()` checks remain 100% clean (`[0,0,0]`, `[0,0,0,0,0,0]`, `0 45`, `1.0 1.0`, `[]`, `first 8 share 0.25`); its older v1 `simulate()` mock (which omits 3-pair `per_pair`) is now strictly rejected at the Phase 0 control gate as an incomplete observation, as required by v2 review Issue 1.

---

## 1. Astra Preflight Audit Findings — Resolution Summary

Verified directly by running Astra's unchanged `python scripts/check_evo10_review.py ../WorkInProgress/evo_v10`:

| Audit Finding (`evo10_review.md`) | Before (v1 `87d4535`) | After (v2) | Code Location |
|---|---:|---:|---|
| **0. Balanced training worlds (`seed=4201`, 1,800 steps)** | First-8 share `0.8457`; worlds `24–31 = 0`; hop2 `14` worlds, conflict `12` worlds | Exact uniform `[1798..1802]` across all 32 worlds (**first-8 share `0.2500`**); hop2 `[332..333]`, conflict `[180..181]` across all 32 worlds | `evo_v10_worlds.py` (`ARENA_V10_VERSION = "..._v2"`, cache tag `v10v2masked_...`) |
| **1a. 2-hop counterfactual collisions & oracle** | `dev` hop1 B `63/64` (`0.9844`); `12/32` disposable worlds failed | **`1.0 / 1.0`** on `smoke`, `dev`, and **0/32** failures across `2500000..2500031`; explicit `batch_disjoint_interventions` label | `evo_v10_worlds.py:build_second_hop_counterfactual_v10` |
| **1b. Shared distractors & paired key parity** | `[32, 32, 32]` A keys missing from B (direct, hop1, hop2) | **`[0, 0, 0]`** missing keys; bit-identical `keys`, `l0_keys`, `l1_keys` & exact payload diff asserted; **3 independent eval world pairs** | `evo_v10_worlds.py:_make_shared_distractors_v10`, `_verify_paired_bsp_stores_v10` |
| **2a. Unconditional `access_disabled` controls** | `[4096, 4096, 0, 4096, 4096, 0]` physical reads in disabled BSP hop probe (`15.6%` swap follow) | **`[0, 0, 0, 0, 0, 0]`** physical reads; `0.0%` hop1/hop2 follow-swap & `0.0` A/B logit diff on all disabled models (incl. `oracle_direct_mode=True`) | `evo_v10_hosts.py`, `evo_v10_vector_register.py`, `evo_v10_worker.py` |
| **2b. Matched disabled controls & transfer twins** | `1` disabled control per host; only winner's disabled twin at transfer (`1` vs `2`); missing control defaulted to `0.0` | Deduplicated strictly by `disabled_control_key_v10(W, D, tap)`; auto-scheduled for mutated paths; **both winner & runner-up** get matched disabled twins at transfer (`2` vs `2`); missing control = ineligible (never `0.0`) | `evo_v10_hosts.py`, `run_evo10_nmlabs.py`, `watch_evo_v10.py` |
| **3a. Restart-invariant RNG & resume validation** | Round-2 restart changed `24/24` jobs (`0` common) | **`0` changed** round-2 jobs via per-round SHA-256 RNG (`_derive_round_rng_v10`); resume validates `arena_version`, `skip_4mb_transfer`, `stop_after_discovery` | `run_evo10_nmlabs.py` |
| **3b. Strict stage gates & `--stop-after-discovery`** | All-failed controls scheduled `2` transfer jobs and set `done=True` | **Blocked at Phase 0 gate** (`RuntimeError`, `0` transfer jobs, `done=False`); Discovery gate requires valid candidates on all 3 hosts + 2 eligible designs; `--stop-after-discovery` freezes `transfer_manifest.json` before TEST | `run_evo10_nmlabs.py` |
| **3c. Fair cross-host shortlist & 2-hop criterion** | Single-host mutations penalized vs 2-host panel; `hop2` unused | Phase 2c (`phase2c_crosshost_shortlist.json`) re-evaluates top `<= 2` novel frontier mutations on the other search hosts; `mean_hop2_both` explicitly included in `select_transfer_interfaces_v10` & logged in `transfer_manifest.json` | `run_evo10_nmlabs.py` |
| **3d. Honest long retrains, checkpoints, per-job wall timer & GPU guard** | Called `long_cont`, omitted from watcher, no `save_ckpt`, bucket-level wall timer, unchecked `CUDA_VISIBLE_DEVICES` | Labelled `long_retrain` (fresh weights & schedule), rendered in watcher, `save_ckpt` on long retrains & transfer finalists/controls, per-job wall timer reset on completion, shared 8-GPU node `0-3` slot rejection in `.sh` launchers | `run_evo10_nmlabs.py`, `watch_evo_v10.py`, `start_evo_v10.sh`, `run_h200_evo_v10.sh` |
| **4a. Host-boundary precision policy** | `host_evo5_gen27` FP32 only in training loop; eval defaulted to BF16 | `default_force_fp32` enforced inside host wrapper for **all** native & adapted forwards (train, eval, latency); `train_precision`, `eval_precision`, `allow_tf32` logged | `evo_v10_hosts.py`, `evo_v10_vector_register.py`, `evo_v10_worker.py` |
| **4b. Multi-task + `tok_hist` + store-prefix memory interventions** | Only `entity_reassign`; `tok_hist` excluded from `joint` & bytes | **8 real legacy tasks** with adaptive prefix cut + separate `tok_hist` drop + included in `joint` & `combined_live_state_bytes` + `store_prefix_adapter_probe` | `evo_v10_hosts.py`, `evo_v10_worker.py` |
| **Vector 1–4. Oracle, variance-matched init & honest index accounting** | `4/45` wrong injected vector targets; std `26/155/541`; `index_bytes=0` despite `65,536 B` summaries & `4 MiB` reordered copy | **`0/45`** wrong targets (all-8-slot public authority resolution); variance-matched `sqrt(W)` pooling (`std = 370/574/541`); `index_bytes = 65536` + explicit `reordered_layout_bytes_per_world(G)` | `evo_v10_vector_register.py` |

**Architecture Reporting Note:** In `Evo10HostedModel`, `recent_tokens_plus_state` reads a softmax distribution over host logits as its causal host-state summary, and `recurrent_update` updates a separate adapter recurrent state (`a_state`, `adapter_state_floats`) that adds a residual to logits without writing retrieved values into the native host recurrent state. In the BSP codec, provenance conflicts are pre-resolved during packing (higher authority wins; tied conflicts encode `TOK_UNK`), so BSP `know_conflict` measures retrieval of pre-resolved facts and missing-key/tie detection rather than multi-record conflict arbitration.

---

## 2. Corrected Balanced-Stream Gate 0 v3 Proof (RTX 5000 Ada, 1,800 Steps, Disjoint `smoke` Worlds)

Evidence (preserved unchanged, table generated directly from JSON fields): [gate0_v3_balanced_rtx5000.json](evo10_evidence/gate0_v3_balanced_rtx5000.json) (earlier v1/v2 baselines preserved in `gate0_v2_rtx5000.json` and `gate0_evo5_fp32_rtx5000.json`). Note: archived `shuffled_store_acc` in this file predates the v3 occupancy-preserving shuffle and should be treated as a corruption control; learned vs disabled `quality_q`, `evo8_legacy_overall`, `knowledge_mean`, compact 3-pair `BOTH`, `unchanged_acc_mean`, and 4 MiB `BOTH` are unaffected.

- **4-Host Init Parity (`zero_adapter_gates_()`):** `0.0e+00` on all 4 hosts (`host_evo5_gen27` `S=1024`, `host_evo8_7c608ee3` `S=4096`, `host_evo8_d17194ce` `S=1152`, reserved `host_evo6_middle` `S=1024`).
- **65,536-Slot 4.000 MiB Oracle Check (`4,096` distractors):** `store_bytes=4,194,304`, `ram_tail_nonzero=0`, `oracle_world_a=1.0`, `oracle_world_b=1.0`.
- **Training Stream:** Uniform 32-world `v10v2masked` stream (`first-8 share = 0.2500`, `0` skipped grads on all 7 runs).

| `host_id` / `mode` | Prec (`train`/`eval`) | `quality_q` (ΔDis) | `evo8_legacy_overall` (ΔDis) | `knowledge_mean` | `direct_split` (`store`/`inline`) | **3-Pair `both_correct_frac` (mean±std)** | **3-Pair `unchanged_acc_mean`** | `swap_4mb_probe.both_correct_frac` | `hop2_cf` BOTH (`hop1`/`hop2`) | `hop2_cf` `follow_swap` (`hop1`/`hop2`) | `tokens_per_second` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| `pos_ctrl_prod_mixed_reader` (`pos_ctrl`, Evo9 `19b54183`) | bf16/bf16 | 28.60% | 27.65% | 33.4% | 93.3 / 0.0 | **78.12% ± 5.61%** | 86.98% | **45.31%** | 1.56 / 1.56% | 50.0 / 53.1% | 383.0k |
| `host_evo5_gen27` / `access_disabled` | fp32/fp32 | 36.37% | 47.10% | 15.5% | 2.2 / 100.0 | **0.00% ± 0.00%** | 6.25% | 0.00% | 0.00 / 0.00% | 0.0 / 0.0% | 27.9k |
| **`host_evo5_gen27` / `learned_access`** | fp32/fp32 | **42.08%** (+5.71) | 46.38% (-0.72) | **39.8%** | **86.7 / 68.4** | **83.33% ± 0.74%** | **90.63%** | **54.69%** | 0.00 / 6.25% | 67.2 / 45.3% | 27.9k |
| `host_evo8_7c608ee3` / `access_disabled` | bf16/bf16 | 34.65% | 43.04% | 17.1% | 2.2 / 100.0 | **0.00% ± 0.00%** | 5.21% | 0.00% | 0.00 / 0.00% | 0.0 / 0.0% | 53.7k |
| **`host_evo8_7c608ee3` / `learned_access`** | bf16/bf16 | **39.92%** (+5.27) | 42.83% (-0.21) | **38.5%** | **86.7 / 63.2** | **86.46% ± 1.47%** | **93.75%** | **57.81%** | 0.00 / 3.12% | 57.8 / 50.0% | 53.1k |
| `host_evo8_d17194ce` / `access_disabled` | bf16/bf16 | 29.37% | 35.14% | 17.8% | 2.2 / 100.0 | **0.00% ± 0.00%** | 7.81% | 0.00% | 0.00 / 0.00% | 0.0 / 0.0% | 244.4k |
| **`host_evo8_d17194ce` / `learned_access`** | bf16/bf16 | **33.61%** (+4.24) | 33.94% (-1.20) | **37.3%** | **97.8 / 10.5** | **88.02% ± 1.95%** | **95.31%** | **62.50%** | 0.00 / 4.69% | 67.2 / 40.6% | **223.8k** |

---

## 3. Separate Vector-to-Register Decomposition Diagnostic (`host_evo8_d17194ce`, Clean Direct Facts, 3 Independent World Pairs, 800 Steps)

Evidence: [vreg_decomp_struct_rtx5000.json](evo10_evidence/vreg_decomp_struct_rtx5000.json), [vreg_decomp_perm_rtx5000.json](evo10_evidence/vreg_decomp_perm_rtx5000.json) (prior mixed-task pilots preserved in `vreg_pilot_d17194ce_rtx5000.json` and `vreg_pilot_hier64x64_d17194ce_rtx5000.json`).

| Decomposition Arm | `vreg_v1_struct` BOTH (interp / hard `1,024 B` near) | `vreg_v1_struct` Unch (Acc/Stab) | `vreg_v1_perm` (blind) BOTH (interp / hard near) | Emp / Dis (`struct`) |
|---|---:|---|---:|---|
| `1_supplied_row_decoder` *(disposable diagnostic)* | **100.0% ± 0.0% / 100.0% ± 0.0%** (`loss=0.000`) | 100.0% / 100.0% | **100.0% ± 0.0% / 100.0% ± 0.0%** (`loss=0.000`) | 9.9% / 9.9% |
| `2a/2b/2c_fixed_dec_scalar` (`G = 256 / 16 / 1`) | 0.0% / 0.0% | 5.7–6.2% / 100.0% | 0.0% / 0.0% | 4.7% / 4.7% |
| `2d_fixed_dec_hier64_G1` | **27.6% ± 0.7% / 27.6% ± 0.7%** | 36.5% / 100.0% | 0.5% / 0.5% | 5.2% / 5.2% |
| `2e_fixed_dec_pubkey_page_G16` | **100.0% ± 0.0% / 100.0% ± 0.0%** | 100.0% / 100.0% | 8.8% / 10.9% | 7.3% / 7.3% |
| `2f_fixed_dec_pubkey_page_G1` | **100.0% ± 0.0% / 100.0% ± 0.0%** | 100.0% / 100.0% | 9.4% / 13.0% | 10.4% / 10.4% |
| `3a_full_learned_scalar_G16` | 0.5% / 0.5% | 6.0% / 54.7% | 0.0% / 0.0% | 5.7% / 7.3% |
| `3b_full_learned_pubkey_page_G16` | 15.6% / 14.6% | 21.6% / 85.4% | 0.5% / 0.0% | 7.3% / 4.7% |
| **`3c_full_learned_pubkey_page_G1`** | **85.9% ± 2.5% / 85.9% ± 2.5%** | **88.5% / 97.9%** | 1.0% / 1.0% | 3.1% / 8.3% |

**Scientific Conclusion:**
1. **Return decoder is 100% healthy** on both `struct` and `perm` (`100.0% ± 0.0% BOTH`, `loss=0.000` in 5.9s when supplied the verified row).
2. **Pure scalar linear interpolation (`u = 4095 * sigmoid(q[g])`) fails strictly at addressing** (`0.0% BOTH` even with a fixed public value decoder across `G=256/16/1`).
3. **Public content-key 64-page selection + learned 64-offset addressing solves `vreg_v1_struct` cleanly** — reaching **`100.0% ± 0.0% BOTH`** with a fixed public decoder (`G=16` & `G=1`) and **`85.9% ± 2.5% BOTH` fully learned end-to-end (`G=1`, `0.0%` interp-to-hard-`1,024 B`-nearest gap!)** in just 800 steps (9.2s), while dropping to `1.0%–13.0%` under blind permutation (`vreg_v1_perm`) where page key averages are scrambled.
4. **Recommendation:** Keep the vector-register research track independent (next step: evaluate `pubkey_page_learned_off` across `G ∈ {256, 16, 1}` on the mixed 5-task arena + multi-seed + conflict-aware raw records), and clear the corrected associative Evo10 panel (`run_evo10_nmlabs.py --stop-after-discovery` first so `transfer_manifest.json` can be audited before unlocking reserved `host_evo6_middle` TEST!) for 4× H200 launch after Astra's re-review.

---

## 4. Verification & Standalone 4× H200 Package (Held for Re-Review)

- **Unit & Regression Tests:** `16/16 OK` (`15.3s` on Ubuntu Linux; `tests/test_hilbert_evolution_v10.py` `9/9`, `tests/test_evo10_vector_register.py` `7/7`).
- **Real GPU Disposable Discovery-Freeze-Transfer Smoke Test (RTX 5000 Ada, `smoke` worlds, `steps=4`, incl. 65,536-slot 4 MiB):** Passed end-to-end (`REAL_GPU_DISPOSABLE_SMOKE_ALL_PASS=True`) covering: `bash -n` on all 3 `.sh` launchers (`SH_SYNTAX_OK`), discovery freeze (`24` panel rows, `manifest_sha256=1b6cf479ef80`, `review_flags` populated, `0` transfer files, `done=False`), plain restart pause preservation, changed scientific config rejection, tampered manifest rejection, flagged-finalist hold without `--allow-flagged-transfer`, explicit release (`5` transfer rows, `store_bytes=4,194,304`, `done=True`), interrupted transfer resume (`2/5` deleted -> resumed to `5/5`), zero-job completed restart (`0 jobs dispatched`), and 100% ASCII `watch_evo_v10.py` output.
- **Astra Independent v2 Diagnostics:** `python scripts/check_evo10_v2_review.py ../WorkInProgress/evo_v10` — canonical 3-pair means recovered on all archived Gate 0 rows (`78.12%`, `83.33%`, `86.46%`, `88.02%`), B (`0.75`) beats A (`0.6875`) identically in both pair orders, discovery pauses cleanly across plain restarts (`0` mock transfer rows, `done=False`, no config mismatch), zero-retrieval holds at frozen manifest, and all 4 shuffled stores have `0` empty live keys, `0` values without keys, and `0` RAM payloads.
- **Recommended 4× H200 Launch Sequence (ONLY after Astra's re-review clears):**
  ```bash
  cd ~/training/WorkInProgress/evo_v10
  # Step 1: Discovery only (DEFAULT! Freezes transfer_manifest.json and pauses BEFORE reserved TEST)
  bash start_evo_v10.sh runs/h200_evo10_interface_v3 1800 3600 2 discovery
  bash watch_evo_v10.sh runs/h200_evo10_interface_v3 30

  # Step 2 (ONLY AFTER auditing transfer_manifest.json): Explicit verified transfer release!
  # bash start_evo_v10.sh runs/h200_evo10_interface_v3 1800 3600 2 transfer
  ```
