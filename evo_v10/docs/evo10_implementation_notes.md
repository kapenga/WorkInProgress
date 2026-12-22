# NM Labs Evo10 (v2 — Post-Audit Revision) — Implementation Notes, Balanced Gate 0 Proof & Vector Decomposition

**Status:** All findings from Astra's independent preflight review (`igma-mechanisms/docs/evo10_review.md`) reproduced, fixed, regression-tested (`13/13 OK`), verified via Astra's unchanged `check_evo10_review.py`, and re-proven on Ubuntu RTX 5000 Ada (`gate0_v3_balanced_rtx5000.json` + `vreg_decomp_*_rtx5000.json`). **Production 4× H200 launch and reserved Evo6 transfer remain held pending Astra's re-review.** Previous v1 evidence JSONs are preserved in `docs/evo10_evidence/`.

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

Evidence: [gate0_v3_balanced_rtx5000.json](evo10_evidence/gate0_v3_balanced_rtx5000.json) (v1/v2 baselines preserved in `gate0_v2_rtx5000.json` and `gate0_evo5_fp32_rtx5000.json`).

- **4-Host Init Parity (`zero_adapter_gates_()`):** `0.0e+00` on all 4 hosts (`host_evo5_gen27` `S=1024`, `host_evo8_7c608ee3` `S=4096`, `host_evo8_d17194ce` `S=1152`, reserved `host_evo6_middle` `S=1024`).
- **65,536-Slot 4.000 MiB Oracle Check (`4,096` distractors):** `store_bytes=4,194,304`, `ram_tail_nonzero=0`, `oracle_world_a=1.0`, `oracle_world_b=1.0`.
- **Training Stream:** Uniform 32-world `v10v2masked` stream (`first-8 share = 0.2500`, `0` skipped grads on all 7 runs).

| Host / Arm | Prec (tr/ev) | Q (ΔDis) | Legacy (ΔDis) | Know | Dir (St/Inl) | App / Cnf / MH | **3-Pair Swap BOTH (mean±std)** | Unch (Acc/Stab/Flip) | **65k 4MiB BOTH** | H2 Follow (1/2) | Mem (8 tasks: d/h/j) | OraSt | tok/s |
|---|---|---:|---:|---:|---|---|---:|---|---:|---|---|---:|---:|
| `pos_ctrl` (`19b54183`) | bf16/bf16 | 28.60% | 27.65% | 33.4% | 93.3 / 0.0 | 17.2 / 76.6 / 18.8 | **78.1% ± 5.6%** | 88.3 / 84.4 / 15.6% | **45.3%** | 50.0 / 53.1 | 0.25 / 0.0 / 0.25 | — | — |
| `host_evo5_gen27` `disabled` | fp32/fp32 | 36.37% | 47.10% | 15.5% | 2.2 / 100.0 | 4.7 / 43.8 / 3.1 | **0.0% ± 0.0%** | 7.8 / 100.0 / 0.0% | 0.0% | **0.0 / 0.0** | 19.6 / 0.4 / 19.7 | 0.0% | 27.9k |
| **`host_evo5_gen27` `learned`** | fp32/fp32 | **42.08%** (+5.71) | 46.38% (-0.72) | **39.8%** | **86.7 / 68.4** | **20.3** / **89.1** / **21.9** | **83.3% ± 0.7%** | **89.1 / 95.3 / 4.7%** | **54.7%** | 67.2 / 45.3 | 21.1 / -0.1 / 20.9 | **100.0%** | 27.9k |
| `host_evo8_7c608ee3` `disabled` | bf16/bf16 | 34.65% | 43.04% | 17.1% | 2.2 / 100.0 | 6.2 / 43.8 / 9.4 | **0.0% ± 0.0%** | 10.9 / 100.0 / 0.0% | 0.0% | **0.0 / 0.0** | 17.7 / -0.3 / 17.5 | 0.0% | 53.7k |
| **`host_evo8_7c608ee3` `learned`** | bf16/bf16 | **39.92%** (+5.27) | 42.83% (-0.21) | **38.5%** | **86.7 / 63.2** | **21.9** / **85.9** / **18.8** | **86.5% ± 1.5%** | **93.0 / 95.3 / 4.7%** | **57.8%** | 57.8 / 50.0 | 18.0 / 0.0 / 17.9 | **95.6%** | 53.1k |
| `host_evo8_d17194ce` `disabled` | bf16/bf16 | 29.37% | 35.14% | 17.8% | 2.2 / 100.0 | 10.9 / 43.8 / 7.8 | **0.0% ± 0.0%** | 10.9 / 100.0 / 0.0% | 0.0% | **0.0 / 0.0** | 6.9 / 0.6 / 7.1 | 0.0% | 244k |
| **`host_evo8_d17194ce` `learned`** | bf16/bf16 | **33.61%** (+4.24) | 33.94% (-1.20) | **37.3%** | **97.8 / 10.5** | **18.8** / **90.6** / **17.2** | **88.0% ± 1.9%** | **96.9 / 98.4 / 1.6%** | **62.5%** | 67.2 / 40.6 | 4.9 / -0.1 / 5.2 | **100.0%** | **224k** |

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

- **Unit & Regression Tests:** `13/13 OK` in `14.7s` (`tests/test_hilbert_evolution_v10.py` `6/6`, `tests/test_evo10_vector_register.py` `7/7`).
- **Astra Independent Audit Script:** `python scripts/check_evo10_review.py ../WorkInProgress/evo_v10` — all audit checks clean (`[0,0,0]` missing paired keys, `[0,0,0,0,0,0]` disabled reads, `0/45` wrong vector oracle, `1.0/1.0` dev + `0/32` hop1 failures, `0.2500` first-8 share across all 32 worlds, `0` changed round-2 restart jobs, `2` disabled transfer twins, failed-control gate blocking TEST).
- **Recommended 4× H200 Launch Sequence (ONLY after Astra's re-review clears):**
  ```bash
  cd ~/training/WorkInProgress/evo_v10
  # Recommended: run discovery first and audit transfer_manifest.json before unlocking reserved Evo6 TEST
  bash start_evo_v10.sh runs/h200_evo10_interface_v2 1800 3600 2
  bash watch_evo_v10.sh runs/h200_evo10_interface_v2 30
  ```
