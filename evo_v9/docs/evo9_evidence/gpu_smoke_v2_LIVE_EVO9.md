================================================================================
STATUS: COMPLETED
   PID=932533 (DEAD) | Phase: all_done | Wave: [####################] 12/12
   Workers: 0/0 active | Heartbeat: 0s ago | error.log: 0 entries | Restarts: 0
================================================================================

# NM Labs Evo9 — Open Evolution + 4 MiB Toy Register + 2-Pass Feedback + Switchboard (`lib=evo9`, `smoke`)
- **Run dir:** `runs/gpu_smoke_v9_v2` | **Updated (UTC):** `2026-12-21 21:56:50Z`
- **Census:** Rung 0 = `19` (`19` credible) -> Rung 1 = `11` (`11` stable) -> Rung 2 = `7` confirmed complete (`0` provisional)
- **Scoring:** `Q = 0.35R + 0.20M + 0.20A + 0.04Dir + 0.04Asc + 0.07MH + 0.06App + 0.04Cnf` | `Fitness = Q + clip(0.01*log2(v/250k), -0.04, +0.015)` | `Evo8 Legacy = (R+M+A)/3` (zero external answers!)

## Read-Only Reference Yardsticks (Zero-Register, Never Bred or Markov-Fit; Evo8 refs run on shared Evo9 token bus)
| Reference | Kind | Reg | Status | Q | Fitness | Evo8 Leg | Know | R / M / A | P / S / tok/s (useful) | b1 dec / pref ms |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| `yardstick_evo6_middle` | `v6-ref` | No | OK (1/1) | **23.49%** | 22.18% | 26.99% | 15.0% | 23.6 / 16.8 / 40.5 | 1.90M / 1024 / 101k (76k) | 1.08 / 0.47 |
| `yardstick_evo5_gen27` | `v6-ref` | No | OK (1/1) | **22.10%** | 19.34% | 25.55% | 13.2% | 23.0 / 14.8 / 38.8 | 2.38M / 1024 / 37k (28k) | 1.89 / 1.45 |
| `ref_evo8_90224e68` | `Evo9-bus` | No | OK (1/1) | **21.90%** | 22.70% | 25.31% | 11.5% | 25.6 / 14.0 / 36.2 | 1.41M / 3328 / 434k (327k) | 0.93 / 0.11 |
| `ref_evo8_d17194ce` | `Evo9-bus` | No | OK (1/1) | **20.95%** | 21.38% | 23.42% | 13.5% | 23.5 / 15.2 / 31.6 | 0.30M / 1152 / 337k (254k) | 0.46 / 0.15 |
| `ref_evo8_7c608ee3` | `Evo9-bus` | No | OK (1/1) | **20.29%** | 18.59% | 23.82% | 11.5% | 20.8 / 12.2 / 38.4 | 1.86M / 4096 / 77k (58k) | 1.23 / 0.64 |
| `yardstick_v30_rtw` | `v6-ref` | No | OK (1/1) | **19.70%** | 18.60% | 25.10% | 4.8% | 23.0 / 15.4 / 36.9 | 0.26M / 256 / 117k (88k) | 0.73 / 0.48 |

## Continuous Mixed-Source Proposal Productivity & Founder Diversity
- **Top-20 Confirmed R2 Diversity:** `eff_founder_diversity = 5.44` | `largest_family_share = 28.6%` | `unique_structures = 7/7`
| Proposal Source | R0 Tried | R0 Cred% | R1 Tested | R2 Conf | Best R1 Comb | Best R2 Q | Best R2 Fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `audit_markov` | 1 | 100% | 1 | 1 | 21.18% | **17.60%** | 14.92% |
| `audit_rand` | 1 | 100% | 1 | 1 | 18.20% | **20.67%** | 22.17% |
| `audit_shuf` | 1 | 100% | 1 | 1 | 19.45% | **20.36%** | 21.86% |
| `crossover` | 1 | 100% | 1 | 0 | 17.53% | N/A | N/A |
| `local_mut` | 1 | 100% | 1 | 1 | 22.73% | **21.86%** | 18.32% |
| `markov_broad` | 1 | 100% | 0 | 0 | N/A | N/A | N/A |
| `markov_elite` | 1 | 100% | 1 | 1 | 19.54% | **20.52%** | 19.50% |
| `markov_spec` | 1 | 100% | 0 | 0 | N/A | N/A | N/A |
| `novelty` | 1 | 100% | 0 | 0 | N/A | N/A | N/A |
| `random_soup` | 9 | 100% | 5 | 2 | 23.73% | **23.03%** | 24.53% |
| `struct_mut` | 1 | 100% | 0 | 0 | N/A | N/A | N/A |

## 3-Arm Matched Audit Scorecard (Preselected Panels — Zero Selection Bias, Late-Bloomer Safe)
| Audit Rd | Arm | R0 (Cred) | Audit R1 (n) | Audit R2 Q (ok/plan/fail) | Est GPU-s |
|---:|---|---:|---|---|---:|
| R1 | `learned_markov` | 1 (100%) | 21.18%±0.00 (1) | **17.60%±0.00** (1/1/0f) | 8.6s |
| R1 | `shuffled_ctrl` | 1 (100%) | 19.45%±0.00 (1) | **20.36%±0.00** (1/1/0f) | 1.4s |
| R1 | `random_ctrl` | 1 (100%) | 18.20%±0.00 (1) | **20.67%±0.00** (1/1/0f) | 0.3s |

### Latest 3-Tier Graph Markov (`markov_g000.json`, R0=8, R1=4, R2=2)
- **`elite_top5`**: P(reg)=51%, P(2pass)=57%, P(switch)=51% | Top: none yet
- **`broad_top25`**: P(reg)=51%, P(2pass)=56%, P(switch)=51% | Top: none yet
- **`specialist`**: P(reg)=50%, P(2pass)=51%, P(switch)=51% | Top: none yet

## Closed-Loop Anatomy & Mechanism Atlas
| Cohort / Slice | R0 Tried | Cred% | R1 Stbl | R2 Conf | Best R2 Q | Best R2 Fit | Med tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_feedforward` | 6 | 100% | 4 | 3 | **20.67%** | 22.17% | 2153k |
| `finite_delay_fir` | 9 | 100% | 4 | 1 | **23.03%** | 24.53% | 1330k |
| `single_vector_recurrent` | 1 | 100% | 1 | 1 | **17.60%** | 14.92% | 33k |
| `dual_vector_recurrent` | 1 | 100% | 0 | 0 | — | — | 85k |
| `multi_vector_recurrent` | 2 | 100% | 2 | 2 | **21.86%** | 18.32% | 27k |
| `strict_single_vector` | 1 | 100% | 1 | 1 | **17.60%** | 14.92% | 33k |
| `multi_node_closed_loop` | 3 | 100% | 2 | 2 | **21.86%** | 18.32% | 32k |
| `uses_register` | 7 | 100% | 3 | 3 | **21.86%** | 19.50% | 130k |
| `zero_register` | 12 | 100% | 8 | 4 | **23.03%** | 24.53% | 3625k |
| `has_switchboard` | 3 | 100% | 1 | 1 | **17.60%** | 14.92% | 652k |
| `has_2pass_feedback` | 4 | 100% | 2 | 2 | **20.52%** | 19.50% | 146k |

## Top 15 Confirmed Rung-2 Architectures (Complete Seed Sets — Ranked by Quality `Q`)
| # | ID | Src | Flags | Q | Fit | Evo8 Leg | Know | Swap Both/Unch/Dis | Reg Rd/Skip/LogB(MatB) | Mem d9-32 | P(Act/Tot) / S / tok/s (useful) |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `G9_finite_N3_S1024_a1ddc48d` | `random_sou` | `---` | **23.03%** | 24.53% | 25.27% | 18.0% | 0%/100%/6% | no-reg | +0.0 | 0.08/0.08M / 1024 / 4932k (3718k) |
| 2 | `G9_multi__R_N5_S1280_fca8b1d1` | `local_mut` | `R--` | **21.86%** | 18.32% | 24.78% | 13.5% | 0%/81%/6% | 100%/0%/8832(8832)B | +0.7 | 0.19/0.19M / 1280 / 21k (16k) |
| 3 | `G9_multi__R_N5_S1248_7ec43c21` | `random_sou` | `R--` | **21.36%** | 17.96% | 24.68% | 11.5% | 0%/100%/0% | 100%/0%/8832(8832)B | +0.0 | 0.19/0.19M / 1248 / 24k (18k) |
| 4 | `G9_pure_f_N10_S0_7c0e5506` | `audit_rand` | `---` | **20.67%** | 22.17% | 23.25% | 13.5% | 0%/100%/6% | no-reg | +0.0 | 0.65/0.65M / 0 / 1666k (1256k) |
| 5 | `G9_pure_f_RF_N4_S0_cfc6ce62` | `markov_eli` | `R-F` | **20.52%** | 19.50% | 22.92% | 13.5% | 0%/100%/6% | 100%/0%/8832(8832)B | +0.0 | 1.32/1.32M / 0 / 124k (93k) |
| 6 | `G9_pure_f_N3_S0_d0ecc056` | `audit_shuf` | `---` | **20.36%** | 21.86% | 22.44% | 13.5% | 0%/100%/6% | no-reg | +0.0 | 0.07/0.07M / 0 / 7028k (5299k) |
| 7 | `G9_single_FS_N4_S64_06a0e0df` | `audit_mark` | `-SF` | **17.60%** | 14.92% | 23.54% | 1.8% | 0%/100%/0% | no-reg | -2.1 | 0.09/0.12M / 64 / 39k (29k) |

### Top 3 Confirmed Rung-2 Blueprints
- **#1 `G9_finite_N3_S1024_a1ddc48d`** (`finite_delay_fir`, `Q=23.03%`, `Fit=24.53%`, `Evo8=25.27%`): `0:IN(256)@Ls 1:dot_!(256) 2:OUT(96) | D:0->1[t-3],0->2[t-4]`
- **#2 `G9_multi__R_N5_S1280_fca8b1d1`** (`multi_vector_recurrent`, `Q=21.86%`, `Fit=18.32%`, `Evo8=24.78%`): `0:IN(192) 1:dot_!(384)*@R 2:R_RD!(96)* 3:R_WR(128)* 4:OUT(128) | D:2->1[t-8],1->2[t-1],3->3[t-1],2->4[t-1]`
- **#3 `G9_multi__R_N5_S1248_7ec43c21`** (`multi_vector_recurrent`, `Q=21.36%`, `Fit=17.96%`, `Evo8=24.68%`): `0:IN(192) 1:conc!(384)*@R 2:R_RD!(96)* 3:R_WR(96)* 4:OUT(128) | D:2->1[t-8],1->2[t-1],3->3[t-1],2->4[t-1]`

## Fresh Untouched Final Confirmation TEST (`final=True`, `split=smoke`, seeds=[3601])
| ID | Slot | Flags | Status | TEST Q | TEST Fit | Evo8 Leg | Know | Swap Both/Unch/Dis | P(Act/Tot) / S / tok/s (useful) | b1 dec / pref ms |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| `ref_evo8_90224e68` | `reference` | `---` | OK (1/1) | **24.05%** | 24.82% | 27.52% | 15.2% | 0%/100%/6% | 1.41/1.41M / 3328 / 424k (319k) | 0.97 / 0.11 |
| `G9_single_FS_N4_S64_06a0e0df` | `switchboard_routed` | `-SF` | OK (1/1) | **23.47%** | 21.03% | 26.93% | 16.0% | 0%/100%/6% | 0.09/0.12M / 64 / 46k (35k) | 0.93 / 0.57 |
| `ref_evo8_7c608ee3` | `reference` | `---` | OK (1/1) | **22.52%** | 20.77% | 25.77% | 12.2% | 0%/100%/6% | 1.86/1.86M / 4096 / 74k (56k) | 1.29 / 0.66 |
| `G9_finite_N3_S1024_a1ddc48d` | `best_quality_q` | `---` | OK (1/1) | **22.30%** | 23.80% | 25.43% | 15.2% | 0%/100%/12% | 0.08/0.08M / 1024 / 4794k (3615k) | 0.29 / 0.02 |
| `yardstick_evo6_middle` | `reference` | `---` | OK (1/1) | **21.48%** | 20.16% | 23.37% | 14.3% | 0%/100%/6% | 1.90/1.90M / 1024 / 100k (75k) | 1.07 / 0.47 |
| `ref_evo8_d17194ce` | `reference` | `---` | OK (1/1) | **20.77%** | 21.16% | 23.98% | 11.8% | 0%/100%/6% | 0.30/0.30M / 1152 / 327k (247k) | 0.46 / 0.15 |
| `yardstick_evo5_gen27` | `reference` | `---` | OK (1/1) | **20.16%** | 17.42% | 22.46% | 14.3% | 0%/100%/12% | 2.38/2.38M / 1024 / 37k (28k) | 1.91 / 1.47 |
| `G9_pure_f_N10_S0_7c0e5506` | `fast_fitness` | `---` | OK (1/1) | **19.50%** | 21.00% | 24.49% | 6.0% | 0%/100%/6% | 0.65/0.65M / 0 / 1529k (1153k) | 0.71 / 0.05 |
| `G9_multi__R_N5_S1248_7ec43c21` | `register_using` | `R--` | OK (1/1) | **19.15%** | 16.21% | 23.93% | 5.5% | 0%/100%/0% | 0.19/0.19M / 1248 / 32k (24k) | 1.41 / 0.96 |
| `yardstick_v30_rtw` | `reference` | `---` | OK (1/1) | **18.97%** | 17.87% | 24.63% | 3.5% | 0%/100%/12% | 0.26/0.26M / 256 / 117k (88k) | 0.75 / 0.48 |
| `G9_pure_f_N3_S0_d0ecc056` | `zero_register` | `---` | OK (1/1) | **18.39%** | 19.89% | 22.68% | 6.0% | 0%/100%/6% | 0.07/0.07M / 0 / 7050k (5315k) | 0.19 / 0.01 |
| `G9_pure_f_RF_N4_S0_cfc6ce62` | `two_pass_feedback` | `R-F` | OK (1/1) | **18.37%** | 17.33% | 22.45% | 6.0% | 0%/100%/6% | 1.32/1.32M / 0 / 122k (92k) | 1.16 / 0.18 |

