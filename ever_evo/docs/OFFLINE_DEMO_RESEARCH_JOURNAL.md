# NM Labs Ever_Evo -- Research Journal (OFFLINE PLUMBING CHECK (CPU BOUNDED DEMO))

- **Journal Mode:** `offline_demo` | **Updated (UTC):** `2026-12-22 19:43:12Z` | **DB:** `ever_evo_offline_demo.sqlite`
- **Queue Status:** `{'completed': 8, 'total': 8}` | **Control Flags:** `paused=False`, `drain=False`
- **Experiment Counts (Measured Dev Only, Holdouts & Fixtures Excluded):** `{'ever_evo_r2': 8, 'evo8_r0': 500, 'evo8_r1': 200, 'evo8_r2': 890, 'total': 1598}`

## 1. Archive Imports & Identity Reconciliation
- `evo8` (`import_evo8_evo8_astra_21343e9d`): Reconciled 25380 raw census rows (R0=18768, R1=5722, R2=890); 413/445 unique R2 arch IDs have stable results on BOTH dev seeds [2201, 2202] (32 incomplete/failed preserved for reliability analysis). 26 final_test holdout files strictly sealed and excluded.

## 2. Executable Neural Blueprint Library (Measured)
| Blueprint ID | Ver | Kind | Status | Canon Hash | Name | Approximation |
|---|---:|---|---|---|---|---|
| `bp_adapter_evo10_assoc_reader_v1` | v1 | `adapter` | **experimental** | `0d5876f487` | Evo10 Associative BSP Reader + Recurrent State Feedback | internal_graph_form: implements causal hidden+pub_bus associativ |
| `bp_backend_evo10_vreg_v1` | v1 | `backend` | **experimental** | `ddf192826f` | Experimental Grouped Vector-to-Register Backend (vreg_v1) | separate_experimental_backend: uses Evo10 vector-table codec (`e |
| `bp_cell_gru_v1` | v1 | `cell` | **established** | `303cce6013` | Standard GRU Recurrent Cell | exact_primitive_decomposition |
| `bp_cell_hilbert_delta_evo5_v1` | v1 | `cell` | **established** | `9c9be27ef3` | Evo5 Gen27 HilbertDelta Einstein-Delta Cell | single_bank_composable_extraction: preserves Gen27's error-drive |
| `bp_mined_motif_2n_5d7fb4c311e2` | v1 | `subgraph` | **dormant** | `c55d48fa13` | Mined abs+min Motif (c311e2) | mined_connected_motif:MOTIF_2N_5d7fb4c311e2 |
| `bp_mined_motif_2n_9f62ab01c59d` | v1 | `subgraph` | **dormant** | `3b4cdea4f5` | Mined gated_add+rmsnorm Motif (01c59d) | mined_connected_motif:MOTIF_2N_9f62ab01c59d |
| `bp_subgraph_evo8_gated_bilinear_v1` | v1 | `subgraph` | **observed** | `ffad36a2d3` | Evo8 Gated-Add + Lag-1 Bilinear Temporal Comparator | exact_subgraph_from_evo8_7c608ee3_nodes_1_2 |
| `bp_subgraph_evo8_minmax_branch_v1` | v1 | `subgraph` | **observed** | `1f3b0362bf` | Evo8 Multi-Lag Min/Max Envelope Branch | exact_3node_delay_envelope_from_markov_donor_86ed1ec5 |

## 3. Immutable Library Revisions
- rev #1: `bp_cell_gru_v1` v1 `none -> established` (key=`seed_init:bp_cell_gru_v1:v1`, sha=`926002af5d`, reason=initial_nm_labs_seed_library)
- rev #2: `bp_cell_hilbert_delta_evo5_v1` v1 `none -> established` (key=`seed_init:bp_cell_hilbert_delta_evo5_v1:v1`, sha=`ff5f563b40`, reason=initial_nm_labs_seed_library)
- rev #3: `bp_subgraph_evo8_gated_bilinear_v1` v1 `none -> observed` (key=`seed_init:bp_subgraph_evo8_gated_bilinear_v1:v1`, sha=`3fd2120278`, reason=initial_nm_labs_seed_library)
- rev #4: `bp_subgraph_evo8_minmax_branch_v1` v1 `none -> observed` (key=`seed_init:bp_subgraph_evo8_minmax_branch_v1:v1`, sha=`eb848413a6`, reason=initial_nm_labs_seed_library)
- rev #5: `bp_adapter_evo10_assoc_reader_v1` v1 `none -> experimental` (key=`seed_init:bp_adapter_evo10_assoc_reader_v1:v1`, sha=`9dc0fdc699`, reason=initial_nm_labs_seed_library)
- rev #6: `bp_backend_evo10_vreg_v1` v1 `none -> experimental` (key=`seed_init:bp_backend_evo10_vreg_v1:v1`, sha=`c7c89ac915`, reason=initial_nm_labs_seed_library)
- rev #7: `bp_mined_motif_2n_5d7fb4c311e2` v1 `none -> experimental` (key=`register_exp:cycle_001:c55d48fa1351`, sha=`6d9984939a`, reason=Accepted for matched trial in cycle_001)
- rev #8: `bp_mined_motif_2n_5d7fb4c311e2` v1 `experimental -> dormant` (key=`cycle_decision:cycle_001:bp_mined_motif_2n_5d7fb4c311e2:v1`, sha=`b3422390da`, reason=cycle_001 matched comparison verdict=negative_or_inconclusive)
- rev #9: `bp_mined_motif_2n_9f62ab01c59d` v1 `none -> experimental` (key=`register_exp:cycle_002:3b4cdea4f549`, sha=`30c7b50142`, reason=Accepted for matched trial in cycle_002)
- rev #10: `bp_mined_motif_2n_9f62ab01c59d` v1 `experimental -> dormant` (key=`cycle_decision:cycle_002:bp_mined_motif_2n_9f62ab01c59d:v1`, sha=`7f70c4842d`, reason=cycle_002 matched comparison verdict=negative_or_inconclusive)

## 4. Budget Ledger (GPU-Seconds, Controls & Retries Charged)
| Bucket | Charges | Reserved (s) | Actual (s) | Committed (s) |
|---|---:|---:|---:|---:|
| `ai_trial` | 8 | 40.00 | 438.57 | 438.57 |

## 5. Complete Research Cycles & Evidence Trails
### `cycle_001` (`status=completed`, model=`scripted_neural_mechanic_v1`, prompt=`neural_mechanic_v1`)
- **Evidence Snapshot SHA-256:** `9adfe13bfcbb8f86`
- **Proposal:** `Mined abs+min Motif (c311e2)` (action=`propose_blueprint`)
- **Cited Source IDs:** `['evo8:G8_multi_v_N15_E33_S4096_ffeca2a8:r2:s2201', 'evo8:G8_multi_v_N15_E33_S4096_ffeca2a8:r2:s2202', 'evo8:G8_multi_v_N15_E33_S4096_59d7c1d2:r2:s2201', 'evo8:G8_multi_v_N15_E33_S4096_59d7c1d2:r2:s2202', 'evo8:G8_multi_v_N14_E32_S4096_252a4327:r2:s2201']`
- **Hypothesis:** Recurring connected motif MOTIF_2N_5d7fb4c311e2 (n0:abs[tanh_clamp] | n1:min :: n0->n1(d=2,p=0,linear), n1->n1(d=1,p=0,scale)) shows dOvr=+0.1376+/-0.0054 across 10 confirmed dev archs (1 independent founder families).
- **Competing Explanation:** Shared ancestry: 100% of carriers (10 archs) trace to 1 independent founder family(s); a single-family discovery warrants a transplant experiment into an unrelated host.; Capacity/compute confound: carriers have 4.45x median params, 2.37x median state floats, and 0.31x median tok/s vs matched non-carriers.
- **Fresh-Context Critic Verdict:** `approve` | Confounders: `['shared_ancestry_inflation', 'sparse_support', 'size_or_compute_confound']`
- **Graph Diff:** host=`seed_gru_internal_reg` (6N/8E) -> cand=`seed_gru_internal_reg+ins(bp_mined_motif_2n_5d7fb4c311e2)` (+1N/+2E, hash=`4f4c4a4299a1`) vs matched ctrl=`gru_internal_reg_matched_ctrl_2N` (7N/10E)
- **Outcome & Decision:** verdict=`negative_or_inconclusive`, blueprint_status=`dormant`, lib_rev_applied=`True`
  - Host `gru_internal_reg`: paired dQ=`+0.01% +/- 0.51%`, dLegacy=`+0.27%`, dSwapBOTH=`+0.00%`, flip=`0.0%`

### `cycle_002` (`status=completed`, model=`scripted_neural_mechanic_v1`, prompt=`neural_mechanic_v1`)
- **Evidence Snapshot SHA-256:** `ab9dce5f54fec2e3`
- **Proposal:** `Mined gated_add+rmsnorm Motif (01c59d)` (action=`propose_blueprint`)
- **Cited Source IDs:** `['evo8:G8_multi_v_N15_E33_S4096_ffeca2a8:r2:s2201', 'evo8:G8_multi_v_N15_E33_S4096_ffeca2a8:r2:s2202', 'evo8:G8_multi_v_N15_E33_S4096_59d7c1d2:r2:s2201', 'evo8:G8_multi_v_N15_E33_S4096_59d7c1d2:r2:s2202', 'evo8:G8_multi_v_N14_E32_S4096_252a4327:r2:s2201']`
- **Hypothesis:** Recurring connected motif MOTIF_2N_9f62ab01c59d (n0:gated_add | n1:rmsnorm :: n0->n0(d=1,p=1,direct), n0->n1(d=0,p=0,direct)) shows dOvr=+0.1376+/-0.0054 across 10 confirmed dev archs (1 independent founder families). Following up after prior hypothesis 'Mined abs+min Motif (c311e2)' ended dormant; testing an independent motif on unrelated host 'hilbert_internal_reg'.
- **Competing Explanation:** Shared ancestry: 100% of carriers (10 archs) trace to 1 independent founder family(s); a single-family discovery warrants a transplant experiment into an unrelated host.; Capacity/compute confound: carriers have 4.45x median params, 2.37x median state floats, and 0.31x median tok/s vs matched non-carriers.
- **Fresh-Context Critic Verdict:** `approve` | Confounders: `['shared_ancestry_inflation', 'sparse_support', 'size_or_compute_confound']`
- **Graph Diff:** host=`seed_hilbert_internal_reg` (6N/8E) -> cand=`seed_hilbert_internal_reg+ins(bp_mined_motif_2n_9f62ab01c59d)` (+1N/+2E, hash=`4e6941df120c`) vs matched ctrl=`hilbert_internal_reg_matched_ctrl_2N` (7N/10E)
- **Outcome & Decision:** verdict=`negative_or_inconclusive`, blueprint_status=`dormant`, lib_rev_applied=`True`
  - Host `hilbert_internal_reg`: paired dQ=`-1.58% +/- 0.16%`, dLegacy=`-2.40%`, dSwapBOTH=`+0.00%`, flip=`43.8%`

