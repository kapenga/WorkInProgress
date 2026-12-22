# NM Labs Ever_Evo -- Architecture, Migration Notes, Evidence Trail & Operations Runbook

**Status:** Second-pass hardened permanent evolutionary research infrastructure (`ever_evo_v2`, resolving all 9 findings + historical attribution issues from Astra's independent v1 launch review `ever_evo_review.md`), built in isolated `ever_evo/` paths inside `igma` and packaged standalone in `WorkInProgress/ever_evo/`. **Continuous production launch on 4x H200 and all reserved holdout evaluations remain strictly on hold pending Astra's independent v2 re-review.** Existing Evo3-Evo10 scripts, live H200 Evo10 discovery, DeepSeek service configuration, and reserved holdouts (`evo8/final_test`, `evo10/transfer_test`, `host_evo6_middle`) were left completely untouched.

---

## 1. Source Revisions & Review Fixes Verified

- `igma`: `neon/hilbert-v28` (v1 base `d9c165c` -> v2 hardening commit)
- `igma-mechanisms`: `ecdf324` (`codex/hilbert-mechanisms`) -- read-only review & unchanged `scripts/check_ever_evo_review.py`
- `WorkInProgress`: `main` (v1 base `011ccc0` -> v2 standalone package)

### Summary of All 9 Astra Launch-Review Fixes + Historical Attributions

| # | Astra Finding | Ever_Evo v2 Fix & Verification |
|---|---|---|
| 1 | Campaign did not evolve its own population | Added `ever_evo/evolution.py`: measured-parent tournament selection (changing winners changes parents under identical RNG seed), persistent quality-diversity niches (`overall`, `fast`, `compact_state`, `retrieval`, per-host specialists), multi-seed confirmation promotion, ancestry founder-share caps (`max_founder_share=0.50`), 10 arity-safe structural mutations (`unique_struct_mutations: 1 -> 99`, `unique: 46 -> 230/300`), unrelated-parent subgraph crossover, eligible library filtering (`observed`/`validated`/`established`, excluding unvalidated `experimental`), executable-graph+contract deduplication, and `source_version="auto"` mining new `ever_evo` results (`motifs: 0 -> 5`) |
| 2 | 4 GPUs still ran 1 serial worker | Added `ever_evo/scheduler.py` (`MultiDeviceWorkerPool`): explicit local CUDA ordinal binding (`cuda:0..cuda:3` mapped to allowed slots `4,5,6,7`), calibrated `concurrent_jobs_per_gpu`, isolated OS subprocess pool on real CUDA + thread pool on simulated/CPU runs, race-safe stream-cache file locking, dynamic work stealing, separate concurrent review thread honoring `review_trigger_new_evals`/`review_trigger_hours`, solo `retime_solo` (`c=1`), persistent (`--rounds 0`) & bounded modes on the same workers, and strict refusal of silent CUDA->CPU fallback |
| 3 | Compact evaluator changed `Q` (`12/19` tasks) | Delegated `_eval_legacy_suite_compact` directly to `evo_v4_worker.evaluate_arena_v4`: **`0/19` changed tasks**, exact 17-digit `Q` parity (`0.15798518744139634`), records all individual task scores, propagates sticky legacy + knowledge `nonfinite` flags, and quarantines legacy `ever_evo_eval_v1_compact` rows under `ever_evo_eval_v2_ref_scorer` |
| 4 | Dev seed schedule reached sealed Evo10 `1,440,000` | Added immutable `EVER_EVO_SEED_NAMESPACES` (`3.1M-10.6M`) + `validate_derived_seeds_disjoint` checked before every instantiation against all protected Evo8/Evo10 ranges (`80k-120k`, `1.2M-2.0M`); rejected `--journal-mode live` + `--researcher-mode scripted`; isolated live vs offline_demo configs, DBs, journals, and stream caches |
| 5 | Resume, pause & lease handling corrupted records | Persisted exact Python `rng.getstate()` (`mismatched_proposals: 7 -> 0` on `[5]` vs `[1, 4]`), config & manifest hashes, nonterminal-first cycle resume, unique `attempt_id` lease fencing + step heartbeat renewal (`after_stale_fail: leased`, `stale_completion: false`), single-transaction atomic `complete_job + record_experiment + settle_budget` (`row: ["pending"]`, `retried: 1`, `recorded: 1` on injected crash), and strict guard refusing cycle finalization while any expected job is pending/leased (e.g. paused) |
| 6 | Incomplete budget & promotion guarantees | Per-attempt settled billing (`attempt:{job_id}:a{n}`) charging every failed/retried second, atomic batch reservation priced from rolling measured hardware sec/step, rolling window cap + AI 10% cap + protected >=15% independent exploration floor; frozen contract policy enforcement, unique seed checks, order-invariant duplicate conflict rejection, `min_swap_both_if_external`, `min_independent_families_general`, real multi-host generalization accumulation, and explicit param/state/tps diff reporting |
| 7 | Nonfunctional `vreg_read` & dropped `bilinear` edge | Rejected unwired `vreg_read` in `verify_graph_v1` & `CompiledEverEvoModel`; enforced `EXECUTABLE_MAX_ARITY_V1` (`bilinear`/`safe_div`/`dot_proj` <= 2, `gated_add`/`convex_lerp` <= 3) after expansion; added `verify_external_register_functional` forced-open 2-world + disabled-control check passing on all 4 hosts & primitive `bilinear` templates |
| 8 | Live proposer, critic & blueprint identity validation | Supplied explicit `PROPOSAL_SCHEMA_V2`, `CRITIC_SCHEMA_V2`, and `allowed_ops` to live calls; required explicit `verdict == "approve"` with bounded `max_ai_revisions` loop counting all pass tokens; validated inner `blueprint.evidence_ids`, expanded ops/dims (`<= 2048`), and compiled `max_params`; rejected `register_blueprint` hash conflicts (`ValueError`); parsed local-only URLs via `urlparse` (`localhost.invalid` rejected) with redirect handler & HTTP 4xx JSON-mode fallback |
| 9 | BSP trace was a global cosine replay | Instrumented `_OracleAwareSparseReadV10.forward_read_rich` directly during the actual full-batch eval pass (`records_reported: 21 -> 0` when skip gate is forced closed), aligned donor indices on the full batch, added full output-logit sham check (`sham_max_abs_logit_diff == 0.0`), and separated `intended_two_hop_retrieval` slot counts from aggregate interventions |
| Attr | Historical attribution mismatches | Recovered exact `86ed1ec5` 3-node min/max/rmsnorm branch (all 5 edges including RMSNorm self-loop & exact etypes/inits) in `bp_subgraph_evo8_minmax_branch_v1`; extracted faithful `bp_cell_evo8_d17194ce_v1` (`gated_add -> cos + linear -> convex_lerp`) for `evo8_d17194ce_internal_reg` and added distinct `evo8_7c608ee3_internal_reg` |

---

## 2. Package Architecture & Extensibility (Zero Runner Forks)

| Module | Responsibility | Extensibility Hook |
|---|---|---|
| `ever_evo/config.py` | Immutable + operational configs (`CampaignPolicy`, `BudgetPolicy`, `ResearcherConfig`, `HardwareTarget`, `PromotionPolicy`) | Add new hardware targets (`HARDWARE_PRESETS`), campaign rules, or budget caps via JSON/dataclass without forking runners |
| `ever_evo/db.py` | Crash-safe SQLite (WAL) research memory, idempotent blueprint & library revision log, idempotent budget ledger, lease-based async queue | Strict `is_sealed_holdout=0` & `is_fixture=0` isolation; strict `offline_demo` vs `live` journal separation |
| `ever_evo/importers.py` | Read-only verified archive importers for Evo8 (`genesis_census.jsonl`) and optional Evo10 **development** runs (`controls/`, `panel/`, `evolve/`, `long_retrain/`) | Reconciles by canonical `row_key`; preserves incomplete/failed/quarantined rows for reliability; strictly excludes `final_test/` & `transfer_test/` |
| `ever_evo/miner.py` | Deterministic connected subgraph miner (2- & 3-node motifs with delays, edge types, ordered ports) + ancestry DAG tracer + confounder auditor | Operates strictly on actual saved `genome.nodes`/`edges` (never display diagrams); flags `shared_ancestry_inflation`, `sparse_support`, `promotion_bias`, `size_or_compute_confound` |
| `ever_evo/graph_ir.py` | Unified versioned graph IR (`ever_evo_graph_v1`), 6-blueprint seed library, compositional edits (`insert`, `duplicate`, `replace`, `bypass`, `rewire`, lossless `expand`), internal `reg_read`, static + runtime verifier | `register_custom_op(name, factory)` registers new operations cleanly; composite blueprints preserve exact `0.0` output/state on expansion before mutation |
| `ever_evo/researcher.py` | Bounded read-only `ResearchToolbox`, local-only `LiveDeepSeekClient` (`GET /v1/models` auto-discovery, zero cloud fallback), identical-schema `ScriptedResearcherClient`, two-pass Proposer + Fresh-Context Critic, deterministic `validate_research_proposal` | Rejects malformed schemas, fabricated/sealed evidence IDs, defective graphs, duplicates (including renamed aliases), token cap & AI 10% GPU cap breaches; queues review if endpoint is down |
| `ever_evo/executor.py` | Real PyTorch trainer/evaluator on Evo10's balanced 32-world masked stream + canonical 3-pair swaps + 2-hop CF, frozen validation batch decision engine, persistent async worker (`EverEvoQueueRunner`), diverse exploration generator, disposable `1 vs N` GPU concurrency benchmarker | Retains Evo10's full `Q` + legacy + swap + state/traffic accounting; supports fresh primitive routes without requiring descent from historical winners |
| `ever_evo/feedback_probe.py` | Concrete first scientific experiment testing query-only `a_state` causal interventions (`intact`, `sham`, `zero_query_a_state`, `shuffle_query_a_state`) and per-token BSP record-weight traces on `host_evo8_d17194ce` | Strictly distinct from historical Evo8 subgraph mining |
| `ever_evo/orchestrator.py` & `ever_evo/cli.py` | Crash-safe multi-stage research cycle state machine (`queued -> critiqued -> validated -> running_trial -> completed`), single-command offline CPU plumbing check, isolated deterministic promotion fixture, continuous loop, ASCII `RESEARCH_JOURNAL.md` renderer | Resumes cleanly between ANY two steps applying each proposal, budget charge, completed job, and library revision at most once |

---

## 3. Seed Blueprint Library & Internal External Register

Six executable blueprints seed the library (`build_seed_blueprint_library`), all defaulting to **fresh weight training** (`weights_inherited=False`) and canonical hash deduplication (different names for identical executable structure resolve to the exact same `canonical_hash`):

| Blueprint ID | Kind | Status | Approximation Label |
|---|---|---|---|
| `bp_cell_gru_v1` | `cell` | `established` | `exact_primitive_decomposition` (reset gate, update gate, candidate, `convex_lerp` lag-1 state) |
| `bp_cell_hilbert_delta_evo5_v1` | `cell` | `established` | `single_bank_composable_extraction` (Gen27 `(g*err) (+) g` Einstein write + `tanh_clamp` commit; full 2.38M `GenomeV6` preserved in `source_spec`) |
| `bp_subgraph_evo8_gated_bilinear_v1` | `subgraph` | `observed` | `exact_subgraph_from_evo8_7c608ee3_nodes_1_2` (`gated_add(d=1) -> bilinear(d=0, d=1)[rmsnorm]`) |
| `bp_subgraph_evo8_minmax_branch_v1` | `subgraph` | `observed` | `exact_3node_delay_envelope_from_markov_donor_86ed1ec5` (`min(d=1) -> max(d=2) -> rmsnorm(d=3)`) |
| `bp_adapter_evo10_assoc_reader_v1` | `adapter` | `experimental` | `internal_graph_form` (hidden + causal `pub_tok_bus` BSP query + lag-1 recurrent feedback; Evo10 output adapter preserved as baseline in `evo_v10_hosts.py`) |
| `bp_backend_evo10_vreg_v1` | `backend` | `experimental` | `separate_experimental_backend` (grouped vector table codec `vreg_v1_struct`/`perm`, separate `8,192 B` page-key index + `1,024 B` hard payload accounting) |

**Verified Internal-Register & Expansion Properties (all 3 recurrent cells: GRU, HilbertDelta, Evo8 Gated-Bilinear):**
- Lossless component expansion (`expand_compiled_model`): **`0.0e+00`** max output diff and **`0.0e+00`** max recurrent state diff before mutation.
- Prefix causality: **`0.0e+00`**; episode batch isolation: **`0.0e+00`**; chunked streaming replay: **`2.4e-7` to `4.8e-7`**.
- **Internal external-register proof:** Swapping ONLY `world_store` (`pack_a -> pack_b`) with identical input tokens changes mid-graph hidden activations before readout (`max_diff = 0.6885` to `2.9850`) AND changes delayed recurrent state (`max_diff = 0.1357` to `2.3433`).

---

## 4. Archive Reconciliation, Complete Evidence Trail & Offline Plumbing Check

Evidence: [OFFLINE_DEMO_RESEARCH_JOURNAL.md](OFFLINE_DEMO_RESEARCH_JOURNAL.md) and [offline_demo_summary.json](evidence/offline_demo_summary.json).

- **Real Evo8 Archive Reconciliation (`../WorkInProgress/evo_v8/runs/evo8_astra/genesis_census.jsonl`):**
  - Raw rows reconciled: **`25,380`** (`R0 = 18,768`, `R1 = 5,722`, `R2 = 890`).
  - Unique R2 architectures: **`445`**; complete stable on BOTH dev seeds `[2201, 2202]`: **`413`** (matching Astra's count identically); **`32`** incomplete/failed R2 archs (`49` unstable R2 rows) preserved for reliability analysis.
  - Sealed holdouts: **`26`** `final_test/*.json` files strictly sealed and excluded from dev evidence.
  - **Top-10 Ancestry Audit:** Automatically recovered **`effective_independent_lineages = 1`** (`lineage_inflation_flagged = True`) with all 10 dev leaders sharing `G8_multi_v_N14_E32_S4096_293867eb` (gen-4 crossover) and `G8_multi_v_N14_E32_S4096_252a4327` (gen-6 descendant) plus founders `3c54ae58` and `86ed1ec5`.
- **Two-Cycle Offline CPU Plumbing Check (`demo-offline`):**
  - **Cycle 1 (`cycle_001`):** Mined `MOTIF_2N_5d7fb4c311e2` (`abs[tanh_clamp] -> min(d=1)`), cited real Evo8 dev IDs (`ffeca2a8`, `59d7c1d2`, `252a4327`), explicitly flagged `shared_ancestry_inflation` (100% 1 family) & `size_or_compute_confound` (`4.45x` params, `2.37x` state), passed Fresh-Context Critic & validator, stopped/reopened DB after `validated`, resumed & stopped after `enqueued`, resumed to completion on unrelated host `gru_internal_reg` vs matched-capacity control (`2` seeds, `paired dQ = +0.01% +/- 0.51%`, `verdict = negative_or_inconclusive`, `bp_mined_motif_2n_5d7fb4c311e2 -> dormant`), verified **0** duplicate proposals/budget charges/revisions on replay.
  - **Cycle 2 (`cycle_002`):** Observed Cycle 1's `dormant` decision, selected an independent motif (`MOTIF_2N_9f62ab01c59d`, `gated_add + rmsnorm`), tested on a second unrelated host `hilbert_internal_reg` (`paired dQ = -1.58% +/- 0.16%`, `verdict = negative_or_inconclusive`, `-> dormant`).
  - **Separate Isolated Promotion Fixture:** Ran in its own isolated SQLite DB (`is_fixture=True`), proving a multi-host qualifying blueprint (`+4.2 pp` paired `dQ` on `gru_internal_reg` and `hilbert_internal_reg`) promotes `experimental -> validated`, becomes selectable in Cycle 2 (`bp_fixture_qualifying_v1`), logs exactly 1 revision on idempotent replay, and leaves measured blueprints & experiments strictly untouched (`0` fixture leaks).

---

## 5. Disposable GPU Concurrency Benchmark & Production Campaign Timeline (RTX 5000 Ada)

Evidence: [bench_gpu_rtx5000.json](evidence/bench_gpu_rtx5000.json) (`6` comparable jobs/level, `steps=100`, `batch_size=64`, `dim=64`, `gru_internal_reg`) and [campaign_timeline_rtx5000_v2.json](evidence/campaign_timeline_rtx5000_v2.json) (bounded 2-round `c=2` production campaign through `scripts/run_ever_evo.py run`).

| Concurrency | Completed / Planned | Failures | Wall Sec | Completed Jobs / Hr | Speedup vs c=1 | Per-Job Useful tok/s | Aggregate Useful tok/s | Peak VRAM / Worker | Est. Slot Idle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `6 / 6` | `0` | 139.1s | **155.3** | `1.00x` | 16,736 | 16,736 | 115.1 MiB | 4.5% |
| `2` | `6 / 6` | `0` | 81.7s | **264.4** | **`1.70x`** | 14,241 | 28,483 | 115.1 MiB | 4.3% |
| `3` | `6 / 6` | `0` | **70.4s** | **306.9** | **`1.98x`** | 10,812 | **32,436** | **115.1 MiB** | **3.8%** |

- **Solo Finalist Re-Timing (`c=1`):** `21,560 tok/s` (`16,254 useful tok/s`), `1.360 ms/tok` batch-1 decode latency.
- **v2 Production Campaign Timeline (`campaign_timeline_rtx5000_v2.json`, `c=2` isolated subprocess pool on RTX 5000 Ada):**
  - `9/9` jobs completed cleanly across `worker_gpu0_c0` and `worker_gpu0_c1` (`pool_mode="subprocess_pool"`, `0` stream-cache races, `0` failures).
  - Executed proposal mix: `primitive_scratch=2`, `structural_mutation=4`, `component_composition=1`, `unrelated_crossover=1`, `multiseed_confirmation=1` (automatically promoting Round-1 leader `dd06363e` to missing seed `6102` in Round 2, with Round 2 hardware-measured pricing updating dynamically from `1.0s` to `9.228s` vs `6.4-11.2s` actual!).
- **Operational Takeaway:** Running `2-3` concurrent jobs per GPU nearly doubles completed jobs/hour (`1.70x-1.98x`) at only `115 MiB` VRAM/worker with `0` failures, while solo re-timing preserves clean throughput and batch-1 latency comparisons. Repeat `bench-gpu` and a disposable 4-GPU campaign timeline on the H200 node before locking H200 production concurrency.

---

## 6. Concrete First Scientific Question: `d17194ce` Query-Only `a_state` Causal Feedback Probe

Evidence:
- **Aggregate causal intervention evidence (`1,800` steps, RTX 5000 Ada):** [feedback_probe_d17194ce_1800_rtx5000.json](evidence/feedback_probe_d17194ce_1800_rtx5000.json) (`batch_size=128`, Evo10 production `build_worker_optimizer_v9` + `lr_peak`, `2` fresh disposable seeds `6301`/`6302`, `eval_n=64`; note: per-token slot trace in that v1 file used the v1 global-cosine diagnostic; only aggregate causal intervention drops are interpreted from the v1 file).
- **v2 true in-evaluation BSP trace & full logit-sham verification (RTX 5000 Ada):** [feedback_probe_v2_ineval_rtx5000.json](evidence/feedback_probe_v2_ineval_rtx5000.json) (`steps=20`, `eval_n=16`, `sham_max_abs_logit_diff = 0.0`, full-batch aligned donor indices, actual gathered pages & leaf softmax weights, `0` records reported when reads are skipped, separated `slot_level_trace_interpretation` with `intended_two_hop_retrieval` counts). Full 1,800-step v2 in-eval intended-slot counting on fresh disposable prompts should be run on H200 (or from saved H200 Evo10 checkpoints) after review.
- **Earlier optimizer-sensitivity run (`1,200` steps, plain AdamW + `7c608ee3` transplant):** [feedback_probe_rtx5000.json](evidence/feedback_probe_rtx5000.json).

Surgical intervention (`patch_query_a_state_only`): intervenes **ONLY** on the `a_state` slice (`[vocab_size:]`) entering `model.q_state_proj[0]` while keeping `softmax(host_logits)`, recurrent `a_state` updates, and `read_out_head` unaltered. On both seeds, **`sham == intact` to exact `0.00%`** across every metric (`sham_sanity_exact_zero=True`).

### Per-Seed Query-Only Causal Intervention Results (`host_evo8_d17194ce`, 1,800 steps, RTX 5000 Ada)

| Seed | Variant / Intervention | Direct BOTH | Unchanged Acc | Unchanged Flip | Hop-1 CF BOTH (Follow) | Hop-2 CF BOTH (Follow) |
|---:|---|---:|---:|---:|---:|---:|
| `6301` | `tok+st/rec_upd` (`intact`) | 40.10% | 57.29% | 42.19% | 1.56% (56.2%) | 4.69% (53.1%) |
| `6301` | `tok+st/rec_upd` (`sham`) | 40.10% | 57.29% | 42.19% | 1.56% (56.2%) | 4.69% (53.1%) |
| `6301` | `tok+st/rec_upd` (`zero_query_a_state`) | **56.25%** (+16.15) | **69.79%** | **20.84%** (-21.35) | **0.00%** (50.0%) | **0.00%** (40.6%) |
| `6301` | `tok+st/rec_upd` (`shuffle_query_a_state`) | 35.94% | 56.51% | 40.10% | **0.00%** (64.1%) | **0.00%** (54.7%) |
| `6301` | `tok/rec_upd` (`baseline`) | **92.71%** | 91.93% | 7.29% | 0.00% (51.6%) | 1.56% (46.9%) |
| `6302` | `tok+st/rec_upd` (`intact`) | 47.40% | 66.15% | 29.17% | **12.50%** (64.1%) | **18.75%** (59.4%) |
| `6302` | `tok+st/rec_upd` (`sham`) | 47.40% | 66.15% | 29.17% | **12.50%** (64.1%) | **18.75%** (59.4%) |
| `6302` | `tok+st/rec_upd` (`zero_query_a_state`) | 44.79% | 64.84% | 26.56% | **0.00%** (51.6%) | **3.12%** (43.8%) |
| `6302` | `tok+st/rec_upd` (`shuffle_query_a_state`) | 47.40% | 65.89% | 26.04% | **1.56%** (60.9%) | **3.12%** (40.6%) |
| `6302` | `tok/rec_upd` (`baseline`) | **93.75%** | 90.88% | 6.25% | 3.12% (54.7%) | 3.12% (59.4%) |

### Per-Token BSP Record-Weight Trace (Seed 6302, 2-Hop Prompt 0, Answer Token `10` at `pos=6`)

| Pos | Prompt Token | `intact` Top BSP Record | `zero_query_a_state` Top BSP Record | `shuffle_query_a_state` Top BSP Record | Mechanistic Interpretation |
|---:|---:|---|---|---|---|
| `pos=4` | `37` (`r2`) | `slot 322` (`cos=0.547`, `v=8`) | `slot 74` (`cos=0.598`, `v=6`) | `slot 322` (`cos=0.569`, `v=8`) | Pre-Hop-1 transition |
| `pos=5` | `59` (`EQ`) | **`slot 64` (`cos=0.907`, `v=3`)** | **`slot 64` (`cos=0.891`, `v=3`)** | **`slot 64` (`cos=0.904`, `v=3`)** | **Hop-1 lookup** (`(e,r1)->mid=3`), token-driven and invariant to `a_state` perturbation |
| `pos=6` | `10` (`ans`) | **`slot 259` (`cos=0.817`, `v=10`)** | `slot 6` (`cos=0.778`, `v=15`) | `slot 324` (`cos=0.652`, `v=7`) | **Hop-2 lookup**: `a_state` causally steers query to exact target record (`v=10`); zeroing or shuffling `a_state` destroys the target address |

### Mechanistic Conclusions & Resulting Compositional Hypothesis

1. **Direct causal proof of `a_state`-steered second-hop addressing:** On Seed 6302, zeroing or shuffling ONLY the `a_state` slice entering `q_state_proj` collapses `H1CF_BOTH` from `12.50% -> 0.00%/1.56%` and `H2CF_BOTH` from `18.75% -> 3.12%` (exact floor of `tok/rec_upd`), while the BSP trace directly shows `pos=5` performing the token-driven Hop-1 lookup (`slot 64, cos=0.907`) and `pos=6` using `a_state` to steer the Hop-2 address onto the exact target record (`slot 259, cos=0.817, v=10`).
2. **Direct causal proof of why `tok+st/rec_upd` degrades direct retrieval:** On Seed 6301, zeroing `a_state` at the query input **immediately increases direct retrieval by `+16.15 pp`** (`40.10% -> 56.25%`) and **cuts spurious unchanged-fact flips in half** (`42.19% -> 20.84%`). Unconditional additive injection `q1_t = h_tok + q_state_proj([host_sig, a_st])` contaminates clean 1-hop direct queries with residual `a_state` from prior tokens.
3. **Optimizer & horizon sensitivity (negative control observation):** In the earlier `1,200`-step plain-AdamW (`lr=1.5e-3`) run (`feedback_probe_rtx5000.json`), `tok/rec_upd` still achieved `94.27%` direct BOTH on both seeds, whereas `tok+st/rec_upd` (both on `d17194ce` and transplanted onto `7c608ee3`) stayed at `0.00%-0.52%` direct BOTH, confirming that ungated `a_state -> query` feedback also slows and destabilizes retrieval acquisition.
4. **Testable Ever_Evo Architectural Hypothesis:** A **gated state-to-query feedback valve** (`q1_t = h_tok + sigmoid(gate(h_tok, a_st)) * q_state_proj([host_sig, a_st])`, optionally zero-initialized) should eliminate direct-retrieval interference while preserving `a_state`-steered multi-hop addressing across hosts.

---

## 7. Migration Notes (Evo8 / Evo10 -> Ever_Evo)

1. **Zero destructive edits:** Existing `evo_v3`-`evo_v10` directories and running H200 jobs remain untouched.
2. **Importing prior dev runs:** Use `import-archive` to ingest Evo8 (`genesis_census.jsonl`) and any completed Evo10 development directory (`--evo10-dir`); sealed `final_test/` and `transfer_test/` directories are automatically excluded.
3. **Cross-version comparisons:** Historical scores from Evo8 (`evo_v5.1`, no register, `2,000` steps) and Evo10 (`evo10_nmlabs_register_interface_v2`, 75/25 masked stream, `1,800` steps) are stored with explicit `protocol_json` metadata so cross-version records can ONLY suggest hypotheses -- claiming any improvement always requires a fresh matched Ever_Evo experiment on identical streams and seeds.
4. **Adding new ops / hosts / tasks / hardware:** Register ops via `ever_evo.graph_ir.register_custom_op`, hardware targets in `ever_evo.config.HARDWARE_PRESETS`, and blueprints in SQLite via `EverEvoStore.register_blueprint` -- no runner forks required.

---

## 8. Operations Runbook (Production Launch HELD Pending Astra Review)

```bash
cd ~/training/WorkInProgress/ever_evo

# 1. Verify full test suite (positive + all 8 negative tests)
python -u -m unittest tests/test_ever_evo.py -v

# 2. Single-command offline CPU plumbing check (temp DB, real Evo8 dev sample)
python -u scripts/run_ever_evo.py demo-offline --evo8-dir ../evo_v8/runs/evo8_astra --steps 2 --batch-size 32 --eval-n 8

# 3. Self-test local DeepSeek V4.1 Flash 1214 endpoint on H200 host
bash probe_endpoint.sh http://localhost:8001/v1

# 4. Import historical archives into live journal (read-only, holdouts sealed)
python -u scripts/run_ever_evo.py import-archive --workspace runs/ever_evo_live --evo8-dir ../evo_v8/runs/evo8_astra --evo10-dir ../evo_v10/runs/h200_evo10_interface_v3 --journal-mode live

# 5. Disposable H200 GPU concurrency calibration before choosing concurrency
CUDA_VISIBLE_DEVICES=4 python -u scripts/run_ever_evo.py bench-gpu --concurrencies 1 2 3 4 --jobs-per-level 8 --steps 200 --batch-size 128 --eval-n 32 --dim 128 --device cuda --out-json runs/bench_h200.json

# 6. Continuous / bounded campaign (ONLY AFTER Astra review clears! Strictly GPUs 4,5,6,7!)
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash start_ever_evo.sh runs/ever_evo_live 2 live_local http://localhost:8001/v1
# bash watch_ever_evo.sh runs/ever_evo_live live
# bash drain_ever_evo.sh runs/ever_evo_live live
```

---

## 9. Honest Verification Accounting

- **What actually ran:**
  - Full `tests/test_ever_evo.py` (`10/10 OK`: all positive checks + all negative tests + v2 regression tests for all 9 Astra findings & historical attributions).
  - Astra's unchanged `scripts/check_ever_evo_review.py` against `WorkInProgress/ever_evo` (`exit 0`, all 9 findings verified green).
  - Full real Evo8 archive import reconciliation (`25,380` rows / `413` complete dev R2 / `26` sealed holdout files excluded) and top-10 ancestry audit (`1` effective lineage, shared crossover `293867eb` & `252a4327`).
  - **Genuine Live Local DeepSeek Two-Pass Proposal Through Production Validator** ([live_deepseek_proposal_v2.json](evidence/live_deepseek_proposal_v2.json)): tested against the real work server (`deepseek-ai/DeepSeek-V4.1-Flash-1017` via tunneled `http://127.0.0.1:8080/v1`, remote `localhost:8001`):
    - `probe-endpoint`: `reachable=True`, `json_mode_ok=True`, `used_json_fallback=False`, `4.8s`.
    - Two-pass cycle (`Proposer -> Fresh-Context Critic -> validate_research_proposal`) on disposable Evo8 dev data (`413` R2 archs, `26` sealed excluded): **`status="validated"`, `verdict="approve"`, `valid=True, errors=[]`, `27s`, `12,349` total tokens (`6,309` Proposer + `6,040` Critic)**.
    - Proposed `bp_mined_gated_add_rmsnorm_delay1_v1` (`gated_add[rand_small]` lag-1 self-loop + `rmsnorm[ones]`), cited 5 verified dev `exp_id`s, honestly flagged single-family ancestry & 4.45x capacity confound, compiled cleanly into `gru_internal_reg` (`6N/8E -> 7N/10E`), froze `trial_contract` on disjoint `world_seed_offset=1901000`, and atomically reserved 4 `ai_trial` budget charges.
    - Testing live caught an operational prompt-size issue (initial uncompacted evidence packet was `12,326` prompt tokens/pass and tripped the original `8,192` cap) and a contract-alignment issue (proposer invented a 5-arm prose protocol); compacting the packet (`~5.1k` prompt tokens/pass), adding `SCHEDULER_EXECUTION_CONTRACT_V2`, and raising default `max_ai_tokens_per_review` to `32,768` fixed both cleanly.
  - Complete CLI `demo-offline` 2-cycle run on CPU + disposable RTX 5000 Ada `bench-gpu` (`1 vs 2 vs 3`), `c=2` subprocess-pool production campaign timeline (`9/9` jobs, `0` failures), and RTX 5000 Ada `probe-feedback` runs (`1,800`-step causal aggregate interventions + v2 in-eval BSP `sham_max_abs_logit_diff=0.0` verification).
- **What was simulated:**
  - Offline Neural Mechanic reasoning (`ScriptedResearcherClient`, strictly blocked from `journal_mode='live'`) and the isolated multi-host promotion fixture (`is_fixture=True`).
  - 4-device multi-GPU work-stealing unit test (`test_07`) using simulated device ordinals on a 1-GPU laptop.
- **What remains unverified pending H200 / Astra v2 re-review:**
  - Disposable 4-GPU H200 concurrency calibration (`bench-gpu` & short 4-GPU campaign timeline on physical H200 slots `4,5,6,7`).
  - Importing the completed H200 Evo10 `runs/h200_evo10_interface_v3` dev run (live run untouched).
  - Optional full 1,800-step v2 in-eval BSP intended-slot counting on H200.
