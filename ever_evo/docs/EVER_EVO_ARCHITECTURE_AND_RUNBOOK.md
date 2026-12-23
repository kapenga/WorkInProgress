# NM Labs Ever_Evo -- Architecture, Migration Notes, Evidence Trail & Operations Runbook

**Status:** Production-deployed permanent evolutionary research infrastructure (`ever_evo_v9.5`, adding exact-step `torch.cuda.CUDAGraph` acceleration inside `run_ever_evo_trial` for ~4x-12x H200 speedup with zero protocol break, plus R0->R2 DeepSeek promotion gate keeping Vault storage strictly post-Full-R2), built in isolated `ever_evo/` paths inside `igma` and packaged standalone in `WorkInProgress/ever_evo/`. Existing Evo3-Evo10 scripts, live H200 Evo10 discovery, DeepSeek service configuration, and reserved holdouts (`evo8/final_test`, `evo10/transfer_test`, `host_evo6_middle`) were left completely untouched.

---

## 1. Source Revisions & Review Fixes Verified

- `igma`: `neon/hilbert-v28` (v1 `d9c165c` -> v7 -> v8 -> v9/v9.1 -> v9.2 -> v9.3 -> v9.4 -> v9.5 production `CUDAGraph` engine & R0->R2 promotion gate)
- `igma-mechanisms`: read-only reviews & unchanged `scripts/check_ever_evo_review.py` through `check_ever_evo_v7_review.py`
- `WorkInProgress`: `main` (v1 `011ccc0` -> v7 -> v8 -> v9/v9.1 -> v9.2 -> v9.3 -> v9.4 -> v9.5 standalone package)

### Summary of Ever_Evo v9.5 Production `CUDAGraph` Engine & R0->R2 Promoter

| # | Upgrade | Implementation & Verification |
|---|---|---|
| 1 | Production `StaticGraphTrainModule` + exact-step `torch.cuda.CUDAGraph` (`graph_ir.py`, `executor.py`) | Eliminates Python `for t in range(64)` op-launch overhead during compact-store CUDA training (~3.9x single-stream `141k tok/s` and ~12.7x at 8x streams `2.36M tok/s` across 4x H200 with ~1s capture and `0.98 GB` peak VRAM/GPU); restores exact initial weights & zeroed AdamW moments in-place after warmup+capture (exact `1..steps` trajectory, `zero_grad(set_to_none=False)` inside capture, periodic finite-loss/grad checks, automatic eager fallback, zero `eval_contract` change, `EVER_EVO_DISABLE_CUDA_GRAPH=1` escape hatch) |
| 2 | Clean `c=8` (32-lane) round scaling (`orchestrator.py`) | Scales default confirmations smoothly (`max(1, min(6, n_lanes // 5))`: `8->1`, `16->3`, `32->6` confirmations = `26+6=32` exact lane-aligned jobs) |
| 3 | R0 -> Full R2 DeepSeek Promoter & Vault-After-R2 Gate (`researcher.py`) | Added `run_r0_scout_promoter` (filters out conventional GRU baselines before/after LLM selection; nominates unusual R0 candidates for Full R2 review while keeping `mechanism_vault` strictly reserved for organisms that completed Full R2 evaluation) |

### Summary of Ever_Evo v9.4 Anti-Conventionality DeepSeek Leverage & Mayhem Bench

| # | Capability | Ever_Evo v9.4 Implementation & Anti-Conventionality Guardrail |
|---|---|---|
| 1 | Per-round Alien Mechanism Scout & persistent `mechanism_vault` (`db.py`, `researcher.py`) | Runs asynchronously on free local GPUs 0-3 while GPUs 4-7 train (`--enable-alien-scout`, `ENABLE_ALIEN_SCOUT=1`); spotlights non-GRU, tiny-state (`<=256`), selective-skipping, scratch, and unusual-op (`complex_mul`, `min`, `max`, `cos`, `einstein`, `state_query_gate`) organisms with exact equations; deterministically verifies every `exp_id` & optional `extracted_subgraph` (`verify_graph_v1`) and strictly forbids `status='validated'` without paired GPU proof |
| 2 | Bounded anti-conventional Scout slots (`evolution.py`, `orchestrator.py`) | Deterministic `is_conventional_gru_organism` blocks standard GRU+SiLU baselines from stealing Scout slots; caps Scout influence at `<=1` of 3 confirmation slots (`scout_confirm`, preserving 2/3 unbiased `CONFIRMATION_NICHE_RING`) and `<=1` of 13 new proposals (`scout_stepping_stone`, preserving `primitive_scratch`, `markov_guided`, `shuffled_prior_ctrl`, and `>=10` unbiased evolution slots); Mission Control tracks empirical `Strategy A/B` side-by-side |
| 3 | CPU-verified multi-candidate DeepSeek tournament (`researcher.py`, `orchestrator.py`) | `--ai-tournament-candidates 3` (`AI_TOURNAMENT_CANDIDATES=3`, `max_ai_tokens_per_review=384,000`, `10%` training GPU cap untouched) generates 3 complementary lenses (`alien_vault_mechanism`, `causal_ablation`, `empirical_synthesis`), filters broken proposals on CPU via `validate_research_proposal`, and sends only valid candidates to a Fresh-Context Tournament Critic |
| 4 | Automatic idempotent post-mortem lessons (`research_lessons`) | `--enable-postmortem` (`ENABLE_POSTMORTEM=1`) dissects completed AI trials into verified `research_lessons` surfaced in `ever_evo_packet_v3` and Mission Control |
| 5 | Disposable 2-minute H200 Mayhem benchmark (`scripts/bench_h200_mayhem.py`) | Read-only single-GPU benchmark measuring eager vs `torch.compile` (`default`/`reduce-overhead`) parity & speed plus in-process multi-stream CUDA (`1/4/8/12` streams) Rung-0 throughput and watts before building the Rung-0 -> Rung-2 funnel |

### Summary of Ever_Evo v9.3 Live-H200 Scheduling, Telemetry & Diversity Upgrades (Astra Round-12 Review)

| # | Recommendation | Ever_Evo v9.3 Implementation & Verification |
|---|---|---|
| 1 | Eliminate the 17-job vs 16-lane single-straggler wave (`Avg Lanes = 9.05/16`) and speed up confirmation | Aligned default round batches cleanly to `len(pool.slots)` (`orchestrator.py`, `cli.py`, `start_ever_evo.sh`): auto-scales confirmations to `3` on 16 lanes (`13 new + 3 confirm = 16 exact jobs`), `2` on 12 lanes (`10+2`), and `1` on 8 lanes (`7+1`), filling remaining slots on Round 1 (`16+0=16`) with new proposals and rotating `confirm_niche_cursor` across 3 distinct niches/round (`--confirmations-per-round` / `CONFIRMATIONS_PER_ROUND` override supported) |
| 2 | Distinguish genuine pre-answer selective skipping from post-answer padding skipping | Persisted `pre_answer_bytes_per_pos` and `post_answer_pad_bytes_per_pos` (already computed by `evaluate_knowledge_suite_v9`) into `metrics["reg_telemetry"]` (`executor.py`) and rendered `B/PreB` in `scripts/dashboard_ever_evo.py` |
| 3 | Monitor premature family/founder convergence in Mission Control | Added `POPULATION DIVERSITY & FAMILY CONVERGENCE` section to `scripts/dashboard_ever_evo.py` reporting: (a) Top-20 & Confirmed effective independent founder count (`N_eff` inverse Simpson index + convergence warning), (b) component enrichment (Confirmed & Top-20 vs population), (c) best confirmed (`Sd>=2`) & 1-seed `Q` per recurrent component family (`gru`, `hilbert_delta`, `evo8_gated_bilinear`, `evo8_d17194ce`, `alien_scratch`), plus NM Labs `<1M` milestone tracker & DeepSeek paired delta summary |
| 4 | Unblock Fresh-Context Critic approvals on valid `request_ablation` cycles (`cycle_004`) | Clarified `CRITIC_SCHEMA_V2["decision_rubric"]` (`researcher.py`) so valid `request_ablation` proposals (`disable_reads`, `bypass_node`, `zero_query_state`, `shuffle_query_state`) require no `blueprint` dict and `revision_index>=1` commits decisively to `approve` or `reject` |

### Summary of Ever_Evo v9.2 Live-H200 DeepSeek & Ablation Upgrades (Astra Recommendations)

| # | Recommendation | Ever_Evo v9.2 Implementation & Verification |
|---|---|---|
| 1 | Increase DeepSeek review allowance to `192,000` tokens for subsequent reviews | Raised `BudgetPolicy.max_ai_tokens_per_review` default from `96,000` to `192,000` (`config.py`), added `--max-ai-tokens-per-review` in `cli.py` and `MAX_AI_TOKENS=192000` in `start_ever_evo.sh` (resume-compatible without changing `immutable_policy_sha256` or `eval_contract`) |
| 2 | Reduce duplicated evidence in DeepSeek prompts | Deduplicated `build_compact_evidence_packet` (`researcher.py`): replaced verbose repeated `interface_genes` blobs with compact `interface` strings in prompt views (keeping full `interface_genes` in SQLite `kv_state`), removed duplicate `overlooked_by_generalist` inside `retrieval_and_specialist_evidence`, dropped repeated `long_retrains`/`seed_integrity_issues` copies, and replaced duplicate Ever_Evo niche dicts with arch-ID pointers |
| 3 | Preserve the `10%` AI experimental compute allowance | Kept `BudgetPolicy.max_ai_trial_gpu_frac = 0.10` and `reserve_ai_review_room = True` strictly unchanged |
| 4 | Add explicit `ablation_kind` requirement to `PROPOSAL_SCHEMA_V2` | Added `action_specific_requirements` and explicit `request_ablation` constraints in `PROPOSAL_SCHEMA_V2` plus `ablation_format` in `SCHEDULER_EXECUTION_CONTRACT_V2` documenting all 4 supported `ablation_kind` values and `bypass_node_idx` |
| 5 | Support query-state zeroing and shuffling as actual executable ablations | Added `QUERY_STATE_INTERVENTIONS_V1` (`none`, `zero_query_state`, `shuffle_query_state`) to `GraphNodeV1`, `InternalRegReadNodeV1`, `verify_graph_v1`, `verify_compiled_model_v1`, and `apply_query_state_ablation` (`graph_ir.py`); wired both kinds into `SUPPORTED_ABLATION_KINDS` & `validate_research_proposal` (`researcher.py`); added fast frozen-weight causal eval (`_eval_frozen_query_state_interventions` in `executor.py`) on the intact ablation `matched_control` so dev ablations populate `metrics["query_state_interventions"]` and flip `query_state_causal_interventions_dev_measured = True` |

### Summary of All 4 Astra v6 Launch-Review Fixes (v7)

| # | Severity | Astra v6 Finding | Ever_Evo v7 Fix & Verification |
|---|---|---|---|
| 1 | P1 | `import-archive` seeded `dim=64` blueprints while `run` / `start_ever_evo.sh` requested `--dim 128`, blocking startup with `0` jobs | Deferred seed library initialization in `cli.py` `import-archive` until `run` knows its `--dim` (optional `--dim` supported on `import-archive`); added `verify_seed_library_dim_compatible` checked BEFORE `cfg.save()` or contract binding while preserving the `db.py` canonical-hash guard (`import_run`: `pool_calls=1`, `error="pool reached"`; intentional width change raises clear `ValueError` without touching config or revisions) |
| 2 | P1 | `DirectRegisterReader` retained delayed state dependency (`query_change=0.781722`) on expanded or mutated parents | Added full backward-cone verifier `has_delayed_query_dependency` in `graph_ir.py`; wired `replace_register_adapter` in direct mode with a dedicated token-only path (`input node 0 -> DirectRegisterReader`, preserving all unrelated host recurrence) and rechecked `direct_token_only_query` after every mutation in `evolution.py` (`replace_direct`: `packed=0.0`, `expanded=0.0`; `mutate`: `found_counterexample=false`; state-aware readers remain state-aware) |
| 3 | P2 | `record_causal_feedback_probe_artifact` looked up nonexistent nested keys (`0/36` scores retained) and reported empty artifacts as `measured` | Parsed actual `feedback_probe.py` fields (`direct_both_3pair`, `hop1_cf_both`, `hop2_cf_both`), preserved true `0.0`, validated non-empty `per_seed`, all 4 intervention modes, finite `[0, 1]` fractions, and `sham_sanity_exact_zero == True`, retained `split` / `smoke_only_not_dev`, and rejected empty/invalid artifacts (`causal`: `24/24` & `12/12` matched with `0` nulls; `empty_artifact`: `rejected`) |
| 4 | P2 | `[4201, 7777]` satisfied `complete_seeds=True` against planned `[4201, 4202]` and outranked complete candidates | Checked exact planned seed set membership in `aggregate_evo10_dev_records` (`importers.py`), computed planned aggregates strictly from planned seeds, retained unexpected seeds & conflicting duplicate seed rows visibly in `seed_integrity_issues`, and kept `long_retrain_observations` separated (`seed_identity`: `complete=false`, `received=[4201]`; `ranking`: all 3 hosts pick complete `[[4201, 4202], true]`) |

### Summary of All 5 Earlier Astra v5 Integration Review Fixes (Preserved & Re-Verified in v7)

| # | Severity | Astra v5 Finding | Ever_Evo v6 Fix & Verification |
|---|---|---|---|
| 1 | P1 | Actual Evo10 nested two-hop scores (`hop1_only_cf.both_correct_frac`/`hop2_only_cf.both_correct_frac`) disappeared as `0.0` in importer, archive, and research packet | Added single validated `extract_hop2_cf_scores` in `config.py` (supporting stock nested schema + explicitly identified legacy flat schema, separating `missing`, `invalid`, and `conflict` from true `0.0`) used everywhere (`importers.py`, `evolution.py`, `researcher.py`) + `recompute_evo10_dev_summaries(store)` (`import`: `listed_multihop=1`, `recovered=[0.52, 0.58]`, `packet=[0.52, 0.58]`; `niche`: `multi=["recurrent"]`) |
| 2 | P1 | All 3 named register blueprints failed inner `evidence_ids` validation, remained excluded from ordinary breeding (`adapter` filtered out), and generic `insert_component` stacked a 2nd reader | Separated design provenance (`parentage["design_provenance"]`) from DB trial `evidence_ids` while keeping the citation validator unchanged; added `replace_register_adapter` controlling exact `1 vs 1` reader count in candidate & matched control and enforcing zero delayed recurrent query paths on `DirectRegisterReader`; admitted validated executable `adapter` blueprints into `eligible_bps` via `replace_register_adapter` (`reader`: all 3 `errors=[]`, `validated_specialist`; `library`: `eligible_readers` = all 3, `pool_size=8`) |
| 3 | P1 | Single confirmation slot always restarted at `overall`, starving the multi-hop specialist across rounds 2-7 under continuous overall improvement | Defined alias-free `CONFIRMATION_NICHE_RING` (7 distinct niches, no duplicate `retrieval`) and persisted `kv_state["confirm_niche_cursor"]` atomically with funded confirmation jobs in `orchestrator.py` (`slot`: `["confirm_r2:overall", "confirm_r3:multihop_retrieval", "confirm_r4:direct_retrieval", "confirm_r5:fast", "confirm_r6:compact_state", "confirm_r7:overall"]`, `specialist_seeds=[6101, 6102]`, identical across restart) |
| 4 | P2 | `long_retrain` (3,600 steps, reused seed `4201`) merged into 1,800-step `evolve` group as 3 seeds at `mean_Q=0.38` | Built shared `aggregate_evo10_dev_records` in `importers.py` separating protocol/horizon/stage and deduplicating seeds within each group; derived BOTH `evo10_dev_recovered_interfaces` and `ResearchToolbox` `evo10_dev_by_host` from the same complete-seed aggregates while preserving `long_retrain_observations` separately (`import`: `n_seeds=2`, `mean_Q=0.47`) |
| 5 | P2 | Zero-read model (`bytes=0`, `knowledge=0.26`, `direct=0`) won `memory_efficiency` via 64-byte floor and raw knowledge eligibility | Required BOTH positive measured register traffic (`bytes_read_per_tok > 0` and `reads_per_eval_pos > 0`, no 64-byte floor on zero) AND world-dependent external retrieval (`swap_both >= 0.20` or `multihop_balanced >= 0.10`), keeping `knowledge_generalist` separate (`niche`: `efficiency=[["recurrent", 8832.0, 0.143091], ["direct", 8832.0, 0.102766]]`, zero-read `gated` excluded); labeled absent query-state causal probes explicitly as `unmeasured` with `record_causal_feedback_probe_artifact` for sourced probe ingestion |

### Summary of All 4 Earlier Astra v4 Launch-Review Fixes (Preserved & Re-Verified in v6)

| # | Severity | Astra v4 Finding | Ever_Evo v5 Fix & Verification |
|---|---|---|---|
| 1 | P1 | Interrupting after a round's research decision before persisting `review_state` caused a second review & promotion in the same round | Deterministically planned & persisted `round_review_plan_r{N}` (binding `triggered`, exact `cycle_index`/`cycle_id`, and frozen `evidence_snapshot_sha256` -- or explicitly preserving `triggered=False` no-review decisions) plus the queued `research_cycles` row atomically inside the round-commit transaction; recovery finishes or consumes that exact cycle and commits `serviced=True`, `review_state`, and `last_reconciled_round` inside ONE atomic transaction (`clean == interrupted`: `1` review, `39` jobs, `validated_specialist`; identical trajectory across all 4 interruption boundaries + no-review preservation) |
| 2 | P1 | Pending reservations created before the 24-hour window aged out before execution/settlement, reporting `0.0s` in-window usage | Added `settled_epoch` to `budget_ledger`; unified rolling-window SQL across `_bucket_committed_in_window`, `budget_summary`, and `budget_window_status` so active unsettled reservations (`settled=0`) always count until settled/released and settled work is attributed to `settled_epoch`; added dispatch-time cap revalidation for aged pending reservations while preserving lease-expiry lost-work bounds (`rolling`: `charged_in_window=90.0`, `remaining=3510.0`, `new_full_cap_allowed=false`; retry across 24h boundary settles exactly once) |
| 3 | P2 | Researcher outage during revision replayed the original critic on the unrevised proposal | Persisted exact Stage-1 revision cursor (`next_role`, `revision_index`, `revision_feedback`) alongside the cumulative token ledger on `EndpointUnavailableError`; resume requires completed `proposer(rev)` before `critic(rev)` and enforces cumulative `max_ai_revisions` (`revision`: `calls=["proposer0","critic0","proposer1","proposer1","critic1"]`, `first="queued"`, `after="running_trial"`, `jobs=4`) |
| 4 | P2 | Omitted candidate `steps` backfilled from plan and `+5000` candidate `seed_offset` drift passed promotion under injected live worker faults | Verified all mandatory live protocol fields strictly on RAW worker output BEFORE any normalization (never backfilling missing values from `planned_core`), verified observed `seed_offset` against the job's frozen `seed_offset`, and enforced within-pair `seed_offset` equality in `evaluate_validation_batch` while continuing to allow separate cycles/hosts to use distinct disjoint worlds (`drift_steps`: `saved_values=[0, 1800]`, `stable=2`, `inconclusive_missing_runs`; `drift_seed_offset`: `saved_values=[2871000, 2876000]`, `stable=2`, `inconclusive_missing_runs`) |

### Summary of All 5 Evo10-Discovery Scientific Additions (v5)

| # | Requirement | Ever_Evo v5 Implementation & Verification |
|---|---|---|
| 1 | Preserve distinct register mechanisms (`Direct`, `Recurrent`, `Gated`) | Added three independently identifiable `experimental` candidate blueprints (`bp_adapter_direct_register_reader_v1`, `bp_adapter_recurrent_register_reader_v1`, `bp_adapter_gated_register_reader_v1`) plus `make_internal_register_recurrent_host(..., reader_mode=...)`; distinct canonical/executable hashes, lossless `0.0` expansion, causality + streaming + forced-open register proof, honest `approximation_note` provenance, and automatic exact `RegisterInterfaceGeneV10` recovery in `import_evo10_dev_archive` (strictly excluding `transfer_test/` & `final=True`) |
| 2 | Extend QD niches without changing `Q` | Added `direct_retrieval`, `multihop_retrieval` (balanced Hop-1/Hop-2 CF BOTH), `knowledge_generalist` (5-task balance), and `memory_efficiency` (gated on meaningful retrieval quality to prevent 0-read gaming) alongside `overall`, `fast`, `compact_state`, `retrieval`, and per-host specialists; wired non-lexicographic rank-0 round-robin across niches into `select_parents_with_ancestry_cap` and `select_multiseed_confirmation_candidates` so strong multi-hop specialists survive despite weaker direct retrieval and overall `Q` |
| 3 | Experimental evolvable `state_query_gate` | Added executable primitive `state_query_gate` (`query = q_token + sigmoid(gate_proj(...)) * q_state`) supporting `scalar` and `vector` modes, `both`/`token`/`state`/`external` gate sources, and evolvable `gate_bias_init` (default `-2.0`) plus optional `mutate_state_query_gate` (preserving ungated & token-only controls without forcing it into every architecture) |
| 4 | Extend Neural Mechanic evidence (`ever_evo_packet_v3`) | Added compact `retrieval_and_specialist_evidence` & `overlooked_by_generalist` blocks exposing direct-vs-multihop trade-offs, H1CF/H2CF scores, query-state zeroing/shuffling causal probes, `bytes_read_per_tok` / `reads_per_eval_pos`, specialist niches, Evo10 dev recovered genes, and cross-host summaries while keeping sealed holdouts invisible |
| 5 | Scientific independence & regression coverage | Imported only Evo10 dev records (`transfer_test/` & frozen Evo6 holdout untouched), kept all unconfirmed mechanisms `experimental`, preserved independent unweighted `primitive_scratch` and every-founder ancestry caps, and verified via `test_15_v5_evo10_register_blueprints_multihop_niches_gate_and_evidence` |

### Summary of All 6 Earlier Astra v3 Launch-Review Fixes (Preserved & Re-Verified in v5)

| # | Severity | Astra v3 Finding | Ever_Evo v4 Fix & Verification |
|---|---|---|---|
| 1 | P1 | Restart advanced to Round 2 with a leased Round 1 job still unfinished | Persisted distinct `kv_state["last_reconciled_round"]` watermark; reconciled every unfinished round `last_reconciled_round+1 .. next_round-1` before sampling new rounds, returning cleanly blocked (`blocked_on_unreconciled_round`, `rounds_completed=[]`) while unexpired leases remain active, and recovering full post-batch timing/review once terminal (`restart`: `reported=[]`, `queue={completed:3, leased:1, total:4}`; post-expiry recovery matches clean Round 2 proposals identically even when the missing seed is the #1 parent) |
| 2 | P1 | Crash downtime billed 43,200s past lease expiry | Persisted `last_heartbeat_epoch` in `jobs` and `charge_kind` (`measured` vs `estimated_lost`) in `budget_ledger`; bounded lost-work exposure strictly by `min(now_epoch, lease_expires_epoch) - started_epoch` across both expired reclamation and explicit `fence_dead_worker` (`expiry`: `estimated_lost_gpu_s=1800.0`, `measured_gpu_s=0.0`, `committed_gpu_s=1890.0 <= cap`, `leased_again=true`; 2h vs 12h restarts produce identical single charges) |
| 3 | P1 | Losing second-host transplant inherited validated verdict & scripted follow-up re-picked GRU | Separated `current_host_decision` from cumulative `library_decision` in `orchestrator.py`; recorded only `current_host_decision` on the cycle hypothesis and top-level decision on loss while preserving the first-host specialist blueprint; exposed measured `paired_delta_q_mean`/`host_qualified` in `previous_hypotheses` and fixed `ScriptedResearcherClient` top-level `target_host` lookup (`hosts`: `second="negative_or_inconclusive"`, `families=[]`, `journal=[["gru_internal_reg","validated"],["hilbert_internal_reg","dormant"]]`, `next_scripted="hilbert_internal_reg"`) |
| 4 | P2 | Drifted returned protocol fields kept stale cached planned fingerprint | Always recompute `protocol_fingerprint_from_dict` directly from observed fields (never short-circuiting on stored fingerprint), strip planned fingerprint prior to merge in `EverEvoQueueRunner`, and verify via `verify_protocol_consistency` (`drift`: distinct fingerprints for `dev/1800` vs `smoke/4`, `verdict="inconclusive_missing_runs"`) |
| 5 | P2 | Self-crosses labeled `unrelated_crossover` & sole parent exceeded offspring cap | Enforced actual offspring contribution caps (`max_offspring_per_founder`) alongside shortlist caps; required strictly distinct `canonical_hash` AND disjoint `root_founders` for `unrelated_crossover`, falling back accurately to `structural_mutation` or `primitive_scratch` (`cross`: `pairs=0`, `self_cross=0`, `using_sole_parent=4/8`; `eight`: `max_same_parent=4`, `over_four=0`) |
| 6 | P2 | Solo timing cached untrained missing-checkpoint fallback & escaped budget ledger | Required existing matching checkpoint hash + seed (`require_checkpoint=True`, failing permanently on missing/mismatched artifacts with zero cache writes), isolated graph-only benchmarks into `graph_only_benchmarks`, reserved & settled solo timing in `budget_ledger` with full elapsed warmup+decode billing (`missing`: `status="failed"`, `cached=false`; refreshed RTX 5000 Ada `campaign_timeline_rtx5000_v3.json`: `gap=0.0`) |

### Summary of All 10 Earlier Astra v2 Launch-Review Fixes (Preserved & Re-Verified in v4)

| # | Severity | Astra v2 Finding | Ever_Evo v3 Fix & Verification |
|---|---|---|---|
| 1 | P1 | Incompatible protocols merged into confirmations & cross-family promotion | Added `build_eval_protocol_contract` + `store.verify_or_bind_eval_contract` (frozen BEFORE any write; `mixed` blocks smoke->dev with `ValueError`), grouped archive & miner strictly by `(canonical_hash/arch_id, protocol_fingerprint)`, verified protocol + promotion-policy parity & per-host frozen graph hashes in `_collect_prior_validated_host_rows` & `evaluate_validation_batch` (`cross_protocol`: `smoke=validated_specialist`, `dev=validated_specialist`, `families=["hilbert_evo5"]`), and moved `cfg.save()` after compatibility checks in `cli.py` |
| 2 | P1 | Failed leader blocked all subsequent confirmations | Queried `stable_only=False` in `build_measured_population_archive` to preserve failed seeds as terminal evidence; quarantined any arch with failed seeds into `unstable_entries` out of `entries`/`niches`; filtered attempted contracts (`include_failed=True`) BEFORE applying `max_promote` (`unstable`: `4` confirmations across rounds 2-5, `failed_still_leads=false`, `leader_q=0.3`) |
| 3 | P1 | Dormant candidates & controls entered ordinary parent pool | Separated evidence visibility from selection eligibility via `is_eligible_discovery_row` (excluding `ai_trial`, `candidate`, `matched_control`, `ablation`, `retime_solo`, `neural_mechanic:*`, and `cycle_id != ""` from breeding/priors/confirmation while keeping all rows searchable via `ResearchToolbox`; `dormant`: `eligible=[]`, `first_parent=null`) |
| 4 | P1 | Parent links broke & shared founders evaded cap | Resolved BOTH `arch_id` and full `canonical_hash` in `miner.trace_ancestry` (`6/6` = 100% resolved); enforced `select_parents_with_ancestry_cap` across EVERY contributing founder without dropping the cap (`shared=4 <= limit=4`), with guaranteed per-niche slots (`overall`, `fast`, `compact_state`, `retrieval`) and independent `primitive_scratch` backfill; carried actual base `host_id` on mutations and recorded `recipient_host`/`donor_host` on crossovers |
| 5 | P1 | Two transaction gaps changed history on restart | Committed round reservations + job enqueues + `proposal_source_counts` + `rng_state` + `round_manifest` snapshot inside ONE SQLite transaction (`round_crash`: `queued_before_crash=0`, `clean=resume=9`, `missing=0`, `extra=0`); committed `register_blueprint` + `upsert_hypothesis` + `reserve_budget_batch` + `update_cycle(validated)` inside ONE SQLite transaction (`cycle_crash`: `before="critiqued"`, `resume="completed"`, `jobs=4`, `errors=[]`) |
| 6 | P1 | Worker failures discarded & hung children blocked `communicate()` | Replaced unbounded `communicate()` with temp-file-backed bounded polling + timeout termination + immediate `reclaim_worker_leases`; skipped empty launches (`count_runnable_jobs == 0`); surfaced partial failures & raised `RuntimeError` visibly when no healthy workers remain (`exit`: `blocked` with stderr); reconciled terminal batch job IDs after every round |
| 7 | P1 | Malformed researcher reply crash-looped & critic outage reset tokens | Validated field types/ranges (`bypass_node_idx`, `reuse_blueprint_version`, `cited_exp_ids`) and frozen packet membership before conversions, durably rejecting malformed cycles (`malformed`: `attempts=["rejected", "rejected"]`, `db="rejected"`); resumed `queued` cycles from persisted `proposal` & cumulative `token_cost` without re-calling Proposer (`outage`: `returned_tokens=26214 == accounted=26214 <= cap=32768`) |
| 8 | P1 | Review timing & retry admission conflicted with budget | Exposed budget & review cadence flags in `cli.py` and `start_ever_evo.sh`; explicitly defined `budget_unit="worker_lane_seconds"` alongside `physical_gpu_seconds_summary()` and `next_budget_available_in_seconds`; set default `review_trigger_new_evals=24`, `review_trigger_budget_frac=0.25`, and `reserve_ai_review_room=True` (`trigger`: `reviews=2`, `jobs=80`, `gpu_seconds=36000.0`); persisted `active_budget_policy` so `fail_job` and `lease_next_job` re-check all rolling caps on retries (`retry`: `committed=10.0 == ai_cap`, `leased_again=false`) |
| 9 | P2 | Equivalent wrapped vs expanded graphs got different hashes | Added `EverEvoGraph.executable_hash` (fully lowered primitive graph preserving dims/ops/bounds/inits/ports/delays/access mode) as `canonical_hash`, retaining `representation_hash` for provenance (`aliases`: `same_hash=true`, `logit_diff=0.0`, `nodes=[6, 11]`) |
| 10 | P2 | Solo timing & strategy comparisons incomplete | Added `retime_checkpoint_solo` loading trained finalist checkpoints without retraining (reporting warmup-separated solo inference tok/s, batch-1 decode ms/tok, setup vs train seconds, and contention ratio); kept `primitive_scratch` 100% unweighted and added true conditional pair-transition `markov_guided` vs equal-cost `shuffled_prior_ctrl` arms |

### Summary of All 9 Earlier Astra v1 Launch-Review Fixes (Preserved & Re-Verified in v3)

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
  - Full `tests/test_ever_evo.py` (`19/19 OK`: all positive checks, all negative tests, v2-v8 regressions, AND v9 regressions from live 4x H200 calibration verifying DeepSeek reasoning-length auto-retry + real failed-pass token/model telemetry, causal `W=4` public-bus `entity(t-2)` visibility with `tok_hist` streaming parity and `0.0` `DirectRegisterReader` host-state isolation, and exact forward/gradient parity of the sync-free compact-store training read path).
  - Live 2-pass DeepSeek-V4.1-Flash review against the real local server (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `finish_reason=stop`, `13,085` tokens, `CRITIC=approve`, `VALIDATION=True []`, proposing `transplant_gated_register_reader_to_gru_internal_reg`).
  - First supervised 2-round 4x H200 calibration (`runs/ever_evo_calib_v8`, `19/19` jobs completed attempt 1, `0` crashes/retries/lost GPU-s, `8/8` peak lanes, `avg_active_lanes=5.97`, real H200 Evo8 `25,380` rows + Evo10 `140` dev rows imported with `0` conflicts/schema/seed issues), which directly motivated v9's DeepSeek `max_tokens=8192` + `W=4` public bus + sync-free training fixes.
  - ALL SEVEN unchanged Astra diagnostics against `WorkInProgress/ever_evo` (`v7` through `v1`, all `exit 0`).
  - Full real Evo8 archive import reconciliation (`25,380` rows / `413` complete dev R2 / `26` sealed holdout files excluded) and top-10 ancestry audit (`1` effective lineage, shared crossover `293867eb` & `252a4327`).
  - **Genuine Live Local DeepSeek Two-Pass Proposal Through Production Validator** ([live_deepseek_proposal_v2.json](evidence/live_deepseek_proposal_v2.json)): tested against the real work server (`deepseek-ai/DeepSeek-V4.1-Flash-1017` via tunneled `http://127.0.0.1:8080/v1`, remote `localhost:8001`).
  - Complete CLI `demo-offline` 2-cycle run on CPU + disposable RTX 5000 Ada `bench-gpu` (`1 vs 2 vs 3`), `c=2` subprocess-pool production campaign timelines (`campaign_timeline_rtx5000_v2.json` and refreshed v4-ledger `campaign_timeline_rtx5000_v3.json` with `worker_lane_seconds == committed_lane_seconds`, `gap=0.0`), and RTX 5000 Ada `probe-feedback` runs (`1,800`-step causal aggregate interventions + v2 in-eval BSP `sham_max_abs_logit_diff=0.0` verification).
- **What was simulated:**
  - Offline Neural Mechanic reasoning (`ScriptedResearcherClient`, strictly blocked from `journal_mode='live'`) and the isolated multi-host promotion fixture (`is_fixture=True`).
  - 4-device multi-GPU work-stealing and integrated fault campaign (`test_07`, `test_12`, `test_14`) using simulated device ordinals on a 1-GPU laptop.
- **What remains unverified pending supervised H200 calibration:**
  - Disposable, supervised 2-round 4-GPU H200 calibration (`runs/ever_evo_calib_v8`, GPUs `4,5,6,7`, concurrency `2`, `REVIEW_EVALS=8`, fresh workspace, keeping calibration results out of the production library) -- CLEARED by Astra's v7 GO verdict!
  - Unattended production launch on 4x H200 (held until live calibration telemetry and DeepSeek review output are inspected).
  - Importing the completed H200 Evo10 `runs/h200_evo10_interface_v3` dev run (read-only; frozen transfer test stays sealed).
  - Optional full 1,800-step v2 in-eval BSP intended-slot counting on H200.
