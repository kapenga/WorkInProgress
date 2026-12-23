"""Read-only verified archive importers for historical Evo8 and Evo10 development records.

Rules enforced strictly:
  - Reconcile every imported row by deterministic identity (`row_key`).
  - Keep incomplete, failed, and quarantined observations available for reliability analysis.
  - Keep historical TEST / `transfer_test/` holdouts strictly sealed (`is_sealed_holdout=1` or skipped)
    and NEVER exposed to researcher queries or automated selection.
  - Preserve full task definitions, precision, seed sets, hardware, and training budget per record so
    downstream comparisons always compare like with like.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from ever_evo.config import canonical_sha256, extract_hop2_cf_scores
from ever_evo.db import EverEvoStore, utc_now


def _read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def import_evo8_archive(
    store: EverEvoStore,
    run_dir: Path,
    *,
    rungs: tuple[int, ...] = (0, 1, 2),
    max_rows_per_rung: dict[int, int] | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Import Evo8 `genesis_census.jsonl` + `config.json` into `EverEvoStore` with full reconciliation.

    Sealed `final_test/` files are counted for audit transparency and NEVER imported into dev evidence.
    """
    run_dir = Path(run_dir).resolve()
    census_p = run_dir / "genesis_census.jsonl"
    cfg_p = run_dir / "config.json"
    if not census_p.exists():
        raise FileNotFoundError(f"Evo8 census not found: {census_p}")
    cfg = _read_json(cfg_p) if cfg_p.exists() else {}

    sealed_test_dir = run_dir / "final_test"
    sealed_test_files = len(list(sealed_test_dir.glob("*.json"))) if sealed_test_dir.exists() else 0

    raw_rung_counts: Counter[int] = Counter()
    kept_rung_counts: Counter[int] = Counter()
    duplicate_keys = 0
    sealed_rows_in_census = 0
    unstable_by_rung: Counter[int] = Counter()
    quarantined_by_rung: Counter[int] = Counter()
    r2_stable_seeds_by_arch: dict[str, set[int]] = defaultdict(set)
    r2_all_arch_ids: set[str] = set()
    seen_row_keys: set[str] = set()

    b_id = batch_id or f"import_evo8_{run_dir.name}_{canonical_sha256({'p': str(run_dir), 'r': list(rungs), 'm': max_rows_per_rung})[:8]}"
    records: list[dict[str, Any]] = []
    allowed_rungs = set(int(x) for x in rungs)

    with census_p.open("r", encoding="utf-8") as fh:
        for line_no, raw_ln in enumerate(fh, start=1):
            ln = raw_ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            rung = int(row.get("rung", -1))
            raw_rung_counts[rung] += 1

            arch_id = str(row.get("id", f"unknown_{line_no}"))
            seed = int(row.get("seed", 0))
            is_final = bool(row.get("final", False))
            stable = bool(row.get("stable", False))
            abort_reason = str(row.get("abort_reason") or "")
            quarantined = bool("quarantin" in abort_reason.lower() or "crash" in abort_reason.lower())

            if rung == 2:
                r2_all_arch_ids.add(arch_id)
                if stable and (not is_final) and seed in (2201, 2202):
                    r2_stable_seeds_by_arch[arch_id].add(seed)

            if rung not in allowed_rungs:
                continue
            if max_rows_per_rung is not None and rung in max_rows_per_rung:
                if kept_rung_counts[rung] >= int(max_rows_per_rung[rung]):
                    continue

            split = "historical_test_sealed" if is_final else "dev"
            if is_final:
                sealed_rows_in_census += 1

            row_key = f"evo8:{arch_id}:r{rung}:s{seed}:{split}"
            if row_key in seen_row_keys:
                duplicate_keys += 1
                continue
            seen_row_keys.add(row_key)
            kept_rung_counts[rung] += 1
            if not stable:
                unstable_by_rung[rung] += 1
            if quarantined:
                quarantined_by_rung[rung] += 1

            genome = row.get("genome") or {}
            canon_hash = canonical_sha256(genome) if genome else arch_id
            exp_id = f"evo8:{arch_id}:r{rung}:s{seed}"
            steps_for_rung = int(row.get("steps") or cfg.get(f"r{rung}_steps", 0))
            protocol = {
                "source_evo_version": str(cfg.get("evo_version", "evo8")),
                "primitive_lib": str(cfg.get("primitive_lib", "extended")),
                "arena_version": str(row.get("arena_version") or cfg.get("arena_version", "evo_v5.1")),
                "arena_mix": str(row.get("arena_mix") or cfg.get("arena_mix", "v5_reasoning")),
                "rung": rung,
                "steps": steps_for_rung,
                "steps_done": int(row.get("steps_done", 0)),
                "batch_size": int(cfg.get("batch_size", 128)),
                "planned_dev_seeds": list(cfg.get("r2_seeds", [2201, 2202])) if rung == 2 else [int(cfg.get(f"r{rung}_seed", 2201))],
                "precision": "bf16_amp_h200_evo8",
                "device": str(row.get("device", "unknown")),
                "stream_hash": str(row.get("stream_hash", "")),
                "has_external_register": False,
                "historical_control": True,
            }
            metrics = {
                "raw_overall": float(row["raw_overall"]) if row.get("raw_overall") is not None else None,
                "rung1_mean": float(row["rung1_mean"]) if row.get("rung1_mean") is not None else None,
                "val_bpt": float(row["val_bpt"]) if row.get("val_bpt") is not None else None,
                "val_raw64_acc": float(row["val_raw64_acc"]) if row.get("val_raw64_acc") is not None else None,
                "final_loss": float(row["final_loss"]) if row.get("final_loss") is not None else None,
                "axes": row.get("axes") or {},
                "task_accuracy": row.get("task_accuracy") or {},
                "memory_probe": row.get("memory_probe") or {},
                "max_abs_psi": float(row["max_abs_psi"]) if row.get("max_abs_psi") is not None else None,
            }
            cost = {
                "parameters": int(row.get("parameters", 0) or 0),
                "total_state_floats": int(row.get("total_state_floats", 0) or 0),
                "tokens_per_second": float(row.get("tokens_per_second", 0.0) or 0.0),
                "seconds": float(row.get("seconds", 0.0) or 0.0),
                "allocated_gpu_seconds": float(row.get("allocated_gpu_seconds", 0.0) or 0.0),
            }
            records.append({
                "row_key": row_key,
                "exp_id": exp_id,
                "source_version": "evo8",
                "arch_id": arch_id,
                "canonical_hash": canon_hash,
                "split": split,
                "is_sealed_holdout": is_final,
                "is_fixture": False,
                "rung": rung,
                "seed": seed,
                "stable": stable,
                "quarantined": quarantined,
                "abort_reason": abort_reason,
                "origin": str(row.get("origin", "")),
                "stage": str(row.get("stage", "")),
                "gen": int(row.get("gen", 0) or 0),
                "anatomy_class": str(row.get("anatomy_class", "")),
                "host_id": "",
                "mode": "historical_evo8",
                "parent_ids": list(row.get("parent_ids") or []),
                "root_founders": list(row.get("root_founders") or []),
                "genome": genome,
                "protocol": protocol,
                "metrics": metrics,
                "cost": cost,
                "import_batch_id": b_id,
                "created_utc": utc_now(),
            })

    inserted, skipped_existing = store.record_experiments_bulk(records)
    both_2201_2202_stable = sum(1 for s in r2_stable_seeds_by_arch.values() if {2201, 2202}.issubset(s))
    incomplete_or_failed_r2_archs = len(r2_all_arch_ids) - both_2201_2202_stable

    summary = {
        "available": True,
        "batch_id": b_id,
        "source_dir": str(run_dir),
        "raw_rows_total": int(sum(raw_rung_counts.values())),
        "raw_rows_by_rung": {f"r{k}": int(v) for k, v in sorted(raw_rung_counts.items())},
        "selected_rows_by_rung": {f"r{k}": int(v) for k, v in sorted(kept_rung_counts.items())},
        "inserted": int(inserted),
        "skipped_already_imported": int(skipped_existing),
        "duplicate_keys_in_file": int(duplicate_keys),
        "unique_r2_arch_ids": int(len(r2_all_arch_ids)),
        "r2_complete_both_2201_2202_stable": int(both_2201_2202_stable),
        "r2_incomplete_or_failed_archs": int(incomplete_or_failed_r2_archs),
        "unstable_rows_by_rung": {f"r{k}": int(v) for k, v in sorted(unstable_by_rung.items())},
        "quarantined_rows_by_rung": {f"r{k}": int(v) for k, v in sorted(quarantined_by_rung.items())},
        "sealed_rows_in_census": int(sealed_rows_in_census),
        "sealed_final_test_files_excluded": int(sealed_test_files),
        "reconciliation_note": (
            f"Reconciled {sum(raw_rung_counts.values())} raw census rows (R0={raw_rung_counts[0]}, R1={raw_rung_counts[1]}, R2={raw_rung_counts[2]}); "
            f"{both_2201_2202_stable}/{len(r2_all_arch_ids)} unique R2 arch IDs have stable results on BOTH dev seeds [2201, 2202] "
            f"({incomplete_or_failed_r2_archs} incomplete/failed preserved for reliability analysis). "
            f"{sealed_test_files} final_test holdout files strictly sealed and excluded."
        ),
    }
    store.record_import_reconciliation(b_id, "evo8", str(run_dir), summary)
    return summary


def import_evo10_dev_archive(
    store: EverEvoStore,
    run_dir: Path | None,
    *,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Read-only importer for completed Evo10 DEVELOPMENT records (`controls/`, `panel/`, `evolve/`, `long_retrain/`).

    Strictly skips `transfer_test/` and any `final=True` holdout record! Runs cleanly without error if
    `run_dir` is None or does not exist yet.
    """
    if run_dir is None:
        return {"available": False, "inserted": 0, "reason": "no_evo10_dir_provided"}
    run_dir = Path(run_dir).resolve()
    if not run_dir.exists():
        return {"available": False, "inserted": 0, "reason": f"path_not_found:{run_dir}"}

    cfg_p = run_dir / "config.json"
    cfg = _read_json(cfg_p) if cfg_p.exists() else {}
    transfer_dir = run_dir / "transfer_test"
    sealed_transfer_files = len(list(transfer_dir.glob("*.json"))) if transfer_dir.exists() else 0

    b_id = batch_id or f"import_evo10_{run_dir.name}"
    records: list[dict[str, Any]] = []
    skipped_sealed = 0
    unstable_cnt = 0
    stage_counts: Counter[str] = Counter()

    for sub in ("controls", "panel", "evolve", "long_retrain"):
        sub_dir = run_dir / sub
        if not sub_dir.exists():
            continue
        for jp in sorted(sub_dir.glob("*.json")):
            try:
                row = _read_json(jp)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            if bool(row.get("final", False)) or str(row.get("split", "")).lower() == "test":
                skipped_sealed += 1
                continue
            host_id = str(row.get("host_id", ""))
            mode = str(row.get("mode", ""))
            iface_id = str(row.get("interface_id", mode))
            seed = int(row.get("seed", 0))
            split = str(row.get("split", "dev"))
            steps = int(row.get("steps", cfg.get("steps", 1800)))
            arch_id = f"{host_id}__{mode}__{iface_id}"
            row_key = f"evo10:{arch_id}:st{steps}:s{seed}:{split}"
            exp_id = f"evo10:{row.get('job_id', arch_id)}"
            stable = bool(row.get("stable", False))
            if not stable:
                unstable_cnt += 1
            stage_counts[sub] += 1

            iface = row.get("interface")
            canon_hash = canonical_sha256({"host_id": host_id, "mode": mode, "interface": iface})
            protocol = {
                "source_evo_version": "evo10",
                "arena_version": str(row.get("arena_version") or cfg.get("arena_version", "evo10_nmlabs_register_interface_v2")),
                "arena_mix": str(row.get("arena_mix") or cfg.get("arena_mix", "v5_reasoning")),
                "split": split,
                "steps": steps,
                "steps_done": int(row.get("steps_done", 0)),
                "batch_size": int(cfg.get("batch_size", 128)),
                "planned_dev_seeds": list(cfg.get("seeds", [4201, 4202])),
                "train_precision": str(row.get("train_precision", "unknown")),
                "eval_precision": str(row.get("eval_precision", "unknown")),
                "allow_tf32": bool(row.get("allow_tf32", False)),
                "device": str(row.get("device", "unknown")),
                "has_external_register": mode in ("learned_access", "pos_ctrl"),
                "access_disabled": mode == "access_disabled",
            }
            metrics = {
                "quality_q": float(row.get("quality_q", 0.0) or 0.0),
                "fitness": float(row.get("fitness", 0.0) or 0.0),
                "evo8_legacy_overall": float(row.get("evo8_legacy_overall", 0.0) or 0.0),
                "knowledge_mean": float(row.get("knowledge_mean", 0.0) or 0.0),
                "world_swap_probe": row.get("world_swap_probe") or {},
                "hop2_cf_probe": row.get("hop2_cf_probe") or {},
                "direct_split": row.get("direct_split") or {},
                "reg_telemetry": row.get("reg_telemetry") or {},
                "memory_probe": row.get("memory_probe") or {},
            }
            cost = {
                "parameters": int(row.get("parameters", 0) or 0),
                "host_parameters": int(row.get("host_parameters", 0) or 0),
                "adapter_parameters": int(row.get("adapter_parameters", 0) or 0),
                "native_state_floats": int(row.get("native_state_floats", 0) or 0),
                "adapter_state_floats": int(row.get("adapter_state_floats", 0) or 0),
                "tok_hist_state_bytes": int(row.get("tok_hist_state_bytes", 0) or 0),
                "tokens_per_second": float(row.get("tokens_per_second", 0.0) or 0.0),
                "useful_tokens_per_second": float(row.get("useful_tokens_per_second", 0.0) or 0.0),
                "batch1_decode_ms_per_tok": float(row.get("batch1_decode_ms_per_tok", 0.0) or 0.0),
                "seconds": float(row.get("seconds", 0.0) or 0.0),
            }
            records.append({
                "row_key": row_key,
                "exp_id": exp_id,
                "source_version": "evo10",
                "arch_id": arch_id,
                "canonical_hash": canon_hash,
                "split": split,
                "is_sealed_holdout": False,
                "is_fixture": False,
                "rung": 2,
                "seed": seed,
                "stable": stable,
                "quarantined": bool(row.get("failure_kind", "").startswith("worker_")),
                "abort_reason": str(row.get("abort_reason") or ""),
                "origin": str(row.get("origin", sub)),
                "stage": sub,
                "gen": int(row.get("gen", 0) or 0),
                "anatomy_class": f"evo10_{host_id}",
                "host_id": host_id,
                "mode": mode,
                "parent_ids": [str(row["parent_id"])] if row.get("parent_id") else [],
                "root_founders": [host_id],
                "genome": {"host_id": host_id, "mode": mode, "interface": iface},
                "protocol": protocol,
                "metrics": metrics,
                "cost": cost,
                "import_batch_id": b_id,
                "created_utc": utc_now(),
            })

    inserted, skipped_existing = store.record_experiments_bulk(records)
    # Recompute protocol-separated, seed-deduplicated Evo10 dev summaries directly from ALL retained raw
    # non-sealed `evo10` rows in SQLite (so re-imports and recomputations stay 100% consistent!).
    recomp = recompute_evo10_dev_summaries(store, batch_id=b_id)

    summary = {
        "available": True,
        "batch_id": b_id,
        "source_dir": str(run_dir),
        "dev_rows_found": len(records),
        "rows_by_stage": dict(stage_counts),
        "inserted": int(inserted),
        "skipped_already_imported": int(skipped_existing),
        "unstable_rows": int(unstable_cnt),
        "sealed_final_rows_skipped": int(skipped_sealed),
        "sealed_transfer_test_files_excluded": int(sealed_transfer_files),
        "recovered_direct_specialists": len(recomp["top_direct_specialists"]),
        "recovered_multihop_specialists": len(recomp["top_multihop_specialists"]),
        "long_retrain_observations": len(recomp["long_retrain_observations"]),
        "hop2_cf_schema_issues": len(recomp["hop2_cf_schema_issues"]),
    }
    store.record_import_reconciliation(b_id, "evo10", str(run_dir), summary)
    return summary


def aggregate_evo10_dev_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Single shared protocol-separated, seed-deduplicated aggregator for Evo10 development records.

    Guarantees (v6):
      - Separates experiment protocols and step horizons (`(host_id, iface_hash, split, steps, batch_size, arena_mix, is_long_retrain)`)
        so 3,600-step retrains NEVER merge into 1,800-step discovery groups!
      - Deduplicates seed identities (`by_seed[seed]`) within each protocol group so reused seeds are NEVER double-counted!
      - Extracts two-hop counterfactual scores exclusively via `extract_hop2_cf_scores` (supporting the real
        nested `hop1_only_cf.both_correct_frac`/`hop2_only_cf.both_correct_frac` format and flagging missing/invalid/conflict honestly!).
      - Derives BOTH `evo10_dev_recovered_interfaces` AND `ResearchToolbox` `evo10_dev_by_host` from the EXACT SAME aggregates!
    """
    groups: dict[tuple[Any, ...], dict[int, list[dict[str, Any]]]] = {}
    schema_issues: list[dict[str, Any]] = []
    seed_integrity_issues: list[dict[str, Any]] = []

    for rec in rows:
        if not bool(rec.get("stable", False)):
            continue
        if str(rec.get("mode", "")) != "learned_access":
            continue
        if bool(rec.get("is_sealed_holdout", False)) or str(rec.get("split", "")).lower() == "test":
            continue
        iface_obj = (rec.get("genome") or {}).get("interface")
        if not isinstance(iface_obj, dict):
            continue
        proto = rec.get("protocol") or {}
        stage = str(rec.get("stage", ""))
        steps = int(proto.get("steps", 0) or 0)
        bs = int(proto.get("batch_size", 0) or 0)
        amix = str(proto.get("arena_mix", "v5_reasoning"))
        sp = str(rec.get("split", proto.get("split", "dev")))
        is_long = (stage == "long_retrain")
        raw_plan = proto.get("planned_dev_seeds")
        planned_tuple = (
            tuple(sorted(set(int(s) for s in raw_plan)))
            if isinstance(raw_plan, list) and raw_plan
            else ()
        )
        gkey = (str(rec.get("host_id", "")), canonical_sha256(iface_obj), sp, steps, bs, amix, is_long, planned_tuple)
        sd = int(rec.get("seed", 0))
        groups.setdefault(gkey, {}).setdefault(sd, []).append(rec)

    primary_aggs: list[dict[str, Any]] = []
    long_retrain_obs: list[dict[str, Any]] = []

    for gkey, by_seed_lists in sorted(groups.items()):
        hid, _, sp, steps, bs, amix, is_long, planned_tuple = gkey
        by_seed: dict[int, dict[str, Any]] = {}
        has_conflicting_dup = False
        for sd, slist in sorted(by_seed_lists.items()):
            if len(slist) > 1:
                q_set = {round(float((x.get("metrics") or {}).get("quality_q", 0.0)), 6) for x in slist}
                h_set = {
                    (
                        extract_hop2_cf_scores((x.get("metrics") or {}).get("hop2_cf_probe"))["hop1_cf_both"],
                        extract_hop2_cf_scores((x.get("metrics") or {}).get("hop2_cf_probe"))["hop2_cf_both"],
                    )
                    for x in slist
                }
                if len(q_set) > 1 or len(h_set) > 1:
                    has_conflicting_dup = True
                    seed_integrity_issues.append({
                        "host_id": hid, "seed": sd, "steps": steps,
                        "issue": "conflicting_duplicate_seed_rows",
                        "exp_ids": [x.get("exp_id") for x in slist],
                    })
            by_seed[sd] = slist[-1]

        planned_list = list(planned_tuple)
        all_received_seeds = sorted(by_seed.keys())
        if planned_list and not is_long:
            planned_set = set(planned_list)
            matched_seeds = [sd for sd in planned_list if sd in by_seed]
            unexpected_seeds = [sd for sd in all_received_seeds if sd not in planned_set]
            complete_seeds = (not has_conflicting_dup) and (len(matched_seeds) == len(planned_list))
            # Compute primary aggregate strictly from EXPECTED planned seeds!
            eval_seeds = matched_seeds if matched_seeds else all_received_seeds
            if unexpected_seeds:
                seed_integrity_issues.append({
                    "host_id": hid, "steps": steps, "issue": "unexpected_seed_outside_plan",
                    "planned_seeds": planned_list, "unexpected_seeds": unexpected_seeds,
                    "exp_ids": [by_seed[s].get("exp_id") for s in unexpected_seeds],
                })
        else:
            matched_seeds = all_received_seeds
            unexpected_seeds = []
            complete_seeds = (not has_conflicting_dup) and (len(all_received_seeds) >= (1 if is_long else 2))
            eval_seeds = all_received_seeds

        grp = [by_seed[sd] for sd in eval_seeds]
        iface_obj = dict((grp[0].get("genome") or {}).get("interface") or {})
        n_seeds = len(grp)

        q_m = sum(float((r.get("metrics") or {}).get("quality_q", 0.0)) for r in grp) / n_seeds
        know_m = sum(float((r.get("metrics") or {}).get("knowledge_mean", 0.0)) for r in grp) / n_seeds
        sw_m = sum(float(((r.get("metrics") or {}).get("world_swap_probe") or {}).get("both_correct_frac", 0.0)) for r in grp) / n_seeds
        b_m = sum(float(((r.get("metrics") or {}).get("reg_telemetry") or {}).get("bytes_read_per_tok", 0.0)) for r in grp) / n_seeds
        rf_m = sum(float(((r.get("metrics") or {}).get("reg_telemetry") or {}).get("reads_per_eval_pos", 0.0)) for r in grp) / n_seeds

        h1_valid_vals: list[float] = []
        h2_valid_vals: list[float] = []
        h_statuses: set[str] = set()
        for r in grp:
            ex_h = extract_hop2_cf_scores((r.get("metrics") or {}).get("hop2_cf_probe"))
            h_statuses.add(ex_h["status"])
            if ex_h["valid"] and ex_h["hop1_cf_both"] is not None and ex_h["hop2_cf_both"] is not None:
                h1_valid_vals.append(float(ex_h["hop1_cf_both"]))
                h2_valid_vals.append(float(ex_h["hop2_cf_both"]))
            elif ex_h["status"] in ("invalid", "conflict"):
                schema_issues.append({"exp_id": r.get("exp_id"), "host_id": hid, "status": ex_h["status"], "error": ex_h["error"]})

        if len(h1_valid_vals) == n_seeds and h1_valid_vals:
            h1_m: float | None = round(sum(h1_valid_vals) / len(h1_valid_vals), 6)
            h2_m: float | None = round(sum(h2_valid_vals) / len(h2_valid_vals), 6)
            hm = (2.0 * h1_m * h2_m / (h1_m + h2_m)) if (h1_m + h2_m) > 1e-9 else 0.0
            mh_bal = round(0.7 * hm + 0.3 * (0.5 * (h1_m + h2_m)), 6)
            hop_status = "measured"
        elif any(s in ("invalid", "conflict") for s in h_statuses):
            h1_m, h2_m, mh_bal, hop_status = None, None, 0.0, "invalid_or_conflict"
        elif h1_valid_vals:
            h1_m = round(sum(h1_valid_vals) / len(h1_valid_vals), 6)
            h2_m = round(sum(h2_valid_vals) / len(h2_valid_vals), 6)
            hm = (2.0 * h1_m * h2_m / (h1_m + h2_m)) if (h1_m + h2_m) > 1e-9 else 0.0
            mh_bal = round(0.7 * hm + 0.3 * (0.5 * (h1_m + h2_m)), 6)
            hop_status = "partial"
        else:
            h1_m, h2_m, mh_bal, hop_status = None, None, 0.0, "missing"

        agg_item = {
            "host_id": hid,
            "arch_id": grp[0]["arch_id"],
            "exp_ids": [r["exp_id"] for r in grp],
            "seeds": list(eval_seeds),
            "planned_seeds": planned_list,
            "unexpected_seeds": unexpected_seeds,
            "unexpected_exp_ids": [by_seed[s]["exp_id"] for s in unexpected_seeds],
            "conflicting_duplicate_seeds": has_conflicting_dup,
            "n_seeds": n_seeds,
            "complete_seeds": complete_seeds,
            "split": sp,
            "steps": steps,
            "batch_size": bs,
            "arena_mix": amix,
            "stage": "long_retrain" if is_long else str(grp[0].get("stage", "evolve")),
            "quality_q": round(q_m, 6),
            "knowledge_mean": round(know_m, 6),
            "direct_swap_both": round(sw_m, 6),
            "hop1_cf_both": h1_m,
            "hop2_cf_both": h2_m,
            "hop2_cf_status": hop_status,
            "multihop_balanced": mh_bal,
            "bytes_read_per_tok": round(b_m, 2),
            "reads_per_eval_pos": round(rf_m, 4),
            "interface_genes": iface_obj,
        }
        if is_long:
            long_retrain_obs.append(agg_item)
        else:
            primary_aggs.append(agg_item)

    top_direct = sorted(
        primary_aggs,
        key=lambda x: (-int(x["complete_seeds"]), -x["direct_swap_both"], -x["quality_q"], x["arch_id"]),
    )[:6]
    top_multihop = sorted(
        [x for x in primary_aggs if x["hop1_cf_both"] is not None and x["hop2_cf_both"] is not None and x["multihop_balanced"] > 0.0],
        key=lambda x: (-int(x["complete_seeds"]), -x["multihop_balanced"], -x["quality_q"], x["arch_id"]),
    )[:6]

    by_host: dict[str, dict[str, Any]] = {}
    for item in primary_aggs:
        hid = item["host_id"]
        hb = by_host.setdefault(hid, {"best_direct": None, "best_multihop": None, "long_retrains": []})
        if hb["best_direct"] is None or (
            (int(item["complete_seeds"]), item["direct_swap_both"], item["quality_q"])
            > (int(hb["best_direct"]["complete_seeds"]), hb["best_direct"]["direct_swap_both"], hb["best_direct"]["quality_q"])
        ):
            hb["best_direct"] = item
        if item["hop1_cf_both"] is not None and item["hop2_cf_both"] is not None and item["multihop_balanced"] > 0.0:
            if hb["best_multihop"] is None or (
                (int(item["complete_seeds"]), item["multihop_balanced"], item["quality_q"])
                > (int(hb["best_multihop"]["complete_seeds"]), hb["best_multihop"]["multihop_balanced"], hb["best_multihop"]["quality_q"])
            ):
                hb["best_multihop"] = item
    for litem in long_retrain_obs:
        hb = by_host.setdefault(litem["host_id"], {"best_direct": None, "best_multihop": None, "long_retrains": []})
        hb["long_retrains"].append(litem)

    return {
        "primary_aggregates": primary_aggs,
        "top_direct_specialists": top_direct,
        "top_multihop_specialists": top_multihop,
        "long_retrain_observations": long_retrain_obs,
        "by_host": by_host,
        "hop2_cf_schema_issues": schema_issues,
        "seed_integrity_issues": seed_integrity_issues,
    }


def recompute_evo10_dev_summaries(store: EverEvoStore, *, batch_id: str = "recomputed") -> dict[str, Any]:
    """Recompute derived Evo10 dev summaries directly from retained raw `evo10` SQLite rows."""
    rows = store.query_experiments(
        source_version="evo10", stable_only=True, include_fixtures=False, include_sealed_holdouts=False
    )
    agg = aggregate_evo10_dev_records(rows)
    if agg["primary_aggregates"] or agg["long_retrain_observations"]:
        store.set_kv(
            "evo10_dev_recovered_interfaces",
            {
                "batch_id": batch_id,
                "top_direct_specialists": agg["top_direct_specialists"][:4],
                "top_multihop_specialists": agg["top_multihop_specialists"][:4],
                "long_retrain_observations": agg["long_retrain_observations"][:4],
                "hop2_cf_schema_issues": agg["hop2_cf_schema_issues"][:8],
                "seed_integrity_issues": agg["seed_integrity_issues"][:8],
            },
        )
    return agg


def _valid_prob_field(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if fv != fv or abs(fv) == float("inf") or fv < 0.0 or fv > 1.0:
        return None
    return fv


def record_causal_feedback_probe_artifact(store: EverEvoStore, artifact_path: Path | str) -> dict[str, Any]:
    """Explicitly validate and ingest a real `probe-feedback` JSON artifact into SQLite for Neural Mechanic evidence.

    Consumes the producer's actual `feedback_probe.py` fields (`direct_both_3pair`, `hop1_cf_both`, `hop2_cf_both`),
    preserves true `0.0`, validates finite `[0, 1]` fractions, required intervention coverage, and sham sanity,
    retains the `split` & artifact identity (keeping smoke evidence distinct from dev claims), and rejects empty
    or invalid artifacts with `ValueError`!
    """
    p = Path(artifact_path).resolve()
    data = _read_json(p)
    if not isinstance(data, dict) or not isinstance(data.get("per_seed"), list) or len(data["per_seed"]) == 0:
        raise ValueError(f"Invalid or empty causal feedback probe artifact (non-empty per_seed required): {p}")

    req_modes = ("intact", "sham", "zero_query_a_state", "shuffle_query_a_state")
    split_lbl = str(data.get("split") or "unknown").strip().lower()
    per_seed_summaries: list[dict[str, Any]] = []
    n_valid_metrics = 0

    for idx_s, ps in enumerate(data["per_seed"][:8]):
        if not isinstance(ps, dict):
            raise ValueError(f"Invalid seed entry at per_seed[{idx_s}] in {p}")
        ivs_raw = ps.get("d17194ce_tokst_rec_upd_interventions")
        if not isinstance(ivs_raw, dict):
            raise ValueError(f"Missing d17194ce_tokst_rec_upd_interventions at per_seed[{idx_s}] in {p}")
        missing_modes = [m for m in req_modes if not isinstance(ivs_raw.get(m), dict)]
        if missing_modes:
            raise ValueError(f"Incomplete intervention coverage at per_seed[{idx_s}] in {p}: missing {missing_modes}")
        sham_zero = ps.get("sham_sanity_exact_zero")
        if sham_zero is not True:
            raise ValueError(f"Sham sanity failed or missing at per_seed[{idx_s}] in {p}: sham_sanity_exact_zero={sham_zero!r}")
        sham_logit = ps.get("sham_max_abs_logit_diff")
        if sham_logit is not None:
            try:
                sl_f = float(sham_logit)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid sham_max_abs_logit_diff at per_seed[{idx_s}] in {p}") from exc
            if sl_f != sl_f or sl_f > 1e-6:
                raise ValueError(f"Non-zero sham_max_abs_logit_diff={sl_f} at per_seed[{idx_s}] in {p}")

        parsed_ivs: dict[str, dict[str, float]] = {}
        for mode_k in req_modes:
            iv = ivs_raw[mode_k]
            d_raw = iv.get("direct_both_3pair")
            if d_raw is None and isinstance(iv.get("direct_swap"), dict):
                d_raw = iv["direct_swap"].get("both_correct_frac")
            h1_raw = iv.get("hop1_cf_both")
            h2_raw = iv.get("hop2_cf_both")
            if (h1_raw is None or h2_raw is None) and isinstance(iv.get("hop2_cf"), dict):
                ex_h = extract_hop2_cf_scores(iv.get("hop2_cf"))
                if h1_raw is None:
                    h1_raw = ex_h["hop1_cf_both"]
                if h2_raw is None:
                    h2_raw = ex_h["hop2_cf_both"]

            d_val = _valid_prob_field(d_raw)
            h1_val = _valid_prob_field(h1_raw)
            h2_val = _valid_prob_field(h2_raw)
            if d_val is None or h1_val is None or h2_val is None:
                raise ValueError(
                    f"Missing or invalid intervention fraction at per_seed[{idx_s}].{mode_k} in {p}: "
                    f"direct={d_raw!r}, hop1={h1_raw!r}, hop2={h2_raw!r}"
                )
            parsed_ivs[mode_k] = {
                "direct_both": d_val,
                "hop1_cf_both": h1_val,
                "hop2_cf_both": h2_val,
            }
            n_valid_metrics += 3

        per_seed_summaries.append({
            "seed": ps.get("seed"),
            "sham_sanity_exact_zero": True,
            "sham_max_abs_logit_diff": float(sham_logit) if sham_logit is not None else None,
            "interventions": parsed_ivs,
        })

    if not per_seed_summaries or n_valid_metrics == 0:
        raise ValueError(f"No valid causal intervention scores extracted from {p}")

    entry = {
        "source_artifact": str(p),
        "artifact_name": p.name,
        "artifact_sha256": canonical_sha256(data),
        "host_id": str(data.get("host_id") or "host_evo8_d17194ce"),
        "split": split_lbl,
        "smoke_only_not_dev": bool(split_lbl != "dev"),
        "steps": int(data.get("steps", 0) or 0),
        "n_seeds": len(per_seed_summaries),
        "n_valid_metrics": int(n_valid_metrics),
        "per_seed_summary": per_seed_summaries,
        "recorded_utc": utc_now(),
    }
    cur = list(store.get_kv("causal_feedback_probes", []) or [])
    cur = [x for x in cur if x.get("artifact_sha256") != entry["artifact_sha256"]]
    cur.append(entry)
    store.set_kv("causal_feedback_probes", cur[-8:])
    return entry
