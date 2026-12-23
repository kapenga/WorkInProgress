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


def evo10_scientific_payload(rec: dict[str, Any], *, include_arch_id: bool = True) -> dict[str, Any]:
    """Canonical scientific payload of an Evo10 observation for order-independent duplicate/conflict checks.

    Includes protocol, stability, quarantine/abort state, horizon/long-retrain class, genome/interface,
    every ranking metric, and cost. Ignores incidental filenames, job_id/exp_id, import_batch_id, and timestamps.
    """
    proto = dict(rec.get("protocol") or {})
    if isinstance(proto.get("planned_dev_seeds"), list):
        proto["planned_dev_seeds"] = sorted(set(int(s) for s in proto["planned_dev_seeds"]))
    payload: dict[str, Any] = {
        "host_id": str(rec.get("host_id", "")),
        "mode": str(rec.get("mode", "")),
        "split": str(rec.get("split", proto.get("split", "dev"))),
        "rung": int(rec.get("rung", 2)),
        "seed": int(rec.get("seed", 0)),
        "is_long_retrain": str(rec.get("stage", "")) == "long_retrain",
        "stable": bool(rec.get("stable", False)),
        "quarantined": bool(rec.get("quarantined", False)),
        "abort_reason": str(rec.get("abort_reason") or ""),
        "genome": rec.get("genome") or {},
        "protocol": proto,
        "metrics": rec.get("metrics") or {},
        "cost": rec.get("cost") or {},
    }
    if include_arch_id:
        payload["arch_id"] = str(rec.get("arch_id", ""))
        payload["canonical_hash"] = str(rec.get("canonical_hash", ""))
    return payload


def evo10_scientific_payload_sha256(rec: dict[str, Any], *, include_arch_id: bool = True) -> str:
    return canonical_sha256(evo10_scientific_payload(rec, include_arch_id=include_arch_id))


def import_evo10_dev_archive(
    store: EverEvoStore,
    run_dir: Path | None,
    *,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Read-only importer for completed Evo10 DEVELOPMENT records (`controls/`, `panel/`, `evolve/`, `long_retrain/`).

    Strictly skips `transfer_test/` and any `final=True` holdout record! Runs cleanly without error if
    `run_dir` is None or does not exist yet.

    v8 order-independent integrity guarantees:
      - Compares duplicate observations sharing a `row_key` BEFORE bulk insertion AND against already-stored
        SQLite rows on reimport, hashing full scientific payload (protocol, stability, genome, every metric, cost)
        while ignoring incidental filenames, job_ids, and timestamps.
      - Collapses scientifically equivalent duplicate copies idempotently.
      - Persists conflicting duplicate copies in `kv_state["evo10_import_conflicts"]` (order-independent sorted
        hashes/exp_ids/values), quarantines any previously stored conflicting row, and excludes conflicting
        observations from complete primary rankings until resolved.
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
            if bool(row.get("final", False)) or str(row.get("split") or "").lower() == "test":
                skipped_sealed += 1
                continue
            host_id = str(row.get("host_id") or "")
            mode = str(row.get("mode") or "")
            iface_id = str(row.get("interface_id") or mode)
            seed = int(row.get("seed") if row.get("seed") is not None else 0)
            split = str(row.get("split") or "dev")
            steps = int(row.get("steps") if row.get("steps") is not None else (cfg.get("steps") or 1800))
            arch_id = f"{host_id}__{mode}__{iface_id}"
            row_key = f"evo10:{arch_id}:st{steps}:s{seed}:{split}"
            exp_id = f"evo10:{row.get('job_id') or arch_id}"
            stable = bool(row.get("stable", False))
            if not stable:
                unstable_cnt += 1
            stage_counts[sub] += 1

            iface = row.get("interface")
            canon_hash = canonical_sha256({"host_id": host_id, "mode": mode, "interface": iface})
            protocol = {
                "source_evo_version": "evo10",
                "arena_version": str(row.get("arena_version") or cfg.get("arena_version") or "evo10_nmlabs_register_interface_v2"),
                "arena_mix": str(row.get("arena_mix") or cfg.get("arena_mix") or "v5_reasoning"),
                "split": split,
                "steps": steps,
                "steps_done": int(row.get("steps_done") or 0),
                "batch_size": int(cfg.get("batch_size") or 128),
                "planned_dev_seeds": list(cfg.get("seeds") or [4201, 4202]),
                "train_precision": str(row.get("train_precision") or "unknown"),
                "eval_precision": str(row.get("eval_precision") or "unknown"),
                "allow_tf32": bool(row.get("allow_tf32", False)),
                "device": str(row.get("device") or "unknown"),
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
            if isinstance(row.get("query_state_interventions"), dict) and row.get("query_state_interventions"):
                metrics["query_state_interventions"] = row["query_state_interventions"]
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
                "quarantined": bool(str(row.get("failure_kind") or "").startswith("worker_")),
                "abort_reason": str(row.get("abort_reason") or ""),
                "origin": str(row.get("origin") or sub),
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

    # Order-independent scientific payload check BEFORE bulk insert AND against stored SQLite rows on reimport!
    existing_rows = store.query_experiments(
        source_version="evo10",
        stable_only=False,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=True,
    )
    existing_by_key: dict[str, dict[str, Any]] = {str(r["row_key"]): r for r in existing_rows}
    existing_conflicts: dict[str, dict[str, Any]] = dict(store.get_kv("evo10_import_conflicts", {}) or {})
    conflicts_changed = False

    incoming_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        incoming_by_key[str(rec["row_key"])].append(rec)

    clean_to_insert: list[dict[str, Any]] = []
    collapsed_equivalent_duplicates = 0
    already_stored_equivalent = 0
    conflicting_keys_in_batch: list[str] = []
    quarantined_existing_on_conflict = 0

    for rk in sorted(incoming_by_key.keys()):
        inc_list = incoming_by_key[rk]
        ex_rec = existing_by_key.get(rk)
        prev_cf = existing_conflicts.get(rk)

        all_hashes: set[str] = set()
        obs_for_meta: list[dict[str, Any]] = []
        if prev_cf is not None:
            all_hashes.update(str(h) for h in (prev_cf.get("distinct_payload_hashes") or []))
        elif ex_rec is not None:
            all_hashes.add(evo10_scientific_payload_sha256(ex_rec))
            obs_for_meta.append(ex_rec)

        for rec in inc_list:
            all_hashes.add(evo10_scientific_payload_sha256(rec))
            obs_for_meta.append(rec)

        if len(all_hashes) == 1 and prev_cf is None:
            if ex_rec is not None:
                already_stored_equivalent += len(inc_list)
            else:
                rep = min(inc_list, key=lambda r: (str(r.get("exp_id", "")), str(r.get("row_key", ""))))
                clean_to_insert.append(rep)
                collapsed_equivalent_duplicates += max(0, len(inc_list) - 1)
        else:
            conflicting_keys_in_batch.append(rk)
            if ex_rec is not None and not bool(ex_rec.get("quarantined", False)):
                if store.quarantine_experiment_row(rk, abort_reason="conflicting_duplicate_seed_rows"):
                    quarantined_existing_on_conflict += 1

            iface_hashes: set[str] = set(str(x) for x in ((prev_cf or {}).get("interface_hashes") or []))
            stages: set[str] = set(str(x) for x in ((prev_cf or {}).get("stages") or []))
            is_long_flags: set[bool] = set(bool(x) for x in ((prev_cf or {}).get("is_long_flags") or []))
            exp_ids: set[str] = set(str(x) for x in ((prev_cf or {}).get("exp_ids") or []))
            q_vals: set[float] = set(float(x) for x in ((prev_cf or {}).get("quality_q_values") or []))
            stable_vals: set[bool] = set(bool(x) for x in ((prev_cf or {}).get("stable_values") or []))
            steps_vals: set[int] = set(int(x) for x in ((prev_cf or {}).get("steps_values") or []))

            rep0 = obs_for_meta[0]
            for ob in obs_for_meta:
                iface_o = (ob.get("genome") or {}).get("interface")
                if isinstance(iface_o, dict):
                    iface_hashes.add(canonical_sha256(iface_o))
                st_str = str(ob.get("stage", ""))
                if st_str:
                    stages.add(st_str)
                is_long_flags.add(st_str == "long_retrain")
                if ob.get("exp_id"):
                    exp_ids.add(str(ob["exp_id"]))
                q_vals.add(round(float((ob.get("metrics") or {}).get("quality_q", 0.0) or 0.0), 6))
                stable_vals.add(bool(ob.get("stable", False)))
                steps_vals.add(int((ob.get("protocol") or {}).get("steps", 0) or 0))

            existing_conflicts[rk] = {
                "row_key": rk,
                "host_id": str((prev_cf or {}).get("host_id") or rep0.get("host_id", "")),
                "arch_id": str((prev_cf or {}).get("arch_id") or rep0.get("arch_id", "")),
                "mode": str((prev_cf or {}).get("mode") or rep0.get("mode", "")),
                "split": str((prev_cf or {}).get("split") or rep0.get("split", "dev")),
                "seed": int((prev_cf or {}).get("seed") if prev_cf is not None else rep0.get("seed", 0)),
                "steps": int(min(steps_vals)) if steps_vals else 0,
                "steps_values": sorted(steps_vals),
                "interface_hashes": sorted(iface_hashes),
                "stages": sorted(stages),
                "is_long_flags": sorted(is_long_flags),
                "stable_values": sorted(stable_vals),
                "issue": "conflicting_duplicate_seed_rows",
                "distinct_payload_hashes": sorted(all_hashes),
                "n_distinct_payloads": len(all_hashes),
                "exp_ids": sorted(exp_ids),
                "quality_q_values": sorted(q_vals),
            }
            conflicts_changed = True

    if conflicts_changed:
        store.set_kv("evo10_import_conflicts", existing_conflicts)

    inserted, skipped_db = store.record_experiments_bulk(clean_to_insert)
    skipped_existing = int(skipped_db + already_stored_equivalent + collapsed_equivalent_duplicates)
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
        "collapsed_equivalent_duplicates": int(collapsed_equivalent_duplicates),
        "conflicting_duplicate_keys": int(len(conflicting_keys_in_batch)),
        "quarantined_existing_on_conflict": int(quarantined_existing_on_conflict),
        "total_recorded_import_conflicts": int(len(existing_conflicts)),
        "unstable_rows": int(unstable_cnt),
        "sealed_final_rows_skipped": int(skipped_sealed),
        "sealed_transfer_test_files_excluded": int(sealed_transfer_files),
        "recovered_direct_specialists": len(recomp["top_direct_specialists"]),
        "recovered_multihop_specialists": len(recomp["top_multihop_specialists"]),
        "long_retrain_observations": len(recomp["long_retrain_observations"]),
        "unexpected_observations": len(recomp["unexpected_observations"]),
        "conflicted_observations": len(recomp["conflicted_observations"]),
        "hop2_cf_schema_issues": len(recomp["hop2_cf_schema_issues"]),
        "seed_integrity_issues": len(recomp["seed_integrity_issues"]),
    }
    store.record_import_reconciliation(b_id, "evo10", str(run_dir), summary)
    return summary


def aggregate_evo10_dev_records(
    rows: list[dict[str, Any]],
    *,
    import_conflicts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Single shared protocol-separated, seed-deduplicated aggregator for Evo10 development records.

    Guarantees (v6-v8):
      - Separates experiment protocols and step horizons (`(host_id, iface_hash, split, steps, batch_size, arena_mix, is_long_retrain)`)
        so 3,600-step retrains NEVER merge into 1,800-step discovery groups!
      - Deduplicates scientifically equivalent seed copies idempotently and excludes conflicting seed copies
        (both in-batch/cross-key and import-recorded `import_conflicts`) order-independently from primary rankings!
      - Keeps groups with ZERO matched planned seeds strictly OUT of primary rankings (`top_direct_specialists`,
        `top_multihop_specialists`, `by_host[*]["best_*"]`), while retaining diagnostics in `unexpected_observations`
        and `seed_integrity_issues`!
      - Extracts two-hop counterfactual scores exclusively via `extract_hop2_cf_scores` (supporting the real
        nested `hop1_only_cf.both_correct_frac`/`hop2_only_cf.both_correct_frac` format and flagging missing/invalid/conflict honestly!).
      - Derives BOTH `evo10_dev_recovered_interfaces` AND `ResearchToolbox` `evo10_dev_by_host` from the EXACT SAME aggregates!
    """
    conflicts_map: dict[str, dict[str, Any]] = dict(import_conflicts or {})
    conflicted_row_keys = set(conflicts_map.keys())
    groups: dict[tuple[Any, ...], dict[int, list[dict[str, Any]]]] = {}
    schema_issues: list[dict[str, Any]] = []
    seed_integrity_issues: list[dict[str, Any]] = []

    for rec in rows:
        if not bool(rec.get("stable", False)):
            continue
        if bool(rec.get("quarantined", False)):
            continue
        if str(rec.get("row_key", "")) in conflicted_row_keys:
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
    unexpected_obs: list[dict[str, Any]] = []
    conflicted_obs: list[dict[str, Any]] = []
    matched_conflict_keys: set[str] = set()

    for gkey, by_seed_lists in sorted(groups.items()):
        hid, iface_hash, sp, steps, bs, amix, is_long, planned_tuple = gkey
        by_seed: dict[int, dict[str, Any]] = {}
        has_conflicting_dup = False
        conflicted_seeds: set[int] = set()

        # Check import-level persisted conflicts that belong to this `(host_id, interface_hash, split, steps, is_long)` group!
        for rk, cf in sorted(conflicts_map.items()):
            if str(cf.get("mode", "")) != "learned_access":
                continue
            if str(cf.get("host_id", "")) != hid or str(cf.get("split", "dev")) != sp:
                continue
            cf_ifaces = set(str(x) for x in (cf.get("interface_hashes") or ()))
            cf_steps = set(int(x) for x in (cf.get("steps_values") or [cf.get("steps", 0)]))
            cf_long = set(bool(x) for x in (cf.get("is_long_flags") or [False]))
            if iface_hash in cf_ifaces and steps in cf_steps and is_long in cf_long:
                matched_conflict_keys.add(rk)
                has_conflicting_dup = True
                conflicted_seeds.add(int(cf.get("seed", 0)))
                seed_integrity_issues.append(dict(cf))

        # Check in-memory / cross-row_key duplicate seed conflicts using FULL scientific payload!
        for sd, slist in sorted(by_seed_lists.items()):
            if sd in conflicted_seeds:
                continue
            if len(slist) > 1:
                payload_hashes = {evo10_scientific_payload_sha256(x, include_arch_id=False) for x in slist}
                if len(payload_hashes) > 1:
                    has_conflicting_dup = True
                    conflicted_seeds.add(sd)
                    seed_integrity_issues.append({
                        "host_id": hid,
                        "seed": sd,
                        "steps": steps,
                        "issue": "conflicting_duplicate_seed_rows",
                        "exp_ids": sorted(str(x.get("exp_id", "")) for x in slist),
                        "distinct_payload_hashes": sorted(payload_hashes),
                        "quality_q_values": sorted({
                            round(float((x.get("metrics") or {}).get("quality_q", 0.0) or 0.0), 6) for x in slist
                        }),
                    })
                    continue
            by_seed[sd] = min(slist, key=lambda x: str(x.get("exp_id", "")))

        planned_list = list(planned_tuple)
        all_received_seeds = sorted(by_seed.keys())
        has_zero_planned_seeds = False
        if planned_list and not is_long:
            planned_set = set(planned_list)
            matched_seeds = [sd for sd in planned_list if sd in by_seed]
            unexpected_seeds = [sd for sd in all_received_seeds if sd not in planned_set]
            has_zero_planned_seeds = (len(matched_seeds) == 0) and (not has_conflicting_dup)
            complete_seeds = (not has_conflicting_dup) and (len(matched_seeds) == len(planned_list))
            # NEVER fall back to unexpected seeds for primary rankings!
            eval_seeds = list(matched_seeds)
            if unexpected_seeds:
                seed_integrity_issues.append({
                    "host_id": hid,
                    "steps": steps,
                    "issue": "unexpected_seed_outside_plan",
                    "planned_seeds": planned_list,
                    "unexpected_seeds": unexpected_seeds,
                    "exp_ids": sorted(str(by_seed[s].get("exp_id", "")) for s in unexpected_seeds),
                })
        else:
            matched_seeds = all_received_seeds
            unexpected_seeds = []
            complete_seeds = (not has_conflicting_dup) and (len(all_received_seeds) >= (1 if is_long else 2))
            eval_seeds = list(all_received_seeds)

        grp = [by_seed[sd] for sd in eval_seeds]
        meta_pool = grp if grp else [r for slist in by_seed_lists.values() for r in slist]
        rep_meta = min(meta_pool, key=lambda r: str(r.get("exp_id", "")))
        iface_obj = dict((rep_meta.get("genome") or {}).get("interface") or {})
        n_seeds = len(grp)

        if n_seeds > 0:
            q_m: float | None = round(sum(float((r.get("metrics") or {}).get("quality_q", 0.0)) for r in grp) / n_seeds, 6)
            know_m: float | None = round(sum(float((r.get("metrics") or {}).get("knowledge_mean", 0.0)) for r in grp) / n_seeds, 6)
            sw_m: float | None = round(
                sum(float(((r.get("metrics") or {}).get("world_swap_probe") or {}).get("both_correct_frac", 0.0)) for r in grp) / n_seeds,
                6,
            )
            b_m: float | None = round(
                sum(float(((r.get("metrics") or {}).get("reg_telemetry") or {}).get("bytes_read_per_tok", 0.0)) for r in grp) / n_seeds,
                2,
            )
            rf_m: float | None = round(
                sum(float(((r.get("metrics") or {}).get("reg_telemetry") or {}).get("reads_per_eval_pos", 0.0)) for r in grp) / n_seeds,
                4,
            )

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
        else:
            q_m, know_m, sw_m, b_m, rf_m = None, None, None, None, None
            h1_m, h2_m, mh_bal, hop_status = None, None, 0.0, "excluded_integrity"

        eligible_for_primary_ranking = (
            (not is_long)
            and (not has_conflicting_dup)
            and (not has_zero_planned_seeds)
            and (n_seeds > 0)
        )

        agg_item = {
            "host_id": hid,
            "arch_id": rep_meta["arch_id"],
            "exp_ids": [r["exp_id"] for r in grp],
            "seeds": list(eval_seeds),
            "planned_seeds": planned_list,
            "unexpected_seeds": unexpected_seeds,
            "unexpected_exp_ids": sorted(str(by_seed[s]["exp_id"]) for s in unexpected_seeds),
            "conflicted_seeds": sorted(conflicted_seeds),
            "conflicting_duplicate_seeds": has_conflicting_dup,
            "eligible_for_primary_ranking": eligible_for_primary_ranking,
            "n_seeds": n_seeds,
            "complete_seeds": complete_seeds,
            "split": sp,
            "steps": steps,
            "batch_size": bs,
            "arena_mix": amix,
            "stage": "long_retrain" if is_long else str(rep_meta.get("stage", "evolve")),
            "quality_q": q_m,
            "knowledge_mean": know_m,
            "direct_swap_both": sw_m,
            "hop1_cf_both": h1_m,
            "hop2_cf_both": h2_m,
            "hop2_cf_status": hop_status,
            "multihop_balanced": mh_bal,
            "bytes_read_per_tok": b_m,
            "reads_per_eval_pos": rf_m,
            "interface_genes": iface_obj,
        }
        if is_long:
            if has_conflicting_dup:
                conflicted_obs.append(agg_item)
            else:
                long_retrain_obs.append(agg_item)
        elif has_zero_planned_seeds:
            unexpected_obs.append(agg_item)
        else:
            primary_aggs.append(agg_item)
            if has_conflicting_dup:
                conflicted_obs.append(agg_item)

    # Surface any remaining persisted import conflicts whose rows had zero unconflicted survivors!
    for rk, cf in sorted(conflicts_map.items()):
        if rk not in matched_conflict_keys:
            cf_copy = dict(cf)
            seed_integrity_issues.append(cf_copy)
            conflicted_obs.append(cf_copy)

    rankable_primary = [x for x in primary_aggs if x["eligible_for_primary_ranking"]]

    top_direct = sorted(
        rankable_primary,
        key=lambda x: (-int(x["complete_seeds"]), -float(x["direct_swap_both"] or 0.0), -float(x["quality_q"] or 0.0), x["arch_id"]),
    )[:6]
    top_multihop = sorted(
        [x for x in rankable_primary if x["hop1_cf_both"] is not None and x["hop2_cf_both"] is not None and x["multihop_balanced"] > 0.0],
        key=lambda x: (-int(x["complete_seeds"]), -x["multihop_balanced"], -float(x["quality_q"] or 0.0), x["arch_id"]),
    )[:6]

    by_host: dict[str, dict[str, Any]] = {}
    for item in rankable_primary:
        hid = item["host_id"]
        hb = by_host.setdefault(hid, {"best_direct": None, "best_multihop": None, "long_retrains": []})
        if hb["best_direct"] is None or (
            (int(item["complete_seeds"]), float(item["direct_swap_both"] or 0.0), float(item["quality_q"] or 0.0))
            > (
                int(hb["best_direct"]["complete_seeds"]),
                float(hb["best_direct"]["direct_swap_both"] or 0.0),
                float(hb["best_direct"]["quality_q"] or 0.0),
            )
        ):
            hb["best_direct"] = item
        if item["hop1_cf_both"] is not None and item["hop2_cf_both"] is not None and item["multihop_balanced"] > 0.0:
            if hb["best_multihop"] is None or (
                (int(item["complete_seeds"]), item["multihop_balanced"], float(item["quality_q"] or 0.0))
                > (
                    int(hb["best_multihop"]["complete_seeds"]),
                    hb["best_multihop"]["multihop_balanced"],
                    float(hb["best_multihop"]["quality_q"] or 0.0),
                )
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
        "unexpected_observations": unexpected_obs,
        "conflicted_observations": conflicted_obs,
        "by_host": by_host,
        "hop2_cf_schema_issues": schema_issues,
        "seed_integrity_issues": seed_integrity_issues,
    }


def recompute_evo10_dev_summaries(store: EverEvoStore, *, batch_id: str = "recomputed") -> dict[str, Any]:
    """Recompute derived Evo10 dev summaries directly from retained raw `evo10` SQLite rows + persisted conflicts."""
    rows = store.query_experiments(
        source_version="evo10",
        stable_only=True,
        include_fixtures=False,
        include_sealed_holdouts=False,
        include_quarantined=False,
    )
    import_conflicts = store.get_kv("evo10_import_conflicts", {}) or {}
    agg = aggregate_evo10_dev_records(rows, import_conflicts=import_conflicts)
    if (
        agg["primary_aggregates"]
        or agg["long_retrain_observations"]
        or agg["unexpected_observations"]
        or agg["conflicted_observations"]
        or agg["seed_integrity_issues"]
    ):
        store.set_kv(
            "evo10_dev_recovered_interfaces",
            {
                "batch_id": batch_id,
                "top_direct_specialists": agg["top_direct_specialists"][:4],
                "top_multihop_specialists": agg["top_multihop_specialists"][:4],
                "long_retrain_observations": agg["long_retrain_observations"][:4],
                "unexpected_observations": agg["unexpected_observations"][:4],
                "conflicted_observations": agg["conflicted_observations"][:4],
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
