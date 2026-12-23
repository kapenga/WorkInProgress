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

from ever_evo.config import canonical_sha256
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
    # Recover exact Evo10 development interface genes (direct specialist vs multi-hop state-aware specialist)
    # strictly from non-sealed dev rows so downstream blueprints & DeepSeek see exact bias/delay/dim genes!
    by_iface: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        if not rec["stable"] or rec["mode"] != "learned_access":
            continue
        iface_obj = (rec.get("genome") or {}).get("interface")
        if not isinstance(iface_obj, dict):
            continue
        ik = (str(rec["host_id"]), canonical_sha256(iface_obj))
        by_iface.setdefault(ik, []).append(rec)

    recovered_specialists: list[dict[str, Any]] = []
    for (hid, _), grp in sorted(by_iface.items()):
        iface_obj = dict((grp[0].get("genome") or {}).get("interface") or {})
        q_m = sum(float(r["metrics"].get("quality_q", 0.0)) for r in grp) / len(grp)
        know_m = sum(float(r["metrics"].get("knowledge_mean", 0.0)) for r in grp) / len(grp)
        sw_m = sum(float((r["metrics"].get("world_swap_probe") or {}).get("both_correct_frac", 0.0)) for r in grp) / len(grp)
        h1_m = sum(float((r["metrics"].get("hop2_cf_probe") or {}).get("hop1_cf_both_correct_frac", 0.0)) for r in grp) / len(grp)
        h2_m = sum(float((r["metrics"].get("hop2_cf_probe") or {}).get("hop2_cf_both_correct_frac", 0.0)) for r in grp) / len(grp)
        b_m = sum(float((r["metrics"].get("reg_telemetry") or {}).get("bytes_read_per_tok", 0.0)) for r in grp) / len(grp)
        recovered_specialists.append({
            "host_id": hid,
            "arch_id": grp[0]["arch_id"],
            "exp_ids": [r["exp_id"] for r in grp],
            "n_seeds": len(grp),
            "quality_q": round(q_m, 6),
            "knowledge_mean": round(know_m, 6),
            "direct_swap_both": round(sw_m, 6),
            "hop1_cf_both": round(h1_m, 6),
            "hop2_cf_both": round(h2_m, 6),
            "bytes_read_per_tok": round(b_m, 2),
            "interface_genes": iface_obj,
        })
    top_direct_evo10 = sorted(recovered_specialists, key=lambda x: (-x["direct_swap_both"], -x["quality_q"]))[:4]
    top_multihop_evo10 = sorted(
        [x for x in recovered_specialists if (x["hop1_cf_both"] + x["hop2_cf_both"]) > 0.0],
        key=lambda x: (-(min(x["hop1_cf_both"], x["hop2_cf_both"]) + 0.5 * (x["hop1_cf_both"] + x["hop2_cf_both"])), -x["quality_q"]),
    )[:4]
    if recovered_specialists:
        store.set_kv(
            "evo10_dev_recovered_interfaces",
            {
                "batch_id": b_id,
                "top_direct_specialists": top_direct_evo10,
                "top_multihop_specialists": top_multihop_evo10,
            },
        )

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
        "recovered_direct_specialists": len(top_direct_evo10),
        "recovered_multihop_specialists": len(top_multihop_evo10),
    }
    store.record_import_reconciliation(b_id, "evo10", str(run_dir), summary)
    return summary
