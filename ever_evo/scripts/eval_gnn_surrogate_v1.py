#!/usr/bin/env python3
"""Read-only Walk-Forward Scientific Evaluation of NM Labs Uncertainty-Aware GNN Surrogate Ensemble.

Evaluates `SurrogateEnsembleV1` strictly chronologically on real measured Ever_Evo SQLite databases
(e.g. `runs/ever_evo_prod_v1/ever_evo_live.sqlite`) with ZERO impact on any running process:
  1. Trains 5-member GNN ensemble on the earliest `train_frac` (default 70%) unique architectures.
  2. Evaluates cold on the unseen final 30% architectures (zero seed/hash leakage).
  3. Reports:
       - Per-axis Spearman rank correlation & MAE (Q, Leg, Know, Swap, H1CF, H2CF, PreB)
       - Stability vs Blowup AUROC
       - Overfitting check (Train vs Test Spearman & per-family MAE across all 5 recurrent families)
       - Uncertainty calibration (mean sigma on Vault aliens & unseen families + error-vs-sigma correlation)
       - Breakthrough Survival Audit at skip = 30%, 50%, 70% WITH the 20% high-certainty balance floor!

Usage:
  python scripts/eval_gnn_surrogate_v1.py runs/ever_evo_prod_v1/ever_evo_live.sqlite --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ever_evo.surrogate import (
    REG_TARGETS_V1,
    SurrogateEnsembleV1,
    load_ever_evo_r2_dataset_from_sqlite,
    select_surrogate_batch,
)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U AUROC
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def evaluate_walkforward(
    db_path: Path,
    *,
    train_frac: float = 0.70,
    n_members: int = 5,
    epochs: int = 45,
    dim: int | None = None,
    device_str: str = "cpu",
    out_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    records, vault_hashes = load_ever_evo_r2_dataset_from_sqlite(db_path, dim=dim)
    n_tot = len(records)
    if n_tot < 20:
        raise RuntimeError(f"Need >= 20 unique R2 architectures in {db_path} (found {n_tot})")

    split_i = max(12, min(n_tot - 8, int(round(n_tot * float(train_frac)))))
    tr_recs = records[:split_i]
    te_recs = records[split_i:]

    ens = SurrogateEnsembleV1(n_members=n_members, device_str=device_str, seed=2026)
    fit_info = ens.fit(tr_recs, epochs=epochs)

    tr_preds = ens.predict([r["feat"] for r in tr_recs])
    te_preds = ens.predict([r["feat"] for r in te_recs])

    def _axis_stats(recs: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
        y_st = np.array([1.0 if r["stable"] else 0.0 for r in recs], dtype=np.float64)
        p_st = np.array([p["p_stable_mu"] for p in preds], dtype=np.float64)
        out_m: dict[str, Any] = {
            "n_total": len(recs),
            "n_stable": int(np.sum(y_st > 0.5)),
            "n_unstable": int(np.sum(y_st <= 0.5)),
            "stable_auroc": round(_auroc(y_st, p_st), 4),
        }
        st_idx = [i for i, r in enumerate(recs) if r["stable"]]
        for j, k in enumerate(REG_TARGETS_V1):
            v_idx = [i for i in st_idx if recs[i]["target_mask"][j] > 0.5]
            if len(v_idx) < 3:
                continue
            yt = np.array([recs[i]["targets"][j] for i in v_idx], dtype=np.float64)
            yp = np.array([preds[i]["mu"][k] for i in v_idx], dtype=np.float64)
            ys = np.array([preds[i]["sigma"][k] for i in v_idx], dtype=np.float64)
            out_m[k] = {
                "spearman": round(_spearman(yt, yp), 4),
                "mae": round(float(np.mean(np.abs(yt - yp))), 4),
                "err_vs_sigma_spearman": round(_spearman(np.abs(yt - yp), ys), 4),
            }
        return out_m

    tr_stats = _axis_stats(tr_recs, tr_preds)
    te_stats = _axis_stats(te_recs, te_preds)

    # Per-family test breakdown (verify zero bias/overfitting against alien families!)
    per_fam: dict[str, Any] = {}
    for fam in sorted({r["family"] for r in te_recs}):
        fi = [i for i, r in enumerate(te_recs) if r["family"] == fam and r["stable"]]
        if not fi:
            continue
        yq = np.array([te_recs[i]["targets"][0] for i in fi])
        pq = np.array([te_preds[i]["mu"]["q"] for i in fi])
        unc = np.array([te_preds[i]["uncertainty_score"] for i in fi])
        per_fam[fam] = {
            "n_stable": len(fi),
            "q_spearman": round(_spearman(yq, pq), 4),
            "q_mae": round(float(np.mean(np.abs(yq - pq))), 4),
            "mean_uncertainty": round(float(np.mean(unc)), 5),
            "mean_ood_dist": round(float(np.mean([te_preds[i]["ood_distance"] for i in fi])), 5),
        }

    # Vault vs non-Vault uncertainty comparison on test split
    v_unc = [te_preds[i]["uncertainty_score"] for i, r in enumerate(te_recs) if r["is_vault"]]
    nv_unc = [te_preds[i]["uncertainty_score"] for i, r in enumerate(te_recs) if not r["is_vault"]]

    # Breakthrough Survival Audit at skip = 30%, 50%, 70% WITH mandatory 20% high-certainty balance floor!
    st_te = [i for i, r in enumerate(te_recs) if r["stable"]]
    top10_q = set(sorted(st_te, key=lambda i: te_recs[i]["targets"][0], reverse=True)[: min(10, len(st_te))])
    top10_h2 = set(sorted(st_te, key=lambda i: te_recs[i]["targets"][5], reverse=True)[: min(10, len(st_te))])
    vault_te = {i for i, r in enumerate(te_recs) if r["is_vault"]}
    skip_audits: list[dict[str, Any]] = []
    for skip_target in (0.30, 0.50, 0.70):
        k_keep = max(4, int(round(len(te_recs) * (1.0 - skip_target))))
        sel = select_surrogate_batch(
            te_preds, k_select=k_keep, uncertain_frac=0.45, ucb_frac=0.35, high_certainty_balance_frac=0.20, seed=42,
        )
        kept = set(sel["selected_indices"])
        skipped = set(sel["skipped_indices"])
        skipped_q_max = max((te_recs[i]["targets"][0] for i in skipped if te_recs[i]["stable"]), default=0.0)
        skipped_h2_max = max((te_recs[i]["targets"][5] for i in skipped if te_recs[i]["stable"]), default=0.0)
        kept_unst = sum(1 for i in kept if not te_recs[i]["stable"])
        skip_unst = sum(1 for i in skipped if not te_recs[i]["stable"])
        skip_audits.append({
            "target_skip_frac": skip_target,
            "actual_skip_frac": sel["skipped_frac"],
            "kept_count": len(kept),
            "skipped_count": len(skipped),
            "top10_q_survived": f"{len(top10_q & kept)}/{len(top10_q)}",
            "top10_q_recall": round(len(top10_q & kept) / max(1, len(top10_q)), 4),
            "top10_h2_survived": f"{len(top10_h2 & kept)}/{len(top10_h2)}",
            "top10_h2_recall": round(len(top10_h2 & kept) / max(1, len(top10_h2)), 4),
            "vault_survived": f"{len(vault_te & kept)}/{len(vault_te)}" if vault_te else "0/0",
            "blowups_skipped": f"{skip_unst}/{kept_unst + skip_unst}",
            "best_skipped_q": round(skipped_q_max, 4),
            "best_skipped_h2": round(skipped_h2_max, 4),
            "bucket_sizes": {bk: len(bv) for bk, bv in sel["buckets"].items()},
        })

    report = {
        "db_path": str(db_path),
        "total_unique_r2_archs": n_tot,
        "train_archs": len(tr_recs),
        "test_archs": len(te_recs),
        "train_gens": [tr_recs[0]["gen"], tr_recs[-1]["gen"]],
        "test_gens": [te_recs[0]["gen"], te_recs[-1]["gen"]],
        "fit_summary": fit_info,
        "train_metrics": tr_stats,
        "test_metrics": te_stats,
        "per_family_test": per_fam,
        "uncertainty_vault_vs_other": {
            "vault_n": len(v_unc),
            "vault_mean_unc": round(float(np.mean(v_unc)), 5) if v_unc else None,
            "other_mean_unc": round(float(np.mean(nv_unc)), 5) if nv_unc else None,
        },
        "skip_policy_audits": skip_audits,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("db_path", type=Path, help="Path to Ever_Evo SQLite DB (read-only)")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rep = evaluate_walkforward(
        args.db_path,
        train_frac=args.train_frac,
        n_members=args.members,
        epochs=args.epochs,
        dim=args.dim,
        device_str=args.device,
        out_json=args.out_json,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
