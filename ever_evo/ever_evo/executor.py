"""Real Training/Evaluation Executor, Validation Decision Engine, Async Queue Runner & GPU Concurrency Bench.

Retains Evo10's verified scientific evaluation guarantees:
  - Balanced 32-world masked 75/25 causal stream (`build_or_load_stream_v10`, `compute_mixed_ce_loss_v9`)
  - Canonical 3-pair world-swap evaluation (changed, unchanged, flip rate, empty, occupancy-preserving
    factual ROM shuffle, and disabled controls)
  - Second-hop counterfactuals (`hop1_only_cf` & `hop2_only_cf`)
  - Full `Q` breakdown + legacy axes + state bytes + index/payload traffic + useful throughput
  - Matched-capacity fresh-weight comparison on identical training stream & seeds
  - Disposable 1-vs-N concurrent jobs/GPU benchmarker + solo finalist re-timing
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

_ROOT_CANDS = (Path(__file__).resolve().parent.parent / "scripts", Path(__file__).resolve().parent / "scripts")
for _sc in _ROOT_CANDS:
    if _sc.exists() and str(_sc) not in sys.path:
        sys.path.insert(0, str(_sc))

from evo_v4_worker import make_lr_schedule_v4
from evo_v5_reasoning_domains import build_eval_suite_v5, score_axes_v5
from evo_v9_worker import compute_mixed_ce_loss_v9, evaluate_knowledge_suite_v9
from evo_v9_worlds import KNOWLEDGE_TASKS_V9, compute_evo9_fitness
from evo_v10_worker import (
    EXPECTED_SWAP_PAIRS_V10,
    canonicalize_world_swap_probe_v10,
    eval_direct_store_vs_inline_v10,
    eval_second_hop_counterfactual_v10,
    eval_world_swap_extended_v10,
)
from evo_v10_worlds import ARENA_V10_VERSION, build_knowledge_suite_v10, build_or_load_stream_v10
from ever_evo.config import CampaignPolicy, EverEvoConfig, PromotionPolicy, canonical_sha256
from ever_evo.db import EverEvoStore, utc_now
from ever_evo.graph_ir import (
    BlueprintSpec,
    CompiledEverEvoModel,
    EverEvoGraph,
    GraphEdgeV1,
    GraphNodeV1,
    PortSpec,
    build_seed_blueprint_library,
    duplicate_component,
    insert_component,
    make_internal_register_recurrent_host,
    verify_graph_v1,
)


def build_matched_capacity_control_graph(
    candidate_graph: EverEvoGraph,
    *,
    target_host: str,
    dim: int,
    blueprint: BlueprintSpec,
) -> EverEvoGraph:
    """Build a matched-capacity neutral control inserting a simple `silu -> linear` block of matching
    node count/dim into the exact same host & attachment site as `candidate_graph`."""
    host_g = make_internal_register_recurrent_host(target_host, dim=dim)
    n_sub = max(1, len((blueprint.constituent_graph or {}).get("nodes", [])) or 2)
    ctrl_nodes = [{"dim": int(dim), "op": ("silu" if i % 2 == 0 else "linear"), "bound": "rmsnorm", "init_mode": "zeros"} for i in range(n_sub)]
    ctrl_edges = [{"src": i, "dst": i + 1, "delay": 0, "etype": "linear", "port": 0} for i in range(n_sub - 1)]
    neutral_bp = BlueprintSpec(
        blueprint_id="bp_control_matched_silu_v1",
        version=1,
        name=f"Matched-Capacity Neutral Control ({n_sub}N)",
        kind="subgraph",
        input_ports=[PortSpec("x_in", dim, "activation")],
        output_ports=[PortSpec("h_out", dim, "activation")],
        shape_rules={"conversion": "linear_proj"},
        delay_semantics={"max_internal_delay": 0, "has_internal_feedback_cycle": False, "state_floats": 0},
        init_policy="zeros",
        permitted_mutations=[],
        constituent_graph={"entry_nodes": [0], "exit_node": n_sub - 1, "nodes": ctrl_nodes, "edges": ctrl_edges},
        parentage={"source_arch_ids": ["matched_control"], "parent_blueprints": [], "weights_inherited": False},
        evidence_ids=[],
        cost={"state_floats": 0, "register_backend": "none", "bytes_per_read": 0},
        validation_status="established",
        approximation_note="matched_capacity_neutral_control",
    )
    ctrl_g = insert_component(host_g, neutral_bp, attach_src=1, attach_dst=4, as_composite=True)
    return EverEvoGraph(
        nodes=ctrl_g.nodes,
        edges=ctrl_g.edges,
        name=f"{target_host}_matched_ctrl_{n_sub}N",
        parent_ids=(host_g.canonical_hash,),
        root_founders=host_g.root_founders,
        is_access_disabled_control=False,
        is_historical_control=False,
        metadata={"role": "matched_control", "matched_to": candidate_graph.canonical_hash},
    )


@torch.no_grad()
def _eval_legacy_suite_compact(
    net: CompiledEverEvoModel,
    legacy_suite: dict[str, dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[dict[str, dict[str, float]], float]:
    """Evaluate legacy arena tasks cleanly on `CompiledEverEvoModel` (zero external reads during legacy eval)."""
    net.eval()
    metrics: dict[str, dict[str, float]] = {}
    max_psi = 0.0
    for name, item in legacy_suite.items():
        toks_all = item["tokens"]
        mask_all = item["mask"]
        lo = int(item.get("valid_lo", 0))
        hi = int(item.get("valid_hi", 64))
        n = int(toks_all.shape[0])
        correct = 0.0
        total = 0.0
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            bt = torch.as_tensor(toks_all[s:e], device=device, dtype=torch.long)
            bm = torch.as_tensor(mask_all[s:e], device=device, dtype=torch.bool)
            lg, diag = net.forward_logits(bt, return_diag=True, world_store=None, world_ids=None, disable_reads=True)
            mp = diag.get("max_abs_psi", 0.0)
            max_psi = max(max_psi, float(mp.item()) if isinstance(mp, torch.Tensor) else float(mp))
            pred = lg[:, :, lo:hi].argmax(dim=-1) + lo
            correct += float(((pred == bt) & bm).float().sum().item())
            total += float(bm.float().sum().item())
        metrics[name] = {"accuracy": float(correct / max(1.0, total))}
    return metrics, max_psi


@torch.no_grad()
def _measure_batch1_decode_ms(net: CompiledEverEvoModel, world_store, device: torch.device) -> float:
    net.eval()
    toks = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)
    w0 = torch.zeros((1,), device=device, dtype=torch.long)
    # Warmup
    _, st = net.forward_logits(toks[:, :2], world_store=world_store, world_ids=w0, return_final_state=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    for t in range(2, 10):
        _, st = net.forward_logits(toks[:, t : t + 1], init_state=st, world_store=world_store, world_ids=w0, return_final_state=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round(((time.monotonic() - t0) / 8.0) * 1000.0, 4)


_EVAL_SUITE_CACHE: dict[tuple, tuple[dict[str, Any], dict[str, Any]]] = {}


def _get_cached_eval_suites(split: str, eval_n: int, seed_offset: int, include_4mb: bool, arena_mix: str) -> tuple[dict[str, Any], dict[str, Any]]:
    key = (str(split), int(eval_n), int(seed_offset), bool(include_4mb), str(arena_mix))
    if key not in _EVAL_SUITE_CACHE:
        eb = build_knowledge_suite_v10(
            split=split,
            n_per_task=max(8, int(eval_n)),
            seed_offset=int(seed_offset),
            include_4mb=bool(include_4mb),
        )
        leg_offset = (860_000 if split == "smoke" else 160_000) + int(seed_offset)
        ls = build_eval_suite_v5(
            seed_offset=leg_offset,
            arena_mix=arena_mix,
            n_per_task=max(8, int(eval_n)),
        )
        if len(_EVAL_SUITE_CACHE) > 8:
            _EVAL_SUITE_CACHE.clear()
        _EVAL_SUITE_CACHE[key] = (eb, ls)
    return _EVAL_SUITE_CACHE[key]


def run_ever_evo_trial(
    graph: EverEvoGraph,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    eval_n: int,
    stream_cache_dir: Path,
    split: str = "smoke",
    arena_mix: str = "v5_reasoning",
    lr_peak: float = 1.5e-3,
    device_str: str = "cpu",
    include_4mb: bool = False,
    seed_offset: int = 0,
    exp_id: str = "",
    role: str = "candidate",
) -> dict[str, Any]:
    """Train and evaluate an `EverEvoGraph` from fresh weights on Evo10's balanced masked stream."""
    t0 = time.monotonic()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    # Verify graph statically before compiling
    v_rep = verify_graph_v1(
        graph,
        CampaignPolicy(
            require_feedback_cycle=False,
            require_reachable_external_read=False,
        ),
    )
    if not v_rep["valid"]:
        return {
            "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
            "arch_id": f"EE_{graph.canonical_hash[:12]}",
            "canonical_hash": graph.canonical_hash,
            "seed": int(seed),
            "stable": False,
            "abort_reason": f"invalid_graph:{v_rep['errors']}",
            "seconds": round(time.monotonic() - t0, 4),
            "metrics": {},
            "cost": {},
        }

    # Build/load deterministic training stream + eval suites (strictly fresh weights!)
    batches_cpu, wids_cpu, masks_cpu, train_pack, stream_hash = build_or_load_stream_v10(
        stream_cache_dir, seed=int(seed), steps=int(steps), batch_size=int(batch_size), arena_mix=arena_mix,
    )
    train_store = train_pack.to_device(device)

    eval_bundle, legacy_suite = _get_cached_eval_suites(split, eval_n, seed_offset, include_4mb, arena_mix)
    know_store = eval_bundle["pack"].to_device(device)

    net = CompiledEverEvoModel(graph, seed=int(seed)).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    tot_params = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(params, lr=lr_peak, weight_decay=0.01)

    B = int(batches_cpu.shape[1])
    T = int(batches_cpu.shape[2])
    useful_frac = float(masks_cpu.mean())
    steps_done = 0
    init_loss = 0.0
    final_loss = 0.0
    abort_reason = ""
    nonfin_skips = 0
    use_amp = device.type == "cuda"

    lr_sched = make_lr_schedule_v4(int(steps), lr_peak, torch.device("cpu"))
    net.train()
    for st in range(1, int(steps) + 1):
        lr_now = float(lr_sched[st - 1].item())
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        bt = torch.as_tensor(batches_cpu[st - 1], device=device, dtype=torch.long)
        bw = torch.as_tensor(wids_cpu[st - 1], device=device, dtype=torch.long)
        bm = torch.as_tensor(masks_cpu[st - 1], device=device, dtype=torch.bool)

        opt.zero_grad(set_to_none=True)
        logits = net.forward_logits(bt, world_store=train_store, world_ids=bw, force_fp32=(not use_amp))
        loss = compute_mixed_ce_loss_v9(logits, bt, bw, bm)
        lv = float(loss.item())
        if st == 1:
            init_loss = lv
        if not math.isfinite(lv):
            abort_reason = "nan_loss"
            break
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not bool(torch.isfinite(gn).item()):
            nonfin_skips += 1
            opt.zero_grad(set_to_none=True)
            if nonfin_skips >= 5:
                abort_reason = "nan_grad_repeated"
                break
            continue
        opt.step()
        final_loss = lv
        steps_done = st

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = max(1e-6, time.monotonic() - t0)
    tps = float((steps_done * B * T) / train_sec)
    useful_tps = tps * useful_frac

    if abort_reason:
        return {
            "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
            "arch_id": f"EE_{graph.canonical_hash[:12]}",
            "canonical_hash": graph.canonical_hash,
            "role": role,
            "seed": int(seed),
            "stable": False,
            "abort_reason": abort_reason,
            "steps_done": steps_done,
            "seconds": round(time.monotonic() - t0, 4),
            "metrics": {"init_loss": init_loss, "final_loss": final_loss},
            "cost": {"parameters": tot_params, "state_floats": net.total_state_floats, "tokens_per_second": round(tps, 2)},
        }

    # --- Full Multi-Axis & Causal Evaluation ---
    net.eval()
    leg_metrics, max_psi_leg = _eval_legacy_suite_compact(net, legacy_suite, device, batch_size=min(64, max(8, B)))
    leg_axes = score_axes_v5(leg_metrics, arena_mix=arena_mix)

    k_acc, k_tel = evaluate_knowledge_suite_v9(
        net, eval_bundle["suite"], know_store, device, batch_size=min(64, max(8, B)), tasks=KNOWLEDGE_TASKS_V9
    )
    max_psi = max(max_psi_leg, float(k_tel.get("max_abs_psi", 0.0)))
    if not math.isfinite(max_psi) or max_psi >= 200.0:
        return {
            "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
            "arch_id": f"EE_{graph.canonical_hash[:12]}",
            "canonical_hash": graph.canonical_hash,
            "role": role,
            "seed": int(seed),
            "stable": False,
            "abort_reason": "eval_state_blowup",
            "steps_done": steps_done,
            "seconds": round(time.monotonic() - t0, 4),
            "metrics": {"max_abs_psi": float(max_psi) if math.isfinite(max_psi) else 999.0},
            "cost": {"parameters": tot_params, "state_floats": net.total_state_floats, "tokens_per_second": round(tps, 2)},
        }

    direct_split = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], know_store, device)
    swap_per_pair = [eval_world_swap_extended_v10(net, sp, device) for sp in eval_bundle["swap_bench_pairs"]]
    swap_probe = canonicalize_world_swap_probe_v10(swap_per_pair, expected_n=EXPECTED_SWAP_PAIRS_V10)
    hop2_probe = eval_second_hop_counterfactual_v10(net, eval_bundle["hop2_cf"], device)
    swap_4mb_probe = None
    if eval_bundle.get("swap_4mb") is not None:
        swap_4mb_probe = eval_world_swap_extended_v10(net, eval_bundle["swap_4mb"], device)
        swap_4mb_probe["store_bytes"] = eval_bundle["swap_4mb"]["store_bytes"]

    fit = compute_evo9_fitness(leg_axes, k_acc, solo_tps=tps)
    b1_ms = _measure_batch1_decode_ms(net, know_store, device)
    total_sec = max(1e-6, time.monotonic() - t0)

    return {
        "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
        "arch_id": f"EE_{graph.canonical_hash[:12]}",
        "canonical_hash": graph.canonical_hash,
        "role": role,
        "seed": int(seed),
        "stable": True,
        "abort_reason": "",
        "steps_done": steps_done,
        "seconds": round(total_sec, 4),
        "protocol": {
            "arena_version": ARENA_V10_VERSION,
            "arena_mix": arena_mix,
            "split": split,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_n": int(eval_n),
            "precision": "bf16_amp" if use_amp else "fp32",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "stream_hash": stream_hash,
            "weights_reused": False,
        },
        "metrics": {
            "quality_q": round(float(fit["quality_q"]), 6),
            "fitness": round(float(fit["fitness"]), 6),
            "evo8_legacy_overall": round(float(fit["evo8_legacy_overall"]), 6),
            "knowledge_mean": round(float(fit["knowledge_mean"]), 6),
            "reasoning": round(float(fit["reasoning"]), 6),
            "memory": round(float(fit["memory"]), 6),
            "adaptability": round(float(fit["adaptability"]), 6),
            "init_loss": round(init_loss, 5),
            "final_loss": round(final_loss, 5),
            "max_abs_psi": round(float(max_psi), 4),
            "direct_split": direct_split,
            "world_swap_probe": swap_probe,
            "hop2_cf_probe": hop2_probe,
            "swap_4mb_probe": swap_4mb_probe,
            "reg_telemetry": {
                "bytes_read_per_tok": float(k_tel.get("bytes_read_per_tok", 0.0)),
                "reads_per_eval_pos": float(k_tel.get("reads_per_eval_pos", 0.0)),
            },
        },
        "cost": {
            "parameters": tot_params,
            "total_state_floats": int(net.total_state_floats),
            "combined_live_state_bytes": int(net.combined_live_state_bytes),
            "tokens_per_second": round(tps, 2),
            "useful_tokens_per_second": round(useful_tps, 2),
            "batch1_decode_ms_per_tok": b1_ms,
            "seconds": round(total_sec, 4),
        },
    }


# ---------------------------------------------------------------------------
# Frozen Validation Batch Decision Engine (General vs Specialist vs Dormant)
# ---------------------------------------------------------------------------
def evaluate_validation_batch(
    *,
    contract: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
    policy: PromotionPolicy,
) -> dict[str, Any]:
    """Compare matched candidate vs control rows strictly per planned seed & host under a frozen contract.

    Requires complete planned seeds on BOTH arms; computes paired deltas, stderr, legacy regressions,
    and decides `validated` (multi-host/multi-family), `specialist` (single-host reproducible gain),
    or `dormant` (negative, inconclusive, or incomplete).
    """
    planned_seeds = [int(s) for s in contract["planned_seeds"]]
    cand_by_hs: dict[tuple[str, int], dict[str, Any]] = {}
    ctrl_by_hs: dict[tuple[str, int], dict[str, Any]] = {}
    for r in candidate_rows:
        cand_by_hs[(str(r.get("host_id", "host0")), int(r["seed"]))] = r
    for r in control_rows:
        ctrl_by_hs[(str(r.get("host_id", "host0")), int(r["seed"]))] = r

    hosts = sorted(set(contract.get("target_hosts") or [k[0] for k in cand_by_hs]))
    per_host: dict[str, dict[str, Any]] = {}
    missing_or_failed: list[str] = []
    qualifying_hosts: list[str] = []

    for h in hosts:
        dq_list: list[float] = []
        dleg_list: list[float] = []
        dboth_list: list[float] = []
        flip_list: list[float] = []
        for sd in planned_seeds:
            cr = cand_by_hs.get((h, sd))
            br = ctrl_by_hs.get((h, sd))
            if cr is None or not cr.get("stable"):
                missing_or_failed.append(f"cand:{h}:s{sd}")
                continue
            if br is None or not br.get("stable"):
                missing_or_failed.append(f"ctrl:{h}:s{sd}")
                continue
            cm, bm = cr["metrics"], br["metrics"]
            dq_list.append(float(cm.get("quality_q", 0.0)) - float(bm.get("quality_q", 0.0)))
            dleg_list.append(float(cm.get("evo8_legacy_overall", 0.0)) - float(bm.get("evo8_legacy_overall", 0.0)))
            c_ws = cm.get("world_swap_probe") or {}
            b_ws = bm.get("world_swap_probe") or {}
            dboth_list.append(float(c_ws.get("both_correct_frac", 0.0)) - float(b_ws.get("both_correct_frac", 0.0)))
            flip_list.append(float(c_ws.get("unchanged_incorrect_flip_rate", 0.0)))

        complete = len(dq_list) >= max(policy.min_complete_seeds, len(planned_seeds))
        mean_dq = float(statistics.mean(dq_list)) if dq_list else 0.0
        se_dq = (float(statistics.stdev(dq_list)) / math.sqrt(len(dq_list))) if len(dq_list) >= 2 else 0.0
        mean_dleg = float(statistics.mean(dleg_list)) if dleg_list else 0.0
        mean_dboth = float(statistics.mean(dboth_list)) if dboth_list else 0.0
        mean_flip = float(statistics.mean(flip_list)) if flip_list else 0.0

        passed_host = (
            complete
            and (mean_dq >= policy.min_primary_delta)
            and (mean_dleg >= -policy.max_legacy_regression)
            and (mean_flip <= policy.max_unchanged_flip_rate)
        )
        if passed_host:
            qualifying_hosts.append(h)

        per_host[h] = {
            "complete": complete,
            "n_paired_seeds": len(dq_list),
            "paired_delta_q_mean": round(mean_dq, 5),
            "paired_delta_q_stderr": round(se_dq, 5),
            "paired_delta_legacy_mean": round(mean_dleg, 5),
            "paired_delta_swap_both_mean": round(mean_dboth, 5),
            "cand_unchanged_flip_mean": round(mean_flip, 5),
            "passed_host_threshold": passed_host,
        }

    if missing_or_failed:
        verdict = "inconclusive_missing_runs"
        target_status = "dormant"
    elif len(qualifying_hosts) >= policy.min_independent_hosts_general:
        verdict = "validated_general"
        target_status = "validated"
    elif len(qualifying_hosts) == 1 and per_host[qualifying_hosts[0]]["paired_delta_q_mean"] >= policy.specialist_min_primary_delta:
        verdict = "validated_specialist"
        target_status = "validated"
    else:
        verdict = "negative_or_inconclusive"
        target_status = "dormant"

    return {
        "verdict": verdict,
        "recommended_blueprint_status": target_status,
        "qualifying_hosts": qualifying_hosts,
        "missing_or_failed_runs": missing_or_failed,
        "per_host": per_host,
        "contract_sha256": canonical_sha256(contract),
        "decided_utc": utc_now(),
    }


# ---------------------------------------------------------------------------
# Persistent Asynchronous Queue Worker (Crash-Safe, Drainable, Budgeted!)
# ---------------------------------------------------------------------------
class EverEvoQueueRunner:
    """Pulls compatible jobs from `EverEvoStore`'s persistent queue, executes them, and commits atomically."""

    def __init__(self, store: EverEvoStore, cfg: EverEvoConfig, worker_id: str = "worker_0"):
        self.store = store
        self.cfg = cfg
        self.worker_id = str(worker_id)
        self.stream_cache = Path(cfg.workspace_dir) / "stream_cache"
        self.stream_cache.mkdir(parents=True, exist_ok=True)

    def process_one_job(self, *, device_str: str = "cpu", now_epoch: float | None = None) -> dict[str, Any] | None:
        job = self.store.lease_next_job(
            self.worker_id,
            lease_ttl_seconds=self.cfg.lease_ttl_seconds,
            now_epoch=now_epoch,
        )
        if job is None:
            return None

        jid = job["job_id"]
        pl = job["payload"]
        charge_key = f"job:{jid}"
        try:
            if job["kind"] == "train_eval":
                g = EverEvoGraph.from_dict(pl["graph"])
                res = run_ever_evo_trial(
                    g,
                    seed=int(pl["seed"]),
                    steps=int(pl["steps"]),
                    batch_size=int(pl["batch_size"]),
                    eval_n=int(pl["eval_n"]),
                    stream_cache_dir=self.stream_cache,
                    split=str(pl.get("split", "smoke")),
                    arena_mix=str(pl.get("arena_mix", self.cfg.arena_mix)),
                    lr_peak=float(pl.get("lr_peak", 1.5e-3)),
                    device_str=device_str,
                    include_4mb=bool(pl.get("include_4mb", False)),
                    seed_offset=int(pl.get("seed_offset", 0)),
                    exp_id=str(pl.get("exp_id", f"ee:{jid}")),
                    role=str(pl.get("role", "candidate")),
                )
                res["host_id"] = str(pl.get("host_id", ""))
                actual_s = float(res.get("seconds", 0.0))
                committed = self.store.complete_job(jid, self.worker_id, res, actual_gpu_s=actual_s)
                self.store.settle_budget(charge_key, actual_s)
                if committed:
                    self.store.record_experiment({
                        "row_key": f"ever_evo:{res['exp_id']}:s{res['seed']}:{pl.get('split', 'smoke')}",
                        "exp_id": res["exp_id"],
                        "source_version": "ever_evo",
                        "arch_id": res["arch_id"],
                        "canonical_hash": res["canonical_hash"],
                        "split": str(pl.get("split", "smoke")),
                        "is_sealed_holdout": False,
                        "is_fixture": bool(pl.get("is_fixture", False)),
                        "rung": 2,
                        "seed": int(res["seed"]),
                        "stable": bool(res["stable"]),
                        "quarantined": False,
                        "abort_reason": str(res.get("abort_reason", "")),
                        "origin": str(pl.get("origin", "ever_evo_trial")),
                        "stage": str(pl.get("stage", "trial")),
                        "gen": int(pl.get("gen", 0)),
                        "anatomy_class": str(pl.get("host_id", "ever_evo")),
                        "host_id": str(pl.get("host_id", "")),
                        "mode": str(pl.get("role", "candidate")),
                        "parent_ids": list(g.parent_ids),
                        "root_founders": list(g.root_founders),
                        "genome": g.to_dict(),
                        "protocol": res.get("protocol", {}),
                        "metrics": res.get("metrics", {}),
                        "cost": res.get("cost", {}),
                        "cycle_id": str(job.get("cycle_id", "")),
                        "job_id": jid,
                    })
                return {"job_id": jid, "status": "completed", "committed": committed, "result": res}
            else:
                raise ValueError(f"Unsupported job kind '{job['kind']}'")
        except Exception as exc:
            self.store.fail_job(jid, self.worker_id, str(exc), actual_gpu_s=0.0)
            return {"job_id": jid, "status": "failed", "error": str(exc)}

    def drain_all_pending(self, *, device_str: str = "cpu", max_jobs: int = 1000) -> list[dict[str, Any]]:
        done: list[dict[str, Any]] = []
        for _ in range(max_jobs):
            r = self.process_one_job(device_str=device_str)
            if r is None:
                break
            done.append(r)
        return done


# ---------------------------------------------------------------------------
# Diverse Population Proposal Mix (Primitive + Component + Mutation + Controls)
# ---------------------------------------------------------------------------
def build_diverse_exploration_proposals(
    store: EverEvoStore,
    rng: random.Random,
    *,
    dim: int = 64,
    n_proposals: int = 4,
    policy: CampaignPolicy | None = None,
) -> list[dict[str, Any]]:
    """Generate a diverse mix of primitive-route, component-composition, mutation, and random-control graphs.

    Does NOT require descent from historical winners: always keeps a fresh primitive route possible!
    """
    pol = policy or CampaignPolicy()
    proposals: list[dict[str, Any]] = []

    # 1. Pure primitive route from scratch (live delayed feedback cycle + internal reg_read — NO historical winner needed!)
    ops_pool = ("gated_add", "convex_lerp", "tanh", "silu", "bilinear", "einstein")
    op_a = rng.choice(ops_pool)
    op_b = rng.choice(("tanh", "silu", "rmsnorm", "cos"))
    prim_g = EverEvoGraph(
        nodes=(
            GraphNodeV1(dim=dim, op="input", bound="none", init_mode="zeros"),
            GraphNodeV1(dim=dim, op="reg_read", bound="rmsnorm", init_mode="zeros", use_pub_bus=True),
            GraphNodeV1(dim=dim, op=op_a, bound="rmsnorm", init_mode=rng.choice(("zeros", "rand_small"))),
            GraphNodeV1(dim=dim, op=op_b, bound="rmsnorm", init_mode="zeros"),
            GraphNodeV1(dim=dim, op="output", bound="rmsnorm", init_mode="zeros"),
        ),
        edges=(
            GraphEdgeV1(0, 1, 0, "linear", 0),
            GraphEdgeV1(2, 1, 1, "linear", 0),   # recurrent state steers internal reg_read!
            GraphEdgeV1(0, 2, 0, "linear", 0),
            GraphEdgeV1(1, 2, 0, "direct", 1),   # retrieved vector enters recurrent state!
            GraphEdgeV1(2, 2, 1, "direct", 2 if op_a in ("gated_add", "convex_lerp") else 0),
            GraphEdgeV1(2, 3, 0, "linear", 0),
            GraphEdgeV1(3, 4, 0, "direct", 0),
        ),
        name=f"prim_scratch_{op_a}_{op_b}",
        root_founders=(f"prim_scratch_{op_a}_{op_b}",),
        metadata={"strategy": "primitive_scratch"},
    )
    if verify_graph_v1(prim_g, pol)["valid"]:
        proposals.append({"strategy": "primitive_scratch", "host_id": "primitive_scratch", "graph": prim_g})

    # 2. Component-based construction using validated/established blueprints from the library!
    bps = [
        BlueprintSpec.from_dict(b["spec"])
        for b in store.list_blueprints(statuses=("established", "validated", "experimental"), include_fixtures=False)
        if b["kind"] in ("subgraph", "cell")
    ]
    if not bps:
        bps = [b for b in build_seed_blueprint_library(dim=dim) if b.kind in ("subgraph", "cell")]
    hosts = ("gru_internal_reg", "hilbert_internal_reg", "evo8_d17194ce_internal_reg")
    for i in range(max(0, n_proposals - len(proposals))):
        h_id = hosts[i % len(hosts)]
        base_g = make_internal_register_recurrent_host(h_id, dim=dim)
        if i % 2 == 0 and bps:
            bp = rng.choice(bps)
            cand = insert_component(base_g, bp, attach_src=1, attach_dst=4, as_composite=True)
            strat = "component_composition"
        else:
            cand = duplicate_component(base_g, 1)
            strat = "structural_mutation"
        if verify_graph_v1(cand, pol)["valid"]:
            proposals.append({"strategy": strat, "host_id": h_id, "graph": cand})

    return proposals[:n_proposals]


# ---------------------------------------------------------------------------
# Disposable 1-vs-N Concurrent Jobs/GPU Benchmarker + Solo Finalist Re-Timing
# ---------------------------------------------------------------------------
def benchmark_gpu_concurrency(
    *,
    concurrencies: tuple[int, ...] = (1, 2),
    jobs_per_level: int = 4,
    steps: int = 120,
    batch_size: int = 64,
    eval_n: int = 16,
    dim: int = 64,
    device_str: str = "cuda",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Benchmark 1 vs N concurrent training jobs on one GPU (or CPU fallback) on disposable workloads.

    Measures: completed comparable jobs per wall-clock hour, aggregate useful tokens/s, per-job
    useful tokens/s, peak CUDA memory, failure count, plus a solo re-timing check!
    """
    use_cuda = (device_str == "cuda") and torch.cuda.is_available()
    eff_dev = "cuda" if use_cuda else "cpu"
    dev_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    g = make_internal_register_recurrent_host("gru_internal_reg", dim=dim)

    td = Path(tempfile.mkdtemp(prefix="ever_evo_bench_"))
    stream_dir = td / "stream_cache"
    stream_dir.mkdir(parents=True, exist_ok=True)
    # Pre-build streams once so stream creation never biases concurrency timing!
    for j_idx in range(jobs_per_level):
        build_or_load_stream_v10(stream_dir, seed=9100 + j_idx, steps=steps, batch_size=batch_size, arena_mix="v5_reasoning")

    results: list[dict[str, Any]] = []
    worker_code = "\n".join([
        "import json, sys, torch",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r})",
        "from ever_evo.graph_ir import EverEvoGraph",
        "from ever_evo.executor import run_ever_evo_trial",
        "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
        "g = EverEvoGraph.from_dict(cfg['graph'])",
        "if torch.cuda.is_available() and cfg['device'] == 'cuda':",
        "    torch.cuda.reset_peak_memory_stats()",
        "res = run_ever_evo_trial(",
        "    g, seed=cfg['seed'], steps=cfg['steps'], batch_size=cfg['batch_size'],",
        "    eval_n=cfg['eval_n'], stream_cache_dir=Path(cfg['stream_dir']),",
        "    split='smoke', device_str=cfg['device'],",
        ")",
        "res['peak_cuda_mb'] = round(torch.cuda.max_memory_allocated() / (1024*1024), 2) if (torch.cuda.is_available() and cfg['device'] == 'cuda') else 0.0",
        "Path(cfg['out_path']).write_text(json.dumps(res), encoding='utf-8')",
    ])

    try:
        for conc in concurrencies:
            conc = max(1, int(conc))
            lvl_dir = td / f"c{conc}"
            lvl_dir.mkdir(parents=True, exist_ok=True)
            pending = list(range(jobs_per_level))
            active: list[tuple[int, subprocess.Popen, Path]] = []
            t_start = time.monotonic()
            failures = 0
            per_job_res: list[dict[str, Any]] = []

            while pending or active:
                while pending and len(active) < conc:
                    idx = pending.pop(0)
                    cfg_p = lvl_dir / f"job_{idx}.cfg.json"
                    out_p = lvl_dir / f"job_{idx}.out.json"
                    cfg_p.write_text(
                        json.dumps({
                            "graph": g.to_dict(),
                            "seed": 9100 + idx,
                            "steps": int(steps),
                            "batch_size": int(batch_size),
                            "eval_n": int(eval_n),
                            "stream_dir": str(stream_dir),
                            "device": eff_dev,
                            "out_path": str(out_p),
                        }),
                        encoding="utf-8",
                    )
                    p = subprocess.Popen([sys.executable, "-c", worker_code, str(cfg_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    active.append((idx, p, out_p))
                still_active = []
                for idx, p, out_p in active:
                    rc = p.poll()
                    if rc is None:
                        still_active.append((idx, p, out_p))
                    else:
                        if rc == 0 and out_p.exists():
                            r = json.loads(out_p.read_text(encoding="utf-8"))
                            if r.get("stable"):
                                per_job_res.append(r)
                            else:
                                failures += 1
                        else:
                            failures += 1
                active = still_active
                if active:
                    time.sleep(0.05)

            wall_s = max(1e-6, time.monotonic() - t_start)
            n_ok = len(per_job_res)
            jobs_per_hr = (n_ok / wall_s) * 3600.0
            mean_useful_tps = float(statistics.mean([r["cost"]["useful_tokens_per_second"] for r in per_job_res])) if per_job_res else 0.0
            agg_useful_tps = mean_useful_tps * min(conc, max(1, n_ok))
            peak_mb = max([float(r.get("peak_cuda_mb", 0.0)) for r in per_job_res], default=0.0)
            sum_job_s = sum(float(r.get("seconds", 0.0)) for r in per_job_res)
            est_idle_frac = max(0.0, 1.0 - (sum_job_s / (wall_s * conc)))
            results.append({
                "concurrency": conc,
                "jobs_planned": jobs_per_level,
                "jobs_completed": n_ok,
                "failures": failures,
                "wall_seconds": round(wall_s, 3),
                "completed_jobs_per_hour": round(jobs_per_hr, 2),
                "mean_per_job_useful_tps": round(mean_useful_tps, 1),
                "est_aggregate_useful_tps": round(agg_useful_tps, 1),
                "peak_cuda_mb_per_worker": round(peak_mb, 2),
                "est_slot_idle_frac": round(est_idle_frac, 4),
            })

        # Solo finalist re-timing (exact solo throughput & batch-1 latency!)
        solo_res = run_ever_evo_trial(
            g, seed=9100, steps=steps, batch_size=batch_size, eval_n=eval_n,
            stream_cache_dir=stream_dir, split="smoke", device_str=eff_dev,
        )
        report = {
            "benchmark_kind": "disposable_gpu_concurrency_v1",
            "device": dev_name,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "dim": int(dim),
            "levels": results,
            "solo_retime": {
                "tokens_per_second": solo_res["cost"].get("tokens_per_second", 0.0),
                "useful_tokens_per_second": solo_res["cost"].get("useful_tokens_per_second", 0.0),
                "batch1_decode_ms_per_tok": solo_res["cost"].get("batch1_decode_ms_per_tok", 0.0),
            },
            "created_utc": utc_now(),
        }
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)
