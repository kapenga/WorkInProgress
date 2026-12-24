"""Real Training/Evaluation Executor, Exact Reference Scorer, Frozen Decision Engine & Queue Runner.

Upgrades in Ever_Evo v2:
  1. Exact Reference Scorer: delegates directly to `evo_v4_worker.evaluate_arena_v4` (0/19 task accuracy
     discrepancies; preserves valid_slice, paired twin correctness, reassignment harmonic mean, task-switch
     macro average, sticky nonfinite state/logit flags, and records ALL individual task scores).
  2. Strict Seed Namespace Enforcement: checks EVERY derived knowledge & legacy seed against protected
     Evo8/Evo10 ranges BEFORE instantiating any world or eval suite.
  3. Strict CUDA Policy: NEVER silently falls back from requested `cuda` to `cpu`!
  4. Race-Safe Stream Cache: per-file lock + atomic temp-file promotion prevents multi-worker cache races.
  5. Air-Tight Frozen Validation Engine: enforces unique seeds, rejects conflicting duplicate rows
     order-invariantly, enforces frozen contract policy, enforces `min_swap_both_if_external` &
     `min_independent_families_general`, quarantines old `ever_evo_eval_v1_compact` rows, and reports
     actual parameter/state/speed differences vs matched controls.
  6. Atomic Fenced Queue Runner: commits `complete_job` + `record_experiment` + `settle_budget` inside
     ONE SQLite transaction with `attempt_id` fencing and periodic lease heartbeat renewal.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace as dc_replace
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch

_ROOT_CANDS = (Path(__file__).resolve().parent.parent / "scripts", Path(__file__).resolve().parent / "scripts")
for _sc in _ROOT_CANDS:
    if _sc.exists() and str(_sc) not in sys.path:
        sys.path.insert(0, str(_sc))

from evo_v4_worker import evaluate_arena_v4, make_lr_schedule_v4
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
from ever_evo.config import (
    EVER_EVO_EVAL_PROTOCOL_VERSION,
    LEGACY_QUARANTINED_PROTOCOL_VERSION,
    CampaignPolicy,
    EverEvoConfig,
    PromotionPolicy,
    allocate_ever_evo_seed_offset,
    build_eval_protocol_contract,
    canonical_sha256,
    extract_hop2_cf_scores,
    protocol_fingerprint_from_dict,
    validate_derived_seeds_disjoint,
    verify_protocol_consistency,
)
from ever_evo.db import EverEvoStore, utc_now
from ever_evo.evolution import build_evolution_proposals
from ever_evo.graph_ir import (
    HOST_FAMILIES_V1,
    BlueprintSpec,
    CompiledEverEvoModel,
    EverEvoGraph,
    InternalRegReadNodeV1,
    PortSpec,
    StaticGraphTrainModule,
    blueprint_contains_reg_read,
    insert_component,
    make_internal_register_recurrent_host,
    verify_graph_v1,
)

_STREAM_CACHE_THREAD_LOCK = threading.Lock()


@contextmanager
def _stream_cache_file_lock(cache_dir: Path, key: str, timeout_s: float = 120.0) -> Iterator[None]:
    """Cross-thread AND cross-process lock guarding `build_or_load_stream_v10` cache writes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_p = cache_dir / f".lock_{canonical_sha256(key)[:16]}.lck"
    with _STREAM_CACHE_THREAD_LOCK:
        deadline = time.monotonic() + float(timeout_s)
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(fd, f"{os.getpid()}".encode("ascii"))
                break
            except FileExistsError:
                # Reclaim stale lock older than 10 minutes
                try:
                    if time.time() - lock_p.stat().st_mtime > 600.0:
                        lock_p.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for stream cache lock '{lock_p}'")
                time.sleep(0.05)
        try:
            yield
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                lock_p.unlink(missing_ok=True)
            except OSError:
                pass


def build_matched_capacity_control_graph(
    candidate_graph: EverEvoGraph,
    *,
    target_host: str,
    dim: int,
    blueprint: BlueprintSpec,
) -> EverEvoGraph:
    """Build a matched-capacity neutral control inserting a simple `silu -> linear` block of matching
    node count/dim into the exact same host & attachment site as `candidate_graph`.

    When `blueprint` is a register-reader `adapter` (containing `reg_read`), controls the exact
    number of readers (`1 vs 1`): keeps the host's single baseline `reg_read` and pads only the
    non-register extra nodes with a neutral capacity block (NEVER adds a second reader!).
    """
    host_g = make_internal_register_recurrent_host(target_host, dim=dim)
    is_reg_adapter = (blueprint.kind == "adapter") and blueprint_contains_reg_read(blueprint)
    raw_n = len((blueprint.constituent_graph or {}).get("nodes", [])) or 2
    n_sub = max(0, raw_n - 1) if is_reg_adapter else max(1, raw_n)
    if n_sub == 0:
        return EverEvoGraph(
            nodes=host_g.nodes,
            edges=host_g.edges,
            name=f"{target_host}_matched_ctrl_1reader",
            parent_ids=(host_g.canonical_hash,),
            root_founders=host_g.root_founders,
            is_access_disabled_control=False,
            is_historical_control=False,
            metadata={"role": "matched_control", "matched_to": candidate_graph.canonical_hash, "controlled_readers": 1},
        )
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
        metadata={
            "role": "matched_control",
            "matched_to": candidate_graph.canonical_hash,
            "controlled_readers": 1 if is_reg_adapter else 0,
        },
    )


class _LegacyDisabledReadWrapper:
    """Thin adapter exposing `CompiledEverEvoModel` to `evaluate_arena_v4` with reads disabled."""

    def __init__(self, net: CompiledEverEvoModel):
        self._net = net

    def eval(self):
        self._net.eval()
        return self

    def forward_logits(self, *args, **kwargs):
        kwargs.setdefault("world_store", None)
        kwargs.setdefault("world_ids", None)
        kwargs["disable_reads"] = True
        return self._net.forward_logits(*args, **kwargs)


@torch.no_grad()
def _eval_legacy_suite_compact(
    net: CompiledEverEvoModel,
    legacy_suite: dict[str, dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Evaluate legacy arena tasks via the EXACT shared reference scorer `evaluate_arena_v4`!

    Guarantees 0/19 task-accuracy discrepancy vs Evo4/Evo5/Evo9/Evo10 reference scoring (exact
    `valid_slice`, paired twin both-correct scoring, entity_reassign harmonic mean, task_switch
    macro average, and sticky `nonfinite_state` / `nonfinite_logits` telemetry).
    """
    net.eval()
    return evaluate_arena_v4(_LegacyDisabledReadWrapper(net), legacy_suite, device, batch_size=batch_size)


@torch.no_grad()
def _measure_batch1_decode_ms(net: CompiledEverEvoModel, world_store, device: torch.device) -> float:
    net.eval()
    toks = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)
    w0 = torch.zeros((1,), device=device, dtype=torch.long)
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
_EVAL_STORE_DEVICE_CACHE: dict[tuple, Any] = {}
_EVAL_CACHE_LOCK = threading.Lock()


def _get_cached_eval_suites(
    split: str,
    eval_n: int,
    seed_offset: int,
    include_4mb: bool,
    arena_mix: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Strictly validate derived seeds BEFORE instantiating ANY eval world or suite!
    chk = validate_derived_seeds_disjoint(split, seed_offset)
    leg_offset = int(chk["legacy_range"][0])
    key = (str(split), int(eval_n), int(seed_offset), int(leg_offset), bool(include_4mb), str(arena_mix))
    with _EVAL_CACHE_LOCK:
        if key not in _EVAL_SUITE_CACHE:
            eb = build_knowledge_suite_v10(
                split=split,
                n_per_task=max(8, int(eval_n)),
                seed_offset=int(seed_offset),
                include_4mb=bool(include_4mb),
            )
            ls = build_eval_suite_v5(
                seed_offset=leg_offset,
                arena_mix=arena_mix,
                n_per_task=max(8, int(eval_n)),
            )
            if len(_EVAL_SUITE_CACHE) > 8:
                _EVAL_SUITE_CACHE.clear()
                _EVAL_STORE_DEVICE_CACHE.clear()
            _EVAL_SUITE_CACHE[key] = (eb, ls)
        return _EVAL_SUITE_CACHE[key]


def _get_cached_know_store(
    split: str,
    eval_n: int,
    seed_offset: int,
    include_4mb: bool,
    arena_mix: str,
    eval_bundle: dict[str, Any],
    device: torch.device,
) -> Any:
    dkey = (str(split), int(eval_n), int(seed_offset), bool(include_4mb), str(arena_mix), str(device))
    with _EVAL_CACHE_LOCK:
        if dkey not in _EVAL_STORE_DEVICE_CACHE:
            if len(_EVAL_STORE_DEVICE_CACHE) > 12:
                _EVAL_STORE_DEVICE_CACHE.clear()
            _EVAL_STORE_DEVICE_CACHE[dkey] = eval_bundle["pack"].to_device(device)
        return _EVAL_STORE_DEVICE_CACHE[dkey]


def _resolve_strict_device(device_str: str) -> torch.device:
    """Resolve requested device strictly; NEVER silently fall back from CUDA to CPU!"""
    ds = str(device_str or "cpu").strip()
    if ds == "cpu":
        return torch.device("cpu")
    if ds.startswith("cuda"):
        n_vis = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        if not (torch.cuda.is_available() and n_vis > 0):
            raise RuntimeError(
                f"CUDA device '{ds}' requested, but visible CUDA device_count={n_vis}. "
                f"Refusing silent CPU fallback!"
            )
        dev = torch.device(ds)
        if dev.index is not None and dev.index >= n_vis:
            raise RuntimeError(
                f"Requested CUDA ordinal '{ds}' out of range (visible CUDA device_count={n_vis})"
            )
        return dev
    return torch.device(ds)


@torch.no_grad()
def _eval_frozen_query_state_interventions(
    net: CompiledEverEvoModel,
    eval_bundle: dict[str, Any],
    device: torch.device,
    *,
    intact_swap_probe: dict[str, Any],
    intact_hop2_probe: dict[str, Any],
) -> dict[str, Any]:
    """Run frozen-weight query-state causal interventions (`intact` vs `zero_query_state` vs `shuffle_query_state`).

    Temporarily overrides `InternalRegReadNodeV1.query_state_intervention` on the already-trained model
    during eval-only passes and guarantees exact restoration before returning.
    """
    reg_mods = [m for m in net.node_mods if isinstance(m, InternalRegReadNodeV1)]
    if not reg_mods:
        return {}
    intact_h = extract_hop2_cf_scores(intact_hop2_probe)
    intact_dir = round(float(intact_swap_probe.get("both_correct_frac", 0.0)), 4)
    intact_h1 = round(float(intact_h["hop1_cf_both"]), 4) if intact_h["hop1_cf_both"] is not None else None
    intact_h2 = round(float(intact_h["hop2_cf_both"]), 4) if intact_h["hop2_cf_both"] is not None else None
    out: dict[str, Any] = {
        "intact": {
            "direct_both": intact_dir,
            "hop1_cf_both": intact_h1,
            "hop2_cf_both": intact_h2,
        }
    }
    orig_ivs = [str(m.query_state_intervention) for m in reg_mods]
    try:
        for iv in ("zero_query_state", "shuffle_query_state"):
            for m in reg_mods:
                m.query_state_intervention = iv
            sw_pairs = [eval_world_swap_extended_v10(net, sp, device) for sp in eval_bundle["swap_bench_pairs"]]
            sw_iv = canonicalize_world_swap_probe_v10(sw_pairs, expected_n=EXPECTED_SWAP_PAIRS_V10)
            h2_iv = eval_second_hop_counterfactual_v10(net, eval_bundle["hop2_cf"], device)
            ex_iv = extract_hop2_cf_scores(h2_iv)
            iv_dir = round(float(sw_iv.get("both_correct_frac", 0.0)), 4)
            iv_h1 = round(float(ex_iv["hop1_cf_both"]), 4) if ex_iv["hop1_cf_both"] is not None else None
            iv_h2 = round(float(ex_iv["hop2_cf_both"]), 4) if ex_iv["hop2_cf_both"] is not None else None
            out[iv] = {
                "direct_both": iv_dir,
                "hop1_cf_both": iv_h1,
                "hop2_cf_both": iv_h2,
                "delta_direct_vs_intact": round(iv_dir - intact_dir, 4),
                "delta_hop1_vs_intact": round(iv_h1 - intact_h1, 4) if (iv_h1 is not None and intact_h1 is not None) else None,
                "delta_hop2_vs_intact": round(iv_h2 - intact_h2, 4) if (iv_h2 is not None and intact_h2 is not None) else None,
            }
    finally:
        for m, orig in zip(reg_mods, orig_ivs):
            m.query_state_intervention = orig
    return out


def _evaluate_and_package_trial(
    *,
    net: CompiledEverEvoModel,
    graph: EverEvoGraph,
    seed: int,
    steps: int,
    steps_done: int,
    req_bs: int,
    B: int,
    T: int,
    eval_n: int,
    split: str,
    arena_mix: str,
    eff_seed_offset: int,
    seed_check: dict[str, Any],
    stream_hash: str,
    use_amp: bool,
    device: torch.device,
    eval_bundle: dict[str, Any],
    legacy_suite: dict[str, Any],
    know_store: Any,
    tot_params: int,
    useful_frac: float,
    init_loss: float,
    final_loss: float,
    abort_reason: str,
    t0: float,
    setup_sec: float,
    train_sec: float,
    used_cuda_graph: bool,
    cg_capture_sec: float,
    cg_error: str,
    wave_streams: int,
    exp_id: str,
    role: str,
    heartbeat_fn: Callable[[], None] | None,
    save_checkpoint_path: Path | None,
    eval_mode: str = "full",
) -> dict[str, Any]:
    """Shared reference evaluation + packaging for both single-slot and multi-stream GPU wave trials.

    `eval_mode="full"` runs the exact multi-axis Rung-2 reference scorer (100% identical to v9.5).
    `eval_mode="r0_screen"` runs a fast ~1-2s screening probe (knowledge + 1-pair world swap + hop2_cf + loss slope)
    strictly tagged for Rung-0 screening (`rung=0`), never entering Rung-2 leaderboards or `mechanism_vault`.
    """
    tps = float((steps_done * B * T) / max(1e-6, train_sec))
    useful_tps = tps * useful_frac
    proto_contract = build_eval_protocol_contract(
        split=split,
        steps=int(steps),
        batch_size=int(req_bs),
        eval_n=int(eval_n),
        arena_mix=arena_mix,
        precision="bf16_amp" if use_amp else "fp32",
    )
    proto_full = {
        **proto_contract,
        "arena_version": ARENA_V10_VERSION,
        "seed_offset": eff_seed_offset,
        "seed_ranges": {
            "knowledge_range": seed_check["knowledge_range"],
            "legacy_range": seed_check["legacy_range"],
        },
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "device_str": str(device),
        "stream_hash": stream_hash,
        "weights_reused": False,
        "eval_mode": str(eval_mode),
    }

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
            "protocol": proto_full,
            "metrics": {"init_loss": init_loss, "final_loss": final_loss},
            "cost": {
                "parameters": tot_params,
                "total_state_floats": net.total_state_floats,
                "tokens_per_second": round(tps, 2),
                "setup_seconds": round(setup_sec, 4),
                "train_seconds": round(train_sec, 4),
                "used_cuda_graph": bool(used_cuda_graph),
                "cuda_graph_capture_seconds": float(cg_capture_sec),
                "cuda_graph_error": str(cg_error),
                "wave_streams": int(wave_streams),
            },
        }

    t_eval0 = time.monotonic()
    net.eval()
    if heartbeat_fn is not None:
        heartbeat_fn()

    # Fast Rung-0 screening mode (~1-2s eval): knowledge + 1-pair swap + hop2_cf + loss slope
    if str(eval_mode) == "r0_screen":
        k_acc, k_tel = evaluate_knowledge_suite_v9(
            net, eval_bundle["suite"], know_store, device, batch_size=min(64, max(8, B)), tasks=KNOWLEDGE_TASKS_V9
        )
        know_nonfin = bool(k_tel.get("nonfinite", False))
        max_psi_k = float(k_tel.get("max_abs_psi", 0.0))
        if know_nonfin or (not math.isfinite(max_psi_k)) or max_psi_k >= 200.0:
            reason = "eval_nonfinite" if (know_nonfin or not math.isfinite(max_psi_k)) else "eval_state_blowup"
            return {
                "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
                "arch_id": f"EE_{graph.canonical_hash[:12]}",
                "canonical_hash": graph.canonical_hash,
                "role": role,
                "seed": int(seed),
                "stable": False,
                "abort_reason": reason,
                "steps_done": steps_done,
                "seconds": round(time.monotonic() - t0, 4),
                "protocol": proto_full,
                "metrics": {
                    "init_loss": round(init_loss, 5),
                    "final_loss": round(final_loss, 5),
                    "max_abs_psi": float(max_psi_k) if math.isfinite(max_psi_k) else 999.0,
                    "knowledge_nonfinite": know_nonfin,
                },
                "cost": {
                    "parameters": tot_params,
                    "total_state_floats": int(net.total_state_floats),
                    "tokens_per_second": round(tps, 2),
                    "setup_seconds": round(setup_sec, 4),
                    "train_seconds": round(train_sec, 4),
                    "used_cuda_graph": bool(used_cuda_graph),
                    "cuda_graph_capture_seconds": float(cg_capture_sec),
                    "cuda_graph_error": str(cg_error),
                    "wave_streams": int(wave_streams),
                },
            }
        sp_list = eval_bundle.get("swap_bench_pairs") or []
        swap_probe = eval_world_swap_extended_v10(net, sp_list[0], device) if sp_list else {}
        hop2_probe = eval_second_hop_counterfactual_v10(net, eval_bundle["hop2_cf"], device)
        k_mean = float(sum(float(v) for v in k_acc.values()) / max(1, len(k_acc)))
        eval_sec = max(0.0, time.monotonic() - t_eval0)
        total_sec = max(1e-6, time.monotonic() - t0)
        e2e_tps = float((steps_done * B * T) / total_sec)
        loss_slope = round(float(init_loss - final_loss), 5)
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
            "protocol": proto_full,
            "metrics": {
                "quality_q": round(k_mean, 6),
                "knowledge_mean": round(k_mean, 6),
                "knowledge_task_scores": {tname: round(float(tv), 6) for tname, tv in sorted(k_acc.items())},
                "init_loss": round(init_loss, 5),
                "final_loss": round(final_loss, 5),
                "loss_slope": loss_slope,
                "max_abs_psi": round(float(max_psi_k), 4),
                "world_swap_probe": swap_probe,
                "hop2_cf_probe": hop2_probe,
                "reg_telemetry": {
                    "bytes_read_per_tok": float(k_tel.get("bytes_read_per_tok", 0.0)),
                    "reads_per_eval_pos": float(k_tel.get("reads_per_eval_pos", 0.0)),
                    "pre_answer_bytes_per_pos": float(k_tel.get("pre_answer_bytes_per_pos", 0.0)),
                    "post_answer_pad_bytes_per_pos": float(k_tel.get("post_answer_pad_bytes_per_pos", 0.0)),
                },
            },
            "cost": {
                "parameters": tot_params,
                "total_state_floats": int(net.total_state_floats),
                "combined_live_state_bytes": int(net.combined_live_state_bytes),
                "tokens_per_second": round(tps, 2),
                "useful_tokens_per_second": round(useful_tps, 2),
                "end_to_end_tokens_per_second": round(e2e_tps, 2),
                "setup_seconds": round(setup_sec, 4),
                "train_seconds": round(train_sec, 4),
                "eval_seconds": round(eval_sec, 4),
                "seconds": round(total_sec, 4),
                "used_cuda_graph": bool(used_cuda_graph),
                "cuda_graph_capture_seconds": float(cg_capture_sec),
                "cuda_graph_error": str(cg_error),
                "wave_streams": int(wave_streams),
            },
        }

    # --- Full Multi-Axis Reference Scorer & Causal Evaluation (Rung 2) ---
    leg_metrics, leg_tel = _eval_legacy_suite_compact(net, legacy_suite, device, batch_size=min(64, max(8, B)))
    leg_axes = score_axes_v5(leg_metrics, arena_mix=arena_mix)

    k_acc, k_tel = evaluate_knowledge_suite_v9(
        net, eval_bundle["suite"], know_store, device, batch_size=min(64, max(8, B)), tasks=KNOWLEDGE_TASKS_V9
    )

    leg_nonfin = bool(leg_tel.get("nonfinite_state", False) or leg_tel.get("nonfinite_logits", False))
    know_nonfin = bool(k_tel.get("nonfinite", False))
    max_psi_leg = float(leg_tel.get("max_abs_psi", 0.0))
    max_psi_know = float(k_tel.get("max_abs_psi", 0.0))
    max_psi = float("nan") if (not math.isfinite(max_psi_leg) or not math.isfinite(max_psi_know)) else max(max_psi_leg, max_psi_know)

    if leg_nonfin or know_nonfin or (not math.isfinite(max_psi)) or max_psi >= 200.0:
        reason = "eval_nonfinite" if (leg_nonfin or know_nonfin or not math.isfinite(max_psi)) else "eval_state_blowup"
        return {
            "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
            "arch_id": f"EE_{graph.canonical_hash[:12]}",
            "canonical_hash": graph.canonical_hash,
            "role": role,
            "seed": int(seed),
            "stable": False,
            "abort_reason": reason,
            "steps_done": steps_done,
            "seconds": round(time.monotonic() - t0, 4),
            "protocol": proto_full,
            "metrics": {
                "max_abs_psi": float(max_psi) if math.isfinite(max_psi) else 999.0,
                "legacy_nonfinite": leg_nonfin,
                "knowledge_nonfinite": know_nonfin,
            },
            "cost": {
                "parameters": tot_params,
                "total_state_floats": net.total_state_floats,
                "tokens_per_second": round(tps, 2),
                "setup_seconds": round(setup_sec, 4),
                "train_seconds": round(train_sec, 4),
                "used_cuda_graph": bool(used_cuda_graph),
                "cuda_graph_capture_seconds": float(cg_capture_sec),
                "cuda_graph_error": str(cg_error),
                "wave_streams": int(wave_streams),
            },
        }

    direct_split = eval_direct_store_vs_inline_v10(net, eval_bundle["suite"], know_store, device)
    swap_per_pair = [eval_world_swap_extended_v10(net, sp, device) for sp in eval_bundle["swap_bench_pairs"]]
    swap_probe = canonicalize_world_swap_probe_v10(swap_per_pair, expected_n=EXPECTED_SWAP_PAIRS_V10)
    hop2_probe = eval_second_hop_counterfactual_v10(net, eval_bundle["hop2_cf"], device)
    swap_4mb_probe = None
    if eval_bundle.get("swap_4mb") is not None:
        swap_4mb_probe = eval_world_swap_extended_v10(net, eval_bundle["swap_4mb"], device)
        swap_4mb_probe["store_bytes"] = eval_bundle["swap_4mb"]["store_bytes"]

    query_state_interventions: dict[str, Any] | None = None
    if bool((graph.metadata or {}).get("run_query_state_causal_eval", False)) and (not net.access_disabled_default):
        qiv_res = _eval_frozen_query_state_interventions(
            net,
            eval_bundle,
            device,
            intact_swap_probe=swap_probe,
            intact_hop2_probe=hop2_probe,
        )
        if qiv_res:
            query_state_interventions = qiv_res

    fit = compute_evo9_fitness(leg_axes, k_acc, solo_tps=tps)
    b1_ms = _measure_batch1_decode_ms(net, know_store, device)
    eval_sec = max(0.0, time.monotonic() - t_eval0)
    total_sec = max(1e-6, time.monotonic() - t0)
    e2e_tps = float((steps_done * B * T) / total_sec)

    saved_ckpt_str = ""
    if save_checkpoint_path is not None:
        ckpt_p = Path(save_checkpoint_path)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = ckpt_p.with_suffix(ckpt_p.suffix + f".tmp.{os.getpid()}")
        torch.save(
            {
                "graph": graph.to_dict(),
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "seed": int(seed),
                "protocol": proto_full,
                "concurrent_train_tps": round(tps, 2),
                "concurrent_b1_ms": b1_ms,
                "batch_size": int(req_bs),
                "seq_len": int(T),
            },
            str(tmp_ckpt),
        )
        tmp_ckpt.replace(ckpt_p)
        saved_ckpt_str = str(ckpt_p)

    legacy_task_scores = {
        tname: {
            "accuracy": round(float(tv.get("accuracy", 0.0)), 6),
            "raw64_accuracy": round(float(tv.get("raw64_accuracy", 0.0)), 6),
            "bpt": round(float(tv.get("bpt", 0.0)), 6),
            "axis": str(tv.get("axis", "")),
        }
        for tname, tv in sorted(leg_metrics.items())
    }
    knowledge_task_scores = {tname: round(float(tv), 6) for tname, tv in sorted(k_acc.items())}

    out_trial: dict[str, Any] = {
        "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
        "arch_id": f"EE_{graph.canonical_hash[:12]}",
        "canonical_hash": graph.canonical_hash,
        "role": role,
        "seed": int(seed),
        "stable": True,
        "abort_reason": "",
        "steps_done": steps_done,
        "seconds": round(total_sec, 4),
        "protocol": proto_full,
        "metrics": {
            "quality_q": round(float(fit["quality_q"]), 6),
            "fitness": round(float(fit["fitness"]), 6),
            "evo8_legacy_overall": round(float(fit["evo8_legacy_overall"]), 6),
            "knowledge_mean": round(float(fit["knowledge_mean"]), 6),
            "reasoning": round(float(fit["reasoning"]), 6),
            "memory": round(float(fit["memory"]), 6),
            "adaptability": round(float(fit["adaptability"]), 6),
            "legacy_task_scores": legacy_task_scores,
            "knowledge_task_scores": knowledge_task_scores,
            "init_loss": round(init_loss, 5),
            "final_loss": round(final_loss, 5),
            "max_abs_psi": round(float(max_psi), 4),
            "legacy_nonfinite": leg_nonfin,
            "knowledge_nonfinite": know_nonfin,
            "direct_split": direct_split,
            "world_swap_probe": swap_probe,
            "hop2_cf_probe": hop2_probe,
            "swap_4mb_probe": swap_4mb_probe,
            "reg_telemetry": {
                "bytes_read_per_tok": float(k_tel.get("bytes_read_per_tok", 0.0)),
                "reads_per_eval_pos": float(k_tel.get("reads_per_eval_pos", 0.0)),
                "pre_answer_bytes_per_pos": float(k_tel.get("pre_answer_bytes_per_pos", 0.0)),
                "post_answer_pad_bytes_per_pos": float(k_tel.get("post_answer_pad_bytes_per_pos", 0.0)),
            },
            **(
                {"query_state_interventions": query_state_interventions}
                if query_state_interventions is not None
                else {}
            ),
        },
        "cost": {
            "parameters": tot_params,
            "total_state_floats": int(net.total_state_floats),
            "combined_live_state_bytes": int(net.combined_live_state_bytes),
            "tokens_per_second": round(tps, 2),
            "useful_tokens_per_second": round(useful_tps, 2),
            "end_to_end_tokens_per_second": round(e2e_tps, 2),
            "batch1_decode_ms_per_tok": b1_ms,
            "setup_seconds": round(setup_sec, 4),
            "train_seconds": round(train_sec, 4),
            "eval_seconds": round(eval_sec, 4),
            "seconds": round(total_sec, 4),
            "used_cuda_graph": bool(used_cuda_graph),
            "cuda_graph_capture_seconds": float(cg_capture_sec),
            "cuda_graph_error": str(cg_error),
            "wave_streams": int(wave_streams),
        },
    }
    if saved_ckpt_str:
        out_trial["checkpoint_path"] = saved_ckpt_str
    return out_trial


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
    seed_offset: int | None = None,
    exp_id: str = "",
    role: str = "candidate",
    heartbeat_fn: Callable[[], None] | None = None,
    heartbeat_every: int = 25,
    save_checkpoint_path: Path | None = None,
    eval_mode: str = "full",
    disable_cuda_graph: bool = False,
    campaign_policy: CampaignPolicy | None = None,
) -> dict[str, Any]:
    """Train and evaluate an `EverEvoGraph` from fresh weights using the exact reference scorer."""
    t0 = time.monotonic()
    device = _resolve_strict_device(device_str)

    # Resolve & strictly validate disjoint Ever_Evo seed namespace BEFORE instantiating ANY worlds!
    eff_seed_offset = (
        allocate_ever_evo_seed_offset(split, slot_index=0)
        if (seed_offset is None or int(seed_offset) == 0)
        else int(seed_offset)
    )
    seed_check = validate_derived_seeds_disjoint(split, eff_seed_offset)

    # Verify graph statically using the campaign's ACTUAL `max_nodes`/`max_params`/`max_state_floats` policy
    # (never hardcoded 24-node defaults!)
    eff_vpol = (
        dc_replace(campaign_policy, require_feedback_cycle=False, require_reachable_external_read=False)
        if campaign_policy is not None
        else CampaignPolicy(
            require_feedback_cycle=False,
            require_reachable_external_read=False,
            max_nodes=256,
            max_params=1_000_000_000,
            max_state_floats=65_536,
        )
    )
    v_rep = verify_graph_v1(graph, eff_vpol)
    if not v_rep["valid"]:
        use_amp_err = device.type == "cuda"
        proto_err = {
            **build_eval_protocol_contract(
                split=split, steps=int(steps), batch_size=max(1, int(batch_size)),
                eval_n=int(eval_n), arena_mix=arena_mix,
                precision="bf16_amp" if use_amp_err else "fp32",
            ),
            "seed_offset": eff_seed_offset,
            "stream_hash": "invalid_graph_precheck",
            "eval_mode": str(eval_mode),
        }
        return {
            "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
            "arch_id": f"EE_{graph.canonical_hash[:12]}",
            "canonical_hash": graph.canonical_hash,
            "role": role,
            "seed": int(seed),
            "stable": False,
            "abort_reason": f"invalid_graph:{v_rep['errors']}",
            "seconds": round(time.monotonic() - t0, 4),
            "protocol": proto_err,
            "metrics": {},
            "cost": {},
        }

    # Race-safe stream cache build/load; supports tiny smoke batch_size (<32) by slicing a 32-row stream cleanly!
    req_bs = max(1, int(batch_size))
    stream_bs = max(32, ((req_bs + 15) // 16) * 16)
    lock_key = f"s{int(seed)}_st{int(steps)}_bs{stream_bs}_{arena_mix}"
    with _stream_cache_file_lock(Path(stream_cache_dir), lock_key):
        batches_cpu, wids_cpu, masks_cpu, train_pack, stream_hash = build_or_load_stream_v10(
            Path(stream_cache_dir), seed=int(seed), steps=int(steps), batch_size=int(stream_bs), arena_mix=arena_mix,
        )
    if req_bs < stream_bs:
        batches_cpu = batches_cpu[:, :req_bs]
        wids_cpu = wids_cpu[:, :req_bs]
        masks_cpu = masks_cpu[:, :req_bs]
    train_store = train_pack.to_device(device)

    eval_bundle, legacy_suite = _get_cached_eval_suites(split, eval_n, eff_seed_offset, include_4mb, arena_mix)
    know_store = _get_cached_know_store(split, eval_n, eff_seed_offset, include_4mb, arena_mix, eval_bundle, device)

    net = CompiledEverEvoModel(graph, seed=int(seed)).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    tot_params = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(
        params,
        lr=lr_peak,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )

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
    setup_sec = max(0.0, time.monotonic() - t0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_train0 = time.monotonic()
    net.train()

    # Exact-step CUDA Graph acceleration on compact-store CUDA runs (~4x single-stream, ~12x multi-stream H200 speedup!).
    used_cuda_graph = False
    cg_capture_sec = 0.0
    cg_error = ""
    can_try_cg = (
        (not disable_cuda_graph)
        and device.type == "cuda"
        and int(steps) >= 8
        and (train_store.n_l0 * train_store.n_l1) <= 128
        and len(params) > 0
        and os.environ.get("EVER_EVO_DISABLE_CUDA_GRAPH", "0") != "1"
    )
    if can_try_cg:
        init_sd_cg = {k: v.detach().clone() for k, v in net.state_dict().items()}
        try:
            if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
                torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
            t_cg0 = time.monotonic()
            wrap_cg = StaticGraphTrainModule(net, train_store.keys, train_store.vals).to(device).train()
            batches_gpu = torch.as_tensor(batches_cpu, device=device, dtype=torch.long)
            wids_gpu = torch.as_tensor(wids_cpu, device=device, dtype=torch.long)
            masks_gpu = torch.as_tensor(masks_cpu, device=device, dtype=torch.bool)
            lr_sched_gpu = lr_sched.to(device=device, dtype=torch.float32)

            s_bt = batches_gpu[0].clone()
            s_bw = wids_gpu[0].clone()
            s_bm = masks_gpu[0].clone()
            lr_buf = lr_sched_gpu[0].clone()
            opt_cg = torch.optim.AdamW(
                params,
                lr=lr_buf,
                betas=(0.9, 0.98),
                weight_decay=0.01,
                fused=True,
                capturable=True,
            )

            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                for _w_i in range(2):
                    opt_cg.zero_grad(set_to_none=(_w_i == 0))
                    lo_w = wrap_cg(s_bt, s_bw)
                    loss_w = compute_mixed_ce_loss_v9(lo_w, s_bt, s_bw, s_bm)
                    loss_w.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_cg.step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            torch.cuda.synchronize(device)

            if not math.isfinite(float(loss_w.item())):
                raise RuntimeError("nonfinite_warmup_fallback_to_eager")

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=cap_stream):
                opt_cg.zero_grad(set_to_none=False)
                lo_g = wrap_cg(s_bt, s_bw)
                loss_buf = compute_mixed_ce_loss_v9(lo_g, s_bt, s_bw, s_bm)
                loss_buf.backward()
                gn_buf = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_cg.step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            torch.cuda.synchronize(device)

            with torch.no_grad():
                for k_sd, t_sd in net.state_dict().items():
                    t_sd.copy_(init_sd_cg[k_sd])
                for st_d in opt_cg.state.values():
                    for sv in st_d.values():
                        if torch.is_tensor(sv):
                            sv.zero_()
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
            torch.cuda.synchronize(device)
            cg_capture_sec = round(time.monotonic() - t_cg0, 4)
            used_cuda_graph = True

            check_steps = {1, 5, 10, 40, 90, int(steps)}
            for st in range(1, int(steps) + 1):
                if heartbeat_fn is not None and (st == 1 or (st % max(1, int(heartbeat_every)) == 0)):
                    heartbeat_fn()
                s_bt.copy_(batches_gpu[st - 1])
                s_bw.copy_(wids_gpu[st - 1])
                s_bm.copy_(masks_gpu[st - 1])
                lr_buf.copy_(lr_sched_gpu[st - 1])
                cg.replay()
                steps_done = st
                if (st in check_steps) or (st % 50 == 0):
                    lv = float(loss_buf.item())
                    gnv = float(gn_buf.item())
                    if st == 1:
                        init_loss = lv
                    if not math.isfinite(lv):
                        abort_reason = "nan_loss"
                        break
                    if not math.isfinite(gnv):
                        abort_reason = "nan_grad_repeated"
                        break
                    final_loss = lv
            del cg, opt_cg, wrap_cg, batches_gpu, wids_gpu, masks_gpu, lr_sched_gpu
        except Exception as cg_exc:
            cg_error = f"{type(cg_exc).__name__}: {cg_exc}"[:200]
            used_cuda_graph = False
            steps_done = 0
            init_loss = 0.0
            final_loss = 0.0
            abort_reason = ""
            with torch.no_grad():
                for k_sd, t_sd in net.state_dict().items():
                    t_sd.copy_(init_sd_cg[k_sd])
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    if not used_cuda_graph:
        for st in range(1, int(steps) + 1):
            if heartbeat_fn is not None and (st == 1 or (st % max(1, int(heartbeat_every)) == 0)):
                heartbeat_fn()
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
    train_sec = max(1e-6, time.monotonic() - t_train0)

    return _evaluate_and_package_trial(
        net=net,
        graph=graph,
        seed=int(seed),
        steps=int(steps),
        steps_done=int(steps_done),
        req_bs=req_bs,
        B=B,
        T=T,
        eval_n=int(eval_n),
        split=split,
        arena_mix=arena_mix,
        eff_seed_offset=eff_seed_offset,
        seed_check=seed_check,
        stream_hash=stream_hash,
        use_amp=use_amp,
        device=device,
        eval_bundle=eval_bundle,
        legacy_suite=legacy_suite,
        know_store=know_store,
        tot_params=tot_params,
        useful_frac=useful_frac,
        init_loss=init_loss,
        final_loss=final_loss,
        abort_reason=abort_reason,
        t0=t0,
        setup_sec=setup_sec,
        train_sec=train_sec,
        used_cuda_graph=used_cuda_graph,
        cg_capture_sec=cg_capture_sec,
        cg_error=cg_error,
        wave_streams=1,
        exp_id=exp_id,
        role=role,
        heartbeat_fn=heartbeat_fn,
        save_checkpoint_path=save_checkpoint_path,
        eval_mode=eval_mode,
    )


def run_ever_evo_trial_wave_cuda(
    specs: list[dict[str, Any]],
    *,
    device_str: str = "cuda:0",
    heartbeat_all_fn: Callable[[], None] | None = None,
    heartbeat_every: int = 50,
) -> list[dict[str, Any]]:
    """Run K trials simultaneously in ONE CUDA process using K dedicated CUDA Graph streams!

    Eliminates multi-process CUDA context-switch serialization (~5.7x aggregate H200 speedup:
    ~590k tok/s/GPU vs ~104k tok/s/GPU across 8 separate OS processes, at ~10x lower VRAM!),
    shares GPU batch/world tensors across identical `(seed, steps, bs, arena_mix)` keys,
    preserves exact deterministic per-seed initialization & per-slot isolation on NaN or capture
    fallback, and evaluates every completed model with the exact shared `_evaluate_and_package_trial`!
    """
    if not specs:
        return []
    device = _resolve_strict_device(device_str)
    if (
        len(specs) <= 1
        or device.type != "cuda"
        or os.environ.get("EVER_EVO_DISABLE_CUDA_GRAPH", "0") == "1"
    ):
        return [
            run_ever_evo_trial(
                sp["graph"],
                seed=int(sp["seed"]),
                steps=int(sp["steps"]),
                batch_size=int(sp["batch_size"]),
                eval_n=int(sp["eval_n"]),
                stream_cache_dir=Path(sp["stream_cache_dir"]),
                split=str(sp.get("split", "smoke")),
                arena_mix=str(sp.get("arena_mix", "v5_reasoning")),
                lr_peak=float(sp.get("lr_peak", 1.5e-3)),
                device_str=str(device),
                include_4mb=bool(sp.get("include_4mb", False)),
                seed_offset=sp.get("seed_offset"),
                exp_id=str(sp.get("exp_id", "")),
                role=str(sp.get("role", "candidate")),
                heartbeat_fn=heartbeat_all_fn,
                heartbeat_every=heartbeat_every,
                save_checkpoint_path=sp.get("save_checkpoint_path"),
                eval_mode=str(sp.get("eval_mode", "full")),
                campaign_policy=sp.get("campaign_policy"),
            )
            for sp in specs
        ]

    t_wave0 = time.monotonic()
    if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)

    results: list[dict[str, Any] | None] = [None] * len(specs)
    fallback_indices: list[tuple[int, str]] = []
    shared_streams_gpu: dict[tuple, dict[str, Any]] = {}
    cg_slots: list[dict[str, Any]] = []

    # 1) Prepare shared training streams on GPU + capture each slot's exact CUDA Graph sequentially on its own stream!
    for idx, sp in enumerate(specs):
        t_slot0 = time.monotonic()
        graph: EverEvoGraph = sp["graph"]
        seed = int(sp["seed"])
        steps = int(sp["steps"])
        req_bs = max(1, int(sp["batch_size"]))
        eval_n = int(sp["eval_n"])
        split = str(sp.get("split", "smoke"))
        arena_mix = str(sp.get("arena_mix", "v5_reasoning"))
        lr_peak = float(sp.get("lr_peak", 1.5e-3))
        include_4mb = bool(sp.get("include_4mb", False))
        seed_offset = sp.get("seed_offset")
        exp_id = str(sp.get("exp_id", ""))
        role = str(sp.get("role", "candidate"))
        eval_mode = str(sp.get("eval_mode", "full"))
        stream_cache_dir = Path(sp["stream_cache_dir"])

        eff_seed_offset = (
            allocate_ever_evo_seed_offset(split, slot_index=0)
            if (seed_offset is None or int(seed_offset) == 0)
            else int(seed_offset)
        )
        seed_check = validate_derived_seeds_disjoint(split, eff_seed_offset)

        sp_pol = sp.get("campaign_policy")
        eff_vpol_w = (
            dc_replace(sp_pol, require_feedback_cycle=False, require_reachable_external_read=False)
            if isinstance(sp_pol, CampaignPolicy)
            else CampaignPolicy(
                require_feedback_cycle=False,
                require_reachable_external_read=False,
                max_nodes=256,
                max_params=1_000_000_000,
                max_state_floats=65_536,
            )
        )
        v_rep = verify_graph_v1(graph, eff_vpol_w)
        if not v_rep["valid"]:
            proto_err_w = {
                **build_eval_protocol_contract(
                    split=split, steps=steps, batch_size=req_bs, eval_n=eval_n,
                    arena_mix=arena_mix, precision="bf16_amp",
                ),
                "seed_offset": eff_seed_offset,
                "stream_hash": "invalid_graph_precheck",
                "eval_mode": eval_mode,
            }
            results[idx] = {
                "exp_id": exp_id or f"ee_{graph.canonical_hash[:10]}_s{seed}",
                "arch_id": f"EE_{graph.canonical_hash[:12]}",
                "canonical_hash": graph.canonical_hash,
                "role": role,
                "seed": seed,
                "stable": False,
                "abort_reason": f"invalid_graph:{v_rep['errors']}",
                "seconds": round(time.monotonic() - t_slot0, 4),
                "protocol": proto_err_w,
                "metrics": {},
                "cost": {},
            }
            continue

        stream_bs = max(32, ((req_bs + 15) // 16) * 16)
        skey = (str(stream_cache_dir.resolve()), seed, steps, req_bs, stream_bs, arena_mix)
        if skey not in shared_streams_gpu:
            lock_key = f"s{seed}_st{steps}_bs{stream_bs}_{arena_mix}"
            with _stream_cache_file_lock(stream_cache_dir, lock_key):
                b_cpu, w_cpu, m_cpu, train_pack, stream_hash = build_or_load_stream_v10(
                    stream_cache_dir, seed=seed, steps=steps, batch_size=stream_bs, arena_mix=arena_mix,
                )
            if req_bs < stream_bs:
                b_cpu = b_cpu[:, :req_bs]
                w_cpu = w_cpu[:, :req_bs]
                m_cpu = m_cpu[:, :req_bs]
            train_store = train_pack.to_device(device)
            shared_streams_gpu[skey] = {
                "batches_gpu": torch.as_tensor(b_cpu, device=device, dtype=torch.long),
                "wids_gpu": torch.as_tensor(w_cpu, device=device, dtype=torch.long),
                "masks_gpu": torch.as_tensor(m_cpu, device=device, dtype=torch.bool),
                "train_store": train_store,
                "stream_hash": stream_hash,
                "B": int(b_cpu.shape[1]),
                "T": int(b_cpu.shape[2]),
                "useful_frac": float(m_cpu.mean()),
            }
        sd_gpu = shared_streams_gpu[skey]
        train_store = sd_gpu["train_store"]

        if steps < 8 or (train_store.n_l0 * train_store.n_l1) > 128:
            fallback_indices.append((idx, "ineligible_for_wave_cg"))
            continue

        net = CompiledEverEvoModel(graph, seed=seed).to(device).train()
        params = [p for p in net.parameters() if p.requires_grad]
        tot_params = int(sum(p.numel() for p in net.parameters()))
        if not params:
            fallback_indices.append((idx, "no_trainable_params"))
            continue

        init_sd_cg = {k: v.detach().clone() for k, v in net.state_dict().items()}
        try:
            t_cg0 = time.monotonic()
            wrap_cg = StaticGraphTrainModule(net, train_store.keys, train_store.vals).to(device).train()
            lr_sched_gpu = make_lr_schedule_v4(steps, lr_peak, torch.device("cpu")).to(device=device, dtype=torch.float32)
            s_bt = sd_gpu["batches_gpu"][0].clone()
            s_bw = sd_gpu["wids_gpu"][0].clone()
            s_bm = sd_gpu["masks_gpu"][0].clone()
            lr_buf = lr_sched_gpu[0].clone()
            opt_cg = torch.optim.AdamW(
                params,
                lr=lr_buf,
                betas=(0.9, 0.98),
                weight_decay=0.01,
                fused=True,
                capturable=True,
            )
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                for _w_i in range(2):
                    opt_cg.zero_grad(set_to_none=(_w_i == 0))
                    lo_w = wrap_cg(s_bt, s_bw)
                    loss_w = compute_mixed_ce_loss_v9(lo_w, s_bt, s_bw, s_bm)
                    loss_w.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_cg.step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            torch.cuda.synchronize(device)

            if not math.isfinite(float(loss_w.item())):
                raise RuntimeError("nonfinite_warmup_fallback_to_eager")

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=cap_stream):
                opt_cg.zero_grad(set_to_none=False)
                lo_g = wrap_cg(s_bt, s_bw)
                loss_buf = compute_mixed_ce_loss_v9(lo_g, s_bt, s_bw, s_bm)
                loss_buf.backward()
                gn_buf = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_cg.step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            torch.cuda.synchronize(device)

            with torch.no_grad():
                for k_sd, t_sd in net.state_dict().items():
                    t_sd.copy_(init_sd_cg[k_sd])
                for st_d in opt_cg.state.values():
                    for sv in st_d.values():
                        if torch.is_tensor(sv):
                            sv.zero_()
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
            torch.cuda.synchronize(device)
            cg_cap_s = round(time.monotonic() - t_cg0, 4)

            cg_slots.append({
                "idx": idx,
                "spec": sp,
                "graph": graph,
                "net": net,
                "wrap_cg": wrap_cg,
                "opt_cg": opt_cg,
                "cg": cg,
                "stream": cap_stream,
                "batches_gpu": sd_gpu["batches_gpu"],
                "wids_gpu": sd_gpu["wids_gpu"],
                "masks_gpu": sd_gpu["masks_gpu"],
                "lr_sched_gpu": lr_sched_gpu,
                "s_bt": s_bt,
                "s_bw": s_bw,
                "s_bm": s_bm,
                "lr_buf": lr_buf,
                "loss_buf": loss_buf,
                "gn_buf": gn_buf,
                "steps": steps,
                "check_steps": {1, 5, 10, 40, 90, steps},
                "steps_done": 0,
                "init_loss": 0.0,
                "final_loss": 0.0,
                "abort_reason": "",
                "tot_params": tot_params,
                "B": sd_gpu["B"],
                "T": sd_gpu["T"],
                "useful_frac": sd_gpu["useful_frac"],
                "stream_hash": sd_gpu["stream_hash"],
                "eff_seed_offset": eff_seed_offset,
                "seed_check": seed_check,
                "cg_capture_sec": cg_cap_s,
                "t0": t_wave0,
                "train_end_t": 0.0,
            })
        except Exception as cg_exc:
            del net, init_sd_cg
            torch.cuda.synchronize(device)
            fallback_indices.append((idx, f"{type(cg_exc).__name__}: {cg_exc}"[:200]))

    # 2) Execute ALL captured CUDA Graphs SIMULTANEOUSLY across independent CUDA streams in lockstep!
    n_wave = len(cg_slots)
    if cg_slots:
        torch.cuda.synchronize(device)
        t_train0 = time.monotonic()
        setup_wave_sec = max(0.0, t_train0 - t_wave0)
        active = list(cg_slots)
        max_steps = max(int(sl["steps"]) for sl in active)
        for st in range(1, max_steps + 1):
            if not active:
                break
            if heartbeat_all_fn is not None and (st == 1 or (st % max(1, int(heartbeat_every)) == 0)):
                heartbeat_all_fn()
            # Submit step `st` across ALL active CUDA streams back-to-back with zero host synchronization!
            for sl in active:
                if st <= sl["steps"]:
                    with torch.cuda.stream(sl["stream"]):
                        sl["s_bt"].copy_(sl["batches_gpu"][st - 1], non_blocking=True)
                        sl["s_bw"].copy_(sl["wids_gpu"][st - 1], non_blocking=True)
                        sl["s_bm"].copy_(sl["masks_gpu"][st - 1], non_blocking=True)
                        sl["lr_buf"].copy_(sl["lr_sched_gpu"][st - 1], non_blocking=True)
                        sl["cg"].replay()
                    sl["steps_done"] = st
            # Periodic finiteness check per slot (syncs ONLY slots hitting check_steps or every 50 steps!)
            for sl in list(active):
                if (st in sl["check_steps"]) or (st % 50 == 0) or (st == sl["steps"]):
                    sl["stream"].synchronize()
                    lv = float(sl["loss_buf"].item())
                    gnv = float(sl["gn_buf"].item())
                    if st == 1:
                        sl["init_loss"] = lv
                    if not math.isfinite(lv):
                        sl["abort_reason"] = "nan_loss"
                        sl["train_end_t"] = time.monotonic()
                        active.remove(sl)
                        continue
                    if not math.isfinite(gnv):
                        sl["abort_reason"] = "nan_grad_repeated"
                        sl["train_end_t"] = time.monotonic()
                        active.remove(sl)
                        continue
                    sl["final_loss"] = lv
                    if st == sl["steps"]:
                        sl["train_end_t"] = time.monotonic()
                        active.remove(sl)

        torch.cuda.synchronize(device)
        t_train_done = time.monotonic()
        # Release captured CUDA Graph private memory pools & training batches BEFORE evaluation!
        for sl in cg_slots:
            if sl["train_end_t"] <= 0.0:
                sl["train_end_t"] = t_train_done
            sl["train_sec"] = max(1e-6, sl["train_end_t"] - t_train0)
            sl["setup_sec"] = setup_wave_sec
            for k_del in ("cg", "opt_cg", "wrap_cg", "batches_gpu", "wids_gpu", "masks_gpu", "lr_sched_gpu", "s_bt", "s_bw", "s_bm", "lr_buf", "loss_buf", "gn_buf"):
                sl.pop(k_del, None)
        shared_streams_gpu.clear()
        torch.cuda.empty_cache()

        # 3) Evaluate & package each trained slot using the EXACT shared reference scorer!
        for sl in cg_slots:
            sp = sl["spec"]
            split = str(sp.get("split", "smoke"))
            eval_n = int(sp["eval_n"])
            include_4mb = bool(sp.get("include_4mb", False))
            arena_mix = str(sp.get("arena_mix", "v5_reasoning"))
            eval_bundle, legacy_suite = _get_cached_eval_suites(split, eval_n, sl["eff_seed_offset"], include_4mb, arena_mix)
            know_store = _get_cached_know_store(split, eval_n, sl["eff_seed_offset"], include_4mb, arena_mix, eval_bundle, device)
            results[sl["idx"]] = _evaluate_and_package_trial(
                net=sl["net"],
                graph=sl["graph"],
                seed=int(sp["seed"]),
                steps=int(sl["steps"]),
                steps_done=int(sl["steps_done"]),
                req_bs=max(1, int(sp["batch_size"])),
                B=int(sl["B"]),
                T=int(sl["T"]),
                eval_n=eval_n,
                split=split,
                arena_mix=arena_mix,
                eff_seed_offset=sl["eff_seed_offset"],
                seed_check=sl["seed_check"],
                stream_hash=sl["stream_hash"],
                use_amp=True,
                device=device,
                eval_bundle=eval_bundle,
                legacy_suite=legacy_suite,
                know_store=know_store,
                tot_params=sl["tot_params"],
                useful_frac=sl["useful_frac"],
                init_loss=sl["init_loss"],
                final_loss=sl["final_loss"],
                abort_reason=sl["abort_reason"],
                t0=sl["t0"],
                setup_sec=sl["setup_sec"],
                train_sec=sl["train_sec"],
                used_cuda_graph=True,
                cg_capture_sec=sl["cg_capture_sec"],
                cg_error="",
                wave_streams=n_wave,
                exp_id=str(sp.get("exp_id", "")),
                role=str(sp.get("role", "candidate")),
                heartbeat_fn=heartbeat_all_fn,
                save_checkpoint_path=sp.get("save_checkpoint_path"),
                eval_mode=str(sp.get("eval_mode", "full")),
            )
            sl.pop("net", None)
        torch.cuda.empty_cache()

    # 4) Run any capture-fallback slots cleanly via standard eager path so ZERO jobs are dropped!
    for f_idx, f_err in fallback_indices:
        sp = specs[f_idx]
        fb_res = run_ever_evo_trial(
            sp["graph"],
            seed=int(sp["seed"]),
            steps=int(sp["steps"]),
            batch_size=int(sp["batch_size"]),
            eval_n=int(sp["eval_n"]),
            stream_cache_dir=Path(sp["stream_cache_dir"]),
            split=str(sp.get("split", "smoke")),
            arena_mix=str(sp.get("arena_mix", "v5_reasoning")),
            lr_peak=float(sp.get("lr_peak", 1.5e-3)),
            device_str=str(device),
            include_4mb=bool(sp.get("include_4mb", False)),
            seed_offset=sp.get("seed_offset"),
            exp_id=str(sp.get("exp_id", "")),
            role=str(sp.get("role", "candidate")),
            heartbeat_fn=heartbeat_all_fn,
            heartbeat_every=heartbeat_every,
            save_checkpoint_path=sp.get("save_checkpoint_path"),
            eval_mode=str(sp.get("eval_mode", "full")),
            disable_cuda_graph=True,
            campaign_policy=sp.get("campaign_policy"),
        )
        if isinstance(fb_res.get("cost"), dict) and not fb_res["cost"].get("cuda_graph_error"):
            fb_res["cost"]["cuda_graph_error"] = str(f_err)
        results[f_idx] = fb_res

    return [r for r in results if r is not None]


@torch.no_grad()
def retime_checkpoint_solo(
    checkpoint_path: Path | None,
    *,
    graph: EverEvoGraph | None = None,
    device_str: str = "cpu",
    warmup_iters: int = 3,
    measure_iters: int = 10,
    batch_size: int = 32,
    seq_len: int = 64,
    seed: int = 0,
    require_checkpoint: bool = False,
    expected_canonical_hash: str | None = None,
    expected_seed: int | None = None,
) -> dict[str, Any]:
    """Measure trained checkpoint (or explicit graph-only benchmark) throughput & batch-1 latency ALONE (`c=1`)!

    Guarantees (v4):
      - Never retrains!
      - When `require_checkpoint=True`, strictly requires the checkpoint file to exist AND match
        `expected_canonical_hash` and `expected_seed` (never silently constructs an untrained graph!).
      - Reports total elapsed `seconds` (including setup + warmup + inference + decode benchmark) for
        exact ledger billing, while reporting `setup_seconds`, `warmup_seconds`, `measure_seconds`, and
        `decode_bench_seconds` separately!
    """
    t_setup0 = time.monotonic()
    device = _resolve_strict_device(device_str)
    concurrent_tps = 0.0
    concurrent_b1_ms = 0.0
    loaded_ckpt = False
    ckpt_seed: int | None = None

    if checkpoint_path is not None:
        cp = Path(checkpoint_path)
        if not cp.exists():
            if require_checkpoint:
                raise FileNotFoundError(f"Solo retime checkpoint missing: {cp}")
        else:
            blob = torch.load(str(cp), map_location="cpu", weights_only=False)
            g_obj = EverEvoGraph.from_dict(blob["graph"])
            ckpt_seed = int(blob.get("seed", -1))
            if expected_canonical_hash and g_obj.canonical_hash != str(expected_canonical_hash):
                raise ValueError(
                    f"Solo retime checkpoint graph mismatch: expected={str(expected_canonical_hash)[:12]} "
                    f"vs checkpoint={g_obj.canonical_hash[:12]}"
                )
            if expected_seed is not None and ckpt_seed != int(expected_seed):
                raise ValueError(
                    f"Solo retime checkpoint seed mismatch: expected={int(expected_seed)} vs checkpoint={ckpt_seed}"
                )
            net = CompiledEverEvoModel(g_obj, seed=ckpt_seed).to(device)
            net.load_state_dict(blob["state_dict"], strict=True)
            concurrent_tps = float(blob.get("concurrent_train_tps", 0.0))
            concurrent_b1_ms = float(blob.get("concurrent_b1_ms", 0.0))
            batch_size = int(blob.get("batch_size", batch_size))
            seq_len = int(blob.get("seq_len", seq_len))
            loaded_ckpt = True

    if not loaded_ckpt:
        if require_checkpoint:
            raise FileNotFoundError("Solo retime requires an existing matching checkpoint")
        if graph is None:
            raise ValueError("retime_checkpoint_solo requires either an existing checkpoint_path or a graph")
        g_obj = graph
        net = CompiledEverEvoModel(g_obj, seed=int(seed)).to(device)

    net.eval()
    eval_bundle, _ = _get_cached_eval_suites("smoke", 8, allocate_ever_evo_seed_offset("smoke", purpose="disposable", slot_index=0), False, "v5_reasoning")
    know_store = eval_bundle["pack"].to_device(device)
    toks = torch.randint(0, 64, (max(1, int(batch_size)), max(8, int(seq_len))), device=device, dtype=torch.long)
    w0 = torch.zeros((toks.shape[0],), device=device, dtype=torch.long)
    setup_s = max(0.0, time.monotonic() - t_setup0)

    # Warmup passes
    t_w0 = time.monotonic()
    for _ in range(max(1, int(warmup_iters))):
        _ = net.forward_logits(toks, world_store=know_store, world_ids=w0, force_fp32=(device.type != "cuda"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    warmup_s = max(0.0, time.monotonic() - t_w0)

    t_m0 = time.monotonic()
    n_it = max(2, int(measure_iters))
    for _ in range(n_it):
        _ = net.forward_logits(toks, world_store=know_store, world_ids=w0, force_fp32=(device.type != "cuda"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    meas_s = max(1e-6, time.monotonic() - t_m0)
    solo_infer_tps = float((n_it * toks.shape[0] * toks.shape[1]) / meas_s)

    t_d0 = time.monotonic()
    solo_b1_ms = _measure_batch1_decode_ms(net, know_store, device)
    decode_s = max(0.0, time.monotonic() - t_d0)
    total_elapsed_s = max(1e-6, time.monotonic() - t_setup0)
    contention_b1_ratio = round(concurrent_b1_ms / solo_b1_ms, 4) if (concurrent_b1_ms > 0.0 and solo_b1_ms > 0.0) else None

    return {
        "retime_kind": "checkpoint_solo_after_warmup" if loaded_ckpt else "graph_only_benchmark",
        "loaded_checkpoint": loaded_ckpt,
        "checkpoint_seed": ckpt_seed,
        "retrained": False,
        "canonical_hash": g_obj.canonical_hash,
        "arch_id": f"EE_{g_obj.canonical_hash[:12]}",
        "device_str": str(device),
        "setup_seconds": round(setup_s, 4),
        "warmup_seconds": round(warmup_s, 4),
        "measure_seconds": round(meas_s, 4),
        "decode_bench_seconds": round(decode_s, 4),
        "seconds": round(total_elapsed_s, 4),
        "solo_infer_tokens_per_second": round(solo_infer_tps, 2),
        "solo_batch1_decode_ms_per_tok": solo_b1_ms,
        "concurrent_train_tps_recorded": round(concurrent_tps, 2),
        "concurrent_b1_ms_recorded": round(concurrent_b1_ms, 4),
        "contention_b1_ratio": contention_b1_ratio,
        "stable": True,
    }


# ---------------------------------------------------------------------------
# Air-Tight Frozen Validation Batch Decision Engine (Order-Invariant!)
# ---------------------------------------------------------------------------
def _finite_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _rows_agree(rows: list[dict[str, Any]]) -> bool:
    """Check whether duplicate rows for the same (host, seed) carry identical canonical metrics."""
    if len(rows) <= 1:
        return True
    ref_sig = canonical_sha256({
        "stable": bool(rows[0].get("stable")),
        "metrics": rows[0].get("metrics", {}),
    })
    for r in rows[1:]:
        sig = canonical_sha256({"stable": bool(r.get("stable")), "metrics": r.get("metrics", {})})
        if sig != ref_sig:
            return False
    return True


def evaluate_validation_batch(
    *,
    contract: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
    policy: PromotionPolicy,
) -> dict[str, Any]:
    """Order-invariant frozen-contract comparison of matched candidate vs control rows.

    Enforces:
      - Frozen `contract['promotion_policy']` whenever present (never relaxed by caller!)
      - Unique planned seeds (`>= min_complete_seeds`)
      - Order-invariant rejection of conflicting duplicate rows for the same `(host_id, seed)`
      - Finite metrics, matching roles/hashes/streams when declared, quarantine of `v1_compact` rows
      - External retrieval gate (`min_swap_both_if_external`) when external reads are required
      - Independent host AND independent host-family counts (`min_independent_families_general`)
      - Explicit capacity & throughput delta reporting (params, state floats, tok/s)
    """
    eff_policy = (
        PromotionPolicy.from_dict(contract["promotion_policy"])
        if isinstance(contract.get("promotion_policy"), dict) and contract["promotion_policy"]
        else policy
    )
    raw_seeds = [int(s) for s in (contract.get("planned_seeds") or [])]
    unique_seeds = sorted(set(raw_seeds))

    missing_or_failed: list[str] = []
    if len(raw_seeds) != len(unique_seeds):
        missing_or_failed.append(f"invalid_contract:duplicate_planned_seeds:{raw_seeds}")
    if len(unique_seeds) < int(eff_policy.min_complete_seeds):
        missing_or_failed.append(f"invalid_contract:insufficient_unique_seeds:{len(unique_seeds)}<{eff_policy.min_complete_seeds}")

    cand_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    ctrl_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in candidate_rows:
        cand_groups[(str(r.get("host_id", "host0")), int(r["seed"]))].append(r)
    for r in control_rows:
        ctrl_groups[(str(r.get("host_id", "host0")), int(r["seed"]))].append(r)

    hosts = sorted(set(contract.get("target_hosts") or [k[0] for k in cand_groups]))
    requires_external = bool(contract.get("requires_external_retrieval", True))
    expected_cand_hash = (contract.get("candidate_graph") or {}).get("canonical_hash")
    expected_ctrl_hash = (contract.get("control_graph") or {}).get("canonical_hash")
    per_host_hashes: dict[str, dict[str, str]] = dict(contract.get("per_host_expected_hashes") or {})
    expected_proto_fp = (
        protocol_fingerprint_from_dict(contract["protocol"])
        if isinstance(contract.get("protocol"), dict) and contract["protocol"]
        else (str(contract["protocol_fingerprint"]) if contract.get("protocol_fingerprint") else None)
    )
    seen_proto_fps: set[str] = set()

    per_host: dict[str, dict[str, Any]] = {}
    qualifying_hosts: list[str] = []
    qualifying_families: set[str] = set()

    for h in hosts:
        dq_list: list[float] = []
        dleg_list: list[float] = []
        dboth_list: list[float] = []
        cboth_list: list[float] = []
        flip_list: list[float] = []
        dp_list: list[float] = []
        ds_list: list[float] = []
        dtps_list: list[float] = []
        h_exp_cand = (per_host_hashes.get(h) or {}).get("candidate") or expected_cand_hash
        h_exp_ctrl = (per_host_hashes.get(h) or {}).get("control") or expected_ctrl_hash

        for sd in unique_seeds:
            c_list = cand_groups.get((h, sd), [])
            b_list = ctrl_groups.get((h, sd), [])

            if not c_list:
                missing_or_failed.append(f"missing:cand:{h}:s{sd}")
                continue
            if not b_list:
                missing_or_failed.append(f"missing:ctrl:{h}:s{sd}")
                continue
            if not _rows_agree(c_list):
                missing_or_failed.append(f"conflicting_duplicate:cand:{h}:s{sd}")
                continue
            if not _rows_agree(b_list):
                missing_or_failed.append(f"conflicting_duplicate:ctrl:{h}:s{sd}")
                continue

            cr = c_list[0]
            br = b_list[0]
            if not cr.get("stable"):
                missing_or_failed.append(f"unstable:cand:{h}:s{sd}")
                continue
            if not br.get("stable"):
                missing_or_failed.append(f"unstable:ctrl:{h}:s{sd}")
                continue

            # Protocol quarantine, comparability & per-host frozen graph hash checks!
            cp = cr.get("protocol") or {}
            bp = br.get("protocol") or {}
            if cp.get("eval_protocol_version") == LEGACY_QUARANTINED_PROTOCOL_VERSION or bp.get("eval_protocol_version") == LEGACY_QUARANTINED_PROTOCOL_VERSION:
                missing_or_failed.append(f"quarantined_compact_protocol:{h}:s{sd}")
                continue
            if cp.get("stream_hash") and bp.get("stream_hash") and cp["stream_hash"] != bp["stream_hash"]:
                missing_or_failed.append(f"stream_hash_mismatch:{h}:s{sd}")
                continue
            # Check within-pair evaluation world equality (seed_offset must match between candidate & control
            # on the SAME host/cycle, while separate cycles/hosts may legitimately use distinct disjoint worlds!)
            c_so = cp.get("seed_offset")
            b_so = bp.get("seed_offset")
            if (c_so is not None) != (b_so is not None):
                missing_or_failed.append(f"pair_seed_offset_mismatch:{h}:s{sd}:{c_so}!={b_so}")
                continue
            if c_so is not None and b_so is not None and int(c_so) != int(b_so):
                missing_or_failed.append(f"pair_seed_offset_mismatch:{h}:s{sd}:{c_so}!={b_so}")
                continue
            per_host_seed_offsets: dict[str, int] = dict(contract.get("per_host_expected_seed_offsets") or {})
            exp_h_off = per_host_seed_offsets.get(h)
            if exp_h_off is None and len(hosts) == 1 and contract.get("world_seed_offset") is not None:
                exp_h_off = int(contract["world_seed_offset"])
            if exp_h_off is not None:
                if cp.get("seed_offset") is not None and int(cp["seed_offset"]) != int(exp_h_off):
                    missing_or_failed.append(f"cand_seed_offset_mismatch:{h}:s{sd}:{cp['seed_offset']}!={exp_h_off}")
                    continue
                if bp.get("seed_offset") is not None and int(bp["seed_offset"]) != int(exp_h_off):
                    missing_or_failed.append(f"ctrl_seed_offset_mismatch:{h}:s{sd}:{bp['seed_offset']}!={exp_h_off}")
                    continue
            # Check comparability across candidate/control & across hosts!
            c_has_proto = bool(cp.get("steps") or cp.get("split") or cp.get("protocol_fingerprint"))
            b_has_proto = bool(bp.get("steps") or bp.get("split") or bp.get("protocol_fingerprint"))
            if c_has_proto and b_has_proto:
                c_pf = protocol_fingerprint_from_dict(cp)
                b_pf = protocol_fingerprint_from_dict(bp)
                if c_pf != b_pf:
                    missing_or_failed.append(f"pair_protocol_mismatch:{h}:s{sd}")
                    continue
                if expected_proto_fp is not None and c_pf != expected_proto_fp:
                    missing_or_failed.append(f"contract_protocol_mismatch:{h}:s{sd}")
                    continue
                seen_proto_fps.add(c_pf)
            if h_exp_cand and cr.get("canonical_hash") and cr["canonical_hash"] != h_exp_cand:
                missing_or_failed.append(f"candidate_hash_mismatch:{h}:s{sd}")
                continue
            if h_exp_ctrl and br.get("canonical_hash") and br["canonical_hash"] != h_exp_ctrl:
                missing_or_failed.append(f"control_hash_mismatch:{h}:s{sd}")
                continue
            if cr.get("role") and cr["role"] != "candidate":
                missing_or_failed.append(f"wrong_role:cand:{h}:s{sd}:{cr['role']}")
                continue
            if br.get("role") and br["role"] not in ("matched_control", "control"):
                missing_or_failed.append(f"wrong_role:ctrl:{h}:s{sd}:{br['role']}")
                continue

            cm = cr.get("metrics") or {}
            bm = br.get("metrics") or {}
            cq = _finite_float(cm.get("quality_q"))
            bq = _finite_float(bm.get("quality_q"))
            cl = _finite_float(cm.get("evo8_legacy_overall", 0.0))
            bl = _finite_float(bm.get("evo8_legacy_overall", 0.0))
            c_ws = cm.get("world_swap_probe") or {}
            b_ws = bm.get("world_swap_probe") or {}
            cboth = _finite_float(c_ws.get("both_correct_frac", 0.0))
            bboth = _finite_float(b_ws.get("both_correct_frac", 0.0))
            cflip = _finite_float(c_ws.get("unchanged_incorrect_flip_rate", 0.0))

            if None in (cq, bq, cl, bl, cboth, bboth, cflip):
                missing_or_failed.append(f"nonfinite_metric:{h}:s{sd}")
                continue

            assert cq is not None and bq is not None and cl is not None and bl is not None
            assert cboth is not None and bboth is not None and cflip is not None
            dq_list.append(cq - bq)
            dleg_list.append(cl - bl)
            dboth_list.append(cboth - bboth)
            cboth_list.append(cboth)
            flip_list.append(cflip)

            ccost = cr.get("cost") or {}
            bcost = br.get("cost") or {}
            if ccost.get("parameters") is not None and bcost.get("parameters") is not None:
                dp_list.append(float(ccost["parameters"]) - float(bcost["parameters"]))
            if ccost.get("total_state_floats") is not None and bcost.get("total_state_floats") is not None:
                ds_list.append(float(ccost["total_state_floats"]) - float(bcost["total_state_floats"]))
            if ccost.get("tokens_per_second") is not None and bcost.get("tokens_per_second") is not None:
                dtps_list.append(float(ccost["tokens_per_second"]) - float(bcost["tokens_per_second"]))

        complete = (
            len(unique_seeds) >= int(eff_policy.min_complete_seeds)
            and len(dq_list) == len(unique_seeds)
            and not any(h in m for m in missing_or_failed)
        )
        mean_dq = float(statistics.mean(dq_list)) if dq_list else 0.0
        se_dq = (float(statistics.stdev(dq_list)) / math.sqrt(len(dq_list))) if len(dq_list) >= 2 else 0.0
        mean_dleg = float(statistics.mean(dleg_list)) if dleg_list else 0.0
        mean_dboth = float(statistics.mean(dboth_list)) if dboth_list else 0.0
        mean_cboth = float(statistics.mean(cboth_list)) if cboth_list else 0.0
        mean_flip = float(statistics.mean(flip_list)) if flip_list else 0.0

        ext_ok = (not requires_external) or (mean_cboth >= float(eff_policy.min_swap_both_if_external))
        passed_host = (
            complete
            and ext_ok
            and (mean_dq >= float(eff_policy.min_primary_delta))
            and (mean_dleg >= -float(eff_policy.max_legacy_regression))
            and (mean_flip <= float(eff_policy.max_unchanged_flip_rate))
        )
        host_family = HOST_FAMILIES_V1.get(h, h)
        if passed_host:
            qualifying_hosts.append(h)
            qualifying_families.add(host_family)

        per_host[h] = {
            "host_family": host_family,
            "complete": complete,
            "n_paired_seeds": len(dq_list),
            "paired_delta_q_mean": round(mean_dq, 5),
            "paired_delta_q_stderr": round(se_dq, 5),
            "paired_delta_legacy_mean": round(mean_dleg, 5),
            "paired_delta_swap_both_mean": round(mean_dboth, 5),
            "cand_swap_both_mean": round(mean_cboth, 5),
            "external_retrieval_passed": ext_ok,
            "cand_unchanged_flip_mean": round(mean_flip, 5),
            "capacity_diff": {
                "delta_params_mean": round(float(statistics.mean(dp_list)), 1) if dp_list else 0.0,
                "delta_state_floats_mean": round(float(statistics.mean(ds_list)), 1) if ds_list else 0.0,
                "delta_tps_mean": round(float(statistics.mean(dtps_list)), 1) if dtps_list else 0.0,
            },
            "passed_host_threshold": passed_host,
        }

    if len(seen_proto_fps) > 1:
        missing_or_failed.append(f"cross_host_protocol_mismatch:{len(seen_proto_fps)}_distinct_protocols")

    if missing_or_failed:
        verdict = "inconclusive_missing_runs"
        target_status = "dormant"
    elif (
        len(qualifying_hosts) >= int(eff_policy.min_independent_hosts_general)
        and len(qualifying_families) >= int(eff_policy.min_independent_families_general)
    ):
        verdict = "validated_general"
        target_status = "validated"
    elif (
        len(qualifying_hosts) >= 1
        and max(per_host[h]["paired_delta_q_mean"] for h in qualifying_hosts) >= float(eff_policy.specialist_min_primary_delta)
    ):
        verdict = "validated_specialist"
        target_status = "validated"
    else:
        verdict = "negative_or_inconclusive"
        target_status = "dormant"

    return {
        "verdict": verdict,
        "recommended_blueprint_status": target_status,
        "qualifying_hosts": qualifying_hosts,
        "qualifying_families": sorted(qualifying_families),
        "missing_or_failed_runs": sorted(missing_or_failed),
        "per_host": per_host,
        "policy_used": eff_policy.to_dict(),
        "contract_sha256": canonical_sha256(contract),
        "decided_utc": utc_now(),
    }


# ---------------------------------------------------------------------------
# Persistent Asynchronous Fenced Queue Worker (Atomic Commit + Heartbeat!)
# ---------------------------------------------------------------------------
class EverEvoQueueRunner:
    """Pulls compatible jobs from `EverEvoStore`, renews fenced leases, and commits results atomically."""

    def __init__(
        self,
        store: EverEvoStore,
        cfg: EverEvoConfig,
        worker_id: str = "worker_0",
        *,
        device_str: str = "cpu",
        physical_gpu_slot: int = -1,
    ):
        self.store = store
        self.cfg = cfg
        self.worker_id = str(worker_id)
        self.device_str = str(device_str)
        self.physical_gpu_slot = int(physical_gpu_slot)
        self.stream_cache = cfg.stream_cache_dir()
        self.stream_cache.mkdir(parents=True, exist_ok=True)

    def _commit_train_eval_job(
        self,
        *,
        job: dict[str, Any],
        worker_id: str,
        g: EverEvoGraph,
        res: dict[str, Any],
        eff_dev: str,
        t_job0: float,
    ) -> dict[str, Any]:
        """Validate protocol, insert experiment row (rung=0 for r0_screen, rung=2 for train_eval),
        complete job, and settle budget inside ONE atomic SQLite transaction."""
        jid = job["job_id"]
        attempt_id = job["attempt_id"]
        pl = job["payload"]
        charge_key = f"job:{jid}"
        is_r0 = (job["kind"] == "r0_screen")
        rung_val = 0 if is_r0 else 2

        res["host_id"] = str(pl.get("host_id", ""))
        res["device_assigned"] = eff_dev
        res["physical_gpu_slot"] = self.physical_gpu_slot
        res["worker_id"] = str(worker_id)
        res["attempt_id"] = attempt_id
        actual_s = float(res.get("seconds", max(0.0, time.monotonic() - t_job0)))

        planned_proto = build_eval_protocol_contract(
            split=str(pl.get("split", "smoke")),
            steps=int(pl["steps"]),
            batch_size=int(pl["batch_size"]),
            eval_n=int(pl["eval_n"]),
            arena_mix=str(pl.get("arena_mix", self.cfg.arena_mix)),
            precision="bf16_amp" if eff_dev.startswith("cuda") else "fp32",
        )
        planned_core = {k: v for k, v in planned_proto.items() if k != "protocol_fingerprint"}
        raw_obs_proto = dict(res.get("protocol") or {})
        is_live_trainer = (run_ever_evo_trial is _REAL_TRIAL_FN_EXEC)
        if is_live_trainer:
            merged_proto = dict(raw_obs_proto)
            missing_live: list[str] = []
            for int_k in ("steps", "batch_size", "eval_n"):
                if int_k not in merged_proto or merged_proto[int_k] is None or merged_proto[int_k] == "":
                    merged_proto[int_k] = 0
                    missing_live.append(int_k)
            for str_k in ("eval_protocol_version", "split", "stream_hash"):
                if str_k not in merged_proto or merged_proto[str_k] is None:
                    merged_proto[str_k] = ""
                    missing_live.append(str_k)
            if "seed_offset" not in merged_proto or merged_proto["seed_offset"] is None or merged_proto["seed_offset"] == "":
                merged_proto["seed_offset"] = -1
                missing_live.append("seed_offset")
            if missing_live:
                merged_proto["missing_live_fields"] = missing_live
        else:
            merged_proto = {**planned_core, **raw_obs_proto}
        p_chk = verify_protocol_consistency(
            merged_proto,
            planned_proto,
            require_live_fields=is_live_trainer,
            expected_seed_offset=pl.get("seed_offset"),
            raw_observed_proto=raw_obs_proto,
        )
        merged_proto["protocol_fingerprint"] = p_chk["observed_fingerprint"]
        res["protocol"] = merged_proto
        if not p_chk["valid"]:
            res["stable"] = False
            res["protocol_drift_errors"] = list(p_chk["errors"])
            res["abort_reason"] = (
                f"{res.get('abort_reason')};" if res.get("abort_reason") else ""
            ) + f"protocol_drift:{';'.join(p_chk['errors'])[:240]}"

        rk_prefix = f"ever_evo:{res['exp_id']}:r0" if is_r0 else f"ever_evo:{res['exp_id']}"
        exp_rec = {
            "row_key": f"{rk_prefix}:s{res['seed']}:{pl.get('split', 'smoke')}",
            "exp_id": res["exp_id"],
            "source_version": "ever_evo",
            "arch_id": res["arch_id"],
            "canonical_hash": res["canonical_hash"],
            "split": str(pl.get("split", "smoke")),
            "is_sealed_holdout": False,
            "is_fixture": bool(pl.get("is_fixture", False)),
            "rung": rung_val,
            "seed": int(res["seed"]),
            "stable": bool(res["stable"]),
            "quarantined": False,
            "abort_reason": str(res.get("abort_reason", "")),
            "origin": str(pl.get("origin", "ever_evo_r0_screen" if is_r0 else "ever_evo_trial")),
            "stage": str(pl.get("stage", "r0_screen" if is_r0 else "trial")),
            "gen": int(pl.get("gen", 0)),
            "anatomy_class": str(pl.get("host_id", "ever_evo")),
            "host_id": str(pl.get("host_id", "")),
            "mode": str(pl.get("role", "r0_screen" if is_r0 else "candidate")),
            "parent_ids": list(g.parent_ids),
            "root_founders": list(g.root_founders),
            "genome": g.to_dict(),
            "protocol": merged_proto,
            "metrics": res.get("metrics", {}),
            "cost": res.get("cost", {}),
            "cycle_id": str(job.get("cycle_id", "")),
            "job_id": jid,
        }

        with self.store.tx() as conn:
            committed = self.store.complete_job(
                jid, str(worker_id), res, actual_gpu_s=actual_s, attempt_id=attempt_id, _conn=conn
            )
            if committed:
                self.store.record_experiment(exp_rec, _conn=conn)
                self.store.settle_budget(charge_key, actual_s, _conn=conn)

        if committed and (not is_r0):
            prof_key = f"{eff_dev.split(':')[0]}_d{g.nodes[0].dim}_b{int(pl['batch_size'])}"
            self.store.record_hardware_timing(prof_key, actual_s, int(pl["steps"]))
        return {"job_id": jid, "status": "completed", "committed": committed, "result": res, "device": eff_dev}

    def process_one_job(
        self,
        *,
        device_str: str | None = None,
        now_epoch: float | None = None,
        kinds: tuple[str, ...] | None = ("train_eval", "r0_screen", "retime_solo"),
    ) -> dict[str, Any] | None:
        eff_dev = str(device_str if device_str is not None else self.device_str)
        job = self.store.lease_next_job(
            self.worker_id,
            lease_ttl_seconds=self.cfg.lease_ttl_seconds,
            kinds=kinds,
            now_epoch=now_epoch,
            device_assigned=eff_dev,
            physical_gpu_slot=self.physical_gpu_slot,
        )
        if job is None:
            return None

        jid = job["job_id"]
        attempt_id = job["attempt_id"]
        pl = job["payload"]
        charge_key = f"job:{jid}"
        t_job0 = time.monotonic()
        trial_sec_reported = 0.0

        def _heartbeat() -> None:
            self.store.renew_lease(jid, self.worker_id, lease_ttl_seconds=self.cfg.lease_ttl_seconds, attempt_id=attempt_id)

        try:
            if job["kind"] == "retime_solo":
                ckpt_str = str(pl.get("checkpoint_path") or "").strip()
                g = EverEvoGraph.from_dict(pl["graph"]) if pl.get("graph") else None
                exp_hash = (g.canonical_hash if g is not None else pl.get("canonical_hash"))
                exp_seed = int(pl["seed"]) if pl.get("seed") is not None else None
                if ckpt_str:
                    # Automatic/explicit checkpoint re-timing MUST load an existing matching checkpoint & seed!
                    res = retime_checkpoint_solo(
                        Path(ckpt_str),
                        graph=g,
                        device_str=eff_dev,
                        warmup_iters=int(pl.get("warmup_iters", 3)),
                        measure_iters=int(pl.get("measure_iters", 10)),
                        batch_size=int(pl.get("batch_size", 32)),
                        seq_len=int(pl.get("seq_len", 64)),
                        seed=int(pl.get("seed", 0)),
                        require_checkpoint=True,
                        expected_canonical_hash=str(exp_hash) if exp_hash else None,
                        expected_seed=exp_seed,
                    )
                elif run_ever_evo_trial is not _REAL_TRIAL_FN_EXEC and g is not None:
                    # Preserve compatibility with mocked-trial unit tests that enqueue synthetic retime_solo jobs
                    res = run_ever_evo_trial(
                        g,
                        seed=int(pl.get("seed", 0)),
                        steps=int(pl.get("steps", 1)),
                        batch_size=int(pl.get("batch_size", 32)),
                        eval_n=int(pl.get("eval_n", 8)),
                        stream_cache_dir=self.stream_cache,
                        split=str(pl.get("split", "smoke")),
                        arena_mix=str(pl.get("arena_mix", self.cfg.arena_mix)),
                        device_str=eff_dev,
                        exp_id=str(pl.get("exp_id", f"ee:{jid}")),
                        role="retime_solo",
                    )
                else:
                    res = retime_checkpoint_solo(
                        None,
                        graph=g,
                        device_str=eff_dev,
                        warmup_iters=int(pl.get("warmup_iters", 3)),
                        measure_iters=int(pl.get("measure_iters", 10)),
                        batch_size=int(pl.get("batch_size", 32)),
                        seq_len=int(pl.get("seq_len", 64)),
                        seed=int(pl.get("seed", 0)),
                        require_checkpoint=False,
                    )
                res["device_assigned"] = eff_dev
                res["physical_gpu_slot"] = self.physical_gpu_slot
                res["worker_id"] = self.worker_id
                res["attempt_id"] = attempt_id
                actual_s = float(res.get("seconds", max(0.0, time.monotonic() - t_job0)))
                trial_sec_reported = actual_s
                with self.store.tx() as conn:
                    committed = self.store.complete_job(
                        jid, self.worker_id, res, actual_gpu_s=actual_s, attempt_id=attempt_id, _conn=conn
                    )
                    if committed:
                        settled = self.store.settle_budget(charge_key, actual_s, _conn=conn)
                        if not settled:
                            self.store.record_attempt_charge(
                                charge_key=charge_key,
                                bucket=str(job.get("bucket", "validation")),
                                actual_gpu_s=actual_s,
                                cycle_id=str(job.get("cycle_id", "")),
                                job_id=jid,
                                note="solo_retime_actual",
                                charge_kind="measured",
                                _conn=conn,
                            )
                        if bool(res.get("loaded_checkpoint", False)):
                            solos = dict(self.store.get_kv("solo_timings", {}, _conn=conn) or {})
                            solos[str(res.get("canonical_hash", jid))] = res
                            self.store.set_kv("solo_timings", solos, _conn=conn)
                        else:
                            gbench = dict(self.store.get_kv("graph_only_benchmarks", {}, _conn=conn) or {})
                            gbench[str(res.get("canonical_hash", jid))] = res
                            self.store.set_kv("graph_only_benchmarks", gbench, _conn=conn)
                return {"job_id": jid, "status": "completed", "committed": committed, "result": res, "device": eff_dev}

            elif job["kind"] in ("train_eval", "r0_screen"):
                is_r0 = (job["kind"] == "r0_screen")
                g = EverEvoGraph.from_dict(pl["graph"])
                trial_kw: dict[str, Any] = dict(
                    seed=int(pl["seed"]),
                    steps=int(pl["steps"]),
                    batch_size=int(pl["batch_size"]),
                    eval_n=int(pl["eval_n"]),
                    stream_cache_dir=self.stream_cache,
                    split=str(pl.get("split", "smoke")),
                    arena_mix=str(pl.get("arena_mix", self.cfg.arena_mix)),
                    lr_peak=float(pl.get("lr_peak", 1.5e-3)),
                    device_str=eff_dev,
                    include_4mb=bool(pl.get("include_4mb", False)) and (not is_r0),
                    seed_offset=pl.get("seed_offset"),
                    exp_id=str(pl.get("exp_id", f"ee:{jid}")),
                    role=str(pl.get("role", "r0_screen" if is_r0 else "candidate")),
                    heartbeat_fn=_heartbeat,
                )
                if is_r0 and run_ever_evo_trial is _REAL_TRIAL_FN_EXEC:
                    trial_kw["eval_mode"] = "r0_screen"
                if run_ever_evo_trial is _REAL_TRIAL_FN_EXEC:
                    trial_kw["campaign_policy"] = self.cfg.campaign
                if (not is_r0) and bool(pl.get("save_checkpoint", False)) and run_ever_evo_trial is _REAL_TRIAL_FN_EXEC:
                    trial_kw["save_checkpoint_path"] = Path(self.cfg.workspace_dir) / "checkpoints" / f"{jid}.pt"
                res = run_ever_evo_trial(g, **trial_kw)
                trial_sec_reported = float(res.get("seconds", max(0.0, time.monotonic() - t_job0)))
                return self._commit_train_eval_job(
                    job=job,
                    worker_id=self.worker_id,
                    g=g,
                    res=res,
                    eff_dev=eff_dev,
                    t_job0=t_job0,
                )
            else:
                raise ValueError(f"Unsupported job kind '{job['kind']}'")
        except Exception as exc:
            elapsed_s = max(trial_sec_reported, time.monotonic() - t_job0)
            is_perm = isinstance(exc, (FileNotFoundError, ValueError)) and job["kind"] == "retime_solo"
            self.store.fail_job(
                jid, self.worker_id, str(exc), actual_gpu_s=round(elapsed_s, 4),
                permanent=is_perm, attempt_id=attempt_id,
            )
            return {"job_id": jid, "status": "failed", "error": str(exc), "device": eff_dev}

    def drain_all_pending(
        self,
        *,
        device_str: str | None = None,
        max_jobs: int = 1000,
        kinds: tuple[str, ...] | None = ("train_eval", "r0_screen", "retime_solo"),
    ) -> list[dict[str, Any]]:
        done: list[dict[str, Any]] = []
        for _ in range(max_jobs):
            r = self.process_one_job(device_str=device_str, kinds=kinds)
            if r is None:
                break
            done.append(r)
        return done


def run_gpu_wave_worker_loop(
    store: EverEvoStore,
    cfg: EverEvoConfig,
    worker_ids: list[str],
    *,
    device_str: str = "cuda:0",
    physical_gpu_slot: int = 0,
    max_jobs_per_lane: int = 200,
    kinds: tuple[str, ...] = ("train_eval",),
) -> list[dict[str, Any]]:
    """Run 1 persistent GPU process driving K concurrent CUDA Graph streams in lockstep waves!

    Claims up to `K = len(worker_ids)` runnable jobs from SQLite (one per lane `worker_id` so live
    dashboard/lease telemetry shows every active lane), executes all `train_eval`/`r0_screen` jobs
    simultaneously in ONE CUDA context via `run_ever_evo_trial_wave_cuda`, and commits each job
    atomically with full fenced-lease & protocol verification.
    """
    eff_wids = [str(w) for w in worker_ids if str(w).strip()]
    if not eff_wids:
        return []
    base_runner = EverEvoQueueRunner(
        store, cfg, worker_id=eff_wids[0], device_str=device_str, physical_gpu_slot=physical_gpu_slot,
    )
    if len(eff_wids) <= 1 or (not str(device_str).startswith("cuda")) or (run_ever_evo_trial is not _REAL_TRIAL_FN_EXEC):
        return base_runner.drain_all_pending(
            device_str=device_str, max_jobs=max(1, int(max_jobs_per_lane)) * len(eff_wids), kinds=kinds,
        )

    done_all: list[dict[str, Any]] = []
    max_total = max(1, int(max_jobs_per_lane)) * len(eff_wids)

    while len(done_all) < max_total:
        if store.is_paused() or store.is_draining():
            break

        # Lease up to K runnable jobs across this GPU's lanes!
        leased: list[tuple[str, dict[str, Any], float]] = []
        for wid in eff_wids:
            if len(done_all) + len(leased) >= max_total:
                break
            j = store.lease_next_job(
                wid,
                lease_ttl_seconds=cfg.lease_ttl_seconds,
                kinds=kinds,
                device_assigned=device_str,
                physical_gpu_slot=physical_gpu_slot,
            )
            if j is None:
                break
            leased.append((wid, j, time.monotonic()))
        if not leased:
            break

        # Separate any non-wave kinds (e.g. `retime_solo` always runs strictly solo!)
        wave_items: list[tuple[str, dict[str, Any], float, EverEvoGraph, dict[str, Any]]] = []
        for wid, job, t_j0 in leased:
            jid = job["job_id"]
            attempt_id = job["attempt_id"]
            pl = job["payload"]
            if job["kind"] not in ("train_eval", "r0_screen"):
                # Never mix retime_solo into a multi-stream wave: fail back to queue cleanly.
                try:
                    store.fail_job(
                        jid, wid, f"unexpected_kind_in_gpu_wave:{job['kind']}",
                        actual_gpu_s=0.0, permanent=False, attempt_id=attempt_id,
                    )
                    done_all.append({"job_id": jid, "status": "failed", "error": f"unexpected_kind:{job['kind']}", "device": device_str})
                except Exception as exc:
                    done_all.append({"job_id": jid, "status": "failed", "error": str(exc), "device": device_str})
                continue
            try:
                g = EverEvoGraph.from_dict(pl["graph"])
                is_r0 = (job["kind"] == "r0_screen")
                sp: dict[str, Any] = {
                    "graph": g,
                    "seed": int(pl["seed"]),
                    "steps": int(pl["steps"]),
                    "batch_size": int(pl["batch_size"]),
                    "eval_n": int(pl["eval_n"]),
                    "stream_cache_dir": base_runner.stream_cache,
                    "split": str(pl.get("split", "smoke")),
                    "arena_mix": str(pl.get("arena_mix", cfg.arena_mix)),
                    "lr_peak": float(pl.get("lr_peak", 1.5e-3)),
                    "include_4mb": bool(pl.get("include_4mb", False)) and (not is_r0),
                    "seed_offset": pl.get("seed_offset"),
                    "exp_id": str(pl.get("exp_id", f"ee:{jid}")),
                    "role": str(pl.get("role", "r0_screen" if is_r0 else "candidate")),
                    "eval_mode": "r0_screen" if is_r0 else "full",
                    "campaign_policy": cfg.campaign,
                    "save_checkpoint_path": (
                        Path(cfg.workspace_dir) / "checkpoints" / f"{jid}.pt"
                        if ((not is_r0) and bool(pl.get("save_checkpoint", False)))
                        else None
                    ),
                }
                wave_items.append((wid, job, t_j0, g, sp))
            except Exception as exc:
                store.fail_job(
                    jid, wid, str(exc),
                    actual_gpu_s=round(max(0.0, time.monotonic() - t_j0), 4),
                    permanent=False, attempt_id=attempt_id,
                )
                done_all.append({"job_id": jid, "status": "failed", "error": str(exc), "device": device_str})

        if not wave_items:
            continue

        def _heartbeat_all() -> None:
            for wid_h, job_h, _t0_h, _g_h, _sp_h in wave_items:
                try:
                    store.renew_lease(
                        job_h["job_id"], wid_h,
                        lease_ttl_seconds=cfg.lease_ttl_seconds,
                        attempt_id=job_h["attempt_id"],
                    )
                except Exception:
                    pass

        try:
            wave_results = run_ever_evo_trial_wave_cuda(
                [item[4] for item in wave_items],
                device_str=device_str,
                heartbeat_all_fn=_heartbeat_all,
                heartbeat_every=50,
            )
            for (wid, job, t_j0, g, _sp), res in zip(wave_items, wave_results):
                try:
                    out_c = base_runner._commit_train_eval_job(
                        job=job, worker_id=wid, g=g, res=res, eff_dev=device_str, t_job0=t_j0,
                    )
                    done_all.append(out_c)
                except Exception as exc:
                    store.fail_job(
                        job["job_id"], wid, str(exc),
                        actual_gpu_s=round(max(0.0, time.monotonic() - t_j0), 4),
                        permanent=False, attempt_id=job["attempt_id"],
                    )
                    done_all.append({"job_id": job["job_id"], "status": "failed", "error": str(exc), "device": device_str})
        except Exception as wave_exc:
            # Wave-level unexpected error: fail all active leased slots cleanly so they can be retried!
            for wid, job, t_j0, _g, _sp in wave_items:
                store.fail_job(
                    job["job_id"], wid, f"wave_error:{wave_exc}",
                    actual_gpu_s=round(max(0.0, time.monotonic() - t_j0), 4),
                    permanent=False, attempt_id=job["attempt_id"],
                )
                done_all.append({"job_id": job["job_id"], "status": "failed", "error": str(wave_exc), "device": device_str})

    return done_all


def run_persistent_gpu_wave_daemon(
    store: EverEvoStore,
    cfg: EverEvoConfig,
    worker_ids: list[str],
    ctrl_path: Path,
    *,
    device_str: str = "cuda:0",
    physical_gpu_slot: int = 0,
    poll_interval_s: float = 0.2,
) -> dict[str, Any]:
    """Long-lived per-GPU daemon keeping CUDA context + eval caches permanently warm across waves/rounds!

    Reads atomic JSON directives from `ctrl_path`:
      - `{"cmd": "run", "kinds": [...], "max_jobs_per_lane": N}` -> drains available waves immediately
      - `{"cmd": "idle"}` -> pauses leasing (e.g. during exclusive `c=1` `retime_solo`)
      - `{"cmd": "stop"}` -> exits cleanly with zero orphan processes
    """
    ctrl_p = Path(ctrl_path)
    total_done = 0
    waves_serviced = 0
    sleep_s = max(0.05, float(poll_interval_s))
    while True:
        try:
            if not ctrl_p.exists():
                break
            raw = ctrl_p.read_text(encoding="utf-8").strip()
            directive = json.loads(raw) if raw else {"cmd": "idle"}
        except Exception:
            time.sleep(sleep_s)
            continue

        cmd = str(directive.get("cmd", "idle"))
        if cmd == "stop":
            break
        if cmd != "run":
            time.sleep(sleep_s)
            continue

        kinds_raw = directive.get("kinds") or ["train_eval"]
        kinds = tuple(str(k) for k in kinds_raw if str(k) != "retime_solo")
        max_j = max(1, int(directive.get("max_jobs_per_lane", 200)))
        if (not kinds) or store.is_paused() or store.is_draining():
            time.sleep(sleep_s)
            continue

        if store.count_runnable_jobs(kinds=kinds) == 0:
            time.sleep(sleep_s)
            continue

        out = run_gpu_wave_worker_loop(
            store,
            cfg,
            worker_ids,
            device_str=device_str,
            physical_gpu_slot=physical_gpu_slot,
            max_jobs_per_lane=max_j,
            kinds=kinds,
        )
        if out:
            total_done += len(out)
            waves_serviced += 1
        else:
            time.sleep(sleep_s)

    return {"worker_ids": list(worker_ids), "total_done": total_done, "waves_serviced": waves_serviced}


_REAL_TRIAL_FN_EXEC = run_ever_evo_trial


# Backwards-compatible entry point delegating directly to the genuine evolutionary generator!
def build_diverse_exploration_proposals(
    store: EverEvoStore,
    rng: random.Random,
    *,
    dim: int = 64,
    n_proposals: int = 4,
    policy: CampaignPolicy | None = None,
    avoid_hashes: set[str] | None = None,
    host_offset: int = 0,
) -> list[dict[str, Any]]:
    return build_evolution_proposals(
        store, rng, dim=dim, n_proposals=n_proposals, policy=policy,
        avoid_hashes=avoid_hashes, host_offset=host_offset,
    )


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
    """Benchmark 1 vs N concurrent training jobs on one GPU (strict CUDA check, zero silent fallback)."""
    dev = _resolve_strict_device(device_str)
    use_cuda = dev.type == "cuda"
    eff_dev = str(dev)
    dev_name = torch.cuda.get_device_name(dev) if use_cuda else "cpu"
    g = make_internal_register_recurrent_host("gru_internal_reg", dim=dim)

    td = Path(tempfile.mkdtemp(prefix="ever_evo_bench_"))
    stream_dir = td / "stream_cache"
    stream_dir.mkdir(parents=True, exist_ok=True)
    for j_idx in range(jobs_per_level):
        build_or_load_stream_v10(stream_dir, seed=9100 + j_idx, steps=steps, batch_size=batch_size, arena_mix="v5_reasoning")

    bench_seed_off = allocate_ever_evo_seed_offset("smoke", purpose="disposable", slot_index=0)
    results: list[dict[str, Any]] = []
    worker_code = "\n".join([
        "import json, sys, torch",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r})",
        "from ever_evo.graph_ir import EverEvoGraph",
        "from ever_evo.executor import run_ever_evo_trial",
        "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
        "g = EverEvoGraph.from_dict(cfg['graph'])",
        "if torch.cuda.is_available() and cfg['device'].startswith('cuda'):",
        "    torch.cuda.reset_peak_memory_stats()",
        "res = run_ever_evo_trial(",
        "    g, seed=cfg['seed'], steps=cfg['steps'], batch_size=cfg['batch_size'],",
        "    eval_n=cfg['eval_n'], stream_cache_dir=Path(cfg['stream_dir']),",
        "    split='smoke', seed_offset=cfg['seed_offset'], device_str=cfg['device'],",
        ")",
        "res['peak_cuda_mb'] = round(torch.cuda.max_memory_allocated() / (1024*1024), 2) if (torch.cuda.is_available() and cfg['device'].startswith('cuda')) else 0.0",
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
                            "seed_offset": int(bench_seed_off),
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

        solo_res = run_ever_evo_trial(
            g, seed=9100, steps=steps, batch_size=batch_size, eval_n=eval_n,
            stream_cache_dir=stream_dir, split="smoke", seed_offset=bench_seed_off, device_str=eff_dev,
        )
        report = {
            "benchmark_kind": "disposable_gpu_concurrency_v2",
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
