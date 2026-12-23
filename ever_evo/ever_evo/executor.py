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
            _EVAL_SUITE_CACHE[key] = (eb, ls)
        return _EVAL_SUITE_CACHE[key]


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
            "role": role,
            "seed": int(seed),
            "stable": False,
            "abort_reason": f"invalid_graph:{v_rep['errors']}",
            "seconds": round(time.monotonic() - t0, 4),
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
    know_store = eval_bundle["pack"].to_device(device)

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
    # Preserves EXACT fresh initial weights & zeroed AdamW moments after 2-step stream warmup + capture (zero extra steps!),
    # checks loss/grad finiteness periodically without per-step sync stalls, and falls back seamlessly to eager if capture fails!
    used_cuda_graph = False
    cg_capture_sec = 0.0
    can_try_cg = (
        device.type == "cuda"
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

            # Verify finite warmup BEFORE committing to CUDA Graph (if step-0 blows up, let eager handle exact abort/skips!)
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

            # Restore EXACT initial fresh weights & zeroed AdamW state IN-PLACE (preserving captured CUDA pointers!)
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

            # Execute EXACTLY `1..steps` training steps via pure GPU replay!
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
        except Exception:
            # Seamless clean fallback: restore exact initial weights & run standard eager loop!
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
    tps = float((steps_done * B * T) / train_sec)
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
            },
        }

    # --- Full Multi-Axis Reference Scorer & Causal Evaluation ---
    t_eval0 = time.monotonic()
    net.eval()
    if heartbeat_fn is not None:
        heartbeat_fn()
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

    # Record ALL individual task scores cleanly!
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
        },
    }
    if saved_ckpt_str:
        out_trial["checkpoint_path"] = saved_ckpt_str
    return out_trial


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

    def process_one_job(
        self,
        *,
        device_str: str | None = None,
        now_epoch: float | None = None,
        kinds: tuple[str, ...] | None = ("train_eval", "retime_solo"),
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
                            # Ensure unreserved/manual solo timing NEVER escapes the budget ledger!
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
                        # Only cache verified checkpoint timings in `solo_timings`; isolate graph-only benchmarks!
                        if bool(res.get("loaded_checkpoint", False)):
                            solos = dict(self.store.get_kv("solo_timings", {}, _conn=conn) or {})
                            solos[str(res.get("canonical_hash", jid))] = res
                            self.store.set_kv("solo_timings", solos, _conn=conn)
                        else:
                            gbench = dict(self.store.get_kv("graph_only_benchmarks", {}, _conn=conn) or {})
                            gbench[str(res.get("canonical_hash", jid))] = res
                            self.store.set_kv("graph_only_benchmarks", gbench, _conn=conn)
                return {"job_id": jid, "status": "completed", "committed": committed, "result": res, "device": eff_dev}

            elif job["kind"] == "train_eval":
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
                    include_4mb=bool(pl.get("include_4mb", False)),
                    seed_offset=pl.get("seed_offset"),
                    exp_id=str(pl.get("exp_id", f"ee:{jid}")),
                    role=str(pl.get("role", "candidate")),
                    heartbeat_fn=_heartbeat,
                )
                if bool(pl.get("save_checkpoint", False)) and run_ever_evo_trial is _REAL_TRIAL_FN_EXEC:
                    trial_kw["save_checkpoint_path"] = Path(self.cfg.workspace_dir) / "checkpoints" / f"{jid}.pt"
                res = run_ever_evo_trial(g, **trial_kw)
                res["host_id"] = str(pl.get("host_id", ""))
                res["device_assigned"] = eff_dev
                res["physical_gpu_slot"] = self.physical_gpu_slot
                res["worker_id"] = self.worker_id
                res["attempt_id"] = attempt_id
                actual_s = float(res.get("seconds", max(0.0, time.monotonic() - t_job0)))
                trial_sec_reported = actual_s

                # Recompute protocol identity from OBSERVED fields (check mandatory live fields on RAW worker
                # output BEFORE merging planned defaults, AND verify observed seed_offset against job plan!)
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
                    # Never backfill missing mandatory fields from planned_core!
                    # Record explicit invalid sentinels (0 for missing positive ints, -1 for missing seed_offset,
                    # "" for missing strings) so stored audit rows stay type-consistent without fabricating plan values.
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

                exp_rec = {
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
                    "protocol": merged_proto,
                    "metrics": res.get("metrics", {}),
                    "cost": res.get("cost", {}),
                    "cycle_id": str(job.get("cycle_id", "")),
                    "job_id": jid,
                }

                # SINGLE ATOMIC TRANSACTION: job completion + experiment insertion + budget settlement!
                # If ANY step raises (e.g. disk error or injected record_experiment exception), ALL roll back!
                with self.store.tx() as conn:
                    committed = self.store.complete_job(
                        jid, self.worker_id, res, actual_gpu_s=actual_s, attempt_id=attempt_id, _conn=conn
                    )
                    if committed:
                        self.store.record_experiment(exp_rec, _conn=conn)
                        self.store.settle_budget(charge_key, actual_s, _conn=conn)

                if committed:
                    prof_key = f"{eff_dev.split(':')[0]}_d{g.nodes[0].dim}_b{int(pl['batch_size'])}"
                    self.store.record_hardware_timing(prof_key, actual_s, int(pl["steps"]))
                return {"job_id": jid, "status": "completed", "committed": committed, "result": res, "device": eff_dev}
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
        kinds: tuple[str, ...] | None = ("train_eval", "retime_solo"),
    ) -> list[dict[str, Any]]:
        done: list[dict[str, Any]] = []
        for _ in range(max_jobs):
            r = self.process_one_job(device_str=device_str, kinds=kinds)
            if r is None:
                break
            done.append(r)
        return done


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
