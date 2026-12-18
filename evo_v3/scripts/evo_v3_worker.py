"""Single-GPU CUDA-Graph worker for HilbertDelta Evolution v3 (Open-Topology EvoArch + 9-task Arena)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from evo_v2_arena import (
    BOOL_0,
    CLOSE_BASE,
    VAL_BASE,
    build_eval_suite,
    build_train_stream,
    score_axes,
)
from evo_v3_genome import MAX_PARAMS_SAFETY, GenomeV3, build_model_v3

_VALID_SLICES: dict[str, tuple[int, int]] = {
    "bool_switch": (BOOL_0, BOOL_0 + 2),
    "bool_majority": (BOOL_0, BOOL_0 + 2),
    "bool_xor": (BOOL_0, BOOL_0 + 2),
    "rule_change": (BOOL_0, BOOL_0 + 2),
    "contradiction": (BOOL_0, BOOL_0 + 2),
    "prog_exec": (0, 32),
    "timeseries": (0, 32),
    "brackets": (CLOSE_BASE, CLOSE_BASE + 4),
    "repeat_stab": (VAL_BASE, VAL_BASE + 8),
    "task_switch": (VAL_BASE, VAL_BASE + 8),
    "entity_reassign": (VAL_BASE, VAL_BASE + 8),
}


def save_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def capture_graph_v3(net, tokens: torch.Tensor):
    def backward():
        logits = net.forward_logits(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        loss.backward()
        return loss

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            net.zero_grad(set_to_none=False)
            ref_loss = backward()
    torch.cuda.current_stream().wait_stream(warm)
    params = [p for p in net.parameters() if p.grad is not None]
    ref_grads = [p.grad.detach().clone() for p in params]

    net.zero_grad(set_to_none=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        net.zero_grad(set_to_none=False)
        loss = backward()

    net.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    max_gerr = max(float((p.grad - g).abs().max().item()) for p, g in zip(params, ref_grads))
    net.zero_grad(set_to_none=False)
    return graph, loss, params, max_gerr, float(ref_loss.item())


@torch.no_grad()
def evaluate_arena_v3(net, eval_suite: dict[str, dict], device: torch.device, batch_size: int = 128) -> tuple[dict, float]:
    net.eval()
    metrics: dict[str, dict] = {}
    global_max_psi = 0.0

    for name, item in eval_suite.items():
        toks_np = item["tokens"]
        mask_np = item["mask"]
        lo, hi = _VALID_SLICES[name]
        N = toks_np.shape[0]

        tot_n = tot_hit = tot_raw64 = 0
        tot_nats = 0.0
        re_hit = re_tot = un_hit = un_tot = stale_hit = 0
        is_er = name == "entity_reassign"
        if is_er:
            m_re_np = item["mask_reassigned"]
            m_un_np = item["mask_untouched"]
            stale_np = item["stale_targets"]

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            bt = torch.as_tensor(toks_np[s:e], device=device, dtype=torch.long)
            bm = torch.as_tensor(mask_np[s:e], device=device, dtype=torch.bool)
            logits, mpsi = net.forward_logits(bt, return_max_psi=True)
            global_max_psi = max(global_max_psi, float(mpsi.item()))

            sel_logits = logits[bm]
            sel_tgt = bt[bm]
            M = int(sel_tgt.numel())
            if M == 0:
                continue

            tot_nats += float(F.cross_entropy(sel_logits, sel_tgt, reduction="sum").item())
            tot_raw64 += int((sel_logits.argmax(dim=-1) == sel_tgt).sum().item())
            dom_pred = sel_logits[:, lo:hi].argmax(dim=-1) + lo
            tot_hit += int((dom_pred == sel_tgt).sum().item())
            tot_n += M

            if is_er:
                pred_full = logits[:, :, lo:hi].argmax(dim=-1) + lo
                bm_re = torch.as_tensor(m_re_np[s:e], device=device, dtype=torch.bool)
                bm_un = torch.as_tensor(m_un_np[s:e], device=device, dtype=torch.bool)
                bstale = torch.as_tensor(stale_np[s:e], device=device, dtype=torch.long)
                re_hit += int((pred_full[bm_re] == bt[bm_re]).sum().item())
                re_tot += int(bm_re.sum().item())
                un_hit += int((pred_full[bm_un] == bt[bm_un]).sum().item())
                un_tot += int(bm_un.sum().item())
                stale_hit += int((pred_full[bm_re] == bstale[bm_re]).sum().item())

        acc = tot_hit / max(1, tot_n)
        entry = {
            "axis": item["axis"],
            "accuracy": float(acc),
            "raw64_accuracy": float(tot_raw64 / max(1, tot_n)),
            "bpt": float((tot_nats / max(1, tot_n)) / math.log(2.0)),
            "n_targets": int(tot_n),
            "chance": float(item["chance"]),
            "shortcut_name": item["shortcut_name"],
            "shortcut_acc": float(item["shortcut_acc"]),
        }
        if is_er:
            re_acc = re_hit / max(1, re_tot)
            un_acc = un_hit / max(1, un_tot)
            harm = (2.0 * re_acc * un_acc) / max(1e-9, re_acc + un_acc)
            entry["reassigned_acc"] = float(re_acc)
            entry["untouched_acc"] = float(un_acc)
            entry["stale_rate"] = float(stale_hit / max(1, re_tot))
            entry["mean_acc"] = float(acc)
            entry["accuracy"] = float(harm)
        metrics[name] = entry

    return metrics, global_max_psi


def run_candidate_v3(
    g: GenomeV3,
    seed: int,
    steps: int,
    batches: torch.Tensor,
    eval_suite: dict[str, dict],
    stream_hash: str,
    device: torch.device,
) -> dict:
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    net = build_model_v3(g, seed=seed, device=device)
    tokens = batches[0].clone()
    B, T = tokens.shape

    # 1. Exact causality check
    with torch.no_grad():
        other = tokens[:8].clone()
        other[:, 7:] = (other[:, 7:] + 1) % 64
        prefix_leak = float((net.forward_logits(tokens[:8])[:, :8] - net.forward_logits(other)[:, :8]).abs().max().item())
        assert prefix_leak == 0.0, f"Causality leak {prefix_leak} on {g.key}"

    # 2. CUDA Graph capture
    if is_cuda:
        graph, loss_buf, params, grad_err, init_loss = capture_graph_v3(net, tokens)
        assert grad_err < 1e-3, f"CUDA Graph grad mismatch {grad_err} on {g.key}"
    else:
        logits = net.forward_logits(tokens)
        loss_buf = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        loss_buf.backward()
        params = [p for p in net.parameters() if p.grad is not None]
        grad_err = 0.0
        init_loss = float(loss_buf.item())
        net.zero_grad(set_to_none=False)
        graph = None

    param_count = sum(p.numel() for p in params)
    assert param_count <= MAX_PARAMS_SAFETY, f"Safety param ceiling exceeded: {param_count} > {MAX_PARAMS_SAFETY}"

    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=is_cuda)

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    nan_abort = False

    for step_idx in range(1, steps + 1):
        b = batches[step_idx - 1]
        if is_cuda:
            tokens.copy_(b)
            graph.replay()
        else:
            opt.zero_grad(set_to_none=False)
            logits = net.forward_logits(b)
            loss_buf = F.cross_entropy(logits.flatten(0, 1), b.flatten())
            loss_buf.backward()
        try:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        except RuntimeError:
            nan_abort = True
            break
        warm_f = min(1.0, step_idx / max(1, min(40, steps // 5)))
        tail_f = 0.12 + max(0.0, (steps - step_idx) / max(1.0, 0.25 * steps))
        opt.param_groups[0]["lr"] = 1.2e-3 * min(warm_f, tail_f)
        opt.step()

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.monotonic() - t0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0
    final_loss = float(loss_buf.item()) if not nan_abort else float("inf")

    if nan_abort or not math.isfinite(final_loss):
        return {
            "genome": g.__dict__,
            "id": g.key,
            "seed": seed,
            "steps": steps,
            "batch_size": B,
            "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
            "parameters": param_count,
            "main_state_dim": net.state_dim,
            "total_state_floats": net.total_state_floats,
            "layer_widths": net.layer_widths,
            "stream_hash": stream_hash,
            "seconds": elapsed,
            "tokens_per_second": 0.0,
            "peak_train_bytes": peak_bytes,
            "prefix_leak": prefix_leak,
            "gradient_error": grad_err,
            "max_abs_psi": 999.0,
            "init_loss": init_loss,
            "final_loss": 999.0,
            "stable": False,
            "metrics": {},
            "axes": {"bool_mean": 0.0, "reasoning": 0.0, "memory": 0.0, "adaptability": 0.0, "overall": 0.0},
            "raw_overall": 0.0,
        }

    metrics, max_abs_psi = evaluate_arena_v3(net, eval_suite, device=device, batch_size=min(256, max(64, B)))
    assert max_abs_psi <= 3.005, f"State bound violated: max|Psi|={max_abs_psi} on {g.key}"
    axes = score_axes(metrics)

    return {
        "genome": g.__dict__,
        "id": g.key,
        "seed": seed,
        "steps": steps,
        "batch_size": B,
        "device": torch.cuda.get_device_name(device) if is_cuda else "cpu",
        "parameters": param_count,
        "main_state_dim": net.state_dim,
        "total_state_floats": net.total_state_floats,
        "layer_widths": net.layer_widths,
        "stream_hash": stream_hash,
        "seconds": elapsed,
        "tokens_per_second": float((steps * B * T) / elapsed),
        "peak_train_bytes": peak_bytes,
        "prefix_leak": prefix_leak,
        "gradient_error": grad_err,
        "max_abs_psi": float(max_abs_psi),
        "init_loss": init_loss,
        "final_loss": final_loss,
        "stable": True,
        "metrics": metrics,
        "axes": axes,
        "raw_overall": axes["overall"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    cached_key = None
    batches = None
    stream_hash = ""
    eval_suite = None

    for job in jobs:
        out_path = Path(job["path"])
        g = GenomeV3(**job["genome"])
        bs = int(job.get("batch_size", 128))
        eval_n = job.get("eval_n")
        key = (int(job["seed"]), int(job["steps"]), bool(job["final"]), bs, eval_n)
        if key != cached_key:
            arr = build_train_stream(seed=key[0], steps=key[1], batch_size=bs)
            stream_hash = hashlib.sha256(arr.tobytes()).hexdigest()
            batches = torch.as_tensor(arr, device=device, dtype=torch.long)
            eval_suite = build_eval_suite(final=key[2], n_per_task=eval_n)
            cached_key = key

        print(f"START {g.key} seed={key[0]} steps={key[1]} final={key[2]}", flush=True)
        row = run_candidate_v3(g, key[0], key[1], batches, eval_suite, stream_hash, device)
        row["final"] = key[2]
        save_atomic(out_path, row)
        ax = row["axes"]
        print(
            f"DONE {g.key} | RAW={ax['overall']*100:.2f}% "
            f"(R={ax['reasoning']*100:.1f}% M={ax['memory']*100:.1f}% A={ax['adaptability']*100:.1f}%) "
            f"| P={row['parameters']:,} S={row['total_state_floats']} | {row['tokens_per_second']:.0f} tok/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
