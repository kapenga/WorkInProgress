"""Evo10 Gate 0 Learning-Signal & Native-Host Parity Verification Script.

Executes Astra's exact Gate 0 checklist on disposable `smoke` worlds BEFORE committing H200 hours:
  1. Verifies exact `0.0` native output difference at initialization on ALL 4 hosts (`evo5_gen27`,
     `evo8_7c608ee3` [full 4,096 state!], `evo8_d17194ce`, and reserved `host_evo6_middle`).
  2. Verifies 100.0% exact record presence & 3-level sparse oracle recall (and 0 RAM-tail records)
     on the full 65,536-slot 4.000 MiB transfer benchmark with 4,096 distractors.
  3. Independently reproduces `pos_ctrl_prod_mixed_reader` on Evo10 disjoint `smoke` worlds.
  4. For each of the 3 search hosts (`evo5_gen27`, `evo8_7c608ee3`, `evo8_d17194ce`), trains & compares:
       - `access_disabled`: trainable adapter + `pub_tok_bus`, reads disabled
       - `learned_access`:  identical adapter + `pub_tok_bus`, ordinary learned SparseRegisterRead
       - `eval_oracle`:     evaluation-only direct-prompt oracle on the trained `learned_access` model
                            (verifying the host's answer pathway can consume retrieved values!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evo_v5_reasoning_domains import build_eval_suite_v5
from evo_v6_soup_worker import build_rung0_probe_batch
from evo_v10_hosts import (
    EVO10_ALL_HOSTS,
    EVO10_SEARCH_HOSTS,
    Evo10HostedModel,
    RegisterInterfaceGeneV10,
    build_evo10_model,
)
from evo_v10_worker import (
    ProgressReporterV10,
    compute_legacy_eval_offset_v10,
    run_evo10_job,
)
from evo_v10_worlds import build_full_4mb_swap_bench_v10, build_knowledge_suite_v10, build_or_load_stream_v10


def verify_native_init_parity_all_hosts(device: torch.device) -> dict[str, dict]:
    """Verify exact `0.0` output difference between unmodified native host and zero-gated Evo10HostedModel!"""
    iface = RegisterInterfaceGeneV10(query_source="recent_tokens_plus_state", return_path="recurrent_update", n_reads=2)
    toks = torch.randint(0, 64, (2, 12), device=device, dtype=torch.long)
    out: dict[str, dict] = {}
    for h_id in EVO10_ALL_HOSTS:
        nat = build_evo10_model(h_id, None, seed=77, device=device, mode="native_unmodified").eval()
        wrp = build_evo10_model(h_id, iface, seed=77, device=device, mode="learned_access").eval()
        wrp.zero_adapter_gates_()
        with torch.no_grad():
            l_nat = nat.forward_logits(toks, force_fp32=True)
            l_wrp = wrp.forward_logits(toks, force_fp32=True)
            diff = float((l_nat - l_wrp).abs().max().item())
        hp, ap = wrp.host_vs_adapter_params()
        out[h_id] = {
            "init_max_diff_vs_native": diff,
            "native_state_floats": int(wrp.native_state_floats),
            "adapter_state_floats": int(wrp.adapter_state_floats),
            "host_params": hp,
            "adapter_params": ap,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/evo10_gate0_cache"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"[EVO10-GATE0] device={dev_name} steps={args.steps} batch={args.batch_size} eval_n={args.eval_n}", flush=True)

    # 1) Exact 0.0 native init parity across all 4 hosts (including reserved host_evo6_middle & 4,096-state 7c608ee3!)
    parity = verify_native_init_parity_all_hosts(device)
    for h_id, info in parity.items():
        print(f"  [init_parity] {h_id}: diff={info['init_max_diff_vs_native']:.1e} native_S={info['native_state_floats']} adap_S={info['adapter_state_floats']}", flush=True)
        assert info["init_max_diff_vs_native"] == 0.0, f"Non-zero init parity on {h_id}: {info}"

    # 2) 65,536-slot 4.000 MiB sparse oracle & RAM-tail check
    s4 = build_full_4mb_swap_bench_v10(base_seed=1_290_000, n_pairs=64, n_distractors=4096)
    s4_check = {
        "store_bytes": s4["store_bytes"],
        "n_slots": s4["n_slots"],
        "n_distractors": s4["n_distractors"],
        "ram_tail_nonzero_a": s4["ram_tail_nonzero_a"],
        "ram_tail_nonzero_b": s4["ram_tail_nonzero_b"],
        "oracle_world_a_acc": s4["oracle_world_a_acc"],
        "oracle_world_b_acc": s4["oracle_world_b_acc"],
    }
    print(f"  [4mb_65k_oracle] {s4_check}", flush=True)
    assert s4["oracle_world_a_acc"] == 1.0 and s4["oracle_world_b_acc"] == 1.0
    assert s4["ram_tail_nonzero_a"] == 0 and s4["ram_tail_nonzero_b"] == 0

    # 3) Shared Evo10 disjoint smoke stream + eval bundle
    batches, wids, masks, tr_pack, sha = build_or_load_stream_v10(args.cache_dir, seed=args.seed, steps=args.steps, batch_size=args.batch_size)
    tr_store = tr_pack.to_device(device)
    leg_suite = build_eval_suite_v5(final=False, n_per_task=args.eval_n, arena_mix="v5_reasoning", seed_offset=compute_legacy_eval_offset_v10("smoke", False, 0))
    pt, pm, _ = build_rung0_probe_batch(leg_suite, device=device)
    eb = build_knowledge_suite_v10(split="smoke", n_per_task=args.eval_n, seed_offset=0, include_4mb=True, n_4mb_distractors=4096)
    k_dev = eb["pack"].to_device(device)
    rep = ProgressReporterV10(None, "gate0", 0, 0)

    # 4) Independent reproduction of `pos_ctrl_prod_mixed_reader`
    pos_job = {
        "job_id": "gate0_pos_ctrl", "host_id": "pos_ctrl_prod_mixed_reader", "mode": "pos_ctrl",
        "seed": args.seed, "steps": args.steps, "eval_n": args.eval_n, "split": "smoke",
        "telemetry_steps": [150, 550] if args.steps >= 1000 else [],
    }
    pos_res = run_evo10_job(pos_job, batches, wids, masks, tr_store, sha, leg_suite, eb, k_dev, pt, pm, device, rep)
    ws_p = pos_res.get("world_swap_probe", {})
    print(
        f"  [pos_ctrl] Q={100*pos_res['quality_q']:.2f}% Know={100*pos_res['knowledge_mean']:.1f}% "
        f"Swap A={100*ws_p.get('world_a_acc',0):.1f}% B={100*ws_p.get('world_b_acc',0):.1f}% "
        f"BOTH={100*ws_p.get('both_correct_frac',0):.1f}% dis={100*ws_p.get('disabled_reads_acc',0):.1f}% "
        f"Unch={100*ws_p.get('unchanged_acc_mean',0):.1f}%/{100*ws_p.get('unchanged_stability',0):.1f}%",
        flush=True,
    )

    # 5) 3 Search Hosts x (access_disabled vs learned_access + eval_oracle)
    iface_g0 = RegisterInterfaceGeneV10(query_source="recent_tokens", return_path="output_residual", n_reads=1, query_window=4, adapter_dim=128)
    host_results: dict[str, dict] = {}
    for h_id in EVO10_SEARCH_HOSTS:
        host_results[h_id] = {}
        for mode in ("access_disabled", "learned_access"):
            job = {
                "job_id": f"gate0_{h_id}_{mode}", "host_id": h_id, "mode": mode,
                "interface": iface_g0.to_dict(), "seed": args.seed, "steps": args.steps,
                "eval_n": args.eval_n, "split": "smoke",
                "run_eval_oracle": (mode == "learned_access"),
                "telemetry_steps": [150, 550] if args.steps >= 1000 else [],
            }
            res = run_evo10_job(job, batches, wids, masks, tr_store, sha, leg_suite, eb, k_dev, pt, pm, device, rep)
            host_results[h_id][mode] = res
            if not res.get("stable"):
                print(f"  [{h_id}:{mode}] FAILED: {res.get('failure_kind')} ({res.get('abort_reason')}) {res.get('fail_diag')}", flush=True)
                continue
            ws = res.get("world_swap_probe", {})
            ds = res.get("direct_split", {})
            ora = res.get("eval_oracle_direct") or {}
            s4r = res.get("swap_4mb_probe") or {}
            print(
                f"  [{h_id}:{mode}] Q={100*res['quality_q']:.2f}% Leg={100*res['evo8_legacy_overall']:.2f}% "
                f"Know={100*res['knowledge_mean']:.1f}% DirSt={100*ds.get('store_required_acc',0):.1f}% "
                f"Swap BOTH={100*ws.get('both_correct_frac',0):.1f}% A={100*ws.get('world_a_acc',0):.1f}% "
                f"Unch={100*ws.get('unchanged_acc_mean',0):.1f}%/{100*ws.get('unchanged_stability',0):.1f}% "
                f"4MiB_BOTH={100*s4r.get('both_correct_frac',0):.1f}% "
                f"EvalOracleSt={100*ora.get('store_required_acc',0):.1f}% tps={res['tokens_per_second']:.0f}",
                flush=True,
            )

    payload = {
        "device": dev_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_n": args.eval_n,
        "seed": args.seed,
        "native_init_parity": parity,
        "full_4mb_oracle_check": s4_check,
        "pos_ctrl": pos_res,
        "search_hosts": host_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[EVO10-GATE0] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
