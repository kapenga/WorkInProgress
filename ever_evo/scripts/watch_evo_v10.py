"""100% ASCII-Safe Live Observatory Dashboard for Evo10 (NM Labs).

Renders `LIVE_EVO10.md` (safe on Windows cp1252 pipes AND Linux terminals — zero non-ASCII symbols!) showing:
  - Honest health banner with cumulative restarts, timeouts, and separated `error.log` (real errors only) vs `events.log`
  - Per-Host Within-Host Pareto Frontiers (NEVER ranking hosts together during discovery!)
  - Matched `access_disabled` vs `learned_access` vs `native_unmodified` comparisons per host
  - Store-required vs inline accuracy, paired BOTH, unchanged acc/stability/bad-flips, second-hop counterfactuals,
    and position-normalized register bytes through answer
  - Reserved `host_evo6_middle` portability transfer + 65,536-slot 4.000 MiB strict sparse verification table
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from evo_v10_hosts import EVO10_RESERVED_HOST, EVO10_SEARCH_HOSTS
from run_evo10_nmlabs import (
    _lookup_disabled_legacy_v10,
    aggregate_complete_v10,
    extract_canonical_world_swap_v10,
    load_rows_v10,
    select_within_host_frontier_v10,
)


def _rjson(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong(0)
                return bool(ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def render_report_v10(run_dir: Path) -> str:
    cfg = _rjson(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    seeds = cfg.get("seeds", [4201, 4202])
    confirm_seeds = cfg.get("confirm_seeds", [4701, 4702])
    st = _rjson(run_dir / "status.json") if (run_dir / "status.json").exists() else None
    err_lines = (run_dir / "error.log").read_text(encoding="utf-8", errors="replace").splitlines() if (run_dir / "error.log").exists() else []
    n_err = sum(1 for ln in err_lines if ln.strip())

    lines: list[str] = ["=" * 80]
    if st is None:
        lines.append(f"STATUS: NO HEARTBEAT YET | error.log: {n_err} real errors")
    else:
        state = str(st.get("state", "UNKNOWN")).upper()
        pid = int(st.get("pid", 0))
        alive = _pid_alive(pid)
        age = max(0, int(time.time() - float(st.get("heartbeat_epoch", 0.0))))
        done, tot = int(st.get("done", 0)), int(st.get("total", 0))
        restarts = int(st.get("cumulative_restarts", 0))
        timeouts = int(st.get("cumulative_timeouts", 0))
        badge = f"STATUS: {state}" if (state == "COMPLETED" or alive) else "STATUS: STOPPED / CRASHED"
        bar = ""
        if tot > 0:
            f = int(round(20 * max(0.0, min(1.0, done / float(tot)))))
            bar = f" | Wave: [{'#' * f}{'-' * (20 - f)}] {done}/{tot}"
        lines.append(f"{badge} | PID={pid} ({'ALIVE' if alive else 'DEAD'}) | Phase: {st.get('phase','?')}{bar}")
        lines.append(f"   Workers: {st.get('alive_workers',0)}/{st.get('total_workers',0)} | HB: {age}s ago | Errors: {n_err} | CumRestarts: {restarts} | CumTimeouts: {timeouts}")
    lines.append("=" * 80)
    lines.append("")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    ctrl_rows = load_rows_v10(run_dir / "controls")
    panel_rows = load_rows_v10(run_dir / "panel")
    evo_rows = load_rows_v10(run_dir / "evolve")
    long_rows = load_rows_v10(run_dir / "long_retrain") + load_rows_v10(run_dir / "long_cont")
    trans_rows = load_rows_v10(run_dir / "transfer_test")

    all_rows = ctrl_rows + panel_rows + evo_rows + long_rows + trans_rows
    fail_cnt = Counter(f"{r.get('failure_kind')}:{r.get('abort_reason')}" for r in all_rows if not r.get("stable"))

    lines.append(f"# NM Labs Evo10 -- Fixed-Host Register Interface Discovery ({'smoke' if cfg.get('smoke_split') else 'dev/test'})")
    lines.append(f"- Run dir: `{run_dir}` | Updated (UTC): `{now_utc}` | Steps: `{cfg.get('steps', 1800)}` | Seeds: `{seeds}`")
    if fail_cnt:
        lines.append("- Failure breakdown: `" + ", ".join(f"{k}={v}" for k, v in fail_cnt.most_common(8)) + "`")
    lines.append("")

    ctrl_conf, _ = aggregate_complete_v10(ctrl_rows + [r for r in evo_rows if r.get("mode") == "access_disabled"], seeds)
    dev_conf, dev_prov = aggregate_complete_v10(panel_rows + [r for r in evo_rows if r.get("mode") == "learned_access"], seeds)
    dis_by_host: dict[str, list[dict]] = {}
    dis_leg_map: dict[tuple[str, str], float] = {}
    for r in ctrl_conf:
        if r["mode"] == "access_disabled":
            dis_by_host.setdefault(r["host_id"], []).append(r)
            if r.get("disabled_ctrl_key"):
                dis_leg_map[(r["host_id"], r["disabled_ctrl_key"])] = float(r["evo8_legacy_overall"])
    nat_by_host = {r["host_id"]: r for r in ctrl_conf if r["mode"] == "native_unmodified"}

    # Positive control summary
    pos_c = [r for r in ctrl_conf if r["host_id"] == "pos_ctrl_prod_mixed_reader"]
    if pos_c:
        p = pos_c[0]
        ws = p["world_swap_probe"]
        lines.append(
            f"## Positive Control (`pos_ctrl_prod_mixed_reader`): Q={100*p['quality_q']:.2f}% | "
            f"Know={100*p['knowledge_mean']:.1f}% | Swap BOTH={100*ws.get('both_correct_frac',0):.1f}% "
            f"(A={100*ws.get('world_a_acc',0):.1f}%, dA={100*ws.get('enabled_a_minus_disabled_a',0):+.1f}, "
            f"UnchAcc={100*ws.get('unchanged_acc_mean',0):.1f}%, Stab={100*ws.get('unchanged_stability',0):.1f}%)"
        )
        lines.append("")

    # Per-host tables (NEVER ranked across hosts!)
    for h_id in EVO10_SEARCH_HOSTS:
        lines.append(f"## Search Host: `{h_id}` (Within-Host Pareto Frontier)")
        nat = nat_by_host.get(h_id)
        dis_list = dis_by_host.get(h_id, [])
        if nat:
            lines.append(f"- Native unmodified: Q={100*nat['quality_q']:.2f}%, Evo8Leg={100*nat['evo8_legacy_overall']:.2f}%, Know={100*nat['knowledge_mean']:.1f}%, tok/s={nat['tokens_per_second']/1e3:.0f}k")
        for dis in dis_list:
            lines.append(f"- Matched access_disabled ({dis.get('disabled_ctrl_key','base')}): Q={100*dis['quality_q']:.2f}%, Evo8Leg={100*dis['evo8_legacy_overall']:.2f}%, Know={100*dis['knowledge_mean']:.1f}%, tok/s={dis['tokens_per_second']/1e3:.0f}k")

        h_cands = [r for r in dev_conf if r["host_id"] == h_id]
        front = select_within_host_frontier_v10(h_cands, dis_leg_map)
        front_ids = {r["interface_id"] for r in front}
        h_cands.sort(key=lambda r: (-float(r["world_swap_probe"].get("both_correct_frac", 0.0)), -float(r["quality_q"]), r["interface_id"]))

        lines.append("| Fr | Interface | Q | dLeg | Know | Dir(St/Inl) | BOTH | A(dA) | Unch(Acc/Stab/Flip) | H2CF(1/2) | B/tok(Pre) | tok/s | b1 ms |")
        lines.append("|---|---|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|")
        for r in h_cands[:12]:
            fr = "*" if r["interface_id"] in front_ids else " "
            ws = r["world_swap_probe"]
            ds = r["direct_split"]
            h2 = r["hop2_cf_summary"]
            rt = r["reg_telemetry"]
            dis_l = _lookup_disabled_legacy_v10(r, dis_leg_map)
            dleg_s = f"{100*(r['evo8_legacy_overall'] - dis_l):+.2f}" if dis_l is not None else "N/A"
            lines.append(
                f"| {fr} | `{r['interface_label']}` | {100*r['quality_q']:.2f}% | {dleg_s} | "
                f"{100*r['knowledge_mean']:.1f}% | {100*ds.get('store_required_acc',0):.0f}/{100*ds.get('inline_acc',0):.0f} | "
                f"**{100*ws.get('both_correct_frac',0):.1f}%** | {100*ws.get('world_a_acc',0):.0f}({100*ws.get('enabled_a_minus_disabled_a',0):+.0f}) | "
                f"{100*ws.get('unchanged_acc_mean',0):.0f}/{100*ws.get('unchanged_stability',0):.0f}/{100*ws.get('unchanged_incorrect_flip_rate',0):.0f} | "
                f"{100*h2.get('hop1_both',0):.0f}/{100*h2.get('hop2_both',0):.0f} | "
                f"{rt.get('bytes_read_per_tok',0):.0f}({rt.get('pre_answer_bytes_per_pos',0):.0f}) | "
                f"{r['tokens_per_second']/1e3:.0f}k | {r['batch1_decode_ms_per_tok']:.2f} |"
            )
        if not h_cands:
            lines.append("| - | (pending) | - | - | - | - | - | - | - | - | - | - | - |")
        lines.append("")

    # Longer Fresh-Weight Retrains (`--long-steps`)
    if long_rows:
        lines.append(f"## Longer Fresh-Weight Retrains (`steps={cfg.get('long_steps', 3600)}`, fresh weights & schedule)")
        lines.append("| Host | Interface | Status | Q | Evo8Leg | Know | BOTH(3p) | UnchAcc(3p) | tok/s |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in sorted(long_rows, key=lambda x: (x.get("host_id", ""), x.get("job_id", ""))):
            ws = extract_canonical_world_swap_v10(r.get("world_swap_probe")) or {}
            st_s = "OK" if (r.get("stable") and ws) else ("INCOMPLETE_SWAP" if r.get("stable") else f"FAIL({r.get('abort_reason')})")
            lines.append(
                f"| `{r.get('host_id')}` | `{r.get('interface_label', r.get('mode'))}` | {st_s} | "
                f"{100*float(r.get('quality_q',0)):.2f}% | {100*float(r.get('evo8_legacy_overall',0)):.2f}% | "
                f"{100*float(r.get('knowledge_mean',0)):.1f}% | **{100*float(ws.get('both_correct_frac',0)):.1f}%** | "
                f"{100*float(ws.get('unchanged_acc_mean',0)):.1f}% | {float(r.get('tokens_per_second',0))/1e3:.0f}k |"
            )
        lines.append("")

    # Frozen Transfer Manifest Status (always shown once frozen!)
    tm_p = run_dir / "transfer_manifest.json"
    if tm_p.exists():
        tm = _rjson(tm_p)
        rflags = tm.get("review_flags") or []
        lines.append(
            f"## Frozen Transfer Manifest (`sha256={str(tm.get('manifest_sha256',''))[:12]}` | "
            f"Flags: `{','.join(rflags) if rflags else 'NONE'}`)"
        )
        for idx_w, w_item in enumerate(tm.get("selected_interfaces", [])):
            role = "winner" if idx_w == 0 else "runner_up"
            wfl = ",".join(w_item.get("flags", [])) or "ok"
            lines.append(
                f"- `{role}`: `{w_item.get('interface_label')}` (`{w_item.get('interface_id')}`) | "
                f"hosts={w_item.get('n_hosts_tested')}/3 (ret>=15%: {w_item.get('n_hosts_with_retrieval')}) | "
                f"3p-BOTH={100*float(w_item.get('mean_both',0)):.2f}% | H2={100*float(w_item.get('mean_hop2_both',0)):.2f}% | flags=`{wfl}`"
            )
        lines.append("")

    # Reserved Portability Transfer Table (`host_evo6_middle` + 65,536-slot 4 MiB!)
    if trans_rows:
        t_conf, t_prov = aggregate_complete_v10(trans_rows, confirm_seeds)
        lines.append(f"## Reserved Portability Transfer: `{EVO10_RESERVED_HOST}` (Untouched TEST, seeds={confirm_seeds})")
        lines.append("| Role | Interface | Status | Q | Evo8Leg | Know | Compact BOTH/Unch | 4MiB-65k BOTH/A/Unch | tok/s | b1 ms |")
        lines.append("|---|---|---|---:|---:|---:|---|---|---:|---:|")
        for r in (t_conf + t_prov):
            st_s = f"OK({r['n_stable']}/{r['n_req']})" if (r["n_failed"] == 0 and r["n_stable"] >= r["n_req"]) else f"PROV({r['n_stable']}/{r['n_req']},{r['n_failed']}f)"
            ws = r["world_swap_probe"]
            s4 = r.get("swap_4mb_probe")
            s4_s = f"**{100*s4['both_correct_frac']:.1f}%**/{100*s4['world_a_acc']:.0f}/{100*s4['unchanged_acc_mean']:.0f}" if s4 else "N/A"
            lines.append(
                f"| `{r['origin']}` | `{r['interface_label']}` | {st_s} | {100*r['quality_q']:.2f}% | "
                f"{100*r['evo8_legacy_overall']:.2f}% | {100*r['knowledge_mean']:.1f}% | "
                f"{100*ws.get('both_correct_frac',0):.1f}%/{100*ws.get('unchanged_acc_mean',0):.0f} | "
                f"{s4_s} | {r['tokens_per_second']/1e3:.0f}k | {r['batch1_decode_ms_per_tok']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--interval", type=int, default=0)
    args = ap.parse_args()

    while True:
        txt = render_report_v10(args.run_dir)
        out_p = args.run_dir / "LIVE_EVO10.md"
        tmp_p = out_p.with_suffix(".md.tmp")
        tmp_p.write_text(txt, encoding="utf-8")
        tmp_p.replace(out_p)
        print(txt, flush=True)
        if args.interval <= 0:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
