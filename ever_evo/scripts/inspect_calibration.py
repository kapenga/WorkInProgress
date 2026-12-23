#!/usr/bin/env python3
"""Read-only inspector for an Ever_Evo workspace (jobs, metrics, GPU overlap, and live DeepSeek replay).

Usage (from WorkInProgress/ever_evo):
  ../.venv/bin/python scripts/inspect_calibration.py runs/ever_evo_calib_v8
  ../.venv/bin/python scripts/inspect_calibration.py runs/ever_evo_calib_v8 --replay-deepseek http://localhost:8001/v1
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ever_evo.config import extract_hop2_cf_scores
from ever_evo.researcher import NEURAL_MECHANIC_SYSTEM_PROMPT, PROPOSAL_SCHEMA_V2


def _call_deepseek_once(base_url: str, mid: str, payload: dict, max_tokens: int) -> dict:
    body = {
        "model": mid,
        "temperature": 0.2,
        "max_tokens": int(max_tokens),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": NEURAL_MECHANIC_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, sort_keys=True)},
        ],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-none"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _print_deepseek_diag(label: str, resp: dict) -> dict:
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    print(f"[{label}] model={resp.get('model')} finish_reason={ch.get('finish_reason')} usage={resp.get('usage')}")
    print(f"[{label}] msg_keys={list(msg.keys())}")
    for k, v in msg.items():
        if isinstance(v, str):
            print(f"  {k}: len={len(v)} head={v[:220]!r} ... tail={v[-220:]!r}")
        else:
            print(f"  {k}: {v!r}")
    return {"finish_reason": ch.get("finish_reason"), "content": msg.get("content")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path, help="Ever_Evo workspace directory (e.g. runs/ever_evo_calib_v8)")
    ap.add_argument("--journal-mode", choices=("live", "offline_demo"), default="live")
    ap.add_argument("--replay-deepseek", type=str, default="", help="Optional local OpenAI-compatible base URL (e.g. http://localhost:8001/v1)")
    ap.add_argument("--cycle-id", type=str, default="cycle_001")
    ap.add_argument("--max-tokens", type=int, default=2560)
    args = ap.parse_args()

    db_name = "ever_evo_offline_demo.sqlite" if args.journal_mode == "offline_demo" else "ever_evo_live.sqlite"
    db_path = args.workspace / db_name
    if not db_path.exists():
        print(f"ERROR: database not found: {db_path}", file=sys.stderr)
        return 1

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    print("=== EVER_EVO MEASURED RUNS ===")
    rows = list(
        con.execute(
            "SELECT exp_id, origin, stable, quarantined, abort_reason, metrics_json, cost_json "
            "FROM experiments WHERE source_version='ever_evo' ORDER BY exp_id"
        )
    )
    for r in rows:
        m = json.loads(r["metrics_json"] or "{}")
        c = json.loads(r["cost_json"] or "{}")
        sw = (m.get("world_swap_probe") or {}).get("both_correct_frac")
        ex_h = extract_hop2_cf_scores(m.get("hop2_cf_probe"))
        bt = (m.get("reg_telemetry") or {}).get("bytes_read_per_tok")
        rf = (m.get("reg_telemetry") or {}).get("reads_per_eval_pos")
        print(
            f"{r['exp_id']} | {r['origin']} | st={r['stable']} q={r['quarantined']} abort={r['abort_reason'] or '-'} | "
            f"Q={m.get('quality_q')} leg={m.get('evo8_legacy_overall')} know={m.get('knowledge_mean')} | "
            f"swap={sw} cf={ex_h['hop1_cf_both']}/{ex_h['hop2_cf_both']}({ex_h['status']}) | "
            f"B/tok={bt} r/pos={rf} | P={c.get('parameters')} S={c.get('total_state_floats')} "
            f"tps={c.get('tokens_per_second')} sec={c.get('seconds')}"
        )

    print("\n=== QUEUE & GPU OVERLAP ===")
    jobs = [
        dict(r)
        for r in con.execute(
            "SELECT job_id, kind, bucket, status, worker_id, physical_gpu_slot, started_epoch, finished_epoch, attempts "
            "FROM jobs ORDER BY started_epoch"
        )
    ]
    print("status:", dict(Counter(j["status"] for j in jobs)), "slots:", dict(Counter(j["physical_gpu_slot"] for j in jobs)))
    spans = [(j["started_epoch"], j["finished_epoch"]) for j in jobs if j["started_epoch"] > 0 and j["finished_epoch"] > 0]
    if spans:
        t0, t1 = min(a for a, _ in spans), max(b for _, b in spans)
        wall = max(1e-6, t1 - t0)
        lane_s = sum(b - a for a, b in spans)
        pts = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans])
        cur = peak = 0
        for _, d in pts:
            cur += d
            peak = max(peak, cur)
        print(f"wall_s={wall:.1f} total_lane_s={lane_s:.1f} avg_active_lanes={lane_s/wall:.2f} peak_lanes={peak}")

    print("\n=== RESEARCH CYCLES ===")
    for r in con.execute(
        "SELECT cycle_id, status, model_id, token_cost_json, validation_json, decision_json FROM research_cycles ORDER BY cycle_index"
    ):
        print(
            r["cycle_id"],
            f"status={r['status']}",
            f"model={r['model_id']}",
            f"tokens={r['token_cost_json']}",
            f"validation={r['validation_json']}",
            f"decision={r['decision_json']}",
        )

    if args.replay_deepseek:
        print("\n=== LIVE DEEPSEEK REPLAY DIAGNOSTIC (READ-ONLY) ===")
        cy = con.execute(
            "SELECT evidence_snapshot_json FROM research_cycles WHERE cycle_id=?", (args.cycle_id,)
        ).fetchone()
        if cy is None:
            print(f"No cycle found with cycle_id={args.cycle_id}")
            return 1
        pkt = json.loads(cy["evidence_snapshot_json"])
        base = args.replay_deepseek.rstrip("/")
        with urllib.request.urlopen(base + "/models", timeout=15) as mresp:
            models = json.loads(mresp.read().decode("utf-8"))
        mid = models["data"][0]["id"]
        payload = {
            "cycle_id": f"diag_{args.cycle_id}",
            "revision_index": 0,
            "target_dim": 128,
            "evidence_packet": pkt,
            "proposal_schema": PROPOSAL_SCHEMA_V2,
        }
        prompt_chars = len(json.dumps(payload, sort_keys=True))
        print(f"endpoint={base} discovered_model={mid} prompt_chars={prompt_chars}")
        r1 = _print_deepseek_diag(f"max_tokens={args.max_tokens}", _call_deepseek_once(base, mid, payload, args.max_tokens))
        if (r1["content"] is None or r1["finish_reason"] == "length") and args.max_tokens < 8192:
            print("Retrying once with max_tokens=8192 to check whether reasoning_content truncated content...")
            _print_deepseek_diag("max_tokens=8192", _call_deepseek_once(base, mid, payload, 8192))

    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
