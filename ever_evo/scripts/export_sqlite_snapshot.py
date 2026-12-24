#!/usr/bin/env python3
"""Safe online SQLite snapshot exporter for live Ever_Evo workspaces.

Uses SQLite's built-in online backup API so snapshots are 100% consistent even while
Ever_Evo is actively running and writing to WAL mode databases.

Usage:
  python scripts/export_sqlite_snapshot.py runs/ever_evo_prod_v1 runs/ever_evo_prod_v2 --out-dir /tmp/ever_evo_export
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3


def backup_workspace(ws_dir: Path, out_dir: Path, journal_mode: str = "live") -> Path:
    db_name = "ever_evo_live.sqlite" if journal_mode == "live" else "ever_evo_offline_demo.sqlite"
    src_path = ws_dir / db_name if ws_dir.is_dir() else ws_dir
    if not src_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {src_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = ws_dir.name if ws_dir.is_dir() else ws_dir.stem
    dst_path = out_dir / f"{stem}.sqlite"
    tmp_path = out_dir / f"{stem}.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    src_con = sqlite3.connect(str(src_path), timeout=30.0)
    dst_con = sqlite3.connect(str(tmp_path))
    try:
        src_con.backup(dst_con)
    finally:
        dst_con.close()
        src_con.close()

    tmp_path.replace(dst_path)
    mb = dst_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[OK] {src_path} -> {dst_path} ({mb:.2f} MiB)")
    return dst_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspaces", nargs="+", type=Path, help="Workspace directories or .sqlite files to back up")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ever_evo_export"))
    ap.add_argument("--journal-mode", choices=("live", "offline_demo"), default="live")
    args = ap.parse_args()

    for ws in args.workspaces:
        backup_workspace(ws, args.out_dir, journal_mode=args.journal_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
