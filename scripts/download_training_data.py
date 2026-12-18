#!/usr/bin/env python3
"""Resumable, firewall-friendly, multi-tier HuggingFace training data downloader for H200 servers.

Prepares the 5-domain HilbertDelta / KinToken training corpus (Math, ArXiv/STEM, Code,
Reasoning CoT, and Clean English) directly on server NVMe storage.

Tiers (--stage):
  pilot     : ~45 GB compressed    — all 5 domains in minutes for immediate H200 scaling tests
  reasoning : ~118 GB compressed   — full verified Reasoning / Math / Code CoT collection
  stage1    : ~600 GB compressed   — ~1.9 TB raw (Reasoning + Code + Math + Proof-Pile-2 + Wiki + StackExchange)
  stage2    : ~792 GB compressed   — ~2.5 TB raw (peS2o v3 + Cosmopedia-v2 + FineWeb-Edu-Dedup)
  all       : ~1.39 TB compressed  — ~4.4 TB raw (stage1 + stage2 full flagship corpus)

Safety & Corporate-Server Features:
  - Locks HF_HOME, HF_HUB_CACHE, HF_XET_CACHE, and TMPDIR strictly inside <root>/_hf_cache.
  - Checks free disk space (--min-free-gb) before every dataset so the server volume never fills.
  - Respects HTTPS_PROXY / HTTP_PROXY / NO_PROXY / HF_TOKEN / HF_ENDPOINT automatically.
  - Resumable per-file downloads; upgrading from --stage pilot -> stage1 -> all reuses existing files.
  - --check runs a fast pre-flight connectivity, repo-availability, and disk-space audit.
  - --verify audits local files without downloading and writes <root>/manifest.json.

Examples:
  # 1. Pre-flight check (proxy, HF Hub reachability, free NVMe space):
  python scripts/download_training_data.py --root /data/hilbert_corpus --stage pilot --check

  # 2. Fast 5-domain pilot pack (~35-55 GB) in background:
  nohup python -u scripts/download_training_data.py --root /data/hilbert_corpus --stage pilot --workers 6 > download_pilot.log 2>&1 < /dev/null &

  # 3. Expand seamlessly to full Stage 1 (~614 GB) later (reuses already downloaded pilot files):
  nohup python -u scripts/download_training_data.py --root /data/hilbert_corpus --stage stage1 --workers 8 > download_stage1.log 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetJob:
    subdir: str
    domain: str
    repo_id: str
    patterns: list[str] | None
    est_gb: float
    note: str = ""


# Fast 5-domain pilot tier (~45 GB compressed): every domain represented with 100% full text,
# using the exact same subdirectory layout as stage1/stage2 so upgrading reuses all files!
PILOT_JOBS: list[DatasetJob] = [
    # Reasoning & CoT (Math + Code + STEM)
    DatasetJob("sft/Bespoke-Stratos-17k", "reasoning", "bespokelabs/Bespoke-Stratos-17k", None, 0.13, "Verified R1-style CoT"),
    DatasetJob("sft/SciRIFF", "reasoning", "allenai/SciRIFF", None, 1.42, "Scientific reasoning"),
    DatasetJob("sft/OpenThoughts-114k", "reasoning", "open-thoughts/OpenThoughts-114k", None, 3.55, "Math/code/sci CoT"),
    DatasetJob("sft/NuminaMath-CoT", "math", "AI-MO/NuminaMath-CoT", None, 1.23, "Competition math CoT"),
    DatasetJob("reasoning/OpenR1-Math-220k", "math", "open-r1/OpenR1-Math-220k", None, 12.65, "Verified math traces"),
    DatasetJob("reasoning/codeforces-cots", "code", "open-r1/codeforces-cots", None, 9.69, "Competitive coding CoT"),
    # Core 5-domain pretraining shards (reused verbatim when expanding to stage1/stage2)
    DatasetJob("finemath_all", "math", "HuggingFaceTB/finemath", ["finemath-4plus/train-0000*.parquet"], 2.87, "FineMath 4+ pilot shards"),
    DatasetJob(
        "proof_pile_2",
        "arxiv",
        "EleutherAI/proof-pile-2",
        [
            "arxiv/train/arXiv_00[0-9].jsonl.zst",
            "open-web-math/train/shard-000[0-5].jsonl.zst",
            "algebraic-stack/train/github-lean-train-0000.jsonl.zst",
            "algebraic-stack/train/github-coq-train-0000.jsonl.zst",
            "algebraic-stack/train/cpp0000.jsonl.zst",
        ],
        4.55,
        "ArXiv + OpenWebMath + Lean/Coq/C++ proofs",
    ),
    DatasetJob("stackv2_edu", "code", "common-pile/stackv2_edu_filtered", ["stack-edu-000[0-9].json.gz"], 5.02, "Filtered full-text edu code"),
    DatasetJob("opc_code_corpus", "code", "OpenCoder-LLM/opc-fineweb-code-corpus", ["data/train-0000*.parquet"], 2.90, "OpenCoder full-text code"),
    DatasetJob("wikipedia_en", "english", "wikimedia/wikipedia", ["20231101.en/train-0000*.parquet", "20231101.en/train-0001*.parquet"], 5.52, "Wikipedia EN pilot shards"),
]

# Full Stage 1 (~600 GB compressed -> ~1.9 TB raw; all full-text datasets, no blob-ID-only stubs)
STAGE1_JOBS: list[DatasetJob] = [
    # High-Signal Verified Reasoning, Math & Code CoT / SFT (~117.5 GB compressed)
    DatasetJob("sft/Bespoke-Stratos-17k", "reasoning", "bespokelabs/Bespoke-Stratos-17k", None, 0.13),
    DatasetJob("sft/SciRIFF", "reasoning", "allenai/SciRIFF", None, 1.42),
    DatasetJob("sft/OpenThoughts-114k", "reasoning", "open-thoughts/OpenThoughts-114k", None, 3.55),
    DatasetJob("sft/NuminaMath-CoT", "math", "AI-MO/NuminaMath-CoT", None, 1.23),
    DatasetJob("sft/GeneralThought-430K", "reasoning", "GeneralReasoning/GeneralThought-430K", None, 1.80),
    DatasetJob("sft/tulu-3-sft-mixture", "reasoning", "allenai/tulu-3-sft-mixture", None, 1.41),
    DatasetJob("reasoning/codeforces-cots", "code", "open-r1/codeforces-cots", None, 9.69),
    DatasetJob("reasoning/OpenCodeReasoning", "code", "nvidia/OpenCodeReasoning", None, 9.73),
    DatasetJob("reasoning/OpenR1-Math-220k", "math", "open-r1/OpenR1-Math-220k", None, 12.65),
    DatasetJob("reasoning/SYNTHETIC-1", "reasoning", "PrimeIntellect/SYNTHETIC-1", None, 26.39),
    DatasetJob("reasoning/OpenMathReasoning", "math", "nvidia/OpenMathReasoning", None, 49.53),
    # Core Pretraining: Coding, Math, Formal Proofs, ArXiv & Technical Q&A (~482.3 GB compressed)
    DatasetJob("wikipedia_en", "english", "wikimedia/wikipedia", ["20231101.en/*"], 11.63),
    DatasetJob("stackexchange", "english", "common-pile/stackexchange", None, 39.19),
    DatasetJob("proof_pile_2", "arxiv", "EleutherAI/proof-pile-2", ["arxiv/*", "open-web-math/*", "algebraic-stack/*"], 51.08),
    DatasetJob("stackv2_edu", "code", "common-pile/stackv2_edu_filtered", None, 83.04),
    DatasetJob("finemath_all", "math", "HuggingFaceTB/finemath", ["finemath-4plus/*", "infiwebmath-4plus/*", "finemath-3plus/*", "infiwebmath-3plus/*"], 149.45),
    DatasetJob("opc_code_corpus", "code", "OpenCoder-LLM/opc-fineweb-code-corpus", None, 147.95),
]

# Full Stage 2 (~792 GB compressed -> ~2.5 TB raw)
STAGE2_JOBS: list[DatasetJob] = [
    DatasetJob("pes2o_v3", "arxiv", "allenai/peS2o", ["data/v3/*"], 119.88),
    DatasetJob("cosmopedia_v2", "english", "HuggingFaceTB/smollm-corpus", ["cosmopedia-v2/*"], 122.36),
    DatasetJob("fineweb_edu_dedup", "english", "HuggingFaceTB/smollm-corpus", ["fineweb-edu-dedup/*"], 550.07),
]


def default_root() -> Path:
    env_root = os.environ.get("HILBERT_DATA_ROOT", "").strip() or os.environ.get("KINTOKEN_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path(r"D:\corpus\hilbert") if os.name == "nt" else Path("/data/hilbert_corpus")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Download HilbertDelta / KinToken multi-domain training corpus.")
    ap.add_argument("--root", type=Path, default=default_root(), help="Target directory on fast NVMe volume")
    ap.add_argument("--stage", choices=["pilot", "reasoning", "stage1", "stage2", "all"], default="pilot")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent download workers (use 4-6 behind corporate proxies)")
    ap.add_argument("--max-retries", type=int, default=6, help="Retries per dataset with exponential backoff")
    ap.add_argument("--min-free-gb", type=float, default=50.0, help="Stop safely if free disk drops below this GB threshold")
    ap.add_argument("--only", type=str, default="", help="Comma-separated subdir names to include exclusively")
    ap.add_argument("--skip", type=str, default="", help="Comma-separated subdir names to skip")
    ap.add_argument("--continue-on-error", action="store_true", help="Log repo errors and continue remaining datasets")
    ap.add_argument("--check", action="store_true", help="Pre-flight check: verify disk space, proxy, and HF Hub repo access without downloading")
    ap.add_argument("--verify", action="store_true", help="Audit local files and write manifest.json without downloading")
    ap.add_argument("--clean-cache", action="store_true", help="Clear <root>/_hf_cache/xet after each completed dataset to save disk")
    return ap.parse_args()


def select_jobs(stage: str, only: str, skip: str) -> list[DatasetJob]:
    if stage == "pilot":
        jobs = list(PILOT_JOBS)
    elif stage == "reasoning":
        jobs = [j for j in STAGE1_JOBS if j.subdir.startswith(("sft/", "reasoning/"))]
    elif stage == "stage1":
        jobs = list(STAGE1_JOBS)
    elif stage == "stage2":
        jobs = list(STAGE2_JOBS)
    else:
        jobs = list(STAGE1_JOBS) + list(STAGE2_JOBS)

    if only.strip():
        want = {x.strip() for x in only.split(",") if x.strip()}
        jobs = [j for j in jobs if j.subdir in want]
    if skip.strip():
        drop = {x.strip() for x in skip.split(",") if x.strip()}
        jobs = [j for j in jobs if j.subdir not in drop]
    return jobs


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / 1e9


def dir_stats(p: Path) -> tuple[int, int]:
    if not p.exists():
        return 0, 0
    n_files, tot_bytes = 0, 0
    for f in p.rglob("*"):
        if f.is_file() and ".cache" not in f.parts and not f.name.endswith(".incomplete"):
            n_files += 1
            tot_bytes += f.stat().st_size
    return n_files, tot_bytes


def run_preflight(root: Path, jobs: list[DatasetJob], min_free_gb: float) -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    fgb = free_gb(root)
    est_tot = sum(j.est_gb for j in jobs)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "none"
    has_tok = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(f"[PREFLIGHT] root={root} | free={fgb:.1f} GB (min_guard={min_free_gb:.1f} GB) | est_download~={est_tot:.1f} GB")
    print(f"[PREFLIGHT] proxy={proxy} | hf_token={'set' if has_tok else 'anon'} | repos={len(jobs)}")
    if fgb < min_free_gb:
        print(f"  [FAIL] Free space {fgb:.1f} GB < --min-free-gb {min_free_gb:.1f} GB!")
        return 1

    ok_cnt, bad_cnt = 0, 0
    live_gb_tot = 0.0
    for idx, job in enumerate(jobs, 1):
        try:
            info = api.dataset_info(job.repo_id, files_metadata=True, timeout=20)
            gated = getattr(info, "gated", False)
            sibs = info.siblings or []
            if job.patterns:
                sibs = [s for s in sibs if any(fnmatch.fnmatch(s.rfilename, p) for p in job.patterns)]
            matched_n = len(sibs)
            matched_gb = sum((s.size or 0) for s in sibs) / 1e9
            live_gb_tot += matched_gb
            if matched_n == 0:
                status = f"ERROR: ZERO_MATCH for patterns={job.patterns}"
                bad_cnt += 1
            else:
                status = f"OK ({matched_n:4d} files, {matched_gb:6.2f} GB, gated={gated})"
                ok_cnt += 1
        except Exception as e:
            status = f"ERROR: {type(e).__name__}: {e}"
            bad_cnt += 1
        print(f"  [{idx:2d}/{len(jobs):2d}] {job.subdir:30s} | {job.domain:9s} | {job.repo_id:40s} | {status}", flush=True)
    print(f"\n[PREFLIGHT SUMMARY] reachable={ok_cnt}/{len(jobs)} | errors={bad_cnt} | live_total={live_gb_tot:.2f} GB")
    return 0 if bad_cnt == 0 else 2


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    cache_dir = root / "_hf_cache"
    tmp_dir = cache_dir / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Strictly isolate all HuggingFace Hub, Xet, and temp files inside <root>/_hf_cache
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["HF_XET_CACHE"] = str(cache_dir / "xet")
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    # Default GPU visibility strictly to GPUs 4,5,6,7 on the shared 8x H200 node
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4,5,6,7")

    jobs = select_jobs(args.stage, args.only, args.skip)
    if not jobs:
        print("[ERROR] No dataset jobs matched your --stage / --only / --skip filters.", file=sys.stderr)
        return 1

    if args.check:
        return run_preflight(root, jobs, args.min_free_gb)

    from huggingface_hub import snapshot_download

    has_tok = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(
        f"[HILBERT-DL] platform={sys.platform} | stage={args.stage} | root={root} "
        f"| free={free_gb(root):.1f} GB | workers={args.workers} | hf_token={'set' if has_tok else 'anon'} "
        f"| jobs={len(jobs)} | verify_only={args.verify}",
        flush=True,
    )

    manifest = {
        "root": str(root),
        "stage": args.stage,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {},
        "errors": {},
    }
    manifest_path = root / "manifest.json"
    t_all = time.time()

    for idx, job in enumerate(jobs, 1):
        out_dir = root / job.subdir
        if not args.verify:
            fgb = free_gb(root)
            if fgb < args.min_free_gb:
                msg = f"Free disk {fgb:.1f} GB < --min-free-gb {args.min_free_gb:.1f} GB — stopping safely!"
                print(f"\n[DISK-GUARD] {msg}", flush=True)
                manifest["errors"][job.subdir] = msg
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                return 3

            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            print(
                f"\n[{idx}/{len(jobs)}] Downloading {job.repo_id} ({job.domain}, ~{job.est_gb:.1f} GB) "
                f"-> {out_dir} (free={fgb:.1f} GB) ...",
                flush=True,
            )
            err_last = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    snapshot_download(
                        repo_id=job.repo_id,
                        repo_type="dataset",
                        local_dir=str(out_dir),
                        allow_patterns=job.patterns,
                        max_workers=args.workers,
                    )
                    err_last = None
                    break
                except Exception as e:
                    err_last = f"{type(e).__name__}: {e}"
                    print(f"  [WARN] attempt {attempt}/{args.max_retries} failed for {job.repo_id}: {err_last}", flush=True)
                    if attempt < args.max_retries:
                        wait_s = min(180, 15 * (2 ** (attempt - 1)))
                        time.sleep(wait_s)

            if err_last is not None:
                manifest["errors"][job.subdir] = err_last
                if not args.continue_on_error:
                    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    raise RuntimeError(f"Failed downloading {job.repo_id}: {err_last}")
                print(f"  [SKIP] Continuing after error on {job.subdir}", flush=True)
            else:
                el = time.time() - t0
                n_files, tot_b = dir_stats(out_dir)
                print(
                    f"  [DONE] {job.subdir}: {n_files:,} files, {tot_b / 1e9:.2f} GB on disk in {el / 60.0:.1f} min "
                    f"(free={free_gb(root):.1f} GB)",
                    flush=True,
                )
                if args.clean_cache:
                    xet_dir = cache_dir / "xet"
                    if xet_dir.exists():
                        shutil.rmtree(xet_dir, ignore_errors=True)
        n_files, tot_b = dir_stats(out_dir)
        if args.verify:
            print(f"  [VERIFY] {job.subdir:30s} | {job.domain:9s} | {n_files:6,d} files | {tot_b / 1e9:7.2f} GB | {job.repo_id}", flush=True)
        manifest["datasets"][job.subdir] = {
            "domain": job.domain,
            "repo_id": job.repo_id,
            "allow_patterns": job.patterns,
            "files": n_files,
            "bytes": tot_b,
            "gb": round(tot_b / 1e9, 3),
        }
        # Persist incremental manifest after every dataset so partial progress is always recorded
        manifest["total_gb"] = round(sum(v["bytes"] for v in manifest["datasets"].values()) / 1e9, 3)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    by_dom: dict[str, float] = {}
    for v in manifest["datasets"].values():
        by_dom[v["domain"]] = round(by_dom.get(v["domain"], 0.0) + v["gb"], 3)
    manifest["gb_by_domain"] = by_dom
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[ALL-DONE] stage={args.stage} | datasets={len(jobs)} | errors={len(manifest['errors'])} "
        f"| total={manifest['total_gb']:.2f} GB | by_domain={by_dom} "
        f"| manifest={manifest_path} | elapsed={(time.time() - t_all) / 60.0:.1f} min",
        flush=True,
    )
    return 0 if not manifest["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
