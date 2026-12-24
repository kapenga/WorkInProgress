"""Crash-safe SQLite (WAL) research memory, immutable library log, budget ledger & persistent async queue.

Key guarantees (v2):
  1. Idempotent upserts on experiments, proposals, budget charges, completed results, and library revisions.
  2. Strict blueprint identity enforcement: registering a DIFFERENT `canonical_hash` under an existing
     `(blueprint_id, version)` raises `ValueError` immediately (never silently mutates or aliases!).
  3. Fenced leases: every lease receives a unique `attempt_id`; stale workers calling `renew_lease`,
     `fail_job`, or `complete_job` after lease reclamation are rejected cleanly (0 rows touched).
  4. Atomic completion: job completion, experiment recording, and budget settlement commit inside ONE
     SQLite transaction (`_conn` support) so crashes or injected errors roll back cleanly and remain retriable.
  5. Per-attempt actual budget charging: failed attempts record their own settled `attempt:{job_id}:a{n}`
     GPU-seconds so retries and crashes are ALWAYS charged; atomic batch reservations enforce the rolling
     budget window, <=10% AI cap, and protected >=15% independent-exploration floor.
  6. Strict holdout (`is_sealed_holdout=0`), fixture (`is_fixture=0`), and journal-mode isolation.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator
import uuid

from ever_evo import EVER_EVO_SCHEMA_VERSION
from ever_evo.config import BudgetPolicy, canonical_json, canonical_sha256, protocol_fingerprint_from_dict

BLUEPRINT_STATUSES: tuple[str, ...] = (
    "observed",
    "proposed",
    "experimental",
    "validated",
    "established",
    "dormant",
    "superseded",
)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=15000;

CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS import_reconciliations (
    batch_id TEXT PRIMARY KEY,
    source_version TEXT NOT NULL,
    source_path TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    row_key TEXT PRIMARY KEY,              -- deterministic identity: "{source_version}:{arch_id}:r{rung}:s{seed}:{split}"
    exp_id TEXT NOT NULL,                  -- human-citeable stable ID
    source_version TEXT NOT NULL,          -- evo8 | evo10 | ever_evo
    arch_id TEXT NOT NULL,
    canonical_hash TEXT NOT NULL,
    split TEXT NOT NULL,                   -- dev | smoke | disposable | historical_test_sealed
    is_sealed_holdout INTEGER NOT NULL DEFAULT 0,
    is_fixture INTEGER NOT NULL DEFAULT 0,
    rung INTEGER NOT NULL DEFAULT 2,
    seed INTEGER NOT NULL DEFAULT 0,
    stable INTEGER NOT NULL DEFAULT 1,
    quarantined INTEGER NOT NULL DEFAULT 0,
    abort_reason TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT '',
    gen INTEGER NOT NULL DEFAULT 0,
    anatomy_class TEXT NOT NULL DEFAULT '',
    host_id TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT '',
    parent_ids_json TEXT NOT NULL DEFAULT '[]',
    root_founders_json TEXT NOT NULL DEFAULT '[]',
    genome_json TEXT NOT NULL DEFAULT '{}',
    protocol_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    cost_json TEXT NOT NULL DEFAULT '{}',
    cycle_id TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL DEFAULT '',
    import_batch_id TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exp_arch ON experiments(arch_id);
CREATE INDEX IF NOT EXISTS idx_exp_source_rung ON experiments(source_version, rung, is_sealed_holdout, is_fixture);
CREATE INDEX IF NOT EXISTS idx_exp_id ON experiments(exp_id);
CREATE INDEX IF NOT EXISTS idx_exp_hash ON experiments(canonical_hash, is_sealed_holdout, is_fixture);

CREATE TABLE IF NOT EXISTS blueprints (
    blueprint_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    canonical_hash TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                    -- primitive | subgraph | cell | adapter | backend
    status TEXT NOT NULL,                  -- observed | proposed | experimental | validated | established | dormant | superseded
    is_fixture INTEGER NOT NULL DEFAULT 0,
    spec_json TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (blueprint_id, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_bp_canon_ver_fix ON blueprints(canonical_hash, version, is_fixture);
CREATE INDEX IF NOT EXISTS idx_bp_status ON blueprints(status, is_fixture);

CREATE TABLE IF NOT EXISTS library_revisions (
    rev_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_key TEXT NOT NULL UNIQUE,     -- idempotency key: applied AT MOST ONCE!
    blueprint_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    from_status TEXT NOT NULL,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    is_fixture INTEGER NOT NULL DEFAULT 0,
    snapshot_sha256 TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_cycles (
    cycle_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    journal_mode TEXT NOT NULL,            -- offline_demo | live
    cycle_index INTEGER NOT NULL,
    status TEXT NOT NULL,                  -- queued | proposed | critiqued | validated | rejected | running_trial | decided | completed
    model_id TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    evidence_snapshot_sha256 TEXT NOT NULL DEFAULT '',
    evidence_snapshot_json TEXT NOT NULL DEFAULT '{}',
    proposal_json TEXT NOT NULL DEFAULT '{}',
    critique_json TEXT NOT NULL DEFAULT '{}',
    validation_json TEXT NOT NULL DEFAULT '{}',
    trial_contract_json TEXT NOT NULL DEFAULT '{}',
    outcome_json TEXT NOT NULL DEFAULT '{}',
    decision_json TEXT NOT NULL DEFAULT '{}',
    token_cost_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL,
    canonical_blueprint_hash TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,                  -- proposed | experimental | validated | specialist | dormant | rejected | superseded
    prediction_json TEXT NOT NULL,
    outcome_json TEXT NOT NULL DEFAULT '{}',
    reopen_count INTEGER NOT NULL DEFAULT 0,
    is_fixture INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hyp_hash ON hypotheses(canonical_blueprint_hash, is_fixture);

CREATE TABLE IF NOT EXISTS mechanism_vault (
    vault_id TEXT PRIMARY KEY,
    round_num INTEGER NOT NULL DEFAULT 0,
    exp_id TEXT NOT NULL,
    arch_id TEXT NOT NULL,
    canonical_hash TEXT NOT NULL UNIQUE,
    host_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'bookmarked',  -- bookmarked | confirmed | retired (NEVER validated!)
    novelty_category TEXT NOT NULL DEFAULT 'other',
    alien_property TEXT NOT NULL,
    conventional_bias_check TEXT NOT NULL DEFAULT '',
    recommended_action TEXT NOT NULL DEFAULT 'preserve_as_stepping_stone',
    is_conventional_family INTEGER NOT NULL DEFAULT 0,
    extracted_subgraph_json TEXT NOT NULL DEFAULT '{}',
    scout_model_id TEXT NOT NULL DEFAULT '',
    scout_tokens INTEGER NOT NULL DEFAULT 0,
    outcome_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vault_status ON mechanism_vault(status, is_conventional_family);

CREATE TABLE IF NOT EXISTS research_lessons (
    lesson_id TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,                  -- cycle_postmortem | vault_confirmation
    source_id TEXT NOT NULL,
    title TEXT NOT NULL,
    verdict TEXT NOT NULL DEFAULT '',
    mechanism_takeaway TEXT NOT NULL,
    next_experimental_clue TEXT NOT NULL DEFAULT '',
    cited_exp_ids_json TEXT NOT NULL DEFAULT '[]',
    model_id TEXT NOT NULL DEFAULT '',
    tokens_used INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lessons_source ON research_lessons(source_kind, source_id);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL DEFAULT '',
    batch_id TEXT NOT NULL DEFAULT '',
    bucket TEXT NOT NULL DEFAULT 'exploration',   -- exploration | ai_trial | baseline | validation | evolution
    kind TEXT NOT NULL,                           -- train_eval | feedback_probe | benchmark | retime_solo | ai_review
    priority INTEGER NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'pending',       -- pending | leased | completed | failed | cancelled
    payload_json TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    eval_contract_sha256 TEXT NOT NULL DEFAULT '',
    worker_id TEXT NOT NULL DEFAULT '',
    attempt_id TEXT NOT NULL DEFAULT '',
    device_assigned TEXT NOT NULL DEFAULT '',
    physical_gpu_slot INTEGER NOT NULL DEFAULT -1,
    started_epoch REAL NOT NULL DEFAULT 0.0,
    last_heartbeat_epoch REAL NOT NULL DEFAULT 0.0,
    finished_epoch REAL NOT NULL DEFAULT 0.0,
    lease_expires_epoch REAL NOT NULL DEFAULT 0.0,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    estimated_gpu_s REAL NOT NULL DEFAULT 0.0,
    actual_gpu_s REAL NOT NULL DEFAULT 0.0,
    result_json TEXT NOT NULL DEFAULT '{}',
    result_sha256 TEXT NOT NULL DEFAULT '',
    error_text TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON jobs(status, priority, created_utc);
CREATE INDEX IF NOT EXISTS idx_jobs_cycle ON jobs(cycle_id);
CREATE INDEX IF NOT EXISTS idx_jobs_eval_sig ON jobs(eval_contract_sha256, status);

CREATE TABLE IF NOT EXISTS budget_ledger (
    charge_key TEXT PRIMARY KEY,           -- idempotent charge key: NEVER double-charged on resume!
    bucket TEXT NOT NULL,                  -- exploration | ai_trial | baseline | validation | evolution
    cycle_id TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL DEFAULT '',
    reserved_gpu_s REAL NOT NULL DEFAULT 0.0,
    actual_gpu_s REAL NOT NULL DEFAULT 0.0,
    settled INTEGER NOT NULL DEFAULT 0,
    charge_kind TEXT NOT NULL DEFAULT 'measured',
    note TEXT NOT NULL DEFAULT '',
    created_epoch REAL NOT NULL DEFAULT 0.0,
    settled_epoch REAL NOT NULL DEFAULT 0.0,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_budget_bucket ON budget_ledger(bucket, created_epoch);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


class EverEvoStore:
    """Crash-safe SQLite research memory, blueprint registry, budget ledger, and fenced async job queue."""

    def __init__(self, db_path: Path, journal_mode: str = "offline_demo"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.journal_mode = str(journal_mode)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    @contextmanager
    def tx(self, conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
        if conn is not None:
            yield conn
            return
        local_conn = self._connect()
        try:
            local_conn.execute("BEGIN IMMEDIATE;")
            yield local_conn
            local_conn.execute("COMMIT;")
        except Exception:
            try:
                local_conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            local_conn.close()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, col: str, ddl: str) -> None:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(SCHEMA_SQL)
            # Safe migrations if opening a v1 SQLite database
            self._ensure_column(conn, "jobs", "attempt_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "eval_contract_sha256", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "device_assigned", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "physical_gpu_slot", "INTEGER NOT NULL DEFAULT -1")
            self._ensure_column(conn, "jobs", "started_epoch", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "jobs", "last_heartbeat_epoch", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "jobs", "finished_epoch", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "budget_ledger", "created_epoch", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "budget_ledger", "settled_epoch", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "budget_ledger", "charge_kind", "TEXT NOT NULL DEFAULT 'measured'")
            now = utc_now()
            conn.execute(
                "INSERT OR IGNORE INTO kv_state(key, value_json, updated_utc) VALUES(?, ?, ?)",
                ("schema_version", json.dumps(EVER_EVO_SCHEMA_VERSION), now),
            )
            existing_jm = conn.execute("SELECT value_json FROM kv_state WHERE key='journal_mode'").fetchone()
            if existing_jm is None:
                conn.execute(
                    "INSERT INTO kv_state(key, value_json, updated_utc) VALUES('journal_mode', ?, ?)",
                    (json.dumps(self.journal_mode), now),
                )
            else:
                saved_jm = json.loads(existing_jm["value_json"])
                if saved_jm != self.journal_mode:
                    raise RuntimeError(
                        f"Journal mode mismatch for DB '{self.db_path}': saved='{saved_jm}' vs requested='{self.journal_mode}'. "
                        f"Offline demo and live journals MUST remain strictly separate!"
                    )
            for k, default_v in (
                ("drain_requested", False),
                ("paused", False),
                ("rng_state", {}),
                ("last_reconciled_round", 0),
                ("hw_pricing", {}),
                ("proposal_source_counts", {}),
                ("review_state", {"last_review_eval_count": 0, "last_review_epoch": 0.0}),
            ):
                conn.execute(
                    "INSERT OR IGNORE INTO kv_state(key, value_json, updated_utc) VALUES(?, ?, ?)",
                    (k, json.dumps(default_v), now),
                )
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Key-Value Control State (drain, pause, RNG, config hash, pricing)
    # ------------------------------------------------------------------
    def get_kv(self, key: str, default: Any = None, *, _conn: sqlite3.Connection | None = None) -> Any:
        if _conn is not None:
            row = _conn.execute("SELECT value_json FROM kv_state WHERE key=?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row is not None else default
        conn = self._connect()
        try:
            row = conn.execute("SELECT value_json FROM kv_state WHERE key=?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row is not None else default
        finally:
            conn.close()

    def set_kv(self, key: str, value: Any, *, _conn: sqlite3.Connection | None = None) -> None:
        with self.tx(_conn) as conn:
            conn.execute(
                "INSERT INTO kv_state(key, value_json, updated_utc) VALUES(?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
                (key, canonical_json(value), utc_now()),
            )

    def set_drain(self, drain: bool) -> None:
        self.set_kv("drain_requested", bool(drain))

    def is_draining(self) -> bool:
        return bool(self.get_kv("drain_requested", False))

    def set_paused(self, paused: bool) -> None:
        self.set_kv("paused", bool(paused))

    def is_paused(self) -> bool:
        return bool(self.get_kv("paused", False))

    def verify_or_bind_config_hash(self, config_sha256: str) -> None:
        """Bind immutable campaign/promotion policy hash on first run and reject tampered resumes."""
        with self.tx() as conn:
            saved = self.get_kv("immutable_policy_sha256", None, _conn=conn)
            if saved is None:
                self.set_kv("immutable_policy_sha256", str(config_sha256), _conn=conn)
            elif str(saved) != str(config_sha256):
                raise RuntimeError(
                    f"Config/policy hash mismatch on resume! saved={saved[:16]} vs current={str(config_sha256)[:16]}. "
                    f"Immutable campaign/promotion policies cannot change mid-workspace."
                )

    def verify_or_bind_eval_contract(
        self,
        contract: dict[str, Any],
        *,
        _conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        """Bind the workspace's discovery EvaluationContract before any write and reject incompatible resumes.

        Raises `ValueError` if a subsequent run attempts to change split, steps, batch_size, eval_n,
        arena_mix, optimizer, precision, world_policy, or eval_protocol_version in the same workspace.
        """
        fp = protocol_fingerprint_from_dict(contract)
        bound = {**dict(contract), "protocol_fingerprint": fp}
        with self.tx(_conn) as conn:
            saved = self.get_kv("discovery_eval_contract", None, _conn=conn)
            if saved is None:
                self.set_kv("discovery_eval_contract", bound, _conn=conn)
                return bound
            saved_fp = protocol_fingerprint_from_dict(saved)
            if saved_fp != fp:
                diffs = {
                    k: {"saved": saved.get(k), "requested": bound.get(k)}
                    for k in ("eval_protocol_version", "split", "arena_mix", "steps", "batch_size", "eval_n", "optimizer", "precision", "world_policy")
                    if saved.get(k) != bound.get(k)
                }
                raise ValueError(
                    f"Discovery evaluation contract mismatch on workspace '{self.db_path.parent.name}': "
                    f"saved_fp={saved_fp[:12]} vs requested_fp={fp[:12]} diffs={diffs}. "
                    f"Start a separate workspace instead of mixing incompatible evaluation protocols!"
                )
            return dict(saved)

    def record_hardware_timing(self, profile_key: str, seconds: float, steps: int) -> None:
        """Maintain rolling observed seconds-per-step pricing for realistic budget estimates."""
        if seconds <= 0.0 or steps <= 0:
            return
        sps = float(seconds) / float(steps)
        with self.tx() as conn:
            pricing = dict(self.get_kv("hw_pricing", {}, _conn=conn) or {})
            hist = list(pricing.get(profile_key, []))
            hist.append(round(sps, 6))
            pricing[profile_key] = hist[-32:]
            self.set_kv("hw_pricing", pricing, _conn=conn)

    def estimate_job_gpu_seconds(self, profile_key: str, steps: int, *, default_sec_per_step: float = 0.05) -> float:
        pricing = dict(self.get_kv("hw_pricing", {}) or {})
        hist = list(pricing.get(profile_key, []))
        if hist:
            s_hist = sorted(float(x) for x in hist)
            med = s_hist[len(s_hist) // 2]
            return max(0.5, round(med * float(max(1, steps)), 3))
        return max(1.0, round(float(default_sec_per_step) * float(max(1, steps)), 3))

    # ------------------------------------------------------------------
    # Experiments (Idempotent Upsert + Holdout/Fixture Isolation)
    # ------------------------------------------------------------------
    def record_experiment(self, rec: dict[str, Any], *, _conn: sqlite3.Connection | None = None) -> bool:
        """Idempotently insert an experiment observation by `row_key`. Returns True if newly inserted."""
        row_key = str(rec["row_key"])
        with self.tx(_conn) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO experiments(
                    row_key, exp_id, source_version, arch_id, canonical_hash, split,
                    is_sealed_holdout, is_fixture, rung, seed, stable, quarantined, abort_reason,
                    origin, stage, gen, anatomy_class, host_id, mode,
                    parent_ids_json, root_founders_json, genome_json, protocol_json,
                    metrics_json, cost_json, cycle_id, job_id, import_batch_id, created_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    row_key,
                    str(rec["exp_id"]),
                    str(rec["source_version"]),
                    str(rec["arch_id"]),
                    str(rec.get("canonical_hash", rec["arch_id"])),
                    str(rec.get("split", "dev")),
                    int(bool(rec.get("is_sealed_holdout", False))),
                    int(bool(rec.get("is_fixture", False))),
                    int(rec.get("rung", 2)),
                    int(rec.get("seed", 0)),
                    int(bool(rec.get("stable", True))),
                    int(bool(rec.get("quarantined", False))),
                    str(rec.get("abort_reason", "")),
                    str(rec.get("origin", "")),
                    str(rec.get("stage", "")),
                    int(rec.get("gen", 0)),
                    str(rec.get("anatomy_class", "")),
                    str(rec.get("host_id", "")),
                    str(rec.get("mode", "")),
                    canonical_json(rec.get("parent_ids", [])),
                    canonical_json(rec.get("root_founders", [])),
                    canonical_json(rec.get("genome", {})),
                    canonical_json(rec.get("protocol", {})),
                    canonical_json(rec.get("metrics", {})),
                    canonical_json(rec.get("cost", {})),
                    str(rec.get("cycle_id", "")),
                    str(rec.get("job_id", "")),
                    str(rec.get("import_batch_id", "")),
                    str(rec.get("created_utc", utc_now())),
                ),
            )
            return cur.rowcount > 0

    def record_experiments_bulk(self, recs: list[dict[str, Any]]) -> tuple[int, int]:
        """Bulk idempotent insert inside one transaction. Returns `(inserted_count, skipped_existing_count)`."""
        inserted = 0
        now = utc_now()
        with self.tx() as conn:
            for rec in recs:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO experiments(
                        row_key, exp_id, source_version, arch_id, canonical_hash, split,
                        is_sealed_holdout, is_fixture, rung, seed, stable, quarantined, abort_reason,
                        origin, stage, gen, anatomy_class, host_id, mode,
                        parent_ids_json, root_founders_json, genome_json, protocol_json,
                        metrics_json, cost_json, cycle_id, job_id, import_batch_id, created_utc
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        str(rec["row_key"]),
                        str(rec["exp_id"]),
                        str(rec["source_version"]),
                        str(rec["arch_id"]),
                        str(rec.get("canonical_hash", rec["arch_id"])),
                        str(rec.get("split", "dev")),
                        int(bool(rec.get("is_sealed_holdout", False))),
                        int(bool(rec.get("is_fixture", False))),
                        int(rec.get("rung", 2)),
                        int(rec.get("seed", 0)),
                        int(bool(rec.get("stable", True))),
                        int(bool(rec.get("quarantined", False))),
                        str(rec.get("abort_reason", "")),
                        str(rec.get("origin", "")),
                        str(rec.get("stage", "")),
                        int(rec.get("gen", 0)),
                        str(rec.get("anatomy_class", "")),
                        str(rec.get("host_id", "")),
                        str(rec.get("mode", "")),
                        canonical_json(rec.get("parent_ids", [])),
                        canonical_json(rec.get("root_founders", [])),
                        canonical_json(rec.get("genome", {})),
                        canonical_json(rec.get("protocol", {})),
                        canonical_json(rec.get("metrics", {})),
                        canonical_json(rec.get("cost", {})),
                        str(rec.get("cycle_id", "")),
                        str(rec.get("job_id", "")),
                        str(rec.get("import_batch_id", "")),
                        str(rec.get("created_utc", now)),
                    ),
                )
                inserted += int(cur.rowcount > 0)
        return inserted, len(recs) - inserted

    def quarantine_experiment_row(
        self,
        row_key: str,
        *,
        abort_reason: str = "conflicting_duplicate_seed_rows",
    ) -> bool:
        """Mark an existing experiment row as quarantined (e.g. when reimport reveals conflicting duplicate data)."""
        with self.tx() as conn:
            cur = conn.execute(
                "UPDATE experiments SET quarantined = 1, abort_reason = ? WHERE row_key = ?",
                (str(abort_reason), str(row_key)),
            )
            return cur.rowcount > 0

    def _row_to_exp(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "row_key": row["row_key"],
            "exp_id": row["exp_id"],
            "source_version": row["source_version"],
            "arch_id": row["arch_id"],
            "canonical_hash": row["canonical_hash"],
            "split": row["split"],
            "is_sealed_holdout": bool(row["is_sealed_holdout"]),
            "is_fixture": bool(row["is_fixture"]),
            "rung": int(row["rung"]),
            "seed": int(row["seed"]),
            "stable": bool(row["stable"]),
            "quarantined": bool(row["quarantined"]),
            "abort_reason": row["abort_reason"],
            "origin": row["origin"],
            "stage": row["stage"],
            "gen": int(row["gen"]),
            "anatomy_class": row["anatomy_class"],
            "host_id": row["host_id"],
            "mode": row["mode"],
            "parent_ids": json.loads(row["parent_ids_json"]),
            "root_founders": json.loads(row["root_founders_json"]),
            "genome": json.loads(row["genome_json"]),
            "protocol": json.loads(row["protocol_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "cost": json.loads(row["cost_json"]),
            "cycle_id": row["cycle_id"],
            "job_id": row["job_id"],
            "import_batch_id": row["import_batch_id"],
            "created_utc": row["created_utc"],
        }

    def query_experiments(
        self,
        *,
        source_version: str | None = None,
        rung: int | None = None,
        stable_only: bool = False,
        arch_id: str | None = None,
        canonical_hash: str | None = None,
        exp_ids: list[str] | None = None,
        cycle_id: str | None = None,
        include_fixtures: bool = False,
        include_sealed_holdouts: bool = False,
        include_quarantined: bool = True,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query experiments. By default strictly excludes sealed holdouts AND deterministic fixtures!"""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_sealed_holdouts:
            clauses.append("is_sealed_holdout = 0")
        if not include_fixtures:
            clauses.append("is_fixture = 0")
        if not include_quarantined:
            clauses.append("quarantined = 0")
        if source_version is not None:
            clauses.append("source_version = ?")
            params.append(str(source_version))
        if rung is not None:
            clauses.append("rung = ?")
            params.append(int(rung))
        if stable_only:
            clauses.append("stable = 1")
        if arch_id is not None:
            clauses.append("arch_id = ?")
            params.append(str(arch_id))
        if canonical_hash is not None:
            clauses.append("canonical_hash = ?")
            params.append(str(canonical_hash))
        if cycle_id is not None:
            clauses.append("cycle_id = ?")
            params.append(str(cycle_id))
        if exp_ids:
            ph = ",".join("?" for _ in exp_ids)
            clauses.append(f"exp_id IN ({ph})")
            params.extend(str(x) for x in exp_ids)
        sql = "SELECT * FROM experiments"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY row_key ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        conn = self._connect()
        try:
            return [self._row_to_exp(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def count_experiments(self, *, include_fixtures: bool = False, include_sealed: bool = False) -> dict[str, int]:
        clauses = []
        if not include_fixtures:
            clauses.append("is_fixture = 0")
        if not include_sealed:
            clauses.append("is_sealed_holdout = 0")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT source_version, rung, COUNT(*) AS n FROM experiments{where} GROUP BY source_version, rung"
            ).fetchall()
            out: dict[str, int] = {}
            total = 0
            for r in rows:
                out[f"{r['source_version']}_r{r['rung']}"] = int(r["n"])
                total += int(r["n"])
            out["total"] = total
            return out
        finally:
            conn.close()

    def record_import_reconciliation(self, batch_id: str, source_version: str, source_path: str, summary: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO import_reconciliations(batch_id, source_version, source_path, summary_json, created_utc) "
                "VALUES(?,?,?,?,?)",
                (str(batch_id), str(source_version), str(source_path), canonical_json(summary), utc_now()),
            )

    def get_import_reconciliations(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM import_reconciliations ORDER BY created_utc ASC").fetchall()
            return [
                {
                    "batch_id": r["batch_id"],
                    "source_version": r["source_version"],
                    "source_path": r["source_path"],
                    "summary": json.loads(r["summary_json"]),
                    "created_utc": r["created_utc"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Blueprints & Immutable Library Revisions (Strict Identity Protection!)
    # ------------------------------------------------------------------
    def register_blueprint(
        self,
        *,
        blueprint_id: str,
        version: int,
        canonical_hash: str,
        name: str,
        kind: str,
        status: str,
        spec: dict[str, Any],
        decision_key: str,
        reason: str = "initial_registration",
        evidence_ids: list[str] | None = None,
        is_fixture: bool = False,
        _conn: sqlite3.Connection | None = None,
    ) -> tuple[str, int, bool]:
        """Idempotently register a blueprint with strict identity collision rejection.

        - If `(blueprint_id, version)` already exists with a DIFFERENT `canonical_hash` or `is_fixture`:
          RAISES `ValueError` immediately (never silently resolves to an unrelated blueprint!).
        - If `(canonical_hash, version, is_fixture)` already exists under another name: resolves alias
          to the existing `(blueprint_id, version, False)`.
        """
        if status not in BLUEPRINT_STATUSES:
            raise ValueError(f"Invalid blueprint status '{status}'; expected one of {BLUEPRINT_STATUSES}")
        now = utc_now()
        with self.tx(_conn) as conn:
            existing_id = conn.execute(
                "SELECT blueprint_id, version, canonical_hash, is_fixture FROM blueprints WHERE blueprint_id=? AND version=?",
                (str(blueprint_id), int(version)),
            ).fetchone()
            if existing_id is not None:
                if str(existing_id["canonical_hash"]) != str(canonical_hash) or bool(existing_id["is_fixture"]) != bool(is_fixture):
                    raise ValueError(
                        f"Blueprint identity conflict for ({blueprint_id}, v{version}): "
                        f"existing canonical_hash={existing_id['canonical_hash'][:12]} (fixture={bool(existing_id['is_fixture'])}) "
                        f"!= requested {str(canonical_hash)[:12]} (fixture={bool(is_fixture)})"
                    )
                return str(existing_id["blueprint_id"]), int(existing_id["version"]), False

            existing_hash = conn.execute(
                "SELECT blueprint_id, version FROM blueprints WHERE canonical_hash=? AND version=? AND is_fixture=?",
                (str(canonical_hash), int(version), int(bool(is_fixture))),
            ).fetchone()
            if existing_hash is not None:
                return str(existing_hash["blueprint_id"]), int(existing_hash["version"]), False

            conn.execute(
                """
                INSERT INTO blueprints(
                    blueprint_id, version, canonical_hash, name, kind, status, is_fixture, spec_json, created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    str(blueprint_id), int(version), str(canonical_hash), str(name), str(kind),
                    str(status), int(bool(is_fixture)), canonical_json(spec), now, now,
                ),
            )
            snap_sha = canonical_sha256({"blueprint_id": blueprint_id, "version": version, "status": status, "spec": spec})
            conn.execute(
                """
                INSERT OR IGNORE INTO library_revisions(
                    decision_key, blueprint_id, version, from_status, to_status, reason,
                    evidence_ids_json, is_fixture, snapshot_sha256, created_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    str(decision_key), str(blueprint_id), int(version), "none", str(status), str(reason),
                    canonical_json(list(evidence_ids or [])), int(bool(is_fixture)), snap_sha, now,
                ),
            )
            return str(blueprint_id), int(version), True

    def transition_blueprint_status(
        self,
        *,
        blueprint_id: str,
        version: int,
        to_status: str,
        decision_key: str,
        reason: str,
        evidence_ids: list[str] | None = None,
        extra_spec_updates: dict[str, Any] | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently transition blueprint status and log an immutable library revision (applied at most once!)."""
        if to_status not in BLUEPRINT_STATUSES:
            raise ValueError(f"Invalid blueprint status '{to_status}'")
        now = utc_now()
        with self.tx(_conn) as conn:
            dup = conn.execute("SELECT rev_id FROM library_revisions WHERE decision_key=?", (str(decision_key),)).fetchone()
            if dup is not None:
                return False
            row = conn.execute(
                "SELECT status, is_fixture, spec_json FROM blueprints WHERE blueprint_id=? AND version=?",
                (str(blueprint_id), int(version)),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown blueprint ({blueprint_id}, v{version})")
            from_status = str(row["status"])
            spec = json.loads(row["spec_json"])
            if extra_spec_updates:
                spec.update(extra_spec_updates)
            spec["validation_status"] = to_status
            if evidence_ids:
                prev_eids = list(spec.get("evidence_ids", []))
                for eid in evidence_ids:
                    if eid not in prev_eids:
                        prev_eids.append(eid)
                spec["evidence_ids"] = prev_eids
            conn.execute(
                "UPDATE blueprints SET status=?, spec_json=?, updated_utc=? WHERE blueprint_id=? AND version=?",
                (str(to_status), canonical_json(spec), now, str(blueprint_id), int(version)),
            )
            snap_sha = canonical_sha256({"blueprint_id": blueprint_id, "version": version, "from": from_status, "to": to_status, "spec": spec})
            conn.execute(
                """
                INSERT INTO library_revisions(
                    decision_key, blueprint_id, version, from_status, to_status, reason,
                    evidence_ids_json, is_fixture, snapshot_sha256, created_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    str(decision_key), str(blueprint_id), int(version), from_status, str(to_status),
                    str(reason), canonical_json(list(evidence_ids or [])), int(row["is_fixture"]), snap_sha, now,
                ),
            )
            return True

    def list_blueprints(
        self,
        *,
        statuses: tuple[str, ...] | None = None,
        kind: str | None = None,
        include_fixtures: bool = False,
        only_fixtures: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if only_fixtures:
            clauses.append("is_fixture = 1")
        elif not include_fixtures:
            clauses.append("is_fixture = 0")
        if statuses:
            ph = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({ph})")
            params.extend(str(s) for s in statuses)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(str(kind))
        sql = "SELECT * FROM blueprints"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY blueprint_id ASC, version ASC"
        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [
                {
                    "blueprint_id": r["blueprint_id"],
                    "version": int(r["version"]),
                    "canonical_hash": r["canonical_hash"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "status": r["status"],
                    "is_fixture": bool(r["is_fixture"]),
                    "spec": json.loads(r["spec_json"]),
                    "created_utc": r["created_utc"],
                    "updated_utc": r["updated_utc"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def get_blueprint(self, blueprint_id: str, version: int = 1) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            r = conn.execute(
                "SELECT * FROM blueprints WHERE blueprint_id=? AND version=?",
                (str(blueprint_id), int(version)),
            ).fetchone()
            if r is None:
                return None
            return {
                "blueprint_id": r["blueprint_id"],
                "version": int(r["version"]),
                "canonical_hash": r["canonical_hash"],
                "name": r["name"],
                "kind": r["kind"],
                "status": r["status"],
                "is_fixture": bool(r["is_fixture"]),
                "spec": json.loads(r["spec_json"]),
                "created_utc": r["created_utc"],
                "updated_utc": r["updated_utc"],
            }
        finally:
            conn.close()

    def find_blueprint_by_hash(self, canonical_hash: str, *, include_fixtures: bool = False) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            q = "SELECT * FROM blueprints WHERE canonical_hash=?"
            if not include_fixtures:
                q += " AND is_fixture=0"
            q += " ORDER BY version DESC LIMIT 1"
            r = conn.execute(q, (str(canonical_hash),)).fetchone()
            if r is None:
                return None
            return {
                "blueprint_id": r["blueprint_id"],
                "version": int(r["version"]),
                "canonical_hash": r["canonical_hash"],
                "name": r["name"],
                "kind": r["kind"],
                "status": r["status"],
                "is_fixture": bool(r["is_fixture"]),
                "spec": json.loads(r["spec_json"]),
                "created_utc": r["created_utc"],
                "updated_utc": r["updated_utc"],
            }
        finally:
            conn.close()

    def list_library_revisions(self, *, include_fixtures: bool = False) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            q = "SELECT * FROM library_revisions"
            if not include_fixtures:
                q += " WHERE is_fixture = 0"
            q += " ORDER BY rev_id ASC"
            return [
                {
                    "rev_id": int(r["rev_id"]),
                    "decision_key": r["decision_key"],
                    "blueprint_id": r["blueprint_id"],
                    "version": int(r["version"]),
                    "from_status": r["from_status"],
                    "to_status": r["to_status"],
                    "reason": r["reason"],
                    "evidence_ids": json.loads(r["evidence_ids_json"]),
                    "is_fixture": bool(r["is_fixture"]),
                    "snapshot_sha256": r["snapshot_sha256"],
                    "created_utc": r["created_utc"],
                }
                for r in conn.execute(q).fetchall()
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Research Cycles & Hypothesis Memory (Idempotent & Nonterminal-First!)
    # ------------------------------------------------------------------
    def create_or_get_cycle(
        self,
        *,
        cycle_id: str,
        idempotency_key: str,
        cycle_index: int,
        model_id: str,
        prompt_version: str,
        evidence_snapshot: dict[str, Any],
        _conn: sqlite3.Connection | None = None,
    ) -> tuple[dict[str, Any], bool]:
        now = utc_now()
        snap_sha = canonical_sha256(evidence_snapshot)
        with self.tx(_conn) as conn:
            row = conn.execute(
                "SELECT * FROM research_cycles WHERE idempotency_key=? OR cycle_id=?",
                (str(idempotency_key), str(cycle_id)),
            ).fetchone()
            if row is not None:
                return self._row_to_cycle(row), False
            conn.execute(
                """
                INSERT INTO research_cycles(
                    cycle_id, idempotency_key, journal_mode, cycle_index, status,
                    model_id, prompt_version, evidence_snapshot_sha256, evidence_snapshot_json,
                    created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    str(cycle_id), str(idempotency_key), self.journal_mode, int(cycle_index), "queued",
                    str(model_id), str(prompt_version), snap_sha, canonical_json(evidence_snapshot), now, now,
                ),
            )
            row = conn.execute("SELECT * FROM research_cycles WHERE cycle_id=?", (str(cycle_id),)).fetchone()
            return self._row_to_cycle(row), True

    def update_cycle(self, cycle_id: str, *, _conn: sqlite3.Connection | None = None, **fields: Any) -> None:
        json_cols = {
            "proposal": "proposal_json",
            "critique": "critique_json",
            "validation": "validation_json",
            "trial_contract": "trial_contract_json",
            "outcome": "outcome_json",
            "decision": "decision_json",
            "token_cost": "token_cost_json",
        }
        sets: list[str] = ["updated_utc = ?"]
        params: list[Any] = [utc_now()]
        for k, v in fields.items():
            if k in json_cols:
                sets.append(f"{json_cols[k]} = ?")
                params.append(canonical_json(v))
            elif k in ("status", "model_id", "prompt_version"):
                sets.append(f"{k} = ?")
                params.append(str(v))
            else:
                raise ValueError(f"Unsupported cycle field '{k}'")
        params.append(str(cycle_id))
        with self.tx(_conn) as conn:
            conn.execute(f"UPDATE research_cycles SET {', '.join(sets)} WHERE cycle_id=?", params)

    def _row_to_cycle(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "cycle_id": r["cycle_id"],
            "idempotency_key": r["idempotency_key"],
            "journal_mode": r["journal_mode"],
            "cycle_index": int(r["cycle_index"]),
            "status": r["status"],
            "model_id": r["model_id"],
            "prompt_version": r["prompt_version"],
            "evidence_snapshot_sha256": r["evidence_snapshot_sha256"],
            "evidence_snapshot": json.loads(r["evidence_snapshot_json"]),
            "proposal": json.loads(r["proposal_json"]),
            "critique": json.loads(r["critique_json"]),
            "validation": json.loads(r["validation_json"]),
            "trial_contract": json.loads(r["trial_contract_json"]),
            "outcome": json.loads(r["outcome_json"]),
            "decision": json.loads(r["decision_json"]),
            "token_cost": json.loads(r["token_cost_json"]),
            "created_utc": r["created_utc"],
            "updated_utc": r["updated_utc"],
        }

    def get_cycle(self, cycle_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            r = conn.execute("SELECT * FROM research_cycles WHERE cycle_id=?", (str(cycle_id),)).fetchone()
            return self._row_to_cycle(r) if r is not None else None
        finally:
            conn.close()

    def list_cycles(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM research_cycles ORDER BY cycle_index ASC, created_utc ASC").fetchall()
            return [self._row_to_cycle(r) for r in rows]
        finally:
            conn.close()

    def list_nonterminal_cycles(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM research_cycles WHERE status NOT IN ('completed', 'rejected') ORDER BY cycle_index ASC, created_utc ASC"
            ).fetchall()
            return [self._row_to_cycle(r) for r in rows]
        finally:
            conn.close()

    def next_cycle_index(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COALESCE(MAX(cycle_index), 0) AS mx FROM research_cycles").fetchone()
            return int(row["mx"]) + 1
        finally:
            conn.close()

    def get_hypothesis(self, hypothesis_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            r = conn.execute("SELECT * FROM hypotheses WHERE hypothesis_id=?", (str(hypothesis_id),)).fetchone()
            if r is None:
                return None
            return {
                "hypothesis_id": r["hypothesis_id"],
                "cycle_id": r["cycle_id"],
                "canonical_blueprint_hash": r["canonical_blueprint_hash"],
                "title": r["title"],
                "status": r["status"],
                "prediction": json.loads(r["prediction_json"]),
                "outcome": json.loads(r["outcome_json"]),
                "reopen_count": int(r["reopen_count"]),
                "is_fixture": bool(r["is_fixture"]),
                "created_utc": r["created_utc"],
                "updated_utc": r["updated_utc"],
            }
        finally:
            conn.close()

    def upsert_hypothesis(
        self,
        *,
        hypothesis_id: str,
        cycle_id: str,
        canonical_blueprint_hash: str,
        title: str,
        status: str,
        prediction: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
        is_fixture: bool = False,
        reopen: bool = False,
        _conn: sqlite3.Connection | None = None,
    ) -> None:
        now = utc_now()
        with self.tx(_conn) as conn:
            old = conn.execute(
                "SELECT reopen_count, prediction_json FROM hypotheses WHERE hypothesis_id=?",
                (str(hypothesis_id),),
            ).fetchone()
            if old is None:
                conn.execute(
                    """
                    INSERT INTO hypotheses(
                        hypothesis_id, cycle_id, canonical_blueprint_hash, title, status,
                        prediction_json, outcome_json, reopen_count, is_fixture, created_utc, updated_utc
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        str(hypothesis_id), str(cycle_id), str(canonical_blueprint_hash), str(title),
                        str(status), canonical_json(prediction or {}), canonical_json(outcome or {}),
                        0, int(bool(is_fixture)), now, now,
                    ),
                )
            else:
                rc = int(old["reopen_count"]) + (1 if reopen else 0)
                eff_pred = canonical_json(prediction) if prediction is not None else old["prediction_json"]
                conn.execute(
                    "UPDATE hypotheses SET status=?, prediction_json=?, outcome_json=?, reopen_count=?, updated_utc=? WHERE hypothesis_id=?",
                    (str(status), eff_pred, canonical_json(outcome or {}), rc, now, str(hypothesis_id)),
                )

    def list_hypotheses(self, *, include_fixtures: bool = False) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            q = "SELECT * FROM hypotheses"
            if not include_fixtures:
                q += " WHERE is_fixture = 0"
            q += " ORDER BY created_utc ASC"
            return [
                {
                    "hypothesis_id": r["hypothesis_id"],
                    "cycle_id": r["cycle_id"],
                    "canonical_blueprint_hash": r["canonical_blueprint_hash"],
                    "title": r["title"],
                    "status": r["status"],
                    "prediction": json.loads(r["prediction_json"]),
                    "outcome": json.loads(r["outcome_json"]),
                    "reopen_count": int(r["reopen_count"]),
                    "is_fixture": bool(r["is_fixture"]),
                    "created_utc": r["created_utc"],
                    "updated_utc": r["updated_utc"],
                }
                for r in conn.execute(q).fetchall()
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Idempotent Per-Attempt Budget Ledger (Atomic Batch + Rolling Window!)
    # ------------------------------------------------------------------
    def _bucket_committed_in_window(
        self,
        conn: sqlite3.Connection,
        bucket: str | None = None,
        since_epoch: float = 0.0,
    ) -> float:
        """Compute active committed lane-seconds under unified rolling-window rules:
          - Unsettled reservations (`settled = 0`) ALWAYS count until settled or released!
          - Settled charges (`settled = 1`) are attributed to `settled_epoch` (falling back to
            `created_epoch` for legacy rows) so work executed inside the window NEVER escapes!
        """
        clauses = ["(settled = 0 OR (CASE WHEN settled_epoch > 0 THEN settled_epoch ELSE created_epoch END) >= ?)"]
        params: list[Any] = [float(since_epoch)]
        if bucket is not None:
            clauses.append("bucket = ?")
            params.append(str(bucket))
        row = conn.execute(
            f"SELECT COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE reserved_gpu_s END), 0.0) AS used "
            f"FROM budget_ledger WHERE {' AND '.join(clauses)}",
            params,
        ).fetchone()
        return float(row["used"])

    def _check_budget_caps(
        self,
        conn: sqlite3.Connection,
        *,
        bucket: str,
        additional_gpu_s: float,
        budget_policy: BudgetPolicy,
        now_epoch: float,
    ) -> tuple[bool, str]:
        """Verify all rolling budget caps (total, AI cap, exploration floor, and reserved AI review room)."""
        if budget_policy.allow_unbounded_budget:
            return True, ""
        since_ep = (
            max(0.0, float(now_epoch) - float(budget_policy.budget_window_seconds))
            if budget_policy.budget_window_seconds > 0
            else 0.0
        )
        add = float(additional_gpu_s)
        used_all = self._bucket_committed_in_window(conn, bucket=None, since_epoch=since_ep)
        if used_all + add > float(budget_policy.total_search_gpu_seconds) + 1e-9:
            return False, (
                f"Aggregate search budget exhausted: used={used_all:.2f}s + requested={add:.2f}s > "
                f"window_total={budget_policy.total_search_gpu_seconds:.2f}s"
            )
        if str(bucket) == "ai_trial":
            used_ai = self._bucket_committed_in_window(conn, bucket="ai_trial", since_epoch=since_ep)
            if used_ai + add > budget_policy.ai_trial_cap_gpu_seconds + 1e-9:
                return False, (
                    f"AI trial budget cap exceeded: used={used_ai:.2f}s + requested={add:.2f}s > "
                    f"cap={budget_policy.ai_trial_cap_gpu_seconds:.2f}s"
                )
        else:
            if budget_policy.reserve_ai_review_room:
                used_ai = self._bucket_committed_in_window(conn, bucket="ai_trial", since_epoch=since_ep)
                used_non_ai = used_all - used_ai
                if used_non_ai + add > budget_policy.non_ai_search_cap_gpu_seconds + 1e-9:
                    return False, (
                        f"AI review room ({budget_policy.max_ai_trial_gpu_frac:.0%}) protected: "
                        f"non-AI used={used_non_ai:.2f}s + requested={add:.2f}s > "
                        f"allowed={budget_policy.non_ai_search_cap_gpu_seconds:.2f}s"
                    )
        if str(bucket) != "exploration":
            used_exp = self._bucket_committed_in_window(conn, bucket="exploration", since_epoch=since_ep)
            used_non_exp = used_all - used_exp
            if used_non_exp + add > budget_policy.non_exploration_cap_gpu_seconds + 1e-9:
                return False, (
                    f"Independent exploration floor (>= {budget_policy.min_exploration_gpu_frac:.0%}) protected: "
                    f"non-exploration used={used_non_exp:.2f}s + requested={add:.2f}s > "
                    f"allowed={budget_policy.non_exploration_cap_gpu_seconds:.2f}s"
                )
        if budget_policy.reserve_ai_review_room and str(bucket) not in ("exploration", "ai_trial"):
            used_exp = self._bucket_committed_in_window(conn, bucket="exploration", since_epoch=since_ep)
            used_ai = self._bucket_committed_in_window(conn, bucket="ai_trial", since_epoch=since_ep)
            used_other = used_all - used_exp - used_ai
            other_cap = float(
                budget_policy.total_search_gpu_seconds
                * max(0.0, 1.0 - budget_policy.min_exploration_gpu_frac - budget_policy.max_ai_trial_gpu_frac)
            )
            if used_other + add > other_cap + 1e-9:
                return False, (
                    f"Protected exploration ({budget_policy.min_exploration_gpu_frac:.0%}) + AI room "
                    f"({budget_policy.max_ai_trial_gpu_frac:.0%}) cap: other search used={used_other:.2f}s + "
                    f"requested={add:.2f}s > allowed={other_cap:.2f}s"
                )
        return True, ""

    def _load_active_budget_policy(self, conn: sqlite3.Connection) -> BudgetPolicy | None:
        raw = self.get_kv("active_budget_policy", None, _conn=conn)
        if isinstance(raw, dict) and raw:
            try:
                return BudgetPolicy.from_dict(raw)
            except Exception:
                return None
        return None

    def reserve_budget(
        self,
        *,
        charge_key: str,
        bucket: str,
        reserved_gpu_s: float,
        cycle_id: str = "",
        job_id: str = "",
        note: str = "",
        cap_gpu_s: float | None = None,
        budget_policy: BudgetPolicy | None = None,
        now_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently reserve GPU-seconds. Enforces bucket cap, rolling window, aggregate limit, exploration floor, and AI room."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        now = utc_now()
        with self.tx(_conn) as conn:
            existing = conn.execute("SELECT charge_key FROM budget_ledger WHERE charge_key=?", (str(charge_key),)).fetchone()
            if existing is not None:
                return False
            if budget_policy is not None:
                self.set_kv("active_budget_policy", budget_policy.to_dict(), _conn=conn)
            since_ep = (
                max(0.0, t_now - float(budget_policy.budget_window_seconds))
                if (budget_policy is not None and budget_policy.budget_window_seconds > 0)
                else 0.0
            )
            if cap_gpu_s is not None:
                used_b = self._bucket_committed_in_window(conn, bucket=str(bucket), since_epoch=since_ep)
                if used_b + float(reserved_gpu_s) > float(cap_gpu_s) + 1e-9:
                    raise RuntimeError(
                        f"Budget exhausted for bucket '{bucket}': used={used_b:.2f}s + requested={reserved_gpu_s:.2f}s > cap={cap_gpu_s:.2f}s"
                    )
            if budget_policy is not None:
                ok_cap, reason_cap = self._check_budget_caps(
                    conn, bucket=str(bucket), additional_gpu_s=float(reserved_gpu_s),
                    budget_policy=budget_policy, now_epoch=t_now,
                )
                if not ok_cap:
                    raise RuntimeError(reason_cap)

            conn.execute(
                """
                INSERT INTO budget_ledger(
                    charge_key, bucket, cycle_id, job_id, reserved_gpu_s, actual_gpu_s, settled, note, created_epoch, created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,0,?,?,?,?)
                """,
                (str(charge_key), str(bucket), str(cycle_id), str(job_id), float(reserved_gpu_s), 0.0, str(note), t_now, now, now),
            )
            return True

    def reserve_budget_batch(
        self,
        charges: list[dict[str, Any]],
        *,
        budget_policy: BudgetPolicy,
        now_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> int:
        """Atomically reserve an entire batch of jobs in ONE transaction (all-or-nothing!)."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        inserted = 0
        with self.tx(_conn) as conn:
            for ch in charges:
                ok = self.reserve_budget(
                    charge_key=str(ch["charge_key"]),
                    bucket=str(ch["bucket"]),
                    reserved_gpu_s=float(ch["reserved_gpu_s"]),
                    cycle_id=str(ch.get("cycle_id", "")),
                    job_id=str(ch.get("job_id", "")),
                    note=str(ch.get("note", "")),
                    budget_policy=budget_policy,
                    now_epoch=t_now,
                    _conn=conn,
                )
                inserted += int(ok)
        return inserted

    def _compute_lost_lease_gpu_seconds(
        self,
        *,
        started_epoch: float,
        last_heartbeat_epoch: float,
        lease_expires_epoch: float,
        estimated_gpu_s: float,
        now_epoch: float,
    ) -> float:
        """Compute conservative lost-work exposure strictly bounded by the last valid lease!

        Never bills crash downtime past `lease_expires_epoch`: restarting 2 hours vs 12 hours after
        the same lease expiry produces the EXACT SAME charge (`lease_expires_epoch - started_epoch`),
        while explicit dead-worker recovery before expiry bounds by `min(now_epoch, lease_expires_epoch)`.
        """
        st_ep = float(started_epoch or 0.0)
        hb_ep = max(st_ep, float(last_heartbeat_epoch or 0.0))
        exp_ep = float(lease_expires_epoch or 0.0)
        t_now = float(now_epoch)
        if st_ep <= 0.0:
            return round(max(0.0, float(estimated_gpu_s or 0.0)), 4)
        valid_end = min(t_now, exp_ep) if exp_ep > 0.0 else t_now
        # Ensure at least observed heartbeat span (never exceeds valid_end if clock monotonic)
        effective_end = max(valid_end, min(hb_ep, exp_ep if exp_ep > 0.0 else hb_ep))
        return round(max(0.0, effective_end - st_ep), 4)

    def record_attempt_charge(
        self,
        *,
        charge_key: str,
        bucket: str,
        actual_gpu_s: float,
        cycle_id: str = "",
        job_id: str = "",
        note: str = "",
        charge_kind: str = "measured",
        now_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently record settled GPU-seconds spent on a failed/retried/unreserved attempt."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        now = utc_now()
        ck = str(charge_kind if charge_kind in ("measured", "estimated_lost") else "measured")
        with self.tx(_conn) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO budget_ledger(
                    charge_key, bucket, cycle_id, job_id, reserved_gpu_s, actual_gpu_s, settled, charge_kind, note,
                    created_epoch, settled_epoch, created_utc, updated_utc
                ) VALUES (?,?,?,?,0.0,?,1,?,?,?,?,?,?)
                """,
                (str(charge_key), str(bucket), str(cycle_id), str(job_id), float(max(0.0, actual_gpu_s)), ck, str(note), t_now, t_now, now, now),
            )
            return cur.rowcount > 0

    def settle_budget(
        self,
        charge_key: str,
        actual_gpu_s: float,
        *,
        charge_kind: str = "measured",
        now_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently settle a budget charge once, attributing settled work to execution/settlement epoch!"""
        ck = str(charge_kind if charge_kind in ("measured", "estimated_lost") else "measured")
        t_now = time.time() if now_epoch is None else float(now_epoch)
        with self.tx(_conn) as conn:
            row = conn.execute("SELECT settled FROM budget_ledger WHERE charge_key=?", (str(charge_key),)).fetchone()
            if row is None or int(row["settled"]) == 1:
                return False
            conn.execute(
                "UPDATE budget_ledger SET actual_gpu_s=?, settled=1, charge_kind=?, settled_epoch=?, updated_utc=? WHERE charge_key=?",
                (float(max(0.0, actual_gpu_s)), ck, t_now, utc_now(), str(charge_key)),
            )
            return True

    def budget_summary(self, *, window_seconds: float | None = None, now_epoch: float | None = None) -> dict[str, dict[str, float]]:
        """Summarize budget ledger using the EXACT same rolling-window rules as cap enforcement!"""
        conn = self._connect()
        try:
            where = ""
            params: list[Any] = []
            if window_seconds is not None and window_seconds > 0:
                t_now = time.time() if now_epoch is None else float(now_epoch)
                where = " WHERE (settled = 0 OR (CASE WHEN settled_epoch > 0 THEN settled_epoch ELSE created_epoch END) >= ?)"
                params.append(max(0.0, t_now - float(window_seconds)))
            rows = conn.execute(
                f"""
                SELECT bucket,
                       COUNT(*) AS n_charges,
                       COALESCE(SUM(reserved_gpu_s), 0.0) AS total_reserved_s,
                       COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE 0.0 END), 0.0) AS total_actual_s,
                       COALESCE(SUM(CASE WHEN settled=1 AND charge_kind='measured' THEN actual_gpu_s ELSE 0.0 END), 0.0) AS measured_s,
                       COALESCE(SUM(CASE WHEN settled=1 AND charge_kind='estimated_lost' THEN actual_gpu_s ELSE 0.0 END), 0.0) AS est_lost_s,
                       COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE reserved_gpu_s END), 0.0) AS committed_s
                FROM budget_ledger{where} GROUP BY bucket
                """,
                params,
            ).fetchall()
            return {
                str(r["bucket"]): {
                    "n_charges": int(r["n_charges"]),
                    "reserved_gpu_s": round(float(r["total_reserved_s"]), 4),
                    "actual_gpu_s": round(float(r["total_actual_s"]), 4),
                    "measured_gpu_s": round(float(r["measured_s"]), 4),
                    "estimated_lost_gpu_s": round(float(r["est_lost_s"]), 4),
                    "committed_gpu_s": round(float(r["committed_s"]), 4),
                }
                for r in rows
            }
        finally:
            conn.close()

    def physical_gpu_seconds_summary(self, *, concurrency_fallback: int = 1) -> dict[str, float]:
        """Estimate physical GPU-seconds from union of overlapping active job intervals per physical GPU slot.

        Distinguishes worker-lane-seconds (sum of individual job durations across concurrent lanes) from
        physical GPU-seconds (union of busy wall time per physical GPU slot).
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT physical_gpu_slot, started_epoch, finished_epoch, actual_gpu_s "
                "FROM jobs WHERE status IN ('completed', 'failed') AND actual_gpu_s > 0"
            ).fetchall()
        finally:
            conn.close()
        lane_s = sum(float(r["actual_gpu_s"]) for r in rows)
        by_slot: dict[int, list[tuple[float, float]]] = {}
        for r in rows:
            s0, s1 = float(r["started_epoch"]), float(r["finished_epoch"])
            if s0 > 0.0 and s1 > s0:
                by_slot.setdefault(int(r["physical_gpu_slot"]), []).append((s0, s1))
        phys_wall_s = 0.0
        for ivs in by_slot.values():
            ivs.sort()
            cur_s, cur_e = ivs[0]
            for a, b in ivs[1:]:
                if a <= cur_e:
                    cur_e = max(cur_e, b)
                else:
                    phys_wall_s += cur_e - cur_s
                    cur_s, cur_e = a, b
            phys_wall_s += cur_e - cur_s
        eff_phys = phys_wall_s if phys_wall_s > 0.0 else (lane_s / max(1, int(concurrency_fallback)))
        return {
            "worker_lane_seconds": round(lane_s, 4),
            "physical_gpu_wall_seconds": round(phys_wall_s, 4),
            "estimated_physical_gpu_seconds": round(eff_phys, 4),
        }

    def budget_window_status(
        self,
        budget_policy: BudgetPolicy,
        *,
        now_epoch: float | None = None,
        concurrency_per_gpu: int = 1,
    ) -> dict[str, Any]:
        """Report remaining lane-second budgets, physical GPU-seconds, and when rolling budget refreshes."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        bsum = self.budget_summary(window_seconds=budget_policy.budget_window_seconds, now_epoch=t_now)
        used_all = sum(float(v["committed_gpu_s"]) for v in bsum.values())
        used_ai = float(bsum.get("ai_trial", {}).get("committed_gpu_s", 0.0))
        used_exp = float(bsum.get("exploration", {}).get("committed_gpu_s", 0.0))
        used_non_ai = used_all - used_ai
        phys = self.physical_gpu_seconds_summary(concurrency_fallback=concurrency_per_gpu)

        next_avail_s = 0.0
        if not budget_policy.allow_unbounded_budget and budget_policy.budget_window_seconds > 0:
            since_ep = max(0.0, t_now - float(budget_policy.budget_window_seconds))
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT MIN(CASE WHEN settled_epoch > 0 THEN settled_epoch ELSE created_epoch END) AS oldest "
                    "FROM budget_ledger WHERE settled = 1 AND actual_gpu_s > 0 AND "
                    "(CASE WHEN settled_epoch > 0 THEN settled_epoch ELSE created_epoch END) >= ?",
                    (since_ep,),
                ).fetchone()
            finally:
                conn.close()
            if row is not None and row["oldest"] is not None:
                next_avail_s = max(0.0, (float(row["oldest"]) + float(budget_policy.budget_window_seconds)) - t_now)

        return {
            "budget_unit": budget_policy.budget_unit,
            "window_seconds": float(budget_policy.budget_window_seconds),
            "total_cap_lane_seconds": float(budget_policy.total_search_gpu_seconds),
            "committed_lane_seconds": round(used_all, 4),
            "remaining_total_lane_seconds": round(max(0.0, budget_policy.total_search_gpu_seconds - used_all), 4),
            "ai_cap_lane_seconds": round(budget_policy.ai_trial_cap_gpu_seconds, 4),
            "ai_committed_lane_seconds": round(used_ai, 4),
            "ai_remaining_lane_seconds": round(max(0.0, budget_policy.ai_trial_cap_gpu_seconds - used_ai), 4),
            "non_ai_cap_lane_seconds": round(budget_policy.non_ai_search_cap_gpu_seconds, 4),
            "non_ai_committed_lane_seconds": round(used_non_ai, 4),
            "exploration_committed_lane_seconds": round(used_exp, 4),
            "reserve_ai_review_room": bool(budget_policy.reserve_ai_review_room),
            "next_budget_available_in_seconds": round(next_avail_s, 2),
            "physical_gpu_accounting": phys,
        }

    # ------------------------------------------------------------------
    # Persistent Asynchronous Job Queue (Fenced Leases, Heartbeat, Dedup!)
    # ------------------------------------------------------------------
    def has_eval_signature(self, eval_contract_sha256: str, *, include_failed: bool = False) -> bool:
        """Check whether an executable graph + evaluation contract already exists in the queue."""
        if not eval_contract_sha256:
            return False
        statuses = "('pending', 'leased', 'completed', 'failed')" if include_failed else "('pending', 'leased', 'completed')"
        conn = self._connect()
        try:
            r = conn.execute(
                f"SELECT 1 FROM jobs WHERE eval_contract_sha256=? AND status IN {statuses} LIMIT 1",
                (str(eval_contract_sha256),),
            ).fetchone()
            return r is not None
        finally:
            conn.close()

    def count_runnable_jobs(self, *, kinds: tuple[str, ...] | None = None, now_epoch: float | None = None) -> int:
        """Count pending jobs (or expired leased jobs eligible for reclamation) matching `kinds`."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        where = ["((status = 'pending' AND attempts < max_attempts) OR (status = 'leased' AND lease_expires_epoch < ?))"]
        params: list[Any] = [t_now]
        if kinds:
            ph = ",".join("?" for _ in kinds)
            where.append(f"kind IN ({ph})")
            params.extend(str(k) for k in kinds)
        conn = self._connect()
        try:
            r = conn.execute(f"SELECT COUNT(*) AS n FROM jobs WHERE {' AND '.join(where)}", params).fetchone()
            return int(r["n"]) if r is not None else 0
        finally:
            conn.close()

    def reclaim_worker_leases(
        self,
        worker_id: str,
        error_text: str,
        *,
        now_epoch: float | None = None,
    ) -> list[str]:
        """Immediately reclaim active leases of a confirmed dead/killed/timed-out worker.

        Applies the exact same lease-bounded lost-work rule (`_compute_lost_lease_gpu_seconds`)
        as expired lease reclamation (never billing crash downtime past `lease_expires_epoch`!).
        """
        t_now = time.time() if now_epoch is None else float(now_epoch)
        reclaimed: list[str] = []
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT job_id, attempt_id, started_epoch, last_heartbeat_epoch, lease_expires_epoch, estimated_gpu_s "
                "FROM jobs WHERE status='leased' AND worker_id=?",
                (str(worker_id),),
            ).fetchall()
        finally:
            conn.close()
        for r in rows:
            lost_s = self._compute_lost_lease_gpu_seconds(
                started_epoch=float(r["started_epoch"]),
                last_heartbeat_epoch=float(r["last_heartbeat_epoch"]),
                lease_expires_epoch=float(r["lease_expires_epoch"]),
                estimated_gpu_s=float(r["estimated_gpu_s"]),
                now_epoch=t_now,
            )
            charge_ep = min(t_now, float(r["lease_expires_epoch"])) if float(r["lease_expires_epoch"]) > 0.0 else t_now
            if self.fail_job(
                str(r["job_id"]),
                str(worker_id),
                str(error_text),
                actual_gpu_s=lost_s,
                charge_kind="estimated_lost",
                attempt_id=str(r["attempt_id"]),
                now_epoch=t_now,
                charge_epoch=charge_ep,
            ):
                reclaimed.append(str(r["job_id"]))
        return reclaimed

    def fence_dead_worker(self, worker_id: str, reason: str = "confirmed_dead_worker", *, now_epoch: float | None = None) -> list[str]:
        """Explicit operator/supervisor fencing of a confirmed dead worker."""
        return self.reclaim_worker_leases(worker_id, reason, now_epoch=now_epoch)

    def reclaim_all_leased_orphans(
        self,
        reason: str = "operator_resume_reclaim_orphans",
        *,
        now_epoch: float | None = None,
    ) -> list[str]:
        """Reclaim all currently leased jobs across dead/orphaned workers when no live run is active."""
        conn = self._connect()
        try:
            wids = [
                str(r[0])
                for r in conn.execute("SELECT DISTINCT worker_id FROM jobs WHERE status='leased' AND worker_id != ''").fetchall()
            ]
        finally:
            conn.close()
        reclaimed: list[str] = []
        for wid in wids:
            reclaimed.extend(self.reclaim_worker_leases(wid, reason, now_epoch=now_epoch))
        return reclaimed

    def enqueue_job(
        self,
        *,
        job_id: str,
        kind: str,
        payload: dict[str, Any],
        bucket: str = "exploration",
        cycle_id: str = "",
        batch_id: str = "",
        priority: int = 100,
        max_attempts: int = 3,
        estimated_gpu_s: float = 0.0,
        eval_contract_sha256: str = "",
        allow_duplicate_eval: bool = False,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently enqueue a job by `job_id` (and optionally deduplicate by `eval_contract_sha256`)."""
        now = utc_now()
        m_sha = canonical_sha256(payload)
        with self.tx(_conn) as conn:
            if eval_contract_sha256 and not allow_duplicate_eval:
                dup_ev = conn.execute(
                    "SELECT job_id FROM jobs WHERE eval_contract_sha256=? AND status IN ('pending', 'leased', 'completed') LIMIT 1",
                    (str(eval_contract_sha256),),
                ).fetchone()
                if dup_ev is not None:
                    return False
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO jobs(
                    job_id, cycle_id, batch_id, bucket, kind, priority, status,
                    payload_json, manifest_sha256, eval_contract_sha256, max_attempts, estimated_gpu_s, created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?,?)
                """,
                (
                    str(job_id), str(cycle_id), str(batch_id), str(bucket), str(kind),
                    int(priority), canonical_json(payload), m_sha, str(eval_contract_sha256),
                    int(max_attempts), float(estimated_gpu_s), now, now,
                ),
            )
            return cur.rowcount > 0

    def lease_next_job(
        self,
        worker_id: str,
        *,
        lease_ttl_seconds: float = 1800.0,
        kinds: tuple[str, ...] | None = None,
        now_epoch: float | None = None,
        device_assigned: str = "",
        physical_gpu_slot: int = -1,
    ) -> dict[str, Any] | None:
        """Atomically reclaim expired leases and lease the highest-priority compatible pending job with a unique attempt_id."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        now_s = utc_now()
        with self.tx() as conn:
            if json.loads(conn.execute("SELECT value_json FROM kv_state WHERE key='paused'").fetchone()["value_json"]):
                return None
            if json.loads(conn.execute("SELECT value_json FROM kv_state WHERE key='drain_requested'").fetchone()["value_json"]):
                return None

            # Reclaim expired leases from dead workers and clear their attempt fencing tokens!
            # Charge ONLY lease-bounded conservative lost exposure (NEVER post-expiry crash downtime!).
            expired_rows = conn.execute(
                "SELECT job_id, bucket, cycle_id, attempts, max_attempts, estimated_gpu_s, "
                "       started_epoch, last_heartbeat_epoch, lease_expires_epoch "
                "FROM jobs WHERE status = 'leased' AND lease_expires_epoch < ?",
                (t_now,),
            ).fetchall()
            for er in expired_rows:
                lost_s = self._compute_lost_lease_gpu_seconds(
                    started_epoch=float(er["started_epoch"]),
                    last_heartbeat_epoch=float(er["last_heartbeat_epoch"]),
                    lease_expires_epoch=float(er["lease_expires_epoch"]),
                    estimated_gpu_s=float(er["estimated_gpu_s"]),
                    now_epoch=t_now,
                )
                charge_ep = min(t_now, float(er["lease_expires_epoch"])) if float(er["lease_expires_epoch"]) > 0.0 else t_now
                if lost_s > 0.0:
                    self.record_attempt_charge(
                        charge_key=f"attempt:{er['job_id']}:a{int(er['attempts'])}",
                        bucket=str(er["bucket"]),
                        actual_gpu_s=lost_s,
                        cycle_id=str(er["cycle_id"]),
                        job_id=str(er["job_id"]),
                        note="reclaimed_expired_lease",
                        charge_kind="estimated_lost",
                        now_epoch=charge_ep,
                        _conn=conn,
                    )
                next_st = "failed" if int(er["attempts"]) >= int(er["max_attempts"]) else "pending"
                err_txt = "lease_expired_max_attempts" if next_st == "failed" else "lease_reclaimed"
                if next_st == "pending":
                    act_pol = self._load_active_budget_policy(conn)
                    if act_pol is not None:
                        ok_r, r_err = self._check_budget_caps(
                            conn, bucket=str(er["bucket"]), additional_gpu_s=0.0,
                            budget_policy=act_pol, now_epoch=t_now,
                        )
                        if not ok_r:
                            next_st = "failed"
                            err_txt = f"retry_budget_cap_exceeded:{r_err}"
                conn.execute(
                    """
                    UPDATE jobs SET status=?, error_text=?, worker_id='', attempt_id='',
                                    lease_expires_epoch=0.0, updated_utc=?
                    WHERE job_id=?
                    """,
                    (next_st, err_txt, now_s, er["job_id"]),
                )
                if next_st == "failed":
                    # Permanently failed: zero out pending reservation so only actual attempt charges remain!
                    self.settle_budget(f"job:{er['job_id']}", 0.0, now_epoch=t_now, _conn=conn)

            where = ["status = 'pending'", "attempts < max_attempts"]
            params: list[Any] = []
            if kinds:
                ph = ",".join("?" for _ in kinds)
                where.append(f"kind IN ({ph})")
                params.extend(str(k) for k in kinds)
            act_pol = self._load_active_budget_policy(conn)
            cand_rows = conn.execute(
                f"SELECT * FROM jobs WHERE {' AND '.join(where)} ORDER BY priority ASC, created_utc ASC, job_id ASC",
                params,
            ).fetchall()
            row = None
            since_ep = (
                max(0.0, t_now - float(act_pol.budget_window_seconds))
                if (act_pol is not None and act_pol.budget_window_seconds > 0)
                else 0.0
            )
            for cand_r in cand_rows:
                # Re-check budget caps before admitting ANY retry attempt OR any aged pending reservation!
                if act_pol is not None:
                    need_recheck = int(cand_r["attempts"]) >= 1
                    if not need_recheck and since_ep > 0.0:
                        res_row = conn.execute(
                            "SELECT settled, created_epoch FROM budget_ledger WHERE charge_key=?",
                            (f"job:{cand_r['job_id']}",),
                        ).fetchone()
                        if res_row is not None and int(res_row["settled"]) == 0 and float(res_row["created_epoch"]) < since_ep:
                            need_recheck = True
                    if need_recheck:
                        ok_r, r_err = self._check_budget_caps(
                            conn, bucket=str(cand_r["bucket"]), additional_gpu_s=0.0,
                            budget_policy=act_pol, now_epoch=t_now,
                        )
                        if not ok_r:
                            tag = "retry_budget_cap_exceeded" if int(cand_r["attempts"]) >= 1 else "aged_reservation_budget_cap_exceeded"
                            conn.execute(
                                "UPDATE jobs SET status='failed', error_text=?, finished_epoch=?, updated_utc=? WHERE job_id=?",
                                (f"{tag}:{r_err}"[:1000], t_now, now_s, cand_r["job_id"]),
                            )
                            self.settle_budget(f"job:{cand_r['job_id']}", 0.0, now_epoch=t_now, _conn=conn)
                            continue
                row = cand_r
                break
            if row is None:
                return None

            # Verify manifest integrity before leasing!
            saved_pl = json.loads(row["payload_json"])
            if canonical_sha256(saved_pl) != str(row["manifest_sha256"]):
                conn.execute(
                    "UPDATE jobs SET status='failed', error_text='manifest_sha256_mismatch', updated_utc=? WHERE job_id=?",
                    (now_s, row["job_id"]),
                )
                return None

            next_att = int(row["attempts"]) + 1
            att_id = f"{worker_id}:a{next_att}:{uuid.uuid4().hex[:10]}"
            exp_t = t_now + float(lease_ttl_seconds)
            conn.execute(
                """
                UPDATE jobs SET status='leased', worker_id=?, attempt_id=?, device_assigned=?, physical_gpu_slot=?,
                                started_epoch=?, last_heartbeat_epoch=?, lease_expires_epoch=?, attempts=?, updated_utc=?
                WHERE job_id=?
                """,
                (str(worker_id), att_id, str(device_assigned), int(physical_gpu_slot), t_now, t_now, exp_t, next_att, now_s, row["job_id"]),
            )
            row2 = conn.execute("SELECT * FROM jobs WHERE job_id=?", (row["job_id"],)).fetchone()
            return self._row_to_job(row2)

    def renew_lease(
        self,
        job_id: str,
        worker_id: str,
        lease_ttl_seconds: float = 1800.0,
        *,
        attempt_id: str | None = None,
        now_epoch: float | None = None,
    ) -> bool:
        t_now = time.time() if now_epoch is None else float(now_epoch)
        with self.tx() as conn:
            if attempt_id is not None:
                cur = conn.execute(
                    "UPDATE jobs SET last_heartbeat_epoch=?, lease_expires_epoch=?, updated_utc=? WHERE job_id=? AND worker_id=? AND attempt_id=? AND status='leased'",
                    (t_now, t_now + float(lease_ttl_seconds), utc_now(), str(job_id), str(worker_id), str(attempt_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET last_heartbeat_epoch=?, lease_expires_epoch=?, updated_utc=? WHERE job_id=? AND worker_id=? AND status='leased'",
                    (t_now, t_now + float(lease_ttl_seconds), utc_now(), str(job_id), str(worker_id)),
                )
            return cur.rowcount > 0

    def complete_job(
        self,
        job_id: str,
        worker_id: str,
        result: dict[str, Any],
        actual_gpu_s: float,
        *,
        attempt_id: str | None = None,
        now_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Fenced completion: succeeds ONLY when `status == 'leased'` AND owned by `(worker_id, attempt_id)`!"""
        r_sha = canonical_sha256(result)
        t_now = time.time() if now_epoch is None else float(now_epoch)
        now_s = utc_now()
        with self.tx(_conn) as conn:
            row = conn.execute(
                "SELECT status, worker_id, attempt_id FROM jobs WHERE job_id=?",
                (str(job_id),),
            ).fetchone()
            if row is None or row["status"] != "leased":
                return False
            if str(row["worker_id"]) != str(worker_id):
                return False
            if attempt_id is not None and str(row["attempt_id"]) != str(attempt_id):
                return False
            conn.execute(
                """
                UPDATE jobs SET status='completed', result_json=?, result_sha256=?,
                                actual_gpu_s=actual_gpu_s+?, finished_epoch=?,
                                lease_expires_epoch=0.0, updated_utc=?
                WHERE job_id=? AND status='leased' AND worker_id=? AND attempt_id=?
                """,
                (
                    canonical_json(result), r_sha, float(max(0.0, actual_gpu_s)), t_now, now_s,
                    str(job_id), str(worker_id), str(row["attempt_id"]),
                ),
            )
            return True

    def fail_job(
        self,
        job_id: str,
        worker_id: str,
        error_text: str,
        actual_gpu_s: float = 0.0,
        *,
        permanent: bool = False,
        charge_kind: str = "measured",
        attempt_id: str | None = None,
        now_epoch: float | None = None,
        charge_epoch: float | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Fenced failure: ONLY the current lease owner `(worker_id, attempt_id)` may release/fail the job!

        Atomically records actual failed GPU-seconds into `budget_ledger` under `attempt:{job_id}:a{attempts}`!
        """
        t_now = time.time() if now_epoch is None else float(now_epoch)
        c_ep = t_now if charge_epoch is None else float(charge_epoch)
        now_s = utc_now()
        with self.tx(_conn) as conn:
            row = conn.execute(
                "SELECT status, worker_id, attempt_id, attempts, max_attempts, bucket, cycle_id "
                "FROM jobs WHERE job_id=?",
                (str(job_id),),
            ).fetchone()
            if row is None or row["status"] != "leased":
                return False
            if str(row["worker_id"]) != str(worker_id):
                return False
            if attempt_id is not None and str(row["attempt_id"]) != str(attempt_id):
                return False

            att_no = int(row["attempts"])
            next_st = "failed" if (permanent or att_no >= int(row["max_attempts"])) else "pending"
            eff_err = str(error_text)[:1000]
            if float(actual_gpu_s) > 0.0:
                self.record_attempt_charge(
                    charge_key=f"attempt:{job_id}:a{att_no}",
                    bucket=str(row["bucket"]),
                    actual_gpu_s=float(actual_gpu_s),
                    cycle_id=str(row["cycle_id"]),
                    job_id=str(job_id),
                    note=f"failed_attempt_{att_no}:{str(error_text)[:80]}",
                    charge_kind=charge_kind,
                    now_epoch=c_ep,
                    _conn=conn,
                )
            # Re-check all active rolling budget caps BEFORE keeping a retry reservation pending!
            if next_st == "pending":
                act_pol = self._load_active_budget_policy(conn)
                if act_pol is not None:
                    ok_r, r_err = self._check_budget_caps(
                        conn, bucket=str(row["bucket"]), additional_gpu_s=0.0,
                        budget_policy=act_pol, now_epoch=t_now,
                    )
                    if not ok_r:
                        next_st = "failed"
                        eff_err = f"retry_budget_cap_exceeded:{r_err}"[:1000]

            conn.execute(
                """
                UPDATE jobs SET status=?, error_text=?, actual_gpu_s=actual_gpu_s+?,
                                worker_id='', attempt_id='', lease_expires_epoch=0.0,
                                finished_epoch=?, updated_utc=?
                WHERE job_id=? AND status='leased' AND worker_id=? AND attempt_id=?
                """,
                (
                    next_st, eff_err, float(max(0.0, actual_gpu_s)),
                    t_now if next_st == "failed" else 0.0, now_s,
                    str(job_id), str(worker_id), str(row["attempt_id"]),
                ),
            )
            if next_st == "failed":
                # Permanently failed: release the reserved estimate on `job:{job_id}` (actual attempts remain billed!)
                self.settle_budget(f"job:{job_id}", 0.0, now_epoch=t_now, _conn=conn)
            return True

    def _row_to_job(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": r["job_id"],
            "cycle_id": r["cycle_id"],
            "batch_id": r["batch_id"],
            "bucket": r["bucket"],
            "kind": r["kind"],
            "priority": int(r["priority"]),
            "status": r["status"],
            "payload": json.loads(r["payload_json"]),
            "manifest_sha256": r["manifest_sha256"],
            "eval_contract_sha256": r["eval_contract_sha256"],
            "worker_id": r["worker_id"],
            "attempt_id": r["attempt_id"],
            "device_assigned": r["device_assigned"],
            "physical_gpu_slot": int(r["physical_gpu_slot"]),
            "started_epoch": float(r["started_epoch"]),
            "last_heartbeat_epoch": float(r["last_heartbeat_epoch"]),
            "finished_epoch": float(r["finished_epoch"]),
            "lease_expires_epoch": float(r["lease_expires_epoch"]),
            "attempts": int(r["attempts"]),
            "max_attempts": int(r["max_attempts"]),
            "estimated_gpu_s": float(r["estimated_gpu_s"]),
            "actual_gpu_s": float(r["actual_gpu_s"]),
            "result": json.loads(r["result_json"]),
            "result_sha256": r["result_sha256"],
            "error_text": r["error_text"],
            "created_utc": r["created_utc"],
            "updated_utc": r["updated_utc"],
        }

    def list_jobs(self, *, cycle_id: str | None = None, batch_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if cycle_id is not None:
            clauses.append("cycle_id = ?")
            params.append(str(cycle_id))
        if batch_id is not None:
            clauses.append("batch_id = ?")
            params.append(str(batch_id))
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        sql = "SELECT * FROM jobs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY priority ASC, created_utc ASC, job_id ASC"
        conn = self._connect()
        try:
            return [self._row_to_job(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def queue_summary(self) -> dict[str, int]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
            out = {str(r["status"]): int(r["n"]) for r in rows}
            out["total"] = sum(out.values())
            return out
        finally:
            conn.close()

    def save_snapshot(self, snapshot_id: str, kind: str, payload: dict[str, Any], *, _conn: sqlite3.Connection | None = None) -> str:
        sha = canonical_sha256(payload)
        with self.tx(_conn) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO snapshots(snapshot_id, kind, sha256, payload_json, created_utc) VALUES(?,?,?,?,?)",
                (str(snapshot_id), str(kind), sha, canonical_json(payload), utc_now()),
            )
        return sha

    # ------------------------------------------------------------------
    # Alien Mechanism Vault & Research Lessons (v9.4 -- Anti-Conventionality Memory)
    # ------------------------------------------------------------------
    def upsert_vault_entry(
        self,
        *,
        exp_id: str,
        arch_id: str,
        canonical_hash: str,
        host_id: str,
        round_num: int,
        novelty_category: str,
        alien_property: str,
        conventional_bias_check: str = "",
        recommended_action: str = "preserve_as_stepping_stone",
        is_conventional_family: bool = False,
        extracted_subgraph: dict[str, Any] | None = None,
        scout_model_id: str = "",
        scout_tokens: int = 0,
        status: str = "bookmarked",
        outcome: dict[str, Any] | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> tuple[str, bool]:
        """Idempotently bookmark a verified alien organism into `mechanism_vault` by `canonical_hash`.

        Strictly forbids setting `status='validated'` (validation requires paired GPU trials!).
        Returns `(vault_id, newly_inserted)`.
        """
        st_clean = str(status)
        if st_clean not in ("bookmarked", "confirmed", "retired"):
            raise ValueError(f"Invalid mechanism_vault status '{st_clean}' (allowed: bookmarked, confirmed, retired)")
        ch = str(canonical_hash).strip()
        vid = f"vault_{ch[:12]}"
        now = utc_now()
        with self.tx(_conn) as conn:
            ex_row = conn.execute(
                "SELECT vault_id, status, outcome_json FROM mechanism_vault WHERE canonical_hash = ?",
                (ch,),
            ).fetchone()
            if ex_row is not None:
                if outcome is not None:
                    merged_out = {**json.loads(ex_row["outcome_json"] or "{}"), **outcome}
                    conn.execute(
                        "UPDATE mechanism_vault SET status=?, outcome_json=?, updated_utc=? WHERE canonical_hash=?",
                        (st_clean if st_clean != "bookmarked" else ex_row["status"], canonical_json(merged_out), now, ch),
                    )
                return str(ex_row["vault_id"]), False
            conn.execute(
                """
                INSERT INTO mechanism_vault(
                    vault_id, round_num, exp_id, arch_id, canonical_hash, host_id, status,
                    novelty_category, alien_property, conventional_bias_check, recommended_action,
                    is_conventional_family, extracted_subgraph_json, scout_model_id, scout_tokens,
                    outcome_json, created_utc, updated_utc
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    vid, int(round_num), str(exp_id), str(arch_id), ch, str(host_id), st_clean,
                    str(novelty_category), str(alien_property)[:400], str(conventional_bias_check)[:300],
                    str(recommended_action), 1 if is_conventional_family else 0,
                    canonical_json(extracted_subgraph or {}), str(scout_model_id), int(scout_tokens),
                    canonical_json(outcome or {}), now, now,
                ),
            )
            return vid, True

    def list_vault_entries(
        self,
        *,
        status: str | None = None,
        non_conventional_only: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        if non_conventional_only:
            clauses.append("is_conventional_family = 0")
        sql = "SELECT * FROM mechanism_vault"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY round_num DESC, created_utc DESC, vault_id ASC LIMIT ?"
        params.append(max(1, int(limit)))
        conn = self._connect()
        try:
            out: list[dict[str, Any]] = []
            for r in conn.execute(sql, params).fetchall():
                out.append({
                    "vault_id": r["vault_id"],
                    "round_num": int(r["round_num"]),
                    "exp_id": r["exp_id"],
                    "arch_id": r["arch_id"],
                    "canonical_hash": r["canonical_hash"],
                    "host_id": r["host_id"],
                    "status": r["status"],
                    "novelty_category": r["novelty_category"],
                    "alien_property": r["alien_property"],
                    "conventional_bias_check": r["conventional_bias_check"],
                    "recommended_action": r["recommended_action"],
                    "is_conventional_family": bool(r["is_conventional_family"]),
                    "extracted_subgraph": json.loads(r["extracted_subgraph_json"] or "{}"),
                    "scout_model_id": r["scout_model_id"],
                    "scout_tokens": int(r["scout_tokens"]),
                    "outcome": json.loads(r["outcome_json"] or "{}"),
                    "created_utc": r["created_utc"],
                    "updated_utc": r["updated_utc"],
                })
            return out
        finally:
            conn.close()

    def update_vault_status(
        self,
        canonical_hash: str,
        *,
        status: str,
        outcome: dict[str, Any] | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        if status not in ("bookmarked", "confirmed", "retired"):
            raise ValueError(f"Invalid mechanism_vault status '{status}'")
        with self.tx(_conn) as conn:
            row = conn.execute(
                "SELECT outcome_json FROM mechanism_vault WHERE canonical_hash = ?",
                (str(canonical_hash),),
            ).fetchone()
            if row is None:
                return False
            merged = {**json.loads(row["outcome_json"] or "{}"), **(outcome or {})}
            conn.execute(
                "UPDATE mechanism_vault SET status=?, outcome_json=?, updated_utc=? WHERE canonical_hash=?",
                (str(status), canonical_json(merged), utc_now(), str(canonical_hash)),
            )
            return True

    def record_research_lesson(
        self,
        *,
        lesson_id: str,
        source_kind: str,
        source_id: str,
        title: str,
        verdict: str,
        mechanism_takeaway: str,
        next_experimental_clue: str = "",
        cited_exp_ids: list[str] | None = None,
        model_id: str = "",
        tokens_used: int = 0,
        _conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Idempotently persist an experimental post-mortem lesson (applied at most once per `lesson_id`)."""
        with self.tx(_conn) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO research_lessons(
                    lesson_id, source_kind, source_id, title, verdict, mechanism_takeaway,
                    next_experimental_clue, cited_exp_ids_json, model_id, tokens_used, created_utc
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    str(lesson_id), str(source_kind), str(source_id), str(title)[:160],
                    str(verdict)[:60], str(mechanism_takeaway)[:450], str(next_experimental_clue)[:350],
                    canonical_json(list(cited_exp_ids or [])), str(model_id), int(tokens_used), utc_now(),
                ),
            )
            return cur.rowcount == 1

    def list_research_lessons(self, *, limit: int = 12) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM research_lessons ORDER BY created_utc DESC, lesson_id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [
                {
                    "lesson_id": r["lesson_id"],
                    "source_kind": r["source_kind"],
                    "source_id": r["source_id"],
                    "title": r["title"],
                    "verdict": r["verdict"],
                    "mechanism_takeaway": r["mechanism_takeaway"],
                    "next_experimental_clue": r["next_experimental_clue"],
                    "cited_exp_ids": json.loads(r["cited_exp_ids_json"] or "[]"),
                    "model_id": r["model_id"],
                    "tokens_used": int(r["tokens_used"]),
                    "created_utc": r["created_utc"],
                }
                for r in rows
            ]
        finally:
            conn.close()
