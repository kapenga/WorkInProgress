"""Crash-safe SQLite (WAL) research memory, immutable library log, budget ledger & persistent async queue.

Key guarantees:
  1. Idempotent upserts on experiments, proposals, budget charges, completed results, and library revisions:
     stopping and resuming between ANY two steps applies each state transition at most once.
  2. Strict holdout & fixture isolation:
     - `is_sealed_holdout = 1` records are NEVER returned to researcher queries or automated selection.
     - `is_fixture = 1` deterministic promotion fixtures are NEVER mixed with measured experimental evidence.
  3. Separate `journal_mode` ("offline_demo" vs "live") prevents offline plumbing checks from polluting
     live research journals.
  4. Persistent asynchronous queue with lease TTLs, heartbeat renewal, attempt tracking, duplicate-return
     protection, and graceful drain / pause / resume controls.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator

from ever_evo import EVER_EVO_SCHEMA_VERSION
from ever_evo.config import canonical_json, canonical_sha256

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

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL DEFAULT '',
    batch_id TEXT NOT NULL DEFAULT '',
    bucket TEXT NOT NULL DEFAULT 'exploration',   -- exploration | ai_trial | baseline | validation
    kind TEXT NOT NULL,                           -- train_eval | feedback_probe | benchmark | retime_solo
    priority INTEGER NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'pending',       -- pending | leased | completed | failed | cancelled
    payload_json TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    worker_id TEXT NOT NULL DEFAULT '',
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

CREATE TABLE IF NOT EXISTS budget_ledger (
    charge_key TEXT PRIMARY KEY,           -- idempotent charge key: NEVER double-charged on resume!
    bucket TEXT NOT NULL,                  -- exploration | ai_trial | baseline | validation
    cycle_id TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL DEFAULT '',
    reserved_gpu_s REAL NOT NULL DEFAULT 0.0,
    actual_gpu_s REAL NOT NULL DEFAULT 0.0,
    settled INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_budget_bucket ON budget_ledger(bucket);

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
    """Crash-safe SQLite research memory, blueprint registry, budget ledger, and async job queue."""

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
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(SCHEMA_SQL)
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
            for k, default_v in (("drain_requested", False), ("paused", False), ("rng_state", {})):
                conn.execute(
                    "INSERT OR IGNORE INTO kv_state(key, value_json, updated_utc) VALUES(?, ?, ?)",
                    (k, json.dumps(default_v), now),
                )
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Key-Value Control State (drain, pause, RNG, checkpoints)
    # ------------------------------------------------------------------
    def get_kv(self, key: str, default: Any = None) -> Any:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value_json FROM kv_state WHERE key=?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row is not None else default
        finally:
            conn.close()

    def set_kv(self, key: str, value: Any) -> None:
        with self.tx() as conn:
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

    # ------------------------------------------------------------------
    # Experiments (Idempotent Upsert + Holdout/Fixture Isolation)
    # ------------------------------------------------------------------
    def record_experiment(self, rec: dict[str, Any]) -> bool:
        """Idempotently insert an experiment observation by `row_key`. Returns True if newly inserted."""
        row_key = str(rec["row_key"])
        with self.tx() as conn:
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
        exp_ids: list[str] | None = None,
        cycle_id: str | None = None,
        include_fixtures: bool = False,
        include_sealed_holdouts: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query experiments. By default strictly excludes sealed holdouts AND deterministic fixtures!"""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_sealed_holdouts:
            clauses.append("is_sealed_holdout = 0")
        if not include_fixtures:
            clauses.append("is_fixture = 0")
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
    # Blueprints & Immutable Library Revisions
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
    ) -> tuple[str, int, bool]:
        """Idempotently register a blueprint.

        If another name already registered the exact same `(canonical_hash, version, is_fixture)`,
        resolves to the EXISTING `(blueprint_id, version)` identity and returns `(existing_id, version, False)`!
        """
        if status not in BLUEPRINT_STATUSES:
            raise ValueError(f"Invalid blueprint status '{status}'; expected one of {BLUEPRINT_STATUSES}")
        now = utc_now()
        with self.tx() as conn:
            existing = conn.execute(
                "SELECT blueprint_id, version FROM blueprints WHERE canonical_hash=? AND version=? AND is_fixture=?",
                (str(canonical_hash), int(version), int(bool(is_fixture))),
            ).fetchone()
            if existing is not None:
                return str(existing["blueprint_id"]), int(existing["version"]), False

            existing_id = conn.execute(
                "SELECT blueprint_id, version FROM blueprints WHERE blueprint_id=? AND version=?",
                (str(blueprint_id), int(version)),
            ).fetchone()
            if existing_id is not None:
                return str(existing_id["blueprint_id"]), int(existing_id["version"]), False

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
    ) -> bool:
        """Idempotently transition blueprint status and log an immutable library revision (applied at most once!)."""
        if to_status not in BLUEPRINT_STATUSES:
            raise ValueError(f"Invalid blueprint status '{to_status}'")
        now = utc_now()
        with self.tx() as conn:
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
    # Research Cycles & Hypothesis Memory (Idempotent!)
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
    ) -> tuple[dict[str, Any], bool]:
        """Idempotently create a research cycle; on resume returns the existing cycle without duplicating it."""
        now = utc_now()
        snap_sha = canonical_sha256(evidence_snapshot)
        with self.tx() as conn:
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

    def update_cycle(self, cycle_id: str, **fields: Any) -> None:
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
        with self.tx() as conn:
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

    def upsert_hypothesis(
        self,
        *,
        hypothesis_id: str,
        cycle_id: str,
        canonical_blueprint_hash: str,
        title: str,
        status: str,
        prediction: dict[str, Any],
        outcome: dict[str, Any] | None = None,
        is_fixture: bool = False,
        reopen: bool = False,
    ) -> None:
        now = utc_now()
        with self.tx() as conn:
            old = conn.execute("SELECT reopen_count FROM hypotheses WHERE hypothesis_id=?", (str(hypothesis_id),)).fetchone()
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
                        str(status), canonical_json(prediction), canonical_json(outcome or {}),
                        0, int(bool(is_fixture)), now, now,
                    ),
                )
            else:
                rc = int(old["reopen_count"]) + (1 if reopen else 0)
                conn.execute(
                    "UPDATE hypotheses SET status=?, outcome_json=?, reopen_count=?, updated_utc=? WHERE hypothesis_id=?",
                    (str(status), canonical_json(outcome or {}), rc, now, str(hypothesis_id)),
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
    # Idempotent Budget Ledger (Reserve -> Settle, NEVER Double-Charged!)
    # ------------------------------------------------------------------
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
    ) -> bool:
        """Idempotently reserve GPU-seconds. Returns True if newly reserved, False if already reserved.
        Raises RuntimeError if a NEW reservation would exceed `cap_gpu_s`."""
        now = utc_now()
        with self.tx() as conn:
            existing = conn.execute("SELECT charge_key FROM budget_ledger WHERE charge_key=?", (str(charge_key),)).fetchone()
            if existing is not None:
                return False
            if cap_gpu_s is not None:
                row = conn.execute(
                    "SELECT COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE reserved_gpu_s END), 0.0) AS used "
                    "FROM budget_ledger WHERE bucket=?",
                    (str(bucket),),
                ).fetchone()
                used = float(row["used"])
                if used + float(reserved_gpu_s) > float(cap_gpu_s) + 1e-9:
                    raise RuntimeError(
                        f"Budget exhausted for bucket '{bucket}': used={used:.2f}s + requested={reserved_gpu_s:.2f}s > cap={cap_gpu_s:.2f}s"
                    )
            conn.execute(
                """
                INSERT INTO budget_ledger(
                    charge_key, bucket, cycle_id, job_id, reserved_gpu_s, actual_gpu_s, settled, note, created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,0,?,?,?)
                """,
                (str(charge_key), str(bucket), str(cycle_id), str(job_id), float(reserved_gpu_s), 0.0, str(note), now, now),
            )
            return True

    def settle_budget(self, charge_key: str, actual_gpu_s: float) -> bool:
        """Idempotently settle a budget charge once (subsequent calls with the same key are no-ops)."""
        with self.tx() as conn:
            row = conn.execute("SELECT settled FROM budget_ledger WHERE charge_key=?", (str(charge_key),)).fetchone()
            if row is None or int(row["settled"]) == 1:
                return False
            conn.execute(
                "UPDATE budget_ledger SET actual_gpu_s=?, settled=1, updated_utc=? WHERE charge_key=?",
                (float(actual_gpu_s), utc_now(), str(charge_key)),
            )
            return True

    def budget_summary(self) -> dict[str, dict[str, float]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT bucket,
                       COUNT(*) AS n_charges,
                       COALESCE(SUM(reserved_gpu_s), 0.0) AS total_reserved_s,
                       COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE 0.0 END), 0.0) AS total_actual_s,
                       COALESCE(SUM(CASE WHEN settled=1 THEN actual_gpu_s ELSE reserved_gpu_s END), 0.0) AS committed_s
                FROM budget_ledger GROUP BY bucket
                """
            ).fetchall()
            return {
                str(r["bucket"]): {
                    "n_charges": int(r["n_charges"]),
                    "reserved_gpu_s": round(float(r["total_reserved_s"]), 4),
                    "actual_gpu_s": round(float(r["total_actual_s"]), 4),
                    "committed_gpu_s": round(float(r["committed_s"]), 4),
                }
                for r in rows
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Persistent Asynchronous Job Queue (Leases, Heartbeat, Crash Recovery)
    # ------------------------------------------------------------------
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
    ) -> bool:
        """Idempotently enqueue a job by `job_id`. Returns True if newly enqueued."""
        now = utc_now()
        m_sha = canonical_sha256(payload)
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO jobs(
                    job_id, cycle_id, batch_id, bucket, kind, priority, status,
                    payload_json, manifest_sha256, max_attempts, estimated_gpu_s, created_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?)
                """,
                (
                    str(job_id), str(cycle_id), str(batch_id), str(bucket), str(kind),
                    int(priority), canonical_json(payload), m_sha, int(max_attempts),
                    float(estimated_gpu_s), now, now,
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
    ) -> dict[str, Any] | None:
        """Atomically reclaim expired leases and lease the highest-priority compatible pending job."""
        t_now = time.time() if now_epoch is None else float(now_epoch)
        now_s = utc_now()
        with self.tx() as conn:
            if json.loads(conn.execute("SELECT value_json FROM kv_state WHERE key='paused'").fetchone()["value_json"]):
                return None
            if json.loads(conn.execute("SELECT value_json FROM kv_state WHERE key='drain_requested'").fetchone()["value_json"]):
                return None

            # Reclaim expired leases from dead workers!
            conn.execute(
                """
                UPDATE jobs
                SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                    error_text = CASE WHEN attempts >= max_attempts THEN 'lease_expired_max_attempts' ELSE 'lease_reclaimed' END,
                    worker_id = '',
                    lease_expires_epoch = 0.0,
                    updated_utc = ?
                WHERE status = 'leased' AND lease_expires_epoch < ?
                """,
                (now_s, t_now),
            )

            where = ["status = 'pending'", "attempts < max_attempts"]
            params: list[Any] = []
            if kinds:
                ph = ",".join("?" for _ in kinds)
                where.append(f"kind IN ({ph})")
                params.extend(str(k) for k in kinds)
            row = conn.execute(
                f"SELECT * FROM jobs WHERE {' AND '.join(where)} ORDER BY priority ASC, created_utc ASC, job_id ASC LIMIT 1",
                params,
            ).fetchone()
            if row is None:
                return None
            exp_t = t_now + float(lease_ttl_seconds)
            conn.execute(
                "UPDATE jobs SET status='leased', worker_id=?, lease_expires_epoch=?, attempts=attempts+1, updated_utc=? WHERE job_id=?",
                (str(worker_id), exp_t, now_s, row["job_id"]),
            )
            row2 = conn.execute("SELECT * FROM jobs WHERE job_id=?", (row["job_id"],)).fetchone()
            return self._row_to_job(row2)

    def renew_lease(self, job_id: str, worker_id: str, lease_ttl_seconds: float = 1800.0) -> bool:
        with self.tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET lease_expires_epoch=?, updated_utc=? WHERE job_id=? AND worker_id=? AND status='leased'",
                (time.time() + float(lease_ttl_seconds), utc_now(), str(job_id), str(worker_id)),
            )
            return cur.rowcount > 0

    def complete_job(
        self,
        job_id: str,
        worker_id: str,
        result: dict[str, Any],
        actual_gpu_s: float,
    ) -> bool:
        """Idempotently mark a leased job completed. Duplicate returns on an already-completed job return False!"""
        r_sha = canonical_sha256(result)
        now_s = utc_now()
        with self.tx() as conn:
            row = conn.execute("SELECT status, worker_id FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
            if row is None or row["status"] == "completed":
                return False
            if row["status"] == "leased" and row["worker_id"] and row["worker_id"] != str(worker_id):
                # Stale worker returning after its lease was reclaimed! Reject safely!
                return False
            conn.execute(
                """
                UPDATE jobs SET status='completed', result_json=?, result_sha256=?, actual_gpu_s=?,
                                lease_expires_epoch=0.0, updated_utc=?
                WHERE job_id=?
                """,
                (canonical_json(result), r_sha, float(actual_gpu_s), now_s, str(job_id)),
            )
            return True

    def fail_job(self, job_id: str, worker_id: str, error_text: str, actual_gpu_s: float = 0.0, permanent: bool = False) -> None:
        now_s = utc_now()
        with self.tx() as conn:
            row = conn.execute("SELECT status, attempts, max_attempts FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
            if row is None or row["status"] == "completed":
                return
            next_st = "failed" if (permanent or int(row["attempts"]) >= int(row["max_attempts"])) else "pending"
            conn.execute(
                """
                UPDATE jobs SET status=?, error_text=?, actual_gpu_s=actual_gpu_s+?,
                                worker_id='', lease_expires_epoch=0.0, updated_utc=?
                WHERE job_id=?
                """,
                (next_st, str(error_text)[:1000], float(actual_gpu_s), now_s, str(job_id)),
            )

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
            "worker_id": r["worker_id"],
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

    def save_snapshot(self, snapshot_id: str, kind: str, payload: dict[str, Any]) -> str:
        sha = canonical_sha256(payload)
        with self.tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO snapshots(snapshot_id, kind, sha256, payload_json, created_utc) VALUES(?,?,?,?,?)",
                (str(snapshot_id), str(kind), sha, canonical_json(payload), utc_now()),
            )
        return sha
