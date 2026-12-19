"""Workspace: content-addressed object store plus a SQLite catalog (WAL, foreign keys on).

Layout (plan S04 / PROVENANCE):
    workspace/objects/sha256/ab/<fullhash>
    workspace/staging/<attempt>/
    workspace/db/catalog.sqlite
    workspace/exports/<release-id>/
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import Blocked, Corrupt, NotFound
from .util import atomic_write_bytes, sha256_bytes, sha256_file, utc_now

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS artifact (
  sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, kind TEXT NOT NULL, relative_path TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_version (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, task TEXT NOT NULL, target TEXT NOT NULL,
  manifest_hash TEXT NOT NULL UNIQUE, source_sha256 TEXT NOT NULL REFERENCES artifact(sha256),
  schema_json TEXT NOT NULL, profile_json TEXT NOT NULL, n_rows INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS split (
  id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES dataset_version(id),
  policy_json TEXT NOT NULL, membership_hash TEXT NOT NULL, membership_sha256 TEXT NOT NULL REFERENCES artifact(sha256),
  audit_json TEXT NOT NULL, status TEXT NOT NULL, holdout_state TEXT NOT NULL DEFAULT 'sealed',
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment (
  id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES dataset_version(id),
  split_id TEXT NOT NULL REFERENCES split(id), spec_json TEXT NOT NULL, spec_hash TEXT NOT NULL UNIQUE,
  plan_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run (
  id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiment(id), model_kind TEXT NOT NULL,
  seed INTEGER NOT NULL, state TEXT NOT NULL, holdout_state TEXT NOT NULL, exploratory INTEGER NOT NULL DEFAULT 0,
  environment_json TEXT NOT NULL, summary_json TEXT, error_json TEXT,
  created_at TEXT NOT NULL, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS run_artifact (
  run_id TEXT NOT NULL REFERENCES run(id), role TEXT NOT NULL, sha256 TEXT NOT NULL REFERENCES artifact(sha256),
  PRIMARY KEY (run_id, role)
);
CREATE TABLE IF NOT EXISTS metric (
  run_id TEXT NOT NULL REFERENCES run(id), cohort TEXT NOT NULL, name TEXT NOT NULL, step INTEGER NOT NULL,
  value REAL, definition_version INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (run_id, cohort, name, step)
);
CREATE TABLE IF NOT EXISTS final_test (
  split_id TEXT PRIMARY KEY REFERENCES split(id), run_id TEXT NOT NULL REFERENCES run(id),
  report_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS release (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES run(id), status TEXT NOT NULL,
  manifest_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inference_batch (
  id TEXT PRIMARY KEY, release_id TEXT NOT NULL REFERENCES release(id), source_sha256 TEXT NOT NULL,
  n_rows INTEGER NOT NULL, summary_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drift_report (
  id TEXT PRIMARY KEY, release_id TEXT NOT NULL REFERENCES release(id),
  batch_id TEXT NOT NULL REFERENCES inference_batch(id), window_no INTEGER NOT NULL,
  report_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload_json TEXT NOT NULL, state TEXT NOT NULL,
  lease_token INTEGER NOT NULL DEFAULT 0, lease_owner TEXT, lease_expires REAL, heartbeat_at REAL,
  attempts INTEGER NOT NULL DEFAULT 0, max_seconds REAL NOT NULL DEFAULT 600, cancel_requested INTEGER NOT NULL DEFAULT 0,
  result_json TEXT, error_json TEXT, created_at TEXT NOT NULL, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS study (
  id TEXT PRIMARY KEY, experiment_base_json TEXT NOT NULL, space_json TEXT NOT NULL, config_json TEXT NOT NULL,
  state TEXT NOT NULL, best_trial INTEGER, created_at TEXT NOT NULL, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS trial (
  study_id TEXT NOT NULL REFERENCES study(id), number INTEGER NOT NULL, params_json TEXT NOT NULL,
  state TEXT NOT NULL, value REAL, run_id TEXT, intermediate_json TEXT, reason TEXT,
  PRIMARY KEY (study_id, number)
);
CREATE TABLE IF NOT EXISTS lab_run (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, config_json TEXT NOT NULL, result_json TEXT NOT NULL,
  artifacts_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS compression_report (
  id TEXT PRIMARY KEY, release_id TEXT NOT NULL REFERENCES release(id), report_json TEXT NOT NULL,
  decision TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS label_join (
  id TEXT PRIMARY KEY, batch_id TEXT NOT NULL REFERENCES inference_batch(id), report_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS export_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, target TEXT NOT NULL, entity_id TEXT NOT NULL, ok INTEGER NOT NULL,
  detail TEXT NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS event (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, entity_id TEXT NOT NULL, type TEXT NOT NULL,
  payload TEXT NOT NULL, at TEXT NOT NULL
);
"""

RUN_TRANSITIONS = {  # CANCELLED is also used for trials stopped early by the pruner
    "QUEUED": {"RUNNING", "CANCELLED"},
    "RUNNING": {"SUCCEEDED", "FAILED", "INTERRUPTED", "CANCELLED"},
    "INTERRUPTED": {"RUNNING", "CANCELLED"},  # resume from the last committed epoch
}


class Workspace:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.db_path = self.root / "db" / "catalog.sqlite"
        if not self.db_path.exists():
            raise NotFound(f"no NeuralFoundry workspace at {self.root} (run `nf init` first)")
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._migrate()

    def _migrate(self) -> None:
        """Additive migrations only: new tables are created, nothing existing is rewritten."""
        row = self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        current = int(row[0]) if row else 0
        if current > SCHEMA_VERSION:
            raise Blocked(f"workspace schema {current} is newer than this NeuralFoundry ({SCHEMA_VERSION}); upgrade first")
        if current < SCHEMA_VERSION:
            self._conn.executescript(SCHEMA)
            self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                               (str(SCHEMA_VERSION),))

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def init(cls, root: Path | str) -> Workspace:
        root = Path(root).resolve()
        for sub in ("objects/sha256", "staging", "db", "exports"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(root / "db" / "catalog.sqlite")
        conn.executescript(SCHEMA)
        conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        conn.commit()
        conn.close()
        return cls(root)

    @classmethod
    def open_or_init(cls, root: Path | str) -> Workspace:
        root = Path(root)
        if (root / "db" / "catalog.sqlite").exists():
            return cls(root)
        return cls.init(root)

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE: a single local writer, as the plan's ADR-02 proposes."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, params).fetchall()

    def q1(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self._conn.execute(sql, params).fetchone()

    # ------------------------------------------------------------------ objects
    def object_path(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise Corrupt(f"invalid object digest {digest!r}")
        return self.root / "objects" / "sha256" / digest[:2] / digest

    def put_bytes(self, data: bytes, kind: str, conn: sqlite3.Connection | None = None) -> str:
        """Store immutable bytes by SHA-256 and register them. Path is derived from the hash only."""
        digest = sha256_bytes(data)
        path = self.object_path(digest)
        if not path.exists():
            atomic_write_bytes(path, data)
        rel = str(path.relative_to(self.root))
        (conn or self._conn).execute(
            "INSERT OR IGNORE INTO artifact(sha256, size, kind, relative_path) VALUES (?,?,?,?)",
            (digest, len(data), kind, rel),
        )
        return digest

    def put_json(self, value: Any, kind: str, conn: sqlite3.Connection | None = None) -> str:
        return self.put_bytes((json.dumps(value, indent=1, sort_keys=True) + "\n").encode(), kind, conn)

    def get_bytes(self, digest: str, *, verify: bool = True) -> bytes:
        path = self.object_path(digest)
        if not path.exists():
            raise Corrupt(f"referenced object {digest[:12]}... is missing from the workspace")
        data = path.read_bytes()
        if verify and sha256_bytes(data) != digest:
            raise Corrupt(f"object {digest[:12]}... failed its hash check")
        return data

    def get_json(self, digest: str) -> Any:
        return json.loads(self.get_bytes(digest))

    def verify_object(self, digest: str) -> bool:
        path = self.object_path(digest)
        return path.exists() and sha256_file(path) == digest

    # ------------------------------------------------------------------ events & runs
    def event(self, entity_id: str, type_: str, payload: dict | None = None, conn: sqlite3.Connection | None = None) -> None:
        (conn or self._conn).execute(
            "INSERT INTO event(entity_id, type, payload, at) VALUES (?,?,?,?)",
            (entity_id, type_, json.dumps(payload or {}, sort_keys=True), utc_now()),
        )

    def transition_run(self, run_id: str, expected: str, new: str, **fields: Any) -> None:
        if new not in RUN_TRANSITIONS.get(expected, set()):
            raise Blocked(f"illegal run transition {expected} -> {new}")
        sets = ["state=?"]
        params: list[Any] = [new]
        for k, v in fields.items():
            sets.append(f"{k}=?")
            params.append(v)
        params += [run_id, expected]
        with self.tx() as conn:
            cur = conn.execute(f"UPDATE run SET {', '.join(sets)} WHERE id=? AND state=?", params)
            if cur.rowcount != 1:
                raise Blocked(f"run {run_id} is not in state {expected}; transition refused")
            self.event(run_id, f"run.{new.lower()}", {"from": expected}, conn)

    def staging_dir(self, attempt: str) -> Path:
        path = self.root / "staging" / attempt
        path.mkdir(parents=True, exist_ok=True)
        return path

    def exports_dir(self, release_id: str) -> Path:
        path = self.root / "exports" / release_id
        path.mkdir(parents=True, exist_ok=True)
        return path


def default_workspace() -> Path:
    return Path(os.environ.get("NEURALFOUNDRY_HOME", ".neuralfoundry"))
