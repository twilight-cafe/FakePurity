"""SQLite bookkeeping database (``meta/fakedream.db``).

The database is a *view* over artefacts, not the artefacts themselves: models,
results and hand-off tables live on disk under content hashes, and every row here
can be recomputed from them.  Connections are short lived and writes are
serialised per file, which keeps the threaded HTTP server honest.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from .errors import db_error

SCHEMA = """
CREATE TABLE IF NOT EXISTS job (
  job_id TEXT PRIMARY KEY,
  operation TEXT NOT NULL,
  action TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  params_json TEXT NOT NULL DEFAULT '{}',
  result_json TEXT NOT NULL DEFAULT '',
  error_code TEXT NOT NULL DEFAULT '',
  error_message TEXT NOT NULL DEFAULT '',
  log_path TEXT NOT NULL DEFAULT '',
  state_hash TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS model (
  hash TEXT PRIMARY KEY,
  library TEXT NOT NULL,
  algorithm TEXT NOT NULL,
  applied_job TEXT NOT NULL DEFAULT '',
  trained_job TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}',
  metrics_json TEXT NOT NULL DEFAULT '{}',
  columns_json TEXT NOT NULL DEFAULT '[]',
  labels_json TEXT NOT NULL DEFAULT '[]',
  is_best INTEGER NOT NULL DEFAULT 0,
  search_job TEXT NOT NULL DEFAULT '',
  committed INTEGER NOT NULL DEFAULT 0,
  committed_at TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  file_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS split (
  job_id TEXT NOT NULL,
  name TEXT NOT NULL,
  rows INTEGER NOT NULL,
  columns_count INTEGER NOT NULL DEFAULT 0,
  criteria_json TEXT NOT NULL DEFAULT '{}',
  source TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (job_id, name)
);
CREATE TABLE IF NOT EXISTS col (
  job_id TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  name TEXT NOT NULL,
  role TEXT NOT NULL,
  kind TEXT NOT NULL,
  encoding TEXT NOT NULL DEFAULT 'passthrough',
  params_json TEXT NOT NULL DEFAULT '{}',
  base_name TEXT NOT NULL DEFAULT '',
  window_position INTEGER NOT NULL DEFAULT -1,
  PRIMARY KEY (job_id, ordinal)
);
CREATE TABLE IF NOT EXISTS script (
  job_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  script_hash TEXT NOT NULL,
  entry TEXT NOT NULL DEFAULT 'run',
  version TEXT NOT NULL DEFAULT 'fakedream-python/1',
  source_name TEXT NOT NULL DEFAULT '',
  sandbox TEXT NOT NULL DEFAULT 'subprocess',
  source_text TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (job_id, idx)
);
CREATE TABLE IF NOT EXISTS inference (
  result_hash TEXT NOT NULL,
  model_hash TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  input_name TEXT NOT NULL,
  job_id TEXT NOT NULL,
  row_count INTEGER NOT NULL DEFAULT 0,
  columns_json TEXT NOT NULL DEFAULT '[]',
  weights_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  PRIMARY KEY (result_hash, model_hash)
);
CREATE TABLE IF NOT EXISTS search_trial (
  job_id TEXT NOT NULL,
  trial INTEGER NOT NULL,
  strategy TEXT NOT NULL,
  score REAL,
  params_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'ok',
  error TEXT NOT NULL DEFAULT '',
  model_hash TEXT NOT NULL DEFAULT '',
  duration_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (job_id, trial)
);
"""

_LOCK_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCK_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = _lock_for(self.path)

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            connection = sqlite3.connect(self.path, timeout=30)
        except sqlite3.Error as exc:  # pragma: no cover - OS level failure
            raise db_error("cannot open the workspace database", str(exc)) from exc
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
            connection.commit()
        except sqlite3.Error as exc:
            # A file that is not a SQLite database connects fine and fails on the
            # first statement; without this it escaped as an internal error.
            raise db_error("the workspace database is not usable", str(exc)) from exc
        finally:
            connection.close()

    def ensure_schema(self) -> None:
        with self._lock, self.connect() as connection:
            connection.executescript(SCHEMA)

    # -- generic --------------------------------------------------------
    def execute(self, statement: str, params: Iterable[Any] = ()) -> None:
        with self._lock, self.connect() as connection:
            connection.execute(statement, tuple(params))

    def query(self, statement: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        if not self.exists:
            return []
        with self.connect() as connection:
            rows = connection.execute(statement, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def scalar(self, statement: str, params: Iterable[Any] = ()) -> Any:
        rows = self.query(statement, params)
        if not rows:
            return None
        return next(iter(rows[0].values()))

    # -- jobs -----------------------------------------------------------
    def insert_job(
        self,
        job_id: str,
        operation: str,
        action: str,
        started_at: str,
        params: dict[str, Any],
        log_path: str,
        state_hash: str = "",
    ) -> None:
        self.execute(
            "INSERT INTO job(job_id, operation, action, status, started_at, params_json,"
            " log_path, state_hash) VALUES(?,?,?,?,?,?,?,?)",
            (
                job_id,
                operation,
                action,
                "running",
                started_at,
                json.dumps(params, sort_keys=True, ensure_ascii=False),
                log_path,
                state_hash,
            ),
        )

    def finish_job(self, job_id: str, finished_at: str, result: dict[str, Any]) -> None:
        self.execute(
            "UPDATE job SET status='succeeded', finished_at=?, result_json=? WHERE job_id=?",
            (
                finished_at,
                json.dumps(result, sort_keys=True, ensure_ascii=False, default=str),
                job_id,
            ),
        )

    def fail_job(
        self,
        job_id: str,
        finished_at: str,
        code: str,
        message: str,
        result: Optional[dict[str, Any]] = None,
    ) -> None:
        self.execute(
            "UPDATE job SET status='failed', finished_at=?, error_code=?, error_message=?,"
            " result_json=? WHERE job_id=?",
            (
                finished_at,
                code,
                message,
                json.dumps(result or {}, sort_keys=True, ensure_ascii=False),
                job_id,
            ),
        )

    def cancel_job(self, job_id: str, finished_at: str) -> None:
        self.execute(
            "UPDATE job SET status='cancelled', finished_at=? WHERE job_id=?",
            (finished_at, job_id),
        )

    def job(self, job_id: str) -> Optional[dict[str, Any]]:
        rows = self.query("SELECT * FROM job WHERE job_id=?", (job_id,))
        return rows[0] if rows else None

    def latest_job(self, operation: str, status: str = "succeeded") -> Optional[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM job WHERE operation=? AND status=? ORDER BY started_at DESC LIMIT 1",
            (operation, status),
        )
        return rows[0] if rows else None

    def jobs(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self.query("SELECT * FROM job ORDER BY started_at DESC, job_id DESC")
        if status is not None:
            rows = [row for row in rows if row["status"] == status]
        return rows[offset : offset + limit]

    def job_counts(self) -> dict[str, int]:
        counts = {"running": 0, "succeeded": 0, "failed": 0, "cancelled": 0}
        for row in self.query("SELECT status, COUNT(*) AS n FROM job GROUP BY status"):
            counts[row["status"]] = row["n"]
        return counts

    def recover_running_jobs(self, finished_at: str) -> int:
        if not self.exists:
            return 0
        rows = self.query("SELECT job_id FROM job WHERE status='running'")
        for row in rows:
            self.fail_job(
                row["job_id"], finished_at, "kCancelled", "interrupted"
            )
        return len(rows)

    # -- models ---------------------------------------------------------
    def upsert_model(self, record: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO model(hash, library, algorithm, applied_job, trained_job,"
            " params_json, metrics_json, columns_json, labels_json, is_best, search_job,"
            " created_at, file_bytes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(hash) DO UPDATE SET"
            " is_best=MAX(model.is_best, excluded.is_best),"
            " search_job=CASE WHEN excluded.search_job<>'' THEN excluded.search_job"
            " ELSE model.search_job END,"
            " file_bytes=excluded.file_bytes",
            (
                record["hash"],
                record["library"],
                record["algorithm"],
                record.get("applied_job", ""),
                record.get("trained_job", ""),
                record.get("params_json", "{}"),
                record.get("metrics_json", "{}"),
                record.get("columns_json", "[]"),
                record.get("labels_json", "[]"),
                1 if record.get("is_best") else 0,
                record.get("search_job", ""),
                record["created_at"],
                record.get("file_bytes", 0),
            ),
        )

    def models(
        self,
        *,
        committed: Optional[bool] = None,
        algorithm: Optional[str] = None,
        is_best: Optional[bool] = None,
        search_job: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        rows = self.query("SELECT * FROM model ORDER BY created_at DESC, hash DESC")
        if committed is not None:
            rows = [row for row in rows if bool(row["committed"]) is committed]
        if algorithm is not None:
            rows = [row for row in rows if row["algorithm"] == algorithm]
        if is_best is not None:
            rows = [row for row in rows if bool(row["is_best"]) is is_best]
        if search_job is not None:
            rows = [row for row in rows if row["search_job"] == search_job]
        return rows

    def model(self, digest: str) -> Optional[dict[str, Any]]:
        rows = self.query("SELECT * FROM model WHERE hash=?", (digest,))
        return rows[0] if rows else None

    def delete_model(self, digest: str) -> int:
        with self._lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM model WHERE hash=?", (digest,))
            return int(cursor.rowcount)

    def commit_models(self, hashes: Iterable[str], timestamp: str) -> int:
        changed = 0
        for digest in hashes:
            self.execute(
                "UPDATE model SET committed=1, committed_at=? WHERE hash=? AND committed=0",
                (timestamp, digest),
            )
            changed += 1
        return changed

    def uncommit_models(self, hashes: Iterable[str]) -> int:
        changed = 0
        for digest in hashes:
            self.execute(
                "UPDATE model SET committed=0, committed_at='' WHERE hash=? AND committed=1",
                (digest,),
            )
            changed += 1
        return changed

    def committed_count(self) -> int:
        return int(self.scalar("SELECT COUNT(*) FROM model WHERE committed=1") or 0)

    # -- columns / scripts / splits --------------------------------------
    def insert_columns(self, job_id: str, columns: list[dict[str, Any]]) -> None:
        with self._lock, self.connect() as connection:
            connection.execute("DELETE FROM col WHERE job_id=?", (job_id,))
            connection.executemany(
                "INSERT INTO col(job_id, ordinal, name, role, kind, encoding, params_json,"
                " base_name, window_position) VALUES(?,?,?,?,?,?,?,?,?)",
                [
                    (
                        job_id,
                        column["ordinal"],
                        column["name"],
                        column["role"],
                        column["kind"],
                        column.get("encoding", "passthrough"),
                        json.dumps(column.get("params", {}), sort_keys=True),
                        column.get("base_name", ""),
                        column.get("window_position", -1),
                    )
                    for column in columns
                ],
            )

    def columns_for_job(self, job_id: str) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM col WHERE job_id=? ORDER BY ordinal", (job_id,)
        )
        return [_column_row(row) for row in rows]

    def copy_columns(self, source_job: str, target_job: str) -> None:
        columns = self.columns_for_job(source_job)
        if columns:
            self.insert_columns(target_job, columns)

    def insert_scripts(self, job_id: str, scripts: list[dict[str, Any]]) -> None:
        with self._lock, self.connect() as connection:
            connection.execute("DELETE FROM script WHERE job_id=?", (job_id,))
            connection.executemany(
                "INSERT INTO script(job_id, idx, script_hash, entry, version, source_name,"
                " sandbox, source_text) VALUES(?,?,?,?,?,?,?,?)",
                [
                    (
                        job_id,
                        script["index"],
                        script["script_hash"],
                        script.get("entry", "run"),
                        script.get("version", "fakedream-python/1"),
                        script.get("source_name", ""),
                        script.get("sandbox", "subprocess"),
                        script.get("source_text", ""),
                    )
                    for script in scripts
                ],
            )

    def scripts_for_job(self, job_id: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM script WHERE job_id=? ORDER BY idx", (job_id,)
        )

    def insert_splits(self, job_id: str, splits: list[dict[str, Any]]) -> None:
        with self._lock, self.connect() as connection:
            connection.execute("DELETE FROM split WHERE job_id=?", (job_id,))
            connection.executemany(
                "INSERT INTO split(job_id, name, rows, columns_count, criteria_json, source)"
                " VALUES(?,?,?,?,?,?)",
                [
                    (
                        job_id,
                        split["name"],
                        split["rows"],
                        split.get("columns", 0),
                        json.dumps(split.get("criteria", {}), sort_keys=True),
                        split.get("source", ""),
                    )
                    for split in splits
                ],
            )

    def splits_for_job(self, job_id: str) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM split WHERE job_id=? ORDER BY name", (job_id,))

    # -- inference ------------------------------------------------------
    def insert_inference(self, record: dict[str, Any]) -> None:
        self.execute(
            "INSERT OR IGNORE INTO inference(result_hash, model_hash, input_hash,"
            " input_name, job_id, row_count, columns_json, weights_json, created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (
                record["result_hash"],
                record["model_hash"],
                record["input_hash"],
                record["input_name"],
                record["job_id"],
                record["row_count"],
                record.get("columns_json", "[]"),
                record.get("weights_json", "{}"),
                record["created_at"],
            ),
        )

    def inferences(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM inference ORDER BY created_at DESC, result_hash DESC"
        )[offset : offset + limit]

    def inference_count(self) -> int:
        return int(self.scalar("SELECT COUNT(*) FROM inference") or 0)

    def inference_for_result(self, result_hash: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM inference WHERE result_hash=? ORDER BY model_hash",
            (result_hash,),
        )

    # -- search trials ---------------------------------------------------
    def insert_trial(self, job_id: str, trial: dict[str, Any]) -> None:
        self.execute(
            "INSERT OR REPLACE INTO search_trial(job_id, trial, strategy, score,"
            " params_json, status, error, model_hash, duration_ms)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (
                job_id,
                trial["trial"],
                trial["strategy"],
                trial.get("score"),
                json.dumps(trial.get("params", {}), sort_keys=True),
                trial.get("status", "ok"),
                trial.get("error", ""),
                trial.get("model_hash", ""),
                trial.get("duration_ms", 0),
            ),
        )

    def trials(self, job_id: str, *, limit: int = 500, offset: int = 0) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM search_trial WHERE job_id=? ORDER BY trial ASC", (job_id,)
        )
        return rows[offset : offset + limit]

    def trial_count(self, job_id: str) -> int:
        return int(
            self.scalar("SELECT COUNT(*) FROM search_trial WHERE job_id=?", (job_id,)) or 0
        )


def _column_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "ordinal": row["ordinal"],
        "name": row["name"],
        "role": row["role"],
        "kind": row["kind"],
        "encoding": row["encoding"],
        "params": decode_json(row["params_json"]) or {},
        "base_name": row["base_name"],
        "window_position": row["window_position"],
    }


def decode_json(document: Optional[str], fallback: Any = None) -> Any:
    if not document:
        return fallback
    try:
        return json.loads(document)
    except json.JSONDecodeError:
        return fallback
