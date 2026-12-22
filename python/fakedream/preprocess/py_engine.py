"""The Python preprocessing engine.

The engine starts one worker per preprocessing job.  The worker receives the
complete job -- every split and every step -- and returns one result; there is no
mid-run conversation.  A job that exceeds its time budget, or one the caller
cancels, is stopped by terminating the worker.

The parent never executes a step itself.  It validates the request, writes the
frames as JSON Lines, and maps the worker's symbolic error back onto the shared
:class:`~fakedream.errors.CommandError` taxonomy.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from ..data.table import Table
from ..errors import CommandError, ErrorCode
from ..errors import cancelled, internal, invalid, preprocess_failed, resource_limit
from . import fdtab
from . import pyscript

PYTHON_DIR = Path(__file__).resolve().parents[2]

RUNTIME = "cpython"
RUNTIME_VERSION = platform.python_version()
ENGINE = f"pandas/{pd.__version__}"
SANDBOX = "fd-python/1"

SOURCE_BYTES = pyscript.SOURCE_BYTES
MAX_ROWS = pyscript.MAX_ROWS
MAX_COLUMNS = pyscript.MAX_COLUMNS
SCRIPT_SECONDS = pyscript.SCRIPT_SECONDS
LOG_BYTES = 65_536
POLL_SECONDS = 0.02


@dataclass
class JobResult:
    frames: dict[str, Table]
    steps: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    duration_ms: int = 0

    def step(self, index: int) -> dict[str, Any]:
        for entry in self.steps:
            if entry.get("index") == index:
                return entry
        raise preprocess_failed(f"the python worker did not report step {index}")


def runtime_metadata() -> dict[str, Any]:
    """The preprocessing block of the capabilities document."""

    return {
        "language": "python",
        "runtime": RUNTIME,
        "runtime_version": RUNTIME_VERSION,
        "engine": ENGINE,
        "sandbox": SANDBOX,
        "limits": {
            "script_seconds": SCRIPT_SECONDS,
            "script_max_rows": MAX_ROWS,
            "script_max_columns": MAX_COLUMNS,
        },
    }


def _check_shape(table: Table, split: str) -> None:
    if table.row_count > MAX_ROWS:
        raise resource_limit(
            f"split '{split}' has {table.row_count} row(s)",
            f"script_max_rows is {MAX_ROWS}",
        )
    if len(table.names) > MAX_COLUMNS:
        raise resource_limit(
            f"split '{split}' has {len(table.names)} column(s)",
            f"script_max_columns is {MAX_COLUMNS}",
        )


def _build_document(steps: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    documents = []
    for step in steps:
        document = dict(step)
        if document.get("type") == "python":
            name = str(document.get("source_name") or f"step_{document.get('index')}")
            pyscript._check_source(str(document.get("source") or ""), name)
        documents.append(document)
    return documents


def _write_job(
    job_dir: Path,
    frames: dict[str, Table],
    documents: list[dict[str, Any]],
    seed: int,
    label: Optional[str],
    columns: list[dict[str, Any]],
    aux: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    job_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for split, table in frames.items():
        _check_shape(table, split)
        fdtab.write_table(job_dir / f"{split}.jsonl", table)
        written[split] = split
    job = {
        "version": 1,
        "dir": str(job_dir),
        "seed": int(seed),
        "label": label,
        "columns": columns,
        "splits": list(frames.keys()),
        "frames": written,
        "steps": documents,
        "aux": dict(aux or {}),
        "limits": {
            "script_seconds": SCRIPT_SECONDS,
            "script_max_rows": MAX_ROWS,
            "script_max_columns": MAX_COLUMNS,
            "log_bytes": LOG_BYTES,
        },
    }
    (job_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    return job


def _worker_command(job_path: Path, result_path: Path) -> list[str]:
    command = [sys.executable, "-m"]
    if os.environ.get("FD_PYTHON_COVERAGE") == "1":
        # Coverage of the worker only works if the child is started under it;
        # the gate sets this for the whole suite.
        command += ["coverage", "run", "--parallel-mode", "-m"]
    command += ["fakedream.preprocess.py_worker", str(job_path), str(result_path)]
    return command


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive
        process.kill()
        process.wait(timeout=5)


def _drain(stream: Any, limit: int, sink: list[str]) -> None:
    """Read one worker pipe while the job runs, keeping at most ``limit`` bytes.

    ``Popen`` pipes hold only a few kilobytes.  Reading them after the child
    exits made a script that printed more block on its next write, and the job
    then ended as a bogus "time budget" failure.  The reader thread keeps the
    child moving; output past the limit is discarded because it is only used to
    explain a crash.
    """

    kept = 0
    for line in stream:
        if kept < limit:
            sink.append(line)
            kept += len(line)
    stream.close()


def _raise_worker_error(document: dict[str, Any]) -> None:
    error = document.get("error") or {}
    code = str(error.get("code") or "kInternal")
    message = str(error.get("message") or "the python worker failed")
    detail = str(error.get("detail") or "")
    try:
        mapped = ErrorCode[code]
    except KeyError:
        mapped = ErrorCode.kInternal
    raise CommandError(mapped, message, detail or None)


def run_job(
    frames: dict[str, Table],
    steps: list[dict[str, Any]],
    *,
    job_dir: Path,
    seed: int = 0,
    label: Optional[str] = None,
    columns: Optional[list[dict[str, Any]]] = None,
    timeout_seconds: int = SCRIPT_SECONDS,
    cancel: Optional[threading.Event] = None,
    aux: Optional[dict[str, str]] = None,
) -> JobResult:
    """Run one complete job in one worker process."""

    if not frames:
        raise invalid("a preprocessing job needs at least one split")
    job_dir = Path(job_dir).resolve()
    documents = _build_document(steps)
    job = _write_job(job_dir, frames, documents, seed, label, columns or [], aux)
    job_path = job_dir / "job.json"
    result_path = job_dir / "result.json"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PYTHON_DIR) + os.pathsep + environment.get("PYTHONPATH", "")
    process = subprocess.Popen(
        _worker_command(job_path, result_path),
        cwd=str(PYTHON_DIR),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    readers = [
        threading.Thread(
            target=_drain, args=(process.stdout, LOG_BYTES, stdout_lines), daemon=True
        ),
        threading.Thread(
            target=_drain, args=(process.stderr, LOG_BYTES, stderr_lines), daemon=True
        ),
    ]
    for reader in readers:
        reader.start()
    try:
        deadline = time.monotonic() + max(0, int(timeout_seconds))
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                _terminate(process)
                raise cancelled("the preprocessing job was cancelled")
            if time.monotonic() > deadline:
                _terminate(process)
                raise resource_limit(
                    "the preprocessing job exceeded its time budget",
                    f"script_seconds is {timeout_seconds}",
                )
            time.sleep(POLL_SECONDS)
    finally:
        for reader in readers:
            reader.join(timeout=5)
    stderr = "".join(stderr_lines)
    if not result_path.is_file():
        detail = stderr.strip().splitlines()[-1] if stderr.strip() else "the worker exited without a result"
        raise internal("the python worker did not produce a result", detail)
    try:
        document = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise internal("the python worker result is not readable", str(error)) from error
    if not document.get("ok"):
        _raise_worker_error(document)
    produced = list(document.get("frames") or job["splits"])
    tables = {}
    for split in produced:
        tables[split] = fdtab.read_table(job_dir / f"out-{split}.jsonl")
    return JobResult(
        frames=tables,
        steps=list(document.get("steps") or []),
        logs=list(document.get("logs") or []),
        duration_ms=int(document.get("duration_ms") or 0),
    )
