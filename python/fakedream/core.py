"""Workspace lifecycle, inventory and job bookkeeping.

This is the only module that writes ``workspace.json`` and the only place that
decides what "stage" a workspace is in.  Commands call into it; HTTP read routes
call into it; nothing else touches metadata directly.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import Config
from .db import Database
from .errors import (
    CommandError,
    ErrorCode,
    conflict,
    invalid,
)
from .events import EventHub, JobLog
from .jobs import JobHandle, JobRegistry
from .layout import (
    BOOKKEEPING,
    DIRECTORY_KEYS,
    Layout,
    WorkspacePaths,
    directory_summary,
    directory_totals,
    has_link,
    is_link,
    iter_temporary,
    replace_with_retry,
    temporary_path,
    validate_workspace_name,
)
from .times import duration_ms, now, now_iso

LOGGER = logging.getLogger("fakedream.core")


@dataclass
class Stage:
    name: str
    summary: str

    def to_json(self) -> dict[str, str]:
        return {"name": self.name, "summary": self.summary}


class WorkspaceService:
    def __init__(
        self,
        layout: Layout,
        config: Config,
        hub: Optional[EventHub] = None,
    ) -> None:
        self.layout = layout
        self.config = config
        self.hub = hub
        self.jobs = JobRegistry()

    # -- metadata -------------------------------------------------------
    def _read_metadata(self, paths: WorkspacePaths) -> dict[str, Any]:
        if not paths.metadata.is_file():
            return {}
        try:
            document = json.loads(paths.metadata.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A half-written file from a crash must not hide every workspace: it
            # is treated as absent and rebuilt by ``existing`` or ``create``.
            return {}
        return document if isinstance(document, dict) else {}

    def _write_metadata(self, paths: WorkspacePaths, document: dict[str, Any]) -> None:
        paths.metadata.parent.mkdir(parents=True, exist_ok=True)
        temporary = temporary_path(paths.metadata)
        temporary.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        replace_with_retry(temporary, paths.metadata)

    def ensure_default(self) -> WorkspacePaths:
        paths = self.layout.workspace("default")
        if not paths.root.exists():
            self.create("default", "default workspace")
        return paths

    # -- CRUD -----------------------------------------------------------
    def create(self, name: str, description: str, *, if_exists: bool = False) -> WorkspacePaths:
        validate_workspace_name(name)
        paths = self.layout.workspace(name)
        if paths.root.exists():
            if not if_exists:
                raise conflict(
                    f"workspace '{name}' already exists",
                    str(paths.root),
                )
            self.layout.init_workspace(name, description)
            document = self._read_metadata(paths)
            if not document:
                self._write_metadata(
                    paths,
                    {
                        "name": name,
                        "description": description or f"workspace {name}",
                        "created_at": now_iso(),
                        "updated_at": now_iso(),
                    },
                )
            return paths
        self.layout.init_workspace(name, description)
        stamp = now_iso()
        self._write_metadata(
            paths,
            {
                "name": name,
                "description": description or f"workspace {name}",
                "created_at": stamp,
                "updated_at": stamp,
            },
        )
        return paths

    def existing(self, name: str) -> WorkspacePaths:
        paths = self.layout.existing_workspace(name)
        if not self._read_metadata(paths):
            self.layout.init_workspace(name, "")
            self._write_metadata(
                paths,
                {
                    "name": name,
                    "description": f"workspace {name}",
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                },
            )
        return paths

    def copy(self, source_name: str, target_name: str, description: str = "") -> WorkspacePaths:
        """Clone a whole workspace, including data, models and bookkeeping."""

        source = self.existing(source_name)
        validate_workspace_name(target_name)
        if target_name == source_name:
            raise conflict(
                "a workspace cannot be copied onto itself",
                "choose a different target name",
            )
        target = self.layout.workspace(target_name)
        if target.root.exists():
            raise conflict(
                f"workspace '{target_name}' already exists",
                "choose another target name or remove it first",
            )
        if self.jobs.active(source_name):
            raise conflict(
                f"workspace '{source_name}' has a running job",
                "wait for the job to finish or stop it before copying",
            )
        if is_link(source.root) or has_link(source.root):
            raise conflict(
                f"workspace '{source_name}' is or contains symbolic links or junctions",
                "remove them before copying; a clone must stay inside its own directory",
            )
        try:
            shutil.copytree(source.root, target.root, symlinks=True)
            # Job scratch space is not part of the workspace's durable state.
            shutil.rmtree(target.root / "meta" / "tmp", ignore_errors=True)
            metadata = self._read_metadata(source)
            copied_description = description or str(metadata.get("description") or "")
            self.layout.init_workspace(target_name, copied_description)
            stamp = now_iso()
            self._write_metadata(
                target,
                {
                    "name": target_name,
                    "description": copied_description or f"workspace {target_name}",
                    "created_at": stamp,
                    "updated_at": stamp,
                },
            )
        except Exception:
            shutil.rmtree(target.root, ignore_errors=True)
            raise
        return target

    def database(self, paths: WorkspacePaths) -> Database:
        return Database(paths.database)

    def touch(self, paths: WorkspacePaths) -> None:
        document = self._read_metadata(paths) or {"name": paths.name}
        document["updated_at"] = now_iso()
        self._write_metadata(paths, document)

    def remove(self, name: str, *, force: bool = False) -> dict[str, Any]:
        paths = self.existing(name)
        summary = directory_summary(paths)
        blocking = self._blocking_files(paths)
        if blocking and not force:
            raise conflict(
                f"workspace '{name}' still contains {len(blocking)} file(s)",
                "re-run with force=1 to delete it together with its content",
            )
        if paths.root.name == "default" and not force:
            raise conflict(
                "the default workspace is never removed without force=1",
                "pass force=1 if you really mean it",
            )
        self.layout.remove_workspace(name)
        return {
            "name": name,
            "removed": True,
            "files_removed": sum(item["file_count"] for item in summary.values()),
            "bytes_removed": sum(item["bytes"] for item in summary.values()),
        }

    def _blocking_files(self, paths: WorkspacePaths) -> list[str]:
        blocking: list[str] = []
        tmp_root = paths.root / "meta" / "tmp"
        for current, dirnames, names in os.walk(paths.root):
            directory = Path(current)
            if directory == tmp_root or tmp_root in directory.parents:
                dirnames[:] = []
                continue
            dirnames[:] = [
                name for name in dirnames if not is_link(directory / name)
            ]
            for name in names:
                entry = directory / name
                if entry.is_symlink() or not entry.is_file():
                    continue
                relative = entry.relative_to(paths.root).as_posix()
                if relative in BOOKKEEPING or relative.endswith((".db-wal", ".db-shm")):
                    continue
                if name.startswith(".tmp-"):
                    continue
                blocking.append(relative)
        return blocking

    def _blocking_count(self, paths: WorkspacePaths) -> int:
        """Count the files that block a non-forced delete without listing them."""

        count = 0
        tmp_root = paths.root / "meta" / "tmp"
        for current, dirnames, names in os.walk(paths.root):
            directory = Path(current)
            if directory == tmp_root or tmp_root in directory.parents:
                dirnames[:] = []
                continue
            dirnames[:] = [
                name for name in dirnames if not is_link(directory / name)
            ]
            for name in names:
                entry = directory / name
                if entry.is_symlink() or not entry.is_file():
                    continue
                relative = entry.relative_to(paths.root).as_posix()
                if relative in BOOKKEEPING or relative.endswith((".db-wal", ".db-shm")):
                    continue
                if name.startswith(".tmp-"):
                    continue
                count += 1
        return count

    # -- views ----------------------------------------------------------
    def stage(
        self, paths: WorkspacePaths, totals: Optional[dict[str, dict[str, object]]] = None
    ) -> Stage:
        totals = totals or directory_totals(paths)
        database = self.database(paths)
        infer_results = int(totals["infer/result"]["file_count"])
        if infer_results:
            return Stage("scored", f"{infer_results} inference result(s)")
        committed = database.committed_count() if database.exists else 0
        if committed > 0:
            return Stage(
                "committed",
                f"{committed} committed model(s): ready to infer",
            )
        models = int(totals["models"]["file_count"])
        if models:
            return Stage("trained", f"{models} trained model(s): commit the ones to keep")
        if paths.handoff.is_file():
            return Stage("preprocessed", "hand-off database present: run train next")
        datasets = int(totals["data"]["file_count"])
        if datasets:
            return Stage("has-data", f"{datasets} dataset file(s): run preprocess next")
        return Stage("empty", "no dataset yet: put a CSV in data/ or upload one")

    def counts(
        self, paths: WorkspacePaths, totals: Optional[dict[str, dict[str, object]]] = None
    ) -> dict[str, int]:
        totals = totals or directory_totals(paths)
        return {
            "datasets": int(totals["data"]["file_count"]),
            "models": int(totals["models"]["file_count"]),
            "infer_inputs": int(totals["infer/data"]["file_count"]),
            "infer_results": int(totals["infer/result"]["file_count"]),
            "evaluations": int(totals["evaluations"]["file_count"]),
            "log": int(totals["log"]["file_count"]),
            "preprocessed": int(totals["preprocessed"]["file_count"]),
        }

    def operations(
        self,
        paths: WorkspacePaths,
        *,
        dataset_count: Optional[int] = None,
        has_handoff: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        if dataset_count is None:
            dataset_count = int(directory_totals(paths)["data"]["file_count"])
        if has_handoff is None:
            has_handoff = paths.handoff.is_file()
        database = self.database(paths)
        uncommitted = (
            len([row for row in database.models(committed=False)])
            if database.exists
            else 0
        )
        committed = database.committed_count() if database.exists else 0
        preprocess_reason = "" if dataset_count else "no dataset in data/ yet"
        train_reason = "" if has_handoff else "run preprocess first"
        commit_reason = "" if uncommitted else "no uncommitted models"
        infer_reason = "" if committed else "commit at least one model first"
        return [
            _operation(
                "preprocess",
                "turn the raw datasets into the train/verify/test hand-off",
                preprocess_reason,
            ),
            _operation("train", "fit one or more algorithms on the hand-off", train_reason),
            _operation(
                "hyper-search",
                "search hyper-parameters on the validation split",
                train_reason,
            ),
            _operation("commit", "commit or withdraw the models used for inference", commit_reason),
            _operation("infer", "score a split or an uploaded file", infer_reason),
        ]

    def context(self, name: str, *, refresh: bool = False) -> dict[str, Any]:
        paths = self.existing(name)
        if refresh:
            self.touch(paths)
        document = self._read_metadata(paths)
        totals = directory_totals(paths)
        directories = [
            {
                "key": key,
                "path": totals[key]["path"],
                "purpose": totals[key]["purpose"],
                "exists": totals[key]["exists"],
                "file_count": totals[key]["file_count"],
                "bytes": totals[key]["bytes"],
                "created_up_front": True,
            }
            for key in DIRECTORY_KEYS
        ]
        counts = self.counts(paths, totals)
        has_handoff = paths.handoff.is_file()
        payload = {
            "name": name,
            "description": document.get("description", ""),
            "path": str(paths.root),
            "created_at": document.get("created_at", ""),
            "updated_at": document.get("updated_at", ""),
            "has_metadata": bool(document),
            "is_default": name == "default",
            "stage": self.stage(paths, totals).to_json(),
            "counts": {
                "log": counts["log"],
                "meta": int(totals["meta"]["file_count"]),
                "meta/scripts": int(totals["meta/scripts"]["file_count"]),
                "data": counts["datasets"],
                "preprocessed": counts["preprocessed"],
                "models": counts["models"],
                "evaluations": counts["evaluations"],
                "infer/data": counts["infer_inputs"],
                "infer/result": counts["infer_results"],
            },
            "directories": directories,
            "operations": self.operations(
                paths, dataset_count=counts["datasets"], has_handoff=has_handoff
            ),
            "has_handoff": has_handoff,
            "has_database": paths.database.is_file(),
        }
        return payload

    def inventory(self, name: str) -> dict[str, Any]:
        paths = self.existing(name)
        summary = directory_summary(paths)
        total_files = sum(item["file_count"] for item in summary.values())
        total_bytes = sum(item["bytes"] for item in summary.values())
        blocking = self._blocking_count(paths)
        directories: dict[str, Any] = {}
        for key in DIRECTORY_KEYS:
            item = summary[key]
            directories[key] = {
                "path": item["path"],
                "exists": item["exists"],
                "file_count": item["file_count"],
                "bytes": item["bytes"],
                "files": [
                    {
                        "name": file["name"],
                        "bytes": file["bytes"],
                        "bookkeeping": file["bookkeeping"],
                    }
                    for file in item["files"]
                ],
                "hidden_files": item["hidden_files"],
                "nested_files": sum(1 for file in item["files"] if "/" in file["name"]),
            }
        return {
            "name": name,
            "total_files": total_files,
            "total_bytes": total_bytes,
            "nested_files": sum(
                item["nested_files"] for item in directories.values()
            ),
            "blocking_files": blocking,
            "directories": directories,
        }

    def files(self, name: str, target: str = "data") -> dict[str, Any]:
        """List one fixed directory; the data page must not walk the model store."""

        if target not in DIRECTORY_KEYS:
            raise invalid(
                f"unknown workspace directory '{target}'",
                "use: " + ", ".join(DIRECTORY_KEYS),
            )
        paths = self.existing(name)
        item = directory_summary(paths, keys=[target])[target]
        return {
            "name": name,
            "target": target,
            "file_count": item["file_count"],
            "bytes": item["bytes"],
            "files": [
                {
                    "name": file["name"],
                    "bytes": file["bytes"],
                    "bookkeeping": file["bookkeeping"],
                }
                for file in item["files"]
            ],
        }

    def list(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for name in self.layout.workspace_names():
            paths = self.layout.workspace(name)
            document = self._read_metadata(paths)
            totals = directory_totals(paths)
            counts = self.counts(paths, totals)
            rows.append(
                {
                    "name": name,
                    "description": document.get("description", ""),
                    "path": str(paths.root),
                    "has_metadata": bool(document),
                    "exists": paths.root.exists(),
                    "counts": {
                        "datasets": counts["datasets"],
                        "models": counts["models"],
                        "infer_inputs": counts["infer_inputs"],
                        "infer_results": counts["infer_results"],
                    },
                    "has_handoff": paths.handoff.is_file(),
                    "has_database": paths.database.is_file(),
                    "stage": self.stage(paths, totals).to_json(),
                    "is_default": name == "default",
                    "directories": {
                        key: int(totals[key]["file_count"]) for key in DIRECTORY_KEYS
                    },
                }
            )
        return {
            "data_root": str(self.layout.root),
            "default_workspace": "default",
            "count": len(rows),
            "workspaces": rows,
        }

    # -- recovery -------------------------------------------------------
    def recover(self) -> dict[str, int]:
        cleaned = 0
        failed = 0
        stamp = now_iso()
        for name in self.layout.workspace_names():
            paths = self.layout.workspace(name)
            if is_link(paths.root):
                # Sweeping through a linked root would clean files (and jobs)
                # that belong outside the data root.
                continue
            for leftover in iter_temporary(paths):
                if leftover.is_dir():
                    shutil.rmtree(leftover, ignore_errors=True)
                    cleaned += 1
                elif leftover.is_file():
                    leftover.unlink(missing_ok=True)
                    cleaned += 1
            database = self.database(paths)
            if database.exists:
                failed += database.recover_running_jobs(stamp)
        return {"tmp_removed": cleaned, "jobs_failed": failed}


def _operation(command: str, summary: str, reason: str) -> dict[str, Any]:
    document = {
        "command": command,
        "operation": command,
        "action": "",
        "summary": summary,
        "available": not reason,
    }
    if reason:
        document["reason"] = reason
    return document


class JobScope:
    """A job row plus its NDJSON log file."""

    def __init__(
        self,
        *,
        service: WorkspaceService,
        paths: WorkspacePaths,
        hub: Optional[EventHub],
        operation: str,
        action: str,
        params: dict[str, Any],
        log_relative: str,
    ) -> None:
        self.service = service
        self.paths = paths
        self.hub = hub
        self.operation = operation
        self.action = action
        self.params = params
        self.job_id = ""
        self.log_relative = log_relative
        self.log_path = paths.root / log_relative
        self.started = now()
        self.database = service.database(paths)
        self.job_log: Optional[JobLog] = None
        self.finished = False
        self.handle: Optional[JobHandle] = None

    def __enter__(self) -> "JobScope":
        from .times import new_job_id

        suffix = None
        self.job_id = new_job_id(self.operation, suffix=suffix)
        self.log_relative = f"log/{self.job_id}.ndjson"
        self.log_path = self.paths.log_file(self.job_id)
        self.database.ensure_schema()
        self.database.insert_job(
            self.job_id,
            self.operation,
            self.action,
            self.started.isoformat(timespec="seconds"),
            self.params,
            self.log_relative,
        )
        self.handle = self.service.jobs.register(self.paths.name, self.job_id)
        self.job_log = JobLog(self.log_path, self.hub, self.operation)
        self.log("info", f"{self.operation} started")
        if self.hub is not None:
            self.hub.progress(self.operation, 0, 1, "started")
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        try:
            if self.finished:
                return False
            if exc is None:
                try:
                    self.succeed({})
                except BaseException as failure:
                    self.fail(failure)
                    raise
            else:
                self.fail(exc)
            return False
        finally:
            if self.handle is not None:
                self.service.jobs.release(self.paths.name, self.job_id)

    # -- logging --------------------------------------------------------
    def log(self, level: str, message: str, **fields: Any) -> None:
        if self.job_log is not None:
            self.job_log.write(level, message, **fields)

    def progress(self, current: int, total: int, message: str = "") -> None:
        if self.hub is not None:
            self.hub.progress(self.operation, current, total, message or None)

    def checkpoint(self) -> None:
        """Raise ``kCancelled`` if the user asked this job to stop."""

        if self.handle is not None:
            self.handle.checkpoint()

    # -- completion -----------------------------------------------------
    def succeed(self, result: dict[str, Any]) -> dict[str, Any]:
        # A stop request can arrive while the last long call is still running.
        # Never report that race as success.
        self.checkpoint()
        self.finished = True
        duration = duration_ms(self.started)
        payload = dict(result)
        payload.setdefault("job_id", self.job_id)
        payload.setdefault("stage", self.operation)
        payload.setdefault("duration_ms", duration)
        payload.setdefault("log_path", self.log_relative)
        self.database.finish_job(self.job_id, now_iso(), payload)
        self.log("info", f"{self.operation} finished in {duration} ms")
        if self.job_log is not None:
            self.job_log.close()
        if self.hub is not None:
            self.hub.progress(self.operation, 1, 1, "finished")
        return payload

    def fail(self, error: BaseException) -> None:
        self.finished = True
        stopped = self.handle is not None and self.handle.requested
        if isinstance(error, CommandError):
            code = error.code.code
            message = error.message
            stopped = stopped or error.code == ErrorCode.kCancelled
        else:
            code, message = ErrorCode.kInternal.code, f"{type(error).__name__}: {error}"
        if stopped:
            self.database.cancel_job(self.job_id, now_iso())
            self.log("warning", message)
        else:
            self.database.fail_job(self.job_id, now_iso(), code, message)
            self.log("error", message)
        if self.job_log is not None:
            self.job_log.close()



@contextmanager
def job_scope(
    *,
    service: WorkspaceService,
    name: str,
    operation: str,
    action: str,
    params: dict[str, Any],
) -> Iterator[JobScope]:
    paths = service.existing(name)
    scope = JobScope(
        service=service,
        paths=paths,
        hub=service.hub,
        operation=operation,
        action=action,
        params=params,
        log_relative="",
    )
    with scope as entered:
        yield entered
