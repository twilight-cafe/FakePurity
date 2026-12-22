"""Every HTTP route that is not the command channel.

Read-only views share one rule: they never change state and they never invent numbers.
When something is missing they say so with a flag (``has_database``, ``has_handoff``)
rather than a 404, because "not trained yet" and "no such workspace" are different
answers.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .. import VERSION, MAJOR, MINOR, PATCH, build_string
from ..capabilities import capabilities_document
from ..model_envelope import FORMAT
from ..commands.handlers import AppContext, commands_document, dispatch
from ..data.handoff import read_meta, read_split, table_names
from ..data.kinds import label_text
from ..data.table import Table, read_table
from ..errors import (
    CommandError,
    ErrorCode,
    conflict,
    invalid,
    not_found,
    not_implemented,
    parse_error,
)
from ..hashing import sha256_bytes, sha256_file, is_hash
from ..train.metrics import compute as compute_metrics
from ..layout import (
    ensure_path_fits,
    replace_with_retry,
    safe_filename,
    temporary_path,
)
from .server import Request, Response, Router, json_response, ok

SPLITS = ("train", "verify", "test")


def build_router(ctx: AppContext) -> Router:
    router = Router()

    # -- system ---------------------------------------------------------
    router.get("/v1/health", lambda request: ok(_health(ctx)))
    router.get("/v1/version", lambda request: ok(_version()))
    router.get("/v1/commands", lambda request: ok(commands_document()))
    router.get("/v1/capabilities", lambda request: ok(capabilities_document()))
    router.get("/v1/help", lambda request: ok(_help(ctx, request)))
    router.post("/v1/command", lambda request: _command(ctx, request))

    # -- workspaces -----------------------------------------------------
    router.get("/v1/workspaces", lambda request: ok(ctx.service.list()))
    router.post("/v1/workspaces", lambda request: _create_workspace(ctx, request))
    router.get("/v1/workspaces/:name", lambda request: ok(ctx.service.context(request.params["name"])))
    router.get(
        "/v1/workspaces/:name/context",
        lambda request: ok(ctx.service.context(request.params["name"])),
    )
    router.get(
        "/v1/workspaces/:name/inventory",
        lambda request: ok(ctx.service.inventory(request.params["name"])),
    )
    router.get(
        "/v1/workspaces/:name/files",
        lambda request: ok(
            ctx.service.files(request.params["name"], request.q("target", "data"))
        ),
    )
    router.delete("/v1/workspaces/:name", lambda request: _delete_workspace(ctx, request))
    router.post("/v1/workspaces/:name/files", lambda request: _upload(ctx, request))
    router.delete("/v1/workspaces/:name/files", lambda request: _delete_file(ctx, request))

    # -- views ----------------------------------------------------------
    router.get("/v1/workspaces/:name/models", lambda request: ok(_models(ctx, request)))
    router.delete(
        "/v1/workspaces/:name/models/:hash",
        lambda request: ok(_delete_model(ctx, request)),
    )
    router.get(
        "/v1/workspaces/:name/models/:hash/evaluation",
        lambda request: ok(_evaluation(ctx, request)),
    )
    router.get("/v1/workspaces/:name/jobs", lambda request: ok(_jobs(ctx, request)))
    router.post(
        "/v1/workspaces/:name/jobs/:job_id/cancel",
        lambda request: ok(_cancel_job(ctx, request)),
    )
    router.get("/v1/workspaces/:name/inferences", lambda request: ok(_inferences(ctx, request)))
    router.get(
        "/v1/workspaces/:name/inferences/:hash",
        lambda request: ok(_inference_rows(ctx, request)),
    )
    router.get("/v1/workspaces/:name/handoff", lambda request: ok(_handoff(ctx, request)))
    router.get("/v1/workspaces/:name/dataset", lambda request: ok(_dataset(ctx, request)))
    router.get("/v1/workspaces/:name/scripts", lambda request: ok(_scripts(ctx, request)))
    router.get("/v1/workspaces/:name/search", lambda request: ok(_search(ctx, request)))
    router.get("/v1/history", lambda request: ok(_history(ctx, request)))
    router.get("/v1/events", lambda request: _events(ctx, request))
    router.add("HEAD", "/v1/events", lambda request: _events_head(ctx, request))
    return router


# --------------------------------------------------------------------------
# system
# --------------------------------------------------------------------------


def _health(ctx: AppContext) -> dict[str, Any]:
    import os

    return {
        "status": "ok",
        "version": VERSION,
        "build": build_string(),
        "pid": os.getpid(),
        "subscribers": ctx.hub.subscriber_count if ctx.hub is not None else 0,
        "data_root": str(ctx.layout.root),
        "workspaces": len(ctx.layout.workspace_names()),
        "events": ctx.hub is not None,
    }


def _version() -> dict[str, Any]:
    # REFACTOR §5.2: the three identities a client negotiates before it does
    # anything else.  `model_format` is the envelope generation, not the build.
    return {
        "version": VERSION,
        "build": build_string(),
        "major": MAJOR,
        "minor": MINOR,
        "patch": PATCH,
        "api": "1",
        "model_format": FORMAT,
        "abi": 1,
    }


def _help(ctx: AppContext, request: Request) -> dict[str, Any]:
    from ..commands.registry import help_for

    return {"text": help_for(request.q("command"))}


def _command(ctx: AppContext, request: Request) -> Response:
    document = request.json()
    if not isinstance(document, dict):
        raise invalid("the request body must be a JSON object")
    command = document.get("name")
    if command is None:
        command = document.get("command")
    if not command:
        raise invalid("the request body needs a 'name'")
    # An absent `args` is an empty object; anything else present is handed to
    # the command binder so a non-object is rejected instead of coerced.
    args = document.get("args")
    if args is None:
        args = {}
    try:
        data = dispatch(ctx, str(command), args)
    except CommandError as error:
        from ..errors import error_envelope

        return json_response(error_envelope(error, command_path=True), status=error.code.http_status)
    if ctx.hub is not None:
        ctx.hub.result(str(command), True, 0, data if isinstance(data, dict) else {})
    return ok(data)


def _create_workspace(ctx: AppContext, request: Request) -> Response:
    document = request.json()
    if not isinstance(document, dict):
        raise invalid("the body must be a JSON object")
    name = document.get("name")
    if not name:
        raise invalid("a workspace needs a name")
    if_exists = bool(document.get("if_exists", False))
    paths = ctx.service.create(
        str(name), str(document.get("description") or f"workspace {name}"), if_exists=if_exists
    )
    return json_response({"ok": True, "data": ctx.service.context(paths.name)}, status=201)


def _delete_workspace(ctx: AppContext, request: Request) -> Response:
    name = request.params["name"]
    ctx.service.existing(name)
    result = ctx.service.remove(name, force=request.flag("force"))
    return ok(result)


# --------------------------------------------------------------------------
# upload
# --------------------------------------------------------------------------

UPLOAD_TARGETS = ("data", "infer/data", "meta/scripts")


def _upload(ctx: AppContext, request: Request) -> Response:
    paths = ctx.service.existing(request.params["name"])
    target = request.q("target") or ""
    if target not in UPLOAD_TARGETS:
        raise invalid(
            f"target '{target}' is not uploadable",
            "use data, infer/data or meta/scripts",
        )
    if not request.body:
        raise invalid("the request body is empty")
    if target == "data":
        name = safe_filename(request.q("name") or "upload.bin")
        destination = paths.sub("data") / name
        overwrite = request.flag("overwrite")
        if destination.exists() and not overwrite:
            raise conflict(
                f"file '{name}' already exists in data/",
                "pass overwrite=1 to replace it",
            )
    elif target == "infer/data":
        name = safe_filename(request.q("name") or "upload.csv")
        digest = sha256_bytes(request.body)
        suffix = Path(name).suffix.lower() or ".csv"
        destination = paths.infer_input(digest).with_suffix(suffix)
        from ..uploads import record as record_upload

        record_upload(paths, digest, name)
        if destination.exists():
            return json_response(
                {
                    "ok": True,
                    "data": {
                        "workspace": paths.name,
                        "target": target,
                        "name": destination.name,
                        "bytes": len(request.body),
                        "sha256": digest,
                        "path": str(destination),
                        "created": False,
                        "replaced": False,
                    },
                },
                status=201,
            )
    else:
        name = safe_filename(request.q("name") or "step.py")
        if not name.endswith(".py"):
            raise invalid("user scripts must end with .py", name)
        destination = paths.script_file(name)
        if destination.exists() and not request.flag("overwrite"):
            raise conflict(
                f"script '{name}' already exists",
                "pass overwrite=1 to replace it",
            )
    ensure_path_fits(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existed = destination.exists()
    temporary = temporary_path(destination)
    temporary.write_bytes(request.body)
    replace_with_retry(temporary, destination)
    payload = {
        "workspace": paths.name,
        "target": target,
        "name": destination.name,
        "bytes": len(request.body),
        "sha256": sha256_file(destination),
        "path": str(destination),
        "created": not existed,
        "replaced": existed,
    }
    return json_response({"ok": True, "data": payload}, status=201)


def _delete_file(ctx: AppContext, request: Request) -> Response:
    """Remove one dataset from data/.  Everything else belongs to a workspace."""

    paths = ctx.service.existing(request.params["name"])
    target = request.q("target") or ""
    if target != "data":
        raise invalid(
            f"target '{target}' cannot be deleted",
            "only a file in data/ can be deleted on its own; delete the workspace for the rest",
        )
    name = safe_filename(request.q("name") or "")
    destination = paths.sub("data") / name
    if not destination.is_file():
        raise not_found(
            f"dataset '{name}' does not exist",
            "list the files with GET /v1/workspaces/<name>/inventory",
        )
    size = destination.stat().st_size
    destination.unlink()
    return ok(
        {
            "workspace": paths.name,
            "target": target,
            "name": name,
            "path": str(destination),
            "bytes": size,
            "removed": True,
        }
    )


# --------------------------------------------------------------------------
# database views
# --------------------------------------------------------------------------


def _models(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    database = ctx.service.database(paths)
    offset, limit = request.page(default_limit=100, max_limit=500)
    committed = _optional_flag(request.q("committed"))
    is_best = _optional_flag(request.q("is_best"))
    algorithm = request.q("algorithm")
    if not database.exists:
        return {
            "workspace": paths.name,
            "has_database": False,
            "count": 0,
            "committed_count": 0,
            "matched": 0,
            "offset": offset,
            "limit": limit,
            "models": [],
        }
    total = len(database.models())
    matched = database.models(
        committed=committed, algorithm=algorithm, is_best=is_best
    )
    rows = []
    source_cache: dict[str, str] = {}
    for record in matched[offset : offset + limit]:
        metrics = _decode(record["metrics_json"])
        params = _decode(record["params_json"])
        columns = _decode(record["columns_json"]) or []
        features = [
            str(column.get("name"))
            for column in columns
            if isinstance(column, dict) and column.get("role") == "feature"
        ]
        path = paths.model_file(record["hash"])
        rows.append(
            {
                "hash": record["hash"],
                "library": record["library"],
                "algorithm": record["algorithm"],
                "applied_job": record["applied_job"],
                "trained_job": record["trained_job"],
                "data_source": _model_data_source(database, record["applied_job"], source_cache),
                "features": features,
                "columns": columns,
                "is_best": bool(record["is_best"]),
                "committed": bool(record["committed"]),
                "committed_at": record["committed_at"],
                "created_at": record["created_at"],
                "search_job": record["search_job"],
                "params": params,
                "params_json": record["params_json"],
                "metrics": metrics,
                "metrics_json": record["metrics_json"],
                "labels": _decode(record["labels_json"]) or [],
                "file": {
                    "name": path.name,
                    "exists": path.is_file(),
                    "bytes": path.stat().st_size if path.is_file() else 0,
                },
            }
        )
    return {
        "workspace": paths.name,
        "has_database": True,
        "count": total,
        "committed_count": database.committed_count(),
        "matched": len(matched),
        "offset": offset,
        "limit": limit,
        "models": rows,
    }


def _model_data_source(database: Any, applied_job: str, cache: dict[str, str]) -> str:
    """Source dataset recorded by the preprocessing job that produced the model."""
    if not applied_job:
        return ""
    if applied_job in cache:
        return cache[applied_job]
    source = ""
    job = database.job(applied_job)
    result = _decode(job["result_json"]) if job else None
    if isinstance(result, dict):
        source = str(result.get("source") or "")
        if not source:
            parts = result.get("parts") or []
            if parts and isinstance(parts[0], dict):
                source = str(parts[0].get("file") or "")
    cache[applied_job] = source
    return source


def _delete_model(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    digest = request.params["hash"]
    if not is_hash(digest):
        raise invalid(
            f"'{digest}' is not a content hash",
            "a model hash is 64 lowercase hexadecimal characters",
        )
    database = ctx.service.database(paths)
    record = database.model(digest)
    if record is None:
        raise not_found(f"model '{digest}' does not exist in this workspace")
    if record["committed"]:
        raise conflict(
            "a committed model cannot be deleted",
            "withdraw it on the evaluation page first, then delete it",
        )
    removed: list[str] = []
    for path in (paths.model_file(digest), paths.evaluation_file(digest)):
        if path.is_file():
            path.unlink()
            removed.append(path.relative_to(paths.root).as_posix())
    database.delete_model(digest)
    return {
        "workspace": paths.name,
        "deleted": digest,
        "files": removed,
        "count": len(database.models()),
    }


def _optional_flag(raw: Optional[str]) -> Optional[bool]:
    if raw is None or raw == "":
        return None
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise invalid(f"'{raw}' is not a boolean", "use 1/0 or true/false")


def _jobs(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    database = ctx.service.database(paths)
    offset, limit = request.page(default_limit=100, max_limit=500)
    status = request.q("status")
    if status is not None and status not in ("running", "succeeded", "failed", "cancelled"):
        raise invalid(
            f"status '{status}' is not a job status",
            "use running, succeeded, failed or cancelled",
        )
    if not database.exists:
        return {
            "workspace": paths.name,
            "has_database": False,
            "count": 0,
            "statuses": {},
            "matched": 0,
            "filtered_after_window": False,
            "offset": offset,
            "limit": limit,
            "jobs": [],
        }
    counts = database.job_counts()
    window = database.jobs(limit=limit, offset=offset)
    filtered = [row for row in window if status is None or row["status"] == status]
    rows = [
        {
            "job_id": row["job_id"],
            "operation": row["operation"],
            "action": row["action"],
            "status": row["status"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "state_hash": row["state_hash"],
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "log_path": row["log_path"],
            "params": _decode(row["params_json"]),
            "params_json": row["params_json"],
            "result": _decode(row["result_json"]),
            "result_json": row["result_json"],
            "stop_requested": row["status"] == "running"
            and ctx.service.jobs.requested(paths.name, row["job_id"]),
        }
        for row in filtered
    ]
    return {
        "workspace": paths.name,
        "has_database": True,
        "count": sum(counts.values()),
        "statuses": counts,
        "filtered_after_window": status is not None,
        "matched": len(rows),
        "offset": offset,
        "limit": limit,
        "jobs": rows,
    }


def _cancel_job(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    database = ctx.service.database(paths)
    job_id = request.params["job_id"]
    row = database.job(job_id) if database.exists else None
    if row is None:
        raise not_found(
            f"job '{job_id}' does not exist",
            "list the workspace jobs with GET /v1/workspaces/<name>/jobs",
        )
    if row["status"] != "running":
        raise conflict(
            f"job '{job_id}' is already {row['status']}",
            "only a running job can be stopped",
        )
    if not ctx.service.jobs.cancel(paths.name, job_id):
        raise conflict(
            f"job '{job_id}' is not running in this server process",
            "restart the task; jobs left behind by an earlier process cannot be stopped",
        )
    return {
        "workspace": paths.name,
        "job_id": job_id,
        "stop_requested": True,
        "job": {
            "job_id": row["job_id"],
            "operation": row["operation"],
            "action": row["action"],
            "status": row["status"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "state_hash": row["state_hash"],
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "log_path": row["log_path"],
            "params": _decode(row["params_json"]),
            "params_json": row["params_json"],
            "result": _decode(row["result_json"]),
            "result_json": row["result_json"],
            "stop_requested": True,
        },
        "text": f"stop requested for {job_id}",
    }


def _inferences(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    database = ctx.service.database(paths)
    offset, limit = request.page(default_limit=100, max_limit=500)
    if not database.exists:
        return {
            "workspace": paths.name,
            "has_database": False,
            "count": 0,
            "offset": offset,
            "limit": limit,
            "inferences": [],
        }
    rows = []
    for record in database.inferences(limit=limit, offset=offset):
        result_path = paths.infer_result(record["result_hash"])
        input_path = paths.infer_input(record["input_hash"])
        rows.append(
            {
                "result_hash": record["result_hash"],
                "input_hash": record["input_hash"],
                "input_name": record["input_name"],
                "model_hash": record["model_hash"],
                "job_id": record["job_id"],
                "row_count": record["row_count"],
                "columns": _decode(record["columns_json"]),
                "columns_json": record["columns_json"],
                "weights": _decode(record["weights_json"]),
                "created_at": record["created_at"],
                "files": {
                    "result": {
                        "name": result_path.name,
                        "exists": result_path.is_file(),
                        "bytes": result_path.stat().st_size if result_path.is_file() else 0,
                    },
                    "input": {
                        "name": input_path.name,
                        "exists": input_path.is_file(),
                        "bytes": input_path.stat().st_size if input_path.is_file() else 0,
                    },
                },
            }
        )
    return {
        "workspace": paths.name,
        "has_database": True,
        "count": database.inference_count(),
        "offset": offset,
        "limit": limit,
        "inferences": rows,
    }


PREDICTION_COLUMN = "model_prediction"


def _result_summary(
    columns: list[str], rows: list[list[str]], name: str, label: str
) -> dict[str, Any]:
    """Whole-file prediction counts and, when ground truth is present, quality metrics."""

    if PREDICTION_COLUMN not in columns:
        raise parse_error(
            f"inference result '{name}' has no '{PREDICTION_COLUMN}' column",
            "re-run inference to write predictions alongside the input columns",
        )
    index = columns.index(PREDICTION_COLUMN)
    label_column = (
        label
        if label and label != PREDICTION_COLUMN and label in columns
        else ""
    )
    pairs: list[tuple[str, str]] = []
    if label_column:
        label_index = columns.index(label_column)
        pairs = [
            (label_text(row[label_index]), label_text(row[index]))
            for row in rows
            if label_text(row[label_index]) and label_text(row[index])
        ]
    metrics: Optional[dict[str, Any]] = None
    if pairs:
        names = sorted({truth for truth, _guess in pairs} | {guess for _truth, guess in pairs})
        codes = {label_name: position for position, label_name in enumerate(names)}
        metrics = compute_metrics(
            [codes[truth] for truth, _guess in pairs],
            [codes[guess] for _truth, guess in pairs],
            names,
        )
    counts = Counter(row[index] for row in rows)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "prediction_column": PREDICTION_COLUMN,
        "predictions": [
            {"label": label, "count": count} for label, count in ordered
        ],
        "feature_columns": len(columns) - 1 - (1 if label_column else 0),
        "label_count": len(counts),
        "label_column": label_column,
        "labeled_rows": len(pairs),
        "metrics": metrics,
    }


def _inference_rows(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    digest = request.params["hash"]
    if not is_hash(digest):
        raise invalid(
            f"'{digest}' is not a content hash",
            "a result hash is 64 lowercase hexadecimal characters",
        )
    path = paths.infer_result(digest)
    if not path.is_file():
        raise not_found(f"inference result '{digest}' does not exist")
    offset, limit = request.page(default_limit=50, max_limit=5000)
    columns, rows = _read_csv_rows(path)
    page = rows[offset : offset + limit]
    return {
        "workspace": paths.name,
        "result_hash": digest,
        "offset": offset,
        "limit": limit,
        "total": len(rows),
        "columns": columns,
        "rows": [dict(zip(columns, row)) for row in page],
        "summary": _result_summary(
            columns,
            rows,
            path.name,
            str(read_meta(paths.handoff).get("label") or "") if paths.handoff.is_file() else "",
        ),
    }


def _read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        # Mirror the dataset reader: a blank line carries no fields and is not a row.
        rows = [row for row in csv.reader(handle) if row]
    if not rows:
        return [], []
    header = rows[0]
    body = rows[1:]
    for index, row in enumerate(body):
        if len(row) != len(header):
            raise parse_error(
                f"row {index + 2} of '{path.name}' does not match the header",
                f"{len(row)} fields, expected {len(header)}",
            )
    return header, body


def _handoff(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    requested = request.q("table")
    if requested is None and paths.handoff.is_file():
        available = table_names(paths.handoff)
        requested = "test" if "test" in available else "verify"
    table = requested or "test"
    if table not in SPLITS:
        raise invalid(f"'{table}' is not a split name", "use train, verify or test")
    offset, limit = request.page(default_limit=200, max_limit=5000)
    if not paths.handoff.is_file():
        return {
            "workspace": paths.name,
            "has_handoff": False,
            "source_job": "",
            "label": "",
            "tables": [],
            "table": table,
            "columns": [],
            "total": 0,
            "offset": offset,
            "limit": limit,
            "rows": [],
        }
    available = table_names(paths.handoff)
    if table not in available:
        raise not_found(
            f"the hand-off database has no '{table}' table",
            "available: " + ", ".join(available),
        )
    data = read_split(paths.handoff, table)
    rows = [
        _row_document(data, index) for index in range(offset, min(offset + limit, data.row_count))
    ]
    meta = read_meta(paths.handoff)
    return {
        "workspace": paths.name,
        "has_handoff": True,
        "source_job": meta.get("source_job", ""),
        "label": meta.get("label", ""),
        "tables": available,
        "table": table,
        "columns": [
            {"name": name, "kind": data.kinds.get(name, "text")} for name in data.names
        ],
        "total": data.row_count,
        "offset": offset,
        "limit": limit,
        "rows": rows,
    }


def _row_document(table: Table, index: int) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for name in table.names:
        value = table.frame[name].iloc[index]
        document[name] = _json_value(value)
    return document


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if value != value:
            return None
        return value
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _dataset(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    name = request.q("name")
    if not name:
        raise invalid("dataset needs name=<file in data/>")
    rows_requested = request.q("rows")
    try:
        rows = int(rows_requested) if rows_requested is not None else 200
    except ValueError as exc:
        raise invalid("rows must be an integer", str(rows_requested)) from exc
    if rows < 1 or rows > 2000:
        raise invalid("rows must be between 1 and 2000", str(rows))
    path = ctx.layout.dataset(paths, name)
    table = read_table(path, max_rows=rows, description="dataset")
    columns = []
    for column in table.names:
        series = table.frame[column]
        values = [label_text(value) for value in series if pd.notna(value)]
        distinct = sorted(set(values))
        truncated = len(distinct) > 50
        columns.append(
            {
                "name": column,
                "kind": table.kinds.get(column, "text"),
                "distinct": distinct[:50],
                "distinct_truncated": truncated,
                "nulls": int(series.isna().sum()),
            }
        )
    return {
        "workspace": paths.name,
        "name": name,
        "rows_sampled": table.row_count,
        "rows_requested": rows,
        "columns": columns,
    }


def _evaluation(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    digest = request.params["hash"]
    if not is_hash(digest):
        raise invalid(
            f"'{digest}' is not a content hash",
            "a model hash is 64 lowercase hexadecimal characters",
        )
    database = ctx.service.database(paths)
    if database.model(digest) is None:
        raise not_found(f"model '{digest}' does not exist in this workspace")
    offset, limit = request.page(default_limit=5000, max_limit=5000)
    requested_split = request.q("split")
    if requested_split is not None and requested_split not in SPLITS:
        raise invalid(
            f"'{requested_split}' is not a split name", "use train, verify or test"
        )
    path = paths.evaluation_file(digest)
    if not path.is_file():
        return {
            "workspace": paths.name,
            "model_hash": digest,
            "has_evaluation": False,
            "split": requested_split or "test",
            "splits": [],
            "total": 0,
            "correct": 0,
            "offset": offset,
            "limit": limit,
            "rows": [],
        }
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits = sorted({record["split"] for record in records})
    split = requested_split or (
        "test" if "test" in splits else "verify" if "verify" in splits else splits[0]
    )
    selected = [record for record in records if record["split"] == split]
    correct = sum(1 for record in selected if record.get("correct"))
    page = selected[offset : offset + limit]
    return {
        "workspace": paths.name,
        "model_hash": digest,
        "has_evaluation": True,
        "split": split,
        "splits": splits,
        "total": len(selected),
        "correct": correct,
        "offset": offset,
        "limit": limit,
        "rows": page,
    }


def _scripts(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    directory = paths.sub("meta/scripts")
    files = []
    if directory.exists():
        for entry in sorted(directory.iterdir()):
            if entry.is_file() and entry.suffix == ".py":
                files.append(
                    {
                        "name": entry.name,
                        "bytes": entry.stat().st_size,
                        "sha256": sha256_file(entry),
                    }
                )
    return {"workspace": paths.name, "count": len(files), "scripts": files}


def _search(ctx: AppContext, request: Request) -> dict[str, Any]:
    paths = ctx.service.existing(request.params["name"])
    database = ctx.service.database(paths)
    job_id = request.q("job_id")
    offset, limit = request.page(default_limit=500, max_limit=5000)
    if not database.exists:
        return {
            "workspace": paths.name,
            "has_database": False,
            "job_id": job_id or "",
            "count": 0,
            "offset": offset,
            "limit": limit,
            "trials": [],
        }
    if not job_id:
        # the newest search, not the search that happened to run the most trials
        latest = database.query(
            "SELECT job_id FROM search_trial ORDER BY rowid DESC LIMIT 1"
        )
        job_id = latest[0]["job_id"] if latest else ""
    trials = database.trials(job_id, limit=limit, offset=offset) if job_id else []
    return {
        "workspace": paths.name,
        "has_database": True,
        "job_id": job_id or "",
        "count": database.trial_count(job_id) if job_id else 0,
        "offset": offset,
        "limit": limit,
        "trials": [
            {
                "trial": row["trial"],
                "strategy": row["strategy"],
                "score": row["score"],
                "params": _decode(row["params_json"]),
                "status": row["status"],
                "error": row["error"],
                "model_hash": row["model_hash"],
                "duration_ms": row["duration_ms"],
            }
            for row in trials
        ],
    }


def _history(ctx: AppContext, request: Request) -> dict[str, Any]:
    workspace = request.q("workspace")
    if not workspace:
        raise invalid("history needs workspace=<name>")
    paths = ctx.service.existing(workspace)
    if not paths.handoff.is_file():
        raise not_found(
            "this workspace has no hand-off database",
            "run preprocess first",
        )
    meta = read_meta(paths.handoff)
    columns = meta.get("columns") or []
    if not columns:
        raise CommandError(
            ErrorCode.kDatabaseError,
            "the hand-off database has no column mapping",
            "run preprocess again to rebuild it",
        )
    date_field = next(
        (
            column["name"]
            for column in columns
            if column.get("kind") == "datetime" and column.get("role") != "ignored"
        ),
        "",
    )
    label_field = next(
        (column["name"] for column in columns if column.get("role") == "label"), ""
    )
    start = request.q("start_date")
    end = request.q("end_date")
    if (start or end) and not date_field:
        raise invalid(
            "this dataset has no datetime column, so date filters cannot apply",
            "drop start_date/end_date",
        )
    offset, limit = request.page(default_limit=100, max_limit=100)
    names = [column["name"] for column in columns if column["name"] != "split"]
    items: list[dict[str, Any]] = []
    total = 0
    cursor = 0
    page_end = offset + limit
    bounds: list[Any] = []
    for split in SPLITS:
        if split not in table_names(paths.handoff):
            continue
        table = read_split(paths.handoff, split)
        frame = table.frame
        parsed = None
        if date_field:
            parsed = pd.to_datetime(frame[date_field], errors="coerce", format="mixed")
            clean = parsed.dropna()
            if len(clean):
                bounds.append(clean.min())
                bounds.append(clean.max())
        indices: Any = range(table.row_count)
        if parsed is not None and (start or end):
            mask = pd.Series([True] * table.row_count)
            if start:
                mask &= parsed >= _parse_bound(start, "start_date")
            if end:
                boundary, inclusive = _end_boundary(end)
                mask &= parsed <= boundary if inclusive else parsed < boundary
            indices = [index for index, keep in enumerate(mask) if keep]
        total += len(indices)
        for index in indices:
            if offset <= cursor < page_end:
                document = {"split": split}
                for name in names:
                    document[name] = _json_value(frame[name].iloc[index])
                items.append(document)
            cursor += 1
    if date_field and bounds:
        bounds_start = min(bounds).strftime("%Y-%m-%d")
        bounds_end = max(bounds).strftime("%Y-%m-%d")
    else:
        bounds_start = ""
        bounds_end = ""
    return {
        "items": items,
        "total": total,
        "offset": offset,
        "limit": limit,
        "start_date": start or bounds_start,
        "end_date": end or bounds_end,
        "date_field": date_field,
        "label_field": label_field,
    }


def _parse_bound(raw: str, field: str) -> pd.Timestamp:
    try:
        value = pd.Timestamp(pd.to_datetime(raw))
    except (ValueError, TypeError) as exc:
        raise invalid(
            f"{field} '{raw}' is not a date",
            "use YYYY-MM-DD, or a full timestamp such as 2024-01-31T09:30:00",
        ) from exc
    if pd.isna(value):
        # pandas parses "nan" (and a few similar spellings) into NaT instead of
        # raising, which silently filtered every row out and looked like an
        # empty history rather than a bad bound.
        raise invalid(
            f"{field} '{raw}' is not a date",
            "use YYYY-MM-DD, or a full timestamp such as 2024-01-31T09:30:00",
        )
    if value.tzinfo is not None:
        # Hand-off timestamps are naive, and comparing a tz-aware bound against
        # them raises inside pandas (which used to surface as a 500).  Keep the
        # wall clock the caller wrote instead of shifting it to another zone.
        value = value.tz_localize(None)
    return value


def _end_boundary(raw: str) -> tuple[pd.Timestamp, bool]:
    """A date-only end date covers the whole day; a timestamp is inclusive as given."""

    value = _parse_bound(raw, "end_date")
    cleaned = raw.strip()
    if ":" not in cleaned and "T" not in cleaned and " " not in cleaned:
        return value + pd.Timedelta(days=1), False
    return value, True


# --------------------------------------------------------------------------
# events
# --------------------------------------------------------------------------


def _events(ctx: AppContext, request: Request) -> Response:
    from ..events import encode

    if ctx.hub is None:
        raise not_implemented("the event stream is disabled")
    subscriber = ctx.hub.subscribe()
    heartbeat = float(ctx.config["server.heartbeat_seconds"])

    def generate(write) -> None:
        import time

        write(encode({"event": "ready", "protocol": "ndjson/1"}))
        for event in ctx.hub.replay():
            write(encode(event))
        last = time.time()
        while not subscriber.closed:
            line = subscriber.pop(1.0)
            if line is not None:
                write(line)
                last = time.time()
                continue
            now = time.time()
            if heartbeat and now - last >= heartbeat:
                write(encode({"event": "heartbeat"}))
                last = now

    return Response(
        status=200,
        content_type="application/x-ndjson; charset=utf-8",
        stream=generate,
        on_close=lambda: ctx.hub.unsubscribe(subscriber),
    )


def _events_head(ctx: AppContext, request: Request) -> Response:
    if ctx.hub is None:
        raise not_implemented("the event stream is disabled")
    return Response(
        status=200,
        content_type="application/x-ndjson; charset=utf-8",
        body=b"",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


def _decode(document: Optional[str]) -> Any:
    if not document:
        return None
    try:
        return json.loads(document)
    except json.JSONDecodeError:
        return None
