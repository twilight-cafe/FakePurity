"""Every command handler in one module.

The HTTP layer only knows about :func:`dispatch`; the command layer knows about
workspaces, jobs and artefacts.  Responses always carry a ``text`` rendering of the
same data, so a client without a UI can still show something useful.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .. import VERSION, MAJOR, MINOR, PATCH, build_string
from ..config import Config, write_settings
from ..core import JobScope, WorkspaceService, job_scope
from ..data.columns import ROLE_FEATURE, assign_columns, to_json
from ..data.handoff import read_meta, write_handoff
from ..data.schema import normalize_schema, validate_table_schema
from ..data.table import Table, read_table
from ..errors import (
    CommandError,
    ErrorCode,
    conflict,
    invalid,
    io_error,
    not_found,
    preprocess_failed,
    training_failed,
)
from ..events import EventHub
from ..hashing import sha256_file, sha256_text
from ..layout import Layout, WorkspacePaths, write_text_atomic
from ..preprocess.catalog import step_catalog
from ..preprocess.pipeline import Pipeline, apply_columns, parse_steps
from ..search import runner as search_runner
from ..search.strategies import STRATEGIES
from ..times import duration_ms, now, now_iso
from ..train import trainer
from ..model_envelope import FORMAT
from ..train.metrics import METRIC_NAMES
from ..train.trainer import load_dataset
from ..train.specs import catalog as algorithm_catalog, get_algorithm
from .spec import ArgSpec, CommandSpec, help_text
from ..spec import MAX_SEED, ParamSpec

LOGGER = __import__("logging").getLogger("fakedream.commands")


@dataclass
class AppContext:
    layout: Layout
    config: Config
    service: WorkspaceService
    hub: Optional[EventHub]
    logger: Any


def _text(lines: Sequence[str]) -> str:
    return "\n".join(str(line) for line in lines)


# --------------------------------------------------------------------------
# system
# --------------------------------------------------------------------------


VERSION_SPEC = CommandSpec(
    name="version",
    summary="version and build identity",
    description="Reports the server version. With short=true only the version string is returned.",
    options=(
        ParamSpec("short", "boolean", default=False, description="return only the version"),
    ),
    examples=({"args": {}, "note": "full identity"},),
)


def cmd_version(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    data = {
        "version": VERSION,
        "build": build_string(),
        "major": MAJOR,
        "minor": MINOR,
        "patch": PATCH,
        "python": __import__("platform").python_version(),
    }
    if args.get("short"):
        return {"version": VERSION}
    data["text"] = f"FakeDream {VERSION}\n{build_string()}"
    return data


CONFIG_SPEC = CommandSpec(
    name="config",
    summary="show the effective configuration",
    description="Lists every setting with its value and where it came from (default, file, environment, command line).",
    positionals=(ArgSpec("key", description="only report this key"),),
)


def cmd_config(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    key = args.get("key")
    if key:
        entry = ctx.config.lookup(key)
        return {
            "key": entry.key,
            "value": entry.value,
            "source": entry.source,
            "description": entry.description,
            "text": f"{entry.key} = {entry.value} ({entry.source})",
        }
    entries = [
        {
            "key": entry.key,
            "value": entry.value,
            "source": entry.source,
            "description": entry.description,
        }
        for entry in ctx.config.entries()
    ]
    lines = [f"{entry['key']} = {entry['value']} ({entry['source']})" for entry in entries]
    return {"entries": entries, "text": _text(lines)}


CONFIG_SET_SPEC = CommandSpec(
    name="config-set",
    summary="write settings back to the configuration file",
    description="Writes key=value pairs to the file the configuration was read from, creating it when needed.",
    options=(
        ParamSpec("set", "string-list", required=True, description="key=value, repeatable"),
    ),
    examples=({"args": {"set": ["logging.level=debug"]}, "note": "raise the log level"},),
)


def cmd_config_set(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    target = ctx.config.file_path or ctx.layout.config_file
    document = write_settings(target, args["set"])
    from ..config import load_config

    reloaded = load_config(
        data_root=ctx.layout.root,
        config_path=target,
        env=ctx.config.environment,
        overrides=ctx.config.overrides,
    )
    ctx.config = reloaded
    ctx.service.config = reloaded
    lines = [f"wrote {len(document['applied'])} setting(s) to {document['file']}"]
    lines += [f"  {item['key']} = {item['value']}" for item in document["applied"]]
    document["text"] = _text(lines)
    return document


DIAGNOSE_SPEC = CommandSpec(
    name="diagnose",
    summary="self-check before a long run",
    description=(
        "Runs the built-in checks (version, command context, data root, workspace "
        "directories, workspace service and the event channel) and reports the "
        "combined result.  The alias is `doctor`."
    ),
    aliases=("doctor",),
)


def cmd_diagnose(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append({"name": "version", "ok": True, "detail": VERSION})
    checks.append(
        {
            "name": "command context",
            "ok": True,
            "detail": "configuration is attached",
        }
    )
    root = ctx.layout.root
    checks.append(
        {
            "name": "data root",
            "ok": root.exists(),
            "detail": f"{root} ({'exists' if root.exists() else 'missing'})",
        }
    )
    workspaces = ctx.layout.workspaces_dir
    checks.append(
        {
            "name": "workspaces",
            "ok": workspaces.exists(),
            "detail": f"{workspaces} ({len(ctx.layout.workspace_names())} workspace(s))",
        }
    )
    checks.append(
        {
            "name": "workspace service",
            "ok": True,
            "detail": "ready",
        }
    )
    checks.append(
        {
            "name": "event channel",
            "ok": True,
            "detail": "wired" if ctx.hub is not None else "not wired (events disabled)",
        }
    )
    lines = [
        f"[ {'ok' if check['ok'] else '!!'} ] {check['name']}: {check['detail']}"
        for check in checks
    ]
    return {
        "ok": all(check["ok"] for check in checks),
        "version": VERSION,
        "checks": checks,
        "text": _text(lines),
    }


SETTINGS_SPEC = CommandSpec(
    name="settings",
    summary="read or replace this workspace's saved settings",
    description=(
        "One JSON object per workspace, stored at meta/settings.json.  The console keeps "
        "the preprocessing recipe, the search plan and the inference defaults there; "
        "FakeDream stores the document without interpreting it.  action=get returns {} "
        "when nothing has been saved yet, action=set replaces the whole document."
    ),
    scope_workspace=True,
    options=(
        ParamSpec("action", "string", default="get", choices=("get", "set"), description="read or replace the document"),
        ParamSpec("document", "json", description="the settings object (action=set)"),
    ),
    examples=(
        {"args": {"workspace": "demo", "action": "get"}, "note": "read the saved settings"},
    ),
)


def cmd_settings(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    paths = ctx.service.existing(args["workspace"])
    target = paths.settings
    if (args.get("action") or "get") == "get":
        if not target.is_file():
            return {
                "settings": {},
                "exists": False,
                "path": str(target),
                "text": f"no settings saved in workspace '{paths.name}'",
            }
        try:
            document = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A truncated document is not worth a 500: report the same empty
            # answer as "never saved", which lets the next action=set heal it.
            return {
                "settings": {},
                "exists": False,
                "path": str(target),
                "text": f"settings file of workspace '{paths.name}' is unreadable; save it again",
            }
        if not isinstance(document, dict):
            return {
                "settings": {},
                "exists": False,
                "path": str(target),
                "text": f"settings file of workspace '{paths.name}' is not a JSON object; save it again",
            }
        return {
            "settings": document,
            "exists": True,
            "path": str(target),
            "text": json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False),
        }
    document = args.get("document")
    if document is None:
        raise invalid(
            "settings action=set needs the 'document' object",
            'add "document": {...} to args',
        )
    if not isinstance(document, dict):
        raise invalid(
            "settings document must be a JSON object",
            f"got {type(document).__name__}",
        )
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        write_text_atomic(target, text)
    except OSError as exc:
        raise io_error(
            f"settings file of workspace '{paths.name}' cannot be written",
            f"{target}: {exc}",
        ) from exc
    return {
        "settings": document,
        "exists": True,
        "path": str(target),
        "keys": sorted(document),
        "text": f"wrote {len(document)} setting(s) to {target}",
    }


WORKSPACE_SPEC = CommandSpec(
    name="workspace",
    summary="create, inspect, copy or remove a workspace",
    description="Workspaces are independent: datasets, models and databases never cross unless you explicitly borrow models.",
    positionals=(
        ArgSpec("action", description="create/new, copy/duplicate/clone, list/ls, show/info, context, inventory/files, refresh, remove/rm/delete"),
        ArgSpec("name", description="workspace name; empty means default"),
    ),
    options=(
        ParamSpec("description", "string", description="description used when creating or copying"),
        ParamSpec("target", "string", description="new workspace name for action=copy"),
        ParamSpec("if_exists", "boolean", default=False, description="adopt an existing workspace instead of failing"),
        ParamSpec("refresh", "boolean", default=False, description="touch updated_at before returning the context"),
        ParamSpec("force", "boolean", default=False, description="remove content as well"),
    ),
    examples=(
        {"args": {"action": "create", "name": "demo", "description": "first run"}, "note": "create"},
        {"args": {"action": "copy", "name": "demo", "target": "demo-copy"}, "note": "clone every artefact"},
        {"args": {"action": "list"}, "note": "list every workspace"},
    ),
)

_WORKSPACE_ACTIONS = {
    "create": "create",
    "new": "create",
    "copy": "copy",
    "duplicate": "copy",
    "clone": "copy",
    "list": "list",
    "ls": "list",
    "show": "show",
    "info": "show",
    "context": "context",
    "inventory": "inventory",
    "files": "inventory",
    "refresh": "refresh",
    "remove": "remove",
    "rm": "remove",
    "delete": "remove",
}


def cmd_workspace(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    action = _WORKSPACE_ACTIONS.get(args.get("action") or "list")
    if action is None:
        raise invalid(
            f"unknown workspace action '{args.get('action')}'",
            "use create, copy, list, show, context, inventory, refresh or remove",
        )
    name = args.get("name") or "default"
    if action == "list":
        return ctx.service.list()
    if action == "create":
        paths = ctx.service.create(
            name,
            args.get("description") or f"workspace {name}",
            if_exists=bool(args.get("if_exists")),
        )
        return ctx.service.context(paths.name)
    if action == "copy":
        target = str(args.get("target") or "").strip()
        if not target:
            raise invalid(
                "workspace copy needs a target name",
                "pass target=<new workspace name>",
            )
        paths = ctx.service.copy(
            name,
            target,
            str(args.get("description") or ""),
        )
        return ctx.service.context(paths.name)
    if action == "remove":
        if name == "default" and not args.get("force"):
            raise conflict(
                "the default workspace is never removed without force=true",
                "pass force=true if you really mean it",
            )
        return ctx.service.remove(name, force=bool(args.get("force")))
    if action == "inventory":
        return ctx.service.inventory(name)
    if action == "refresh":
        return ctx.service.context(name, refresh=True)
    return ctx.service.context(name, refresh=bool(args.get("refresh")))


# --------------------------------------------------------------------------
# preprocess
# --------------------------------------------------------------------------


PREPROCESS_SPEC = CommandSpec(
    name="preprocess",
    summary="run the preprocessing flow chain on an uploaded dataset",
    description=(
        "One stage. The chain starts from the uploaded file every time and ends in a "
        "split flow that writes train and verify (and test when enabled). Every other "
        "flow is a built-in Python/pandas flow or a user Python script running in the "
        "sandbox; the sliding-window flow must run before the split."
    ),
    scope_workspace=True,
    options=(
        ParamSpec("action", "string", default="run", choices=("run", "plan", "catalog"), description="what to do"),
        ParamSpec("source", "string", description="dataset in data/ to preprocess from scratch"),
        ParamSpec("source_table", "string", description="table to read when the dataset is SQLite"),
        ParamSpec(
            "schema",
            "json",
            description="required columns, declared kinds and whether extra columns are allowed",
        ),
        ParamSpec(
            "on_unknown",
            "string",
            default="error",
            choices=("error", "unknown", "ignore", "other"),
            description="what an unseen category or a non-numeric value does during encoding",
        ),
        ParamSpec(
            "unknown_value",
            "integer",
            default=-1,
            description="code used when on_unknown=unknown or on_unknown=ignore",
        ),
        ParamSpec(
            "steps",
            "json",
            description=(
                "non-empty flow chain; it must contain exactly one split flow and the "
                "window flow must run before it"
            ),
        ),
        ParamSpec("label", "string", description="label column"),
        ParamSpec("ids", "string-list", description="columns kept for display, never features"),
        ParamSpec("ignored", "string-list", description="columns dropped from modelling"),
        ParamSpec("seed", "integer", default=0, minimum=0, maximum=MAX_SEED, description="pipeline seed"),
        ParamSpec("max_rows", "integer", default=0, minimum=0, description="read at most this many rows (0 = all)"),
        ParamSpec("delimiter", "string", description="single character delimiter"),
        ParamSpec("null_token", "string", description="text that means NULL"),
        ParamSpec("kind", "string", choices=("numeric", "category", "boolean", "datetime", "text"), description="force the kind of every column"),
    ),
    examples=(
        {
            "args": {
                "workspace": "demo",
                "source": "prices.csv",
                "label": "next_day_up",
                "steps": [
                    {"type": "window", "params": {"n": 3, "tag": "next_day_up"}},
                    {
                        "type": "split",
                        "params": {"split": {"by": "random", "train": 0.8, "verify": 0.2}},
                    },
                ],
            },
            "note": "three-row window, then train/verify split",
        },
        {"args": {"workspace": "demo", "action": "catalog"}, "note": "categorised flow catalogue"},
    ),
)


def cmd_preprocess(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    action = args.get("action") or "run"
    if action == "catalog":
        columns: list[dict[str, Any]] = []
        pipeline: dict[str, Any] = {}
        workspace_name = args.get("workspace")
        if workspace_name:
            try:
                paths = ctx.service.existing(workspace_name)
                columns = _current_columns(paths)
                pipeline = _pipeline_document(paths)
            except CommandError:
                columns = []
        return step_catalog(columns, pipeline)
    paths = ctx.service.existing(args["workspace"])
    steps = parse_steps(args.get("steps"))
    if action == "plan":
        table, part = _read_source(ctx, paths, args)
        return _run_flow_chain(
            ctx, paths, args, steps, table=table, part=part, job=None, dry_run=True
        )
    with job_scope(
        service=ctx.service,
        name=paths.name,
        operation="preprocess",
        action="run",
        params={"source": args.get("source")},
    ) as job:
        def report_rows(done: int, total: int) -> None:
            job.progress(done, total, "读取数据")
            job.checkpoint()

        table, part = _read_source(ctx, paths, args, on_rows=report_rows)
        result = _run_flow_chain(
            ctx, paths, args, steps, table=table, part=part, job=job, dry_run=False
        )
        payload = job.succeed(result)
        payload["text"] = result["text"]
        return payload


def _read_source(
    ctx: AppContext,
    paths: WorkspacePaths,
    args: dict[str, Any],
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> tuple[Table, dict[str, Any]]:
    name = args.get("source")
    if not name:
        raise invalid(
            "preprocess needs a source dataset",
            "pass source=<file in data/>",
        )
    path = ctx.layout.dataset(paths, name)
    schema = normalize_schema(args.get("schema"))
    table = read_table(
        path,
        source_table=args.get("source_table"),
        delimiter=args.get("delimiter"),
        null_token=args.get("null_token"),
        max_rows=int(args.get("max_rows") or 0),
        kind=args.get("kind"),
        description="dataset",
        on_rows=on_rows,
    )
    validate_table_schema(table, schema, description=f"dataset '{name}'")
    part = {
        "file": name,
        "table": args.get("source_table") or "",
        "rows": table.row_count,
        "columns": [
            {"name": column, "kind": table.kinds[column]} for column in table.names
        ],
        "sha256": sha256_file(path),
    }
    return table, part


def _window_size(steps: Sequence[Any]) -> int:
    for spec in steps:
        if spec.type == "builtin" and spec.name == "window":
            return int(spec.params.get("n", 1))
    return 1


def _run_flow_chain(
    ctx: AppContext,
    paths: WorkspacePaths,
    args: dict[str, Any],
    steps,
    *,
    table: Table,
    part: dict[str, Any],
    job: Optional[JobScope],
    dry_run: bool,
) -> dict[str, Any]:
    label = str(args.get("label")) if args.get("label") else None
    base_columns = assign_columns(
        table.names,
        table.kinds,
        label=label,
        ids=args.get("ids") or (),
        ignored=args.get("ignored") or (),
    )
    seed = int(args.get("seed") or 0)
    job_id = job.job_id if job else "plan"
    pipeline = Pipeline(
        job_id=job_id,
        seed=seed,
        label=label,
        columns=base_columns,
        workspace=paths,
        tmp_dir=paths.tmp_job_dir(job_id),
        timeout_seconds=int(ctx.config["sandbox.timeout_seconds"]),
        logger=(lambda message: job.log("info", message)) if job else None,
        cancel=job.handle.event if job is not None and job.handle is not None else None,
    )
    result = pipeline.run({"input": table}, steps)
    if job is not None:
        job.checkpoint()
    columns = apply_columns(base_columns, result.frames, result.updates, result.removed)
    split_report = next(
        (report for report in result.reports if report.get("type") == "split"), {}
    )
    split_criteria = split_report.get("split") or {}
    window = _window_size(steps)
    meta = {
        "source_job": job_id,
        "window": window,
        "window_flow": window > 1,
        "seed": seed,
        "label": label or "",
        "columns": to_json(columns),
        "steps": [spec.to_meta() for spec in result.specs],
        "schema": normalize_schema(args.get("schema")),
        "on_unknown": str(args.get("on_unknown") or "error"),
        "unknown_value": int(
            args.get("unknown_value") if args.get("unknown_value") is not None else -1
        ),
    }
    tables_report = {
        name: {
            "rows": result.frames[name].row_count,
            "columns": len(result.frames[name].names),
            "names": list(result.frames[name].names),
        }
        for name in result.frames
    }
    handoff_report: dict[str, Any] = {}
    if not dry_run:
        # A run never reads or keeps the previous stage: the old split artefacts
        # are removed and the hand-off below is replaced in one atomic write.
        for stale in (paths.staged, paths.split_state):
            if stale.is_file():
                stale.unlink()
        write_handoff(paths.handoff, result.frames, meta)
        handoff_report = {
            "path": str(paths.handoff),
            "sha256": sha256_file(paths.handoff),
            "bytes": paths.handoff.stat().st_size,
            "tables": list(result.frames),
            "window": window,
        }
        database = ctx.service.database(paths)
        database.ensure_schema()
        database.insert_splits(
            job_id,
            [
                {
                    "name": name,
                    "rows": result.frames[name].row_count,
                    "columns": len(result.frames[name].names),
                    "criteria": {"split": split_criteria},
                    "source": part["file"],
                }
                for name in result.frames
            ],
        )
        database.insert_columns(job_id, [column.to_json() for column in columns])
        database.insert_scripts(
            job_id,
            [
                {
                    "index": spec.index,
                    "script_hash": spec.script_hash or sha256_text(spec.name),
                    "entry": spec.entry,
                    "version": "fd-python/1",
                    "source_name": spec.source_name or spec.name,
                    "sandbox": (
                        "python"
                        if spec.type == "python"
                        else "pandas"
                        if spec.type == "pandas"
                        else "split"
                        if spec.type == "split"
                        else "builtin"
                    ),
                    "source_text": spec.source,
                }
                for spec in result.specs
            ],
        )
    steps_report = []
    for spec, report in zip(result.specs, result.reports):
        entry = dict(report)
        entry["fit_on"] = spec.fit_on
        if spec.type == "python":
            entry["script"] = {
                "script_hash": spec.script_hash,
                "entry": spec.entry,
                "source_name": spec.source_name,
                "sandbox": "python",
            }
        steps_report.append(entry)
    summary_lines = [
        f"preprocess {'plan' if dry_run else 'run'} on workspace '{paths.name}'",
        "flows: "
        + " -> ".join(
            spec.name if spec.type != "split" else "split" for spec in result.specs
        ),
        "split: "
        + ", ".join(f"{name}={result.frames[name].row_count}" for name in result.frames),
        f"features: {len([column for column in columns if column.role == ROLE_FEATURE])}",
    ]
    payload = {
        "plan": dry_run,
        "stage": "preprocessed",
        "window": window,
        "seed": seed,
        "parts": [part],
        "steps": steps_report,
        "tables": tables_report,
        "handoff": handoff_report,
        "columns": [column.to_json() for column in columns],
        "split": split_criteria,
        "scripts": [
            {
                "index": spec.index,
                "type": spec.type,
                "name": spec.name,
                "script_hash": spec.script_hash,
                "source_name": spec.source_name,
                "fit_on": spec.fit_on,
            }
            for spec in result.specs
        ],
        "duration_ms": sum(report["duration_ms"] for report in result.reports),
        "text": _text(summary_lines),
    }
    return payload


def _pipeline_document(paths: WorkspacePaths) -> dict[str, Any]:
    """The serialized flow chain a client can store and replay elsewhere."""

    if not paths.handoff.is_file():
        return {}
    meta = read_meta(paths.handoff)
    if not meta:
        return {}
    return {
        "version": "fakedream-preprocessor/2",
        "seed": int(meta.get("seed", 0)),
        "window": int(meta.get("window", 1)),
        "label": meta.get("label", ""),
        "schema": meta.get("schema") or {},
        "on_unknown": meta.get("on_unknown") or "error",
        "unknown_value": int(meta.get("unknown_value", -1)),
        "steps": meta.get("steps") or [],
    }


def _current_columns(paths: WorkspacePaths) -> list[dict[str, Any]]:
    """The columns the next flow will see, for the console's pickers."""

    if not paths.handoff.is_file():
        return []
    documents = read_meta(paths.handoff).get("columns") or []
    return [
        {"name": item.get("name"), "kind": item.get("kind"), "role": item.get("role")}
        for item in documents
        if item.get("name")
    ]


# --------------------------------------------------------------------------
# train / hyper-search
# --------------------------------------------------------------------------


TRAIN_SPEC = CommandSpec(
    name="train",
    summary="train one or more classification models on the hand-off",
    description=(
        "Trains every requested algorithm and reports metrics for all three splits. "
        "Model files are named by content hash, so retraining the same data with the same "
        "parameters and seed is a no-op."
    ),
    scope_workspace=True,
    options=(
        ParamSpec("action", "string", default="run", choices=("run", "catalog"), description="run or show the catalogue"),
        ParamSpec("library", "string", description="sklearn, lightgbm, xgboost or torch"),
        ParamSpec("algorithm", "string", description="algorithm name, e.g. logistic_regression"),
        ParamSpec("params", "json", default={}, description="algorithm parameters"),
        ParamSpec("algorithms", "json", description="batch form: [{library, algorithm, params}]"),
        ParamSpec("seed", "integer", default=0, minimum=0, maximum=MAX_SEED, description="random seed"),
        ParamSpec("threads", "integer", default=0, minimum=0, maximum=256, description="0 = configured default"),
        ParamSpec("device", "string", default="auto", choices=("auto", "cpu", "cuda"), description="torch device"),
    ),
    examples=(
        {"args": {"workspace": "demo", "library": "sklearn", "algorithm": "logistic_regression"}, "note": "single model"},
    ),
)


def cmd_train(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    if (args.get("action") or "run") == "catalog":
        return algorithm_catalog()
    paths = ctx.service.existing(args["workspace"])
    requests = _train_requests(args)
    with job_scope(
        service=ctx.service,
        name=paths.name,
        operation="train",
        action="run",
        params={"algorithms": requests},
    ) as job:
        result = _train_requests_run(ctx, paths, requests, args, job)
        payload = job.succeed(result)
        payload["text"] = result["text"]
        return payload


def _train_requests(args: dict[str, Any]) -> list[dict[str, Any]]:
    batch = args.get("algorithms")
    if batch is not None:
        if not isinstance(batch, list) or not batch:
            raise invalid("algorithms must be a non-empty list")
        requests = []
        for entry in batch:
            if not isinstance(entry, dict):
                raise invalid("every entry of algorithms must be an object")
            library = entry.get("library")
            algorithm = entry.get("algorithm")
            if (
                not isinstance(library, str)
                or not library
                or not isinstance(algorithm, str)
                or not algorithm
            ):
                # ``INDEX.get((library, algorithm))`` raises TypeError on a list or
                # object, which used to escape the command as a 500.
                raise invalid(
                    "every entry of algorithms needs string library and algorithm",
                    repr({"library": library, "algorithm": algorithm}),
                )
            params = entry.get("params")
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise invalid(f"params of {library}/{algorithm} must be a JSON object")
            requests.append(
                {"library": library, "algorithm": algorithm, "params": params}
            )
        return requests
    library = args.get("library")
    algorithm = args.get("algorithm")
    if not library or not algorithm:
        raise invalid(
            "train needs library and algorithm",
            "or pass algorithms=[{library, algorithm, params}]",
        )
    # ``params`` has a ``{}`` default, so the binder always supplies a value here.
    params = args.get("params", {})
    if not isinstance(params, dict):
        raise invalid("params must be a JSON object", "example: {\"C\": 1.0}")
    return [{"library": library, "algorithm": algorithm, "params": params}]


def _train_requests_run(
    ctx: AppContext,
    paths: WorkspacePaths,
    requests: list[dict[str, Any]],
    args: dict[str, Any],
    job: JobScope,
) -> dict[str, Any]:
    job.checkpoint()
    dataset = load_dataset(paths)
    applied_job = str(dataset.meta.get("source_job", ""))
    seed = int(args.get("seed") or 0)
    threads = int(args.get("threads") or 0) or ctx.config.threads
    device = str(args.get("device") or ctx.config.device)
    # ``device`` is a torch setting.  Asking for cuda on a CPU-only trainer used to
    # be dropped without a word, which made a GPU request indistinguishable from a
    # CPU run; report the algorithms that stayed on the CPU instead.
    cpu_only = sorted(
        {
            f"{request['library']}/{request['algorithm']}"
            for request in requests
            if device == "cuda"
            and not get_algorithm(request["library"], request["algorithm"]).device_aware
        }
    )
    database = ctx.service.database(paths)
    database.ensure_schema()
    job_id = job.job_id
    models: list[dict[str, Any]] = []
    lines: list[str] = []
    total = len(requests)
    for index, request in enumerate(requests):
        job.checkpoint()
        spec = get_algorithm(request["library"], request["algorithm"])
        outcome = trainer.train_one(
            dataset,
            library=request["library"],
            algorithm=request["algorithm"],
            params=request["params"],
            seed=seed,
            threads=threads,
            device=device,
            paths=paths,
            should_cancel=job.checkpoint,
        )
        job.checkpoint()
        trainer.persist(
            database,
            paths,
            outcome,
            job_id=job_id,
            applied_job=applied_job,
            is_best=0,
        )
        verify = outcome.metrics.get("verify") or {}
        models.append(
            {
                "hash": outcome.digest,
                "library": spec.library,
                "algorithm": spec.name,
                "path": str(outcome.path),
                "format": FORMAT,
                "bytes": outcome.bytes,
                "params": outcome.params,
                "resolved": outcome.resolved,
                "rows": outcome.rows,
                "labels": outcome.labels,
                "features": len(outcome.features),
                "metrics": outcome.metrics,
                "duration_ms": outcome.duration_ms,
            }
        )
        lines.append(
            f"{spec.library}/{spec.name}: verify accuracy "
            f"{verify.get('accuracy')} -> {outcome.digest[:12]}"
        )
        job.log("info", f"trained {spec.library}/{spec.name} as {outcome.digest[:12]}")
        job.progress(index + 1, total, spec.name)
    payload = {
        "stage": "trained",
        "applied_job": applied_job,
        "trained_job": job_id,
        "seed": seed,
        "threads": threads,
        "device": device,
        "rows": dataset.rows,
        "labels": dataset.labels,
        "models": models,
        "model": models[0] if len(models) == 1 else None,
        "text": _text(lines),
    }
    if cpu_only:
        payload["warnings"] = [
            "device=cuda applies to torch algorithms only; these ran on cpu: "
            + ", ".join(cpu_only)
        ]
    return payload


HYPER_SPEC = CommandSpec(
    name="hyper-search",
    summary="search hyper-parameters, scored on the validation split",
    description=(
        "Strategies: random, grid, bayesian (Tree-structured Parzen Estimator), annealing, "
        "annealing-multi, perpetual-csa (Perpetual Coupled Simulated Annealing) and "
        "quantum-annealing (a transverse-field tunnelling proposal that fades into plain "
        "annealing). Only the winner is kept, marked as the best model of its algorithm."
    ),
    scope_workspace=True,
    options=(
        ParamSpec("action", "string", default="run", choices=("run", "catalog"), description="run or show strategies and space"),
        ParamSpec("library", "string", description="sklearn, lightgbm, xgboost or torch"),
        ParamSpec("algorithm", "string", description="algorithm name"),
        ParamSpec("strategy", "string", default="random", choices=STRATEGIES, description="search strategy"),
        ParamSpec("space", "json", description="per-parameter overrides: {min,max,step,log,choices}"),
        ParamSpec("trials", "integer", default=20, minimum=1, maximum=10000, description="model fits"),
        ParamSpec("metric", "string", default="balanced_accuracy", description="validation metric to maximise"),
        ParamSpec(
            "target_weighting",
            "json",
            description="verify weights for target_weighted_* metrics: alpha, max_weight, classifier, C, max_iter",
        ),
        ParamSpec("options", "json", description="strategy options: t0, tmin, cooling, chains, reheat, coupling, radius_min, radius_max, gamma, gamma_min, tunneling"),
        ParamSpec("time_limit_seconds", "integer", default=0, minimum=0, description="stop after this long (0 = no limit)"),
        ParamSpec("seed", "integer", default=0, minimum=0, maximum=MAX_SEED, description="random seed"),
        ParamSpec("threads", "integer", default=0, minimum=0, maximum=256, description="0 = configured default"),
        ParamSpec("device", "string", default="auto", choices=("auto", "cpu", "cuda"), description="torch device"),
    ),
    examples=(
        {
            "args": {
                "workspace": "demo",
                "library": "lightgbm",
                "algorithm": "gbdt",
                "strategy": "perpetual-csa",
                "trials": 12,
            },
            "note": "parameter-free coupled annealing",
        },
        {
            "args": {
                "workspace": "demo",
                "library": "lightgbm",
                "algorithm": "gbdt",
                "strategy": "quantum-annealing",
                "trials": 12,
                "options": {"gamma": 0.6, "gamma_min": 1e-06, "tunneling": 0.85},
            },
            "note": "tunnelling proposals that fade into plain annealing",
        },
    ),
)


def _trial_reporter(job: "JobScope", metric_name: str) -> Callable[[Any, int], None]:
    """One log line and one progress tick per finished trial."""

    def report(trial: Any, budget: int) -> None:
        done = trial.index + 1
        if trial.score is None:
            job.log("warning", f"trial {done}/{budget} failed: {trial.error}")
            job.progress(done, budget, f"第 {done} 次失败")
            return
        job.log(
            "info",
            f"trial {done}/{budget}: {metric_name}={trial.score:.6g}"
            f" in {trial.duration_ms} ms",
        )
        job.progress(done, budget, f"第 {done} 次：{trial.score:.6g}")

    return report


def cmd_hyper(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    if (args.get("action") or "run") == "catalog":
        return {
            "strategies": list(STRATEGIES),
            "algorithms": algorithm_catalog()["combinations"],
            "metric": "balanced_accuracy",
            "text": "strategies: " + ", ".join(STRATEGIES),
        }
    library = args.get("library")
    algorithm = args.get("algorithm")
    if not library or not algorithm:
        raise invalid("hyper-search needs library and algorithm")
    paths = ctx.service.existing(args["workspace"])
    dataset = load_dataset(paths)
    spec = get_algorithm(library, algorithm)
    device = str(args.get("device") or ctx.config.device)
    with job_scope(
        service=ctx.service,
        name=paths.name,
        operation="hyper-search",
        action=str(args.get("strategy") or "random"),
        params={
            "library": library,
            "algorithm": algorithm,
            "strategy": args.get("strategy"),
            "trials": args.get("trials"),
        },
    ) as job:
        metric_name = str(args.get("metric") or "balanced_accuracy")

        outcome = search_runner.execute(
            paths=paths,
            database=ctx.service.database(paths),
            job_id=job.job_id,
            applied_job=str(dataset.meta.get("source_job", "")),
            library=library,
            algorithm=algorithm,
            space_overrides=args.get("space"),
            strategy=str(args.get("strategy") or "random"),
            trials=int(args.get("trials") or 20),
            metric=metric_name,
            seed=int(args.get("seed") or 0),
            threads=int(args.get("threads") or 0) or ctx.config.threads,
            device=device,
            options=search_runner.parse_options(args.get("options")),
            target_weighting=args.get("target_weighting"),
            time_limit_seconds=int(args.get("time_limit_seconds") or 0),
            on_trial=_trial_reporter(job, metric_name),
            should_cancel=job.checkpoint,
        )
        best = outcome.outcome
        assert best is not None
        payload = {
            "stage": "trained",
            "strategy": outcome.strategy,
            "metric": outcome.metric,
            "trials": len(outcome.trials),
            "space": outcome.space,
            "model": {
                "hash": best.digest,
                "algorithm": best.algorithm,
                "library": best.library,
                "params": best.params,
                "metrics": best.metrics,
                "is_best": True,
            },
            "best": {
                "trial": outcome.best.index if outcome.best else -1,
                "score": outcome.best.score if outcome.best else None,
                "params": outcome.best.params if outcome.best else {},
            },
            "history": [
                {
                    "trial": trial.index,
                    "score": trial.score,
                    "params": trial.params,
                    "error": trial.error,
                }
                for trial in outcome.trials
            ],
            "text": search_runner.summarize(outcome),
        }
        if device == "cuda" and not spec.device_aware:
            payload["warnings"] = [
                "device=cuda applies to torch algorithms only; this search ran on cpu"
            ]
        return job.succeed(payload)


# --------------------------------------------------------------------------
# commit / infer
# --------------------------------------------------------------------------


COMMIT_SPEC = CommandSpec(
    name="commit",
    summary="commit or withdraw models used for inference",
    description=(
        "Commit by hash, by metric filter, the best model of each algorithm, or "
        "everything; mode=uncommit withdraws previously committed hashes."
    ),
    scope_workspace=True,
    options=(
        ParamSpec(
            "mode",
            "string",
            default="hashes",
            choices=("hashes", "best", "all", "filter", "uncommit"),
            description="selection mode",
        ),
        ParamSpec(
            "model_hashes",
            "string-list",
            description="models to commit (hashes) or withdraw (uncommit)",
        ),
        ParamSpec("filter_expression", "string", description="e.g. test.accuracy > 0.8"),
    ),
    examples=(
        {"args": {"workspace": "demo", "mode": "filter", "filter_expression": "test.accuracy >= 0.5"}, "note": "commit good models"},
        {"args": {"workspace": "demo", "mode": "uncommit", "model_hashes": ["abc"]}, "note": "withdraw committed models"},
    ),
)


def cmd_commit(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    paths = ctx.service.existing(args["workspace"])
    database = ctx.service.database(paths)
    if not database.exists:
        raise invalid(
            "this workspace has no models yet",
            "train something before committing",
        )
    mode = args.get("mode") or "hashes"
    records = database.models()
    if not records:
        raise invalid(
            "this workspace has no models yet",
            "train something before committing",
        )
    if mode == "uncommit":
        hashes = args.get("model_hashes") or []
        if not hashes:
            raise invalid("mode=uncommit needs model_hashes")
        selected = []
        for digest in hashes:
            record = database.model(digest)
            if record is None:
                raise not_found(f"model '{digest}' does not exist")
            selected.append(record)
        withdrawn = [record["hash"] for record in selected if record["committed"]]
        if not withdrawn:
            raise conflict(
                "none of the selected models is committed",
                "commit a model before withdrawing it",
            )
        database.uncommit_models(withdrawn)
        lines = [f"withdrew {len(withdrawn)} committed model(s)"] + [
            f"  {digest}" for digest in withdrawn
        ]
        return {
            "uncommitted": withdrawn,
            "mode": mode,
            "committed_count": database.committed_count(),
            "text": _text(lines),
        }
    if mode == "hashes":
        hashes = args.get("model_hashes") or []
        if not hashes:
            raise invalid("mode=hashes needs model_hashes")
        selected = []
        for digest in hashes:
            record = database.model(digest)
            if record is None:
                raise not_found(f"model '{digest}' does not exist")
            selected.append(record)
    elif mode == "all":
        selected = records
    elif mode == "best":
        best: dict[str, dict[str, Any]] = {}
        for record in records:
            current = best.get(record["algorithm"])
            if current is None or _better_record(record, current):
                best[record["algorithm"]] = record
        selected = list(best.values())
    else:
        expression = args.get("filter_expression")
        if not expression:
            raise invalid("mode=filter needs filter_expression")
        selected = [record for record in records if _matches(record, expression)]
        if not selected:
            raise not_found(
                "no model matches the filter",
                "check the expression, e.g. test.accuracy > 0.8",
            )
    hashes = [record["hash"] for record in selected]
    database.commit_models(hashes, now_iso())
    lines = [f"committed {len(hashes)} model(s)"] + [f"  {digest}" for digest in hashes]
    return {
        "committed": hashes,
        "mode": mode,
        "committed_count": database.committed_count(),
        "text": _text(lines),
    }


def _better_record(candidate: dict[str, Any], current: dict[str, Any]) -> bool:
    """Prefer the search winner of an algorithm, then the higher validation accuracy."""

    candidate_best = bool(candidate.get("is_best"))
    current_best = bool(current.get("is_best"))
    if candidate_best != current_best:
        return candidate_best
    return _metric_of(candidate) > _metric_of(current)


def _metric_of(record: dict[str, Any]) -> float:
    metrics = _metrics_of(record)
    candidate = (metrics.get("verify") or {}).get("accuracy")
    return float(candidate) if isinstance(candidate, (int, float)) else -1.0


def _metrics_of(record: dict[str, Any]) -> dict[str, Any]:
    document = record.get("metrics")
    if isinstance(document, dict):
        return document
    raw = record.get("metrics_json") or ""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


_FILTER = re.compile(
    r"^\s*(?:(?P<split>train|verify|test)\s*\.\s*)?(?P<metric>[A-Za-z_][A-Za-z0-9_]*)"
    r"\s*(?P<op>>=|<=|==|!=|>|<)\s*(?P<value>[-+0-9.eE]+)\s*$"
)


#: Metrics a filter may name.  ``rows`` is the only non-metric number in the block.
FILTER_METRICS = frozenset(METRIC_NAMES) | {"rows"}


def _matches(record: dict[str, Any], expression: str) -> bool:
    match = _FILTER.match(expression)
    if match is None:
        raise invalid(
            f"filter expression '{expression}' cannot be parsed",
            "use <split>.<metric> <op> <number>, e.g. test.accuracy > 0.8",
        )
    split = match.group("split") or "verify"
    metric = match.group("metric")
    operator = match.group("op")
    if metric not in FILTER_METRICS:
        # A typo ("test.accuraci > 0.8") would otherwise report "no model matches",
        # which reads like a legitimate empty result.
        raise invalid(
            f"filter expression names an unknown metric '{metric}'",
            "use one of: " + ", ".join(sorted(FILTER_METRICS)),
        )
    try:
        threshold = float(match.group("value"))
    except ValueError as exc:
        raise invalid(f"'{match.group('value')}' is not a number") from exc
    metrics = _metrics_of(record)
    block = metrics.get(split) or {}
    value = block.get(metric)
    if not isinstance(value, (int, float)):
        return False
    number = float(value)
    if math.isnan(number):
        return False
    return {
        ">": number > threshold,
        ">=": number >= threshold,
        "<": number < threshold,
        "<=": number <= threshold,
        "==": number == threshold,
        "!=": number != threshold,
    }[operator]


INFER_SPEC = CommandSpec(
    name="infer",
    summary="score a split or an uploaded file",
    description=(
        "Write the input's columns plus model_prediction. Choose input_file or table, name the "
        "models, and pick how their answers are merged. retrain_every_days > 0 retrains the "
        "selected models while scoring a labeled test split."
    ),
    scope_workspace=True,
    options=(
        ParamSpec("input_file", "string", description="absolute path inside data/ or infer/data"),
        ParamSpec("table", "string", choices=("train", "verify", "test"), description="score a hand-off split"),
        ParamSpec("model_hashes", "string-list", description="models to use; default: every committed model"),
        ParamSpec("voting_strategy", "string", default="single", choices=("single", "majority", "weighted_average"), description="how to merge answers"),
        ParamSpec("weights", "json", description="per-model weights, list or {hash: weight}"),
        ParamSpec("teacher_forcing", "boolean", default=True, description="use real past labels instead of predictions"),
        ParamSpec("retrain_every_days", "integer", default=0, minimum=0, maximum=3650, description="retrain the selected models every N calendar days while scoring; 0 disables"),
        ParamSpec("retrain_include_train", "boolean", default=True, description="include the train split in every inference retrain"),
        ParamSpec("retrain_include_verify", "boolean", default=True, description="include the verify split in every inference retrain"),
    ),
    examples=(
        {"args": {"workspace": "demo", "table": "test", "voting_strategy": "majority"}, "note": "test split"},
        {
            "args": {
                "workspace": "demo",
                "table": "test",
                "voting_strategy": "weighted_average",
                "retrain_every_days": 30,
                "retrain_include_train": True,
                "retrain_include_verify": True,
            },
            "note": "monthly retraining while scoring the test split",
        },
    ),
)


def cmd_infer(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    paths = ctx.service.existing(args["workspace"])
    with job_scope(
        service=ctx.service,
        name=paths.name,
        operation="infer",
        action="",
        params={
            "table": args.get("table"),
            "input_file": args.get("input_file"),
            "voting": args.get("voting_strategy"),
            "retrain_every_days": args.get("retrain_every_days"),
        },
    ) as job:
        outcome = _infer_runner().run(
            paths=paths,
            database=ctx.service.database(paths),
            input_file=args.get("input_file"),
            table=args.get("table"),
            model_hashes=args.get("model_hashes"),
            voting_strategy=str(args.get("voting_strategy") or "single"),
            weights=args.get("weights"),
            teacher_forcing=bool(args.get("teacher_forcing", True)),
            retrain_every_days=int(args.get("retrain_every_days") or 0),
            retrain_include_train=bool(args.get("retrain_include_train", True)),
            retrain_include_verify=bool(args.get("retrain_include_verify", True)),
            job_id=job.job_id,
            tmp_dir=paths.tmp_job_dir(job.job_id),
            timeout_seconds=int(ctx.config["sandbox.timeout_seconds"]),
            logger=lambda message: job.log("info", message),
            progress=lambda current, total, message: job.progress(current, total, message),
            cancel=job.handle.event if job.handle is not None else None,
            should_cancel=job.checkpoint,
        )
        payload = {
            "stage": "scored",
            "result_hash": outcome.result_hash,
            "input_hash": outcome.input_hash,
            "input_name": outcome.input_name,
            "row_count": outcome.row_count,
            "columns": outcome.columns,
            "columns_json": json.dumps(outcome.columns, ensure_ascii=False),
            "model_hashes": outcome.model_hashes,
            "voting_strategy": outcome.voting_strategy,
            "weights": outcome.weights,
            "retrain": outcome.retrain,
            "result_path": str(outcome.path),
            "text": _text(
                [
                    f"scored {outcome.row_count} row(s) with {len(outcome.model_hashes)} model(s)",
                    f"voting: {outcome.voting_strategy}",
                    f"result: {outcome.path}",
                ]
            ),
        }
        return job.succeed(payload)


def _infer_runner():
    from ..infer import runner as module

    return module


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


SPECS: tuple[CommandSpec, ...] = (
    VERSION_SPEC,
    CONFIG_SPEC,
    CONFIG_SET_SPEC,
    DIAGNOSE_SPEC,
    SETTINGS_SPEC,
    WORKSPACE_SPEC,
    PREPROCESS_SPEC,
    TRAIN_SPEC,
    HYPER_SPEC,
    COMMIT_SPEC,
    INFER_SPEC,
)

HANDLERS: dict[str, Callable[[AppContext, dict[str, Any]], dict[str, Any]]] = {
    "version": cmd_version,
    "config": cmd_config,
    "config-set": cmd_config_set,
    "diagnose": cmd_diagnose,
    "settings": cmd_settings,
    "workspace": cmd_workspace,
    "preprocess": cmd_preprocess,
    "train": cmd_train,
    "hyper-search": cmd_hyper,
    "commit": cmd_commit,
    "infer": cmd_infer,
}

_ALIASES: dict[str, str] = {}
for _spec in SPECS:
    for _alias in _spec.aliases:
        _ALIASES[_alias] = _spec.name


def resolve(name: str) -> tuple[CommandSpec, Callable[[AppContext, dict[str, Any]], dict[str, Any]]]:
    canonical = _ALIASES.get(name, name)
    spec = next((item for item in SPECS if item.name == canonical), None)
    handler = HANDLERS.get(canonical)
    if spec is None or handler is None:
        raise invalid(
            f"unknown command '{name}'",
            "see GET /v1/commands for the list",
        )
    return spec, handler


def dispatch(ctx: AppContext, command: str, args: Any) -> dict[str, Any]:
    spec, handler = resolve(command)
    bound, warnings = spec.bind(args)
    result = handler(ctx, bound)
    if warnings:
        result = dict(result)
        result["warnings"] = list(result.get("warnings") or []) + list(warnings)
    return result


def commands_document() -> dict[str, Any]:
    return {
        "count": len(SPECS),
        "commands": [spec.to_json() for spec in SPECS],
        "aliases": dict(_ALIASES),
        "text": help_text(SPECS),
    }