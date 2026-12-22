"""Preprocessing pipeline: step specs, the sandboxed job and replay.

The pipeline no longer executes steps itself.  It resolves script sources,
builds the job documents, hands the whole job to the Python worker and maps the
worker's per-step reports back onto :class:`PipelineResult`.  A replay (infer)
is the same job with one split and the recorded step states.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..errors import invalid, not_found, preprocess_failed, resource_limit
from ..hashing import sha256_text
from ..layout import ensure_relative, ensure_within
from ..spec import coerce_document
from ..data.columns import ColumnSpec, ROLE_FEATURE
from ..data.table import Table, read_table
from . import fdtab
from . import pandas_ops, py_engine
from .builtin import BUILTIN_STEPS


@dataclass
class StepSpec:
    index: int
    type: str
    name: str
    params: dict[str, Any]
    fit_on: str = "train"
    state: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    source_name: str = ""
    entry: str = "run"
    script_hash: str = ""
    duration_ms: int = 0
    notes: list[str] = field(default_factory=list)

    def to_meta(self) -> dict[str, Any]:
        document = {
            "index": self.index,
            "type": self.type,
            "name": self.name,
            "params": self.params,
            "fit_on": self.fit_on,
            "state": self.state,
        }
        if self.type == "python":
            document["source"] = self.source
            document["source_name"] = self.source_name
            document["entry"] = self.entry
            document["script_hash"] = self.script_hash
        return document


@dataclass
class PipelineResult:
    frames: dict[str, Table]
    reports: list[dict[str, Any]]
    updates: dict[str, dict[str, Any]]
    removed: list[str]
    specs: list[StepSpec]


def parse_steps(raw_steps: Any) -> list[StepSpec]:
    if not isinstance(raw_steps, list) or not raw_steps:
        raise invalid(
            "steps must be a non-empty list",
            'example: [{"type":"split","params":{"split":{"by":"random",'
            '"train":0.8,"verify":0.2}}}]',
        )
    specs: list[StepSpec] = []
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            raise invalid(f"step {index} must be a JSON object")
        kind = raw.get("type", "builtin")
        if not isinstance(kind, str):
            # ``type`` is raw JSON: a list or object is unhashable and made the
            # registry lookup below raise TypeError instead of a command error.
            raise invalid(f"step {index} type must be a string", repr(kind))
        if kind == "split":
            name = "split"
        elif kind == "python":
            name = raw.get("name")
            if not name:
                name = f"inline_{index}"
        elif kind == "pandas":
            name = raw.get("op") or raw.get("name")
            if not name:
                raise invalid(f"step {index} is missing 'op'")
        elif kind == "builtin":
            name = raw.get("name")
            if not name:
                raise invalid(f"step {index} is missing 'name'")
            if name == "split":
                kind = "split"
        elif kind in BUILTIN_STEPS:
            name = kind
            kind = "builtin"
        else:
            raise invalid(
                f"step {index} has unknown type '{kind}'",
                "use a built-in step name, a pandas operation, the split flow "
                "or type 'python'",
            )
        if not isinstance(name, str):
            # A list or object here is unhashable, so the built-in/operation
            # lookup raised a bare TypeError (a 500) before this check.
            raise invalid(f"step {index} needs a string name", repr(name))
        params = raw.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise invalid(f"step {index} params must be a JSON object")
        fit_on = str(raw.get("fit_on", "train"))
        if fit_on not in ("train", "split"):
            raise invalid(
                f"step {index} fit_on='{fit_on}' is not supported",
                "use 'train' (default) or 'split'",
            )
        spec = StepSpec(index=index, type=kind, name=name, params=params, fit_on=fit_on)
        if kind == "split":
            spec.params = dict(params)
        elif kind == "pandas":
            operation = pandas_ops.get_operation(name)
            spec.params, _ = coerce_document(
                operation.params,
                params,
                context=f"step {index} pandas operation '{name}'",
                strict=True,
            )
        if kind == "builtin" and name == "window":
            # ``window`` is the spelling the old two-stage option used; accept
            # it as an alias for ``n`` and nothing else.
            if "n" not in params and "window" in params:
                params = {**params, "n": params["window"]}
                params.pop("window", None)
            spec.params = dict(params)
        if kind == "builtin":
            step = BUILTIN_STEPS.get(name)
            if step is None:
                raise invalid(
                    f"step {index} names unknown built-in '{name}'",
                    "run preprocess with action=catalog for the list",
                )
            values, _ = coerce_document(
                step.params,
                spec.params,
                context=f"step {index} '{name}'",
                strict=True,
            )
            spec.params = values
        if kind == "python":
            spec.source = str(raw.get("source") or "")
            stored = str(raw.get("script") or "")
            display = str(raw.get("source_name") or "")
            if spec.source and stored:
                raise invalid(
                    f"step {index} has both 'script' and 'source'",
                    "pick one: a stored script or inline code",
                )
            if not spec.source and not stored:
                # A bare ``source_name`` (and the documented ``name`` shorthand)
                # points at a file in meta/scripts.
                stored = display or (str(name) if str(name).endswith(".py") else "")
            spec.source_name = stored or display
            spec.entry = str(raw.get("entry") or "run")
            if spec.source and not spec.source_name:
                spec.source_name = f"inline_{index}.py"
            if not spec.source and not spec.source_name:
                raise invalid(
                    f"step {index} is a {kind} step without code",
                    "provide 'script' (a file in meta/scripts) or inline 'source'",
                )
        specs.append(spec)
    split_indexes = [spec.index for spec in specs if spec.type == "split"]
    if len(split_indexes) != 1:
        raise invalid(
            "the flow chain needs exactly one split flow",
            "add {\"type\":\"split\",\"params\":{\"split\":{...}}} once",
        )
    split_index = split_indexes[0]
    for spec in specs:
        if (
            spec.type == "builtin"
            and spec.name in ("window", "rolling_rank")
            and spec.index >= split_index
        ):
            raise invalid(
                f"the {spec.name} flow at step {spec.index} must run before the split flow",
                "move the flow ahead of the split so it sees the complete history",
            )
    return specs


def read_script(workspace, name: str) -> tuple[str, str]:
    from ..layout import safe_filename

    filename = safe_filename(name)
    path = workspace.script_file(filename)
    if not path.is_file():
        raise preprocess_failed(
            f"script '{filename}' does not exist in meta/scripts",
            "upload it with POST /v1/workspaces/<name>/files?target=meta/scripts",
        )
    return path.read_text(encoding="utf-8"), filename


def resolve_script_source(spec: StepSpec, workspace) -> None:
    if not spec.source and not spec.source_name:
        return
    if spec.type != "python" or spec.source:
        if spec.source:
            spec.source_name = spec.source_name or f"inline_step_{spec.index}.py"
        return
    source, filename = read_script(workspace, spec.source_name)
    spec.source = source
    spec.source_name = filename


def _document(spec: StepSpec) -> dict[str, Any]:
    if spec.type == "split":
        return {
            "index": spec.index,
            "type": "split",
            "name": "split",
            "params": spec.params,
            "fit_on": spec.fit_on,
            "state": spec.state,
        }
    if spec.type == "builtin":
        step = BUILTIN_STEPS[spec.name]
        return {
            "index": spec.index,
            "type": "builtin",
            "name": spec.name,
            "params": spec.params,
            "fittable": step.fittable,
            "fit_on": spec.fit_on,
            "state": spec.state,
        }
    if spec.type == "pandas":
        return {
            "index": spec.index,
            "type": "pandas",
            "op": spec.name,
            "name": spec.name,
            "params": spec.params,
            "fit_on": spec.fit_on,
            "state": spec.state,
        }
    return {
        "index": spec.index,
        "type": "python",
        "name": spec.name,
        "params": spec.params,
        "fit_on": spec.fit_on,
        "state": spec.state,
        "source": spec.source,
        "source_name": spec.source_name,
        "entry": spec.entry,
        "script_hash": spec.script_hash,
    }


def prepare_aux_files(
    workspace,
    requests: list[tuple[int, dict[str, Any]]],
    job_dir: Path,
) -> dict[str, str]:
    """Copy merge_aux datasets into the job directory.

    The worker only sees the job directory, so an auxiliary dataset is read
    here (through the same CSV/SQLite reader as the primary source), written as
    FD-Tab and handed over by name.  The job document keeps the user-facing
    ``source`` parameter; the temporary copy never reaches the recorded steps.
    """

    files: dict[str, str] = {}
    for index, params in requests:
        source = str(params.get("source") or "")
        if not source:
            raise invalid(
                "merge_aux needs an auxiliary dataset",
                "pass source=<file in data/>",
            )
        if source in files:
            continue
        if workspace is None:
            raise invalid(
                "merge_aux needs a workspace data/ directory",
                f"cannot resolve auxiliary dataset '{source}'",
            )
        data_dir = workspace.sub("data")
        target = ensure_within(data_dir, data_dir / ensure_relative(source))
        if not target.is_file():
            raise not_found(
                f"auxiliary dataset '{source}' does not exist in data/",
                f"looked at {target}",
            )
        table = read_table(target, description=f"auxiliary dataset '{source}'")
        if table.row_count > py_engine.MAX_ROWS:
            raise resource_limit(
                f"auxiliary dataset '{source}' has {table.row_count} row(s)",
                f"script_max_rows is {py_engine.MAX_ROWS}",
            )
        if len(table.names) > py_engine.MAX_COLUMNS:
            raise resource_limit(
                f"auxiliary dataset '{source}' has {len(table.names)} column(s)",
                f"script_max_columns is {py_engine.MAX_COLUMNS}",
            )
        job_dir.mkdir(parents=True, exist_ok=True)
        name = f"aux-{index}.jsonl"
        fdtab.write_table(job_dir / name, table)
        files[source] = name
    return files


class Pipeline:
    def __init__(
        self,
        *,
        job_id: str,
        seed: int,
        label: Optional[str],
        columns: list[ColumnSpec],
        workspace,
        tmp_dir: Path,
        timeout_seconds: int,
        logger: Optional[Callable[[str], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> None:
        self.job_id = job_id
        self.seed = seed
        self.label = label
        self.columns = columns
        self.workspace = workspace
        self.tmp_dir = tmp_dir
        self.timeout_seconds = timeout_seconds
        self.logger = logger
        self.cancel = cancel

    def run(self, frames: dict[str, Table], specs: list[StepSpec]) -> PipelineResult:
        for spec in specs:
            if spec.type == "split":
                continue
            if spec.type == "python":
                resolve_script_source(spec, self.workspace)
                spec.script_hash = sha256_text(spec.source)
            elif spec.type == "pandas":
                operation = pandas_ops.get_operation(spec.name)
                values, _ = coerce_document(
                    operation.params,
                    spec.params,
                    context=f"step '{spec.name}'",
                    strict=True,
                )
                spec.params = values
            else:
                step = BUILTIN_STEPS[spec.name]
                values, _ = coerce_document(
                    step.params, spec.params, context=f"step '{spec.name}'", strict=True
                )
                spec.params = values
        documents = [_document(spec) for spec in specs]
        job_dir = self.tmp_dir / "python"
        aux_requests = [
            (spec.index, spec.params)
            for spec in specs
            if spec.type == "builtin" and spec.name == "merge_aux"
        ]
        aux_files = prepare_aux_files(self.workspace, aux_requests, job_dir)
        result = py_engine.run_job(
            frames,
            documents,
            job_dir=job_dir,
            seed=self.seed,
            label=self.label,
            columns=[column.to_json() for column in self.columns],
            timeout_seconds=self.timeout_seconds,
            cancel=self.cancel,
            aux=aux_files,
        )
        for required in ("train", "verify"):
            if required not in result.frames:
                raise preprocess_failed(
                    f"the split flow did not produce a '{required}' table",
                    "the chain must contain a split flow that outputs train and verify",
                )
        extra = [name for name in result.frames if name not in ("train", "verify", "test")]
        if extra:
            raise preprocess_failed(
                "the preprocessing job returned unknown tables: " + ", ".join(extra),
                "only train, verify and test can leave a preprocessing run",
            )
        updates: dict[str, dict[str, Any]] = {}
        removed: list[str] = []
        reports: list[dict[str, Any]] = []
        for spec in specs:
            entry = result.step(spec.index)
            spec.duration_ms = int(entry.get("duration_ms") or 0)
            spec.notes = list(entry.get("notes") or [])
            state = entry.get("state") or {}
            spec.state = state if isinstance(state, dict) else {}
            updates.update(entry.get("updates") or {})
            removed.extend(entry.get("removed") or [])
            added = entry.get("added") or {}
            outputs = list(entry.get("outputs") or [])
            if not outputs:
                outputs = [
                    name
                    for names in added.values()
                    for name in names
                    if name not in outputs
                ]
            per_split = entry.get("per_split") or {}
            report = {
                "index": spec.index,
                "type": spec.type,
                "name": spec.name,
                "outputs": outputs,
                "notes": list(dict.fromkeys(spec.notes)),
                "rows_before": int(
                    entry.get(
                        "rows_before",
                        sum(int(item.get("before") or 0) for item in per_split.values())
                        if per_split
                        else sum(table.row_count for table in frames.values()),
                    )
                ),
                "rows_produced": int(
                    entry.get(
                        "rows_produced",
                        sum(int(item.get("after") or 0) for item in per_split.values())
                        if per_split
                        else sum(table.row_count for table in result.frames.values()),
                    )
                ),
                "per_split": {
                    split: {
                        "before": int((per_split.get(split) or {}).get("before") or 0),
                        "after": int((per_split.get(split) or {}).get("after") or 0),
                    }
                    for split in per_split
                },
                "duration_ms": spec.duration_ms,
            }
            if isinstance(entry.get("split"), dict):
                report["split"] = dict(entry["split"])
            reports.append(report)
            if self.logger is not None:
                for line in entry.get("logs") or []:
                    self.logger(f"script[{spec.index}]: {line}")
        return PipelineResult(
            frames=result.frames,
            reports=reports,
            updates=updates,
            removed=list(dict.fromkeys(removed)),
            specs=specs,
        )


def apply_columns(
    base: list[ColumnSpec],
    frames: dict[str, Table],
    updates: dict[str, dict[str, Any]],
    removed: list[str],
) -> list[ColumnSpec]:
    """Recompute the column mapping from the final tables and step updates."""

    reference = frames.get("train") or next(iter(frames.values()))
    final_names = list(reference.names)
    kinds = dict(reference.kinds)
    previous = {column.name: column for column in base}
    columns: list[ColumnSpec] = []
    for ordinal, name in enumerate(final_names):
        old = previous.get(name)
        update = updates.get(name, {})
        source = old or previous.get(update.get("base_name", ""))
        role = update.get("role") or (source.role if source else ROLE_FEATURE)
        if role == ROLE_FEATURE and name in removed:
            continue
        columns.append(
            ColumnSpec(
                ordinal=ordinal,
                name=name,
                role=role,
                kind=update.get("kind") or kinds.get(name, source.kind if source else "text"),
                encoding=update.get("encoding", source.encoding if source else "passthrough"),
                params=update.get("params", dict(source.params) if source else {}),
                base_name=update.get("base_name", source.base_name if source else ""),
                window_position=int(
                    update.get(
                        "window_position",
                        source.window_position if source else -1,
                    )
                ),
            )
        )
    return columns


def replay_steps(
    table: Table,
    steps_meta: list[dict[str, Any]],
    *,
    workspace,
    tmp_dir: Path,
    timeout_seconds: int,
    seed: int,
    label: Optional[str],
    columns: list[ColumnSpec],
    job_id: str = "",
    logger: Optional[Callable[[str], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> Table:
    """Re-apply recorded steps to one frame (inference replay)."""

    if not steps_meta:
        return table
    specifications: list[dict[str, Any]] = []
    for index, document in enumerate(steps_meta):
        kind = document.get("type", "builtin")
        name = document.get("name", "")
        if kind == "split":
            # Inference starts from one raw file.  Replaying the split would turn
            # it into train/verify/test again, which is not an input shape.
            continue
        if kind == "python":
            source = document.get("source") or ""
            if not source:
                raise preprocess_failed(
                    f"recorded step {index} has no source",
                    "re-run preprocess to store the script again",
                )
            specifications.append(
                {
                    "index": index,
                    "type": "python",
                    "name": name,
                    "params": document.get("params") or {},
                    "fit_on": document.get("fit_on") or "train",
                    "state": document.get("state") or {},
                    "source": source,
                    "source_name": document.get("source_name", f"step_{index}.py"),
                    "entry": document.get("entry", "run"),
                }
            )
        elif kind == "pandas":
            operation = pandas_ops.get_operation(name)
            values, _ = coerce_document(
                operation.params,
                document.get("params") or {},
                context=f"recorded step {index} '{name}'",
                strict=True,
            )
            specifications.append(
                {
                    "index": index,
                    "type": "pandas",
                    "op": name,
                    "name": name,
                    "params": values,
                    "fit_on": document.get("fit_on") or "train",
                    "state": document.get("state") or {},
                }
            )
        else:
            step = BUILTIN_STEPS.get(name)
            if step is None:
                raise invalid(f"recorded step {index} uses unknown built-in '{name}'")
            values, _ = coerce_document(
                step.params,
                document.get("params") or {},
                context=f"recorded step {index} '{name}'",
                strict=True,
            )
            specifications.append(
                {
                    "index": index,
                    "type": "builtin",
                    "name": name,
                    "params": values,
                    "fittable": step.fittable,
                    "fit_on": document.get("fit_on") or "train",
                    "state": document.get("state") or {},
                }
            )
    job_dir = tmp_dir / (f"script-replay-{job_id}" if job_id else "script-replay")
    aux_requests = [
        (int(spec.get("index", 0)), dict(spec.get("params") or {}))
        for spec in specifications
        if spec.get("name") == "merge_aux"
    ]
    aux_files = prepare_aux_files(workspace, aux_requests, job_dir)
    result = py_engine.run_job(
        {"infer": table},
        specifications,
        job_dir=job_dir,
        seed=seed,
        label=label,
        columns=[column.to_json() for column in columns],
        timeout_seconds=timeout_seconds,
        cancel=cancel,
        aux=aux_files,
    )
    if logger is not None:
        for line in result.logs:
            logger(line)
    return result.frames["infer"]
