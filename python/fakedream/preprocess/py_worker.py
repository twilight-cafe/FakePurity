"""Execute one preprocessing job in a child process.

The parent (:mod:`fakedream.preprocess.py_engine`) writes the whole job -- every
split and every step -- as JSON Lines frames plus ``job.json``, then starts this
module once.  There is no mid-run conversation: the child writes
``out-<split>.jsonl`` for each split and one ``result.json`` describing every
step, and the parent maps that back onto the pipeline's report.

Built-in steps run through :mod:`fakedream.preprocess.steps`; a user script runs
through :mod:`fakedream.preprocess.pyscript`, which installs the audit hook
before the first script executes.  Everything the child needs is imported first,
so the hook never sees the host's own start-up traffic.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Imported before the audit hook goes in: pandas pulls in optional modules that
# would otherwise look like user actions.
import numpy  # noqa: F401
import pandas  # noqa: F401

from ..data.split import resolve_split_step, split_table
from ..errors import CommandError, ErrorCode, internal, invalid, resource_limit
from . import fdtab
from . import pandas_ops
from . import pyscript
from . import steps as rules

ENTRY = "run"


def _error(code: ErrorCode, message: str, detail: str = "") -> dict[str, Any]:
    return {
        "ok": False,
        "error": {"code": code.name, "message": message, "detail": detail},
    }


def _apply_builtin(
    document: dict[str, Any],
    frames: dict[str, Any],
    label: str | None,
    roles: dict[str, str],
    seed: int,
    split_document: dict[str, Any] | None = None,
):
    """Fit on one split (when the step learns) and apply to every split."""

    name = str(document.get("name"))
    params = dict(document.get("params") or {})
    state: dict[str, Any] = dict(document.get("state") or {})
    fit_on = str(document.get("fit_on") or "train")
    entries = {}
    if not state and rules.is_fittable(name):
        if fit_on == "split":
            # fit_on=split learns one state per split: the verify/test tables get
            # their own statistics instead of the training ones.
            for split, table in frames.items():
                learned = rules.fit_step(
                    name,
                    table,
                    params,
                    label=label,
                    split=split,
                    roles=roles,
                    seed=seed,
                )
                produced, meta = rules.apply_step(
                    name, table, params, learned, split=split, label=label,
                    roles=roles, seed=seed,
                )
                entries[split] = (produced, meta, [])
            return entries, {}
        source = frames.get(fit_on)
        if source is None:
            # A step placed before the split still learns from the training rows
            # of the fixed split, not from every row the later split will score.
            split, include_test = resolve_split_step(dict(split_document.get("params") or {}))
            result = split_table(
                next(iter(frames.values())), split, default_seed=seed,
                include_test=include_test,
            )
            source = result.tables[fit_on]
        state = rules.fit_step(
            name, source, params, label=label, split=fit_on, roles=roles, seed=seed
        )
    for split, table in frames.items():
        produced, meta = rules.apply_step(
            name, table, params, state, split=split, label=label, roles=roles, seed=seed
        )
        entries[split] = (produced, meta, [])
    return entries, state


def _apply_pandas(document: dict[str, Any], frames: dict[str, Any]):
    """One declarative pandas operation, applied to every split unchanged."""

    name = str(document.get("op") or document.get("name"))
    params = dict(document.get("params") or {})
    entries = {}
    for split, table in frames.items():
        produced, meta = pandas_ops.apply_op(name, table, params)
        entries[split] = (produced, meta, [])
    return entries, {}


def _apply_merge(
    document: dict[str, Any],
    frames: dict[str, Any],
    job_dir: Path,
    aux_map: dict[str, str],
    cache: dict[Any, Any],
):
    """Join an auxiliary table prepared by the parent process."""

    params = dict(document.get("params") or {})
    source = str(params.get("source") or "")
    reference = aux_map.get(source)
    if not reference:
        raise invalid(
            f"merge_aux auxiliary dataset '{source}' was not prepared",
            "pass source=<file in the workspace data/ directory>",
        )
    cache_key = (source, json.dumps(params, ensure_ascii=False, sort_keys=True))
    prepared = cache.get(cache_key)
    if prepared is None:
        table = fdtab.read_table(job_dir / reference)
        aux_table, aux_meta = rules.prepare_aux(table, params)
        cache[cache_key] = (aux_table, list(aux_meta.notes))
        prepared = cache[cache_key]
    notes = list(prepared[1])
    entries = {}
    for split, table in frames.items():
        produced, meta = rules.merge_aux_frame(table, prepared[0], params)
        meta.notes = notes + list(meta.notes)
        entries[split] = (produced, meta.to_json(), [])
    return entries, {}


def _apply_split(document: dict[str, Any], frames: dict[str, Any], seed: int):
    """Turn the single input frame into train/verify (and optionally test)."""

    split, include_test = resolve_split_step(dict(document.get("params") or {}))
    table = next(iter(frames.values()))
    result = split_table(
        table, split, default_seed=seed, include_test=include_test
    )
    entries = {}
    for name, produced in result.tables.items():
        entries[name] = (
            produced,
            {"notes": [f"split '{name}' kept {produced.row_count} row(s)"]},
            [],
        )
    return entries, {}, result.criteria, list(result.tables)


def _apply_script(document: dict[str, Any], frames: dict[str, Any], label: str | None, seed: int):
    params = dict(document.get("params") or {})
    entry = str(document.get("entry") or ENTRY)
    source_name = str(document.get("source_name") or "inline.py")
    state: dict[str, Any] = dict(document.get("state") or {})
    per_split = str(document.get("fit_on") or "train") == "split"
    entries = {}
    recorded: dict[str, Any] = {}
    for split, table in frames.items():
        if per_split:
            state = dict(document.get("state") or {})
        produced, learned, logs = pyscript.run_script(
            str(document.get("source") or ""),
            table,
            params,
            entry=entry,
            source_name=source_name,
            state=state,
            split=split,
            label=label,
            seed=seed,
        )
        entries[split] = (
            produced,
            {
                "logs": logs,
                "state": learned,
                "notes": [f"script {source_name} kept {len(table.frame)} row(s)"],
            },
            logs,
        )
        if split == "train" or len(frames) == 1:
            recorded = learned
        if not per_split:
            state = learned
    return entries, recorded


def execute(job: dict[str, Any]) -> dict[str, Any]:
    job_dir = Path(job["dir"])
    label = job.get("label")
    seed = int(job.get("seed") or 0)
    frames = {split: fdtab.read_table(job_dir / f"{split}.jsonl") for split in job["splits"]}
    roles = {
        str(item.get("name")): str(item.get("role"))
        for item in job.get("columns") or []
        if item.get("name")
    }
    aux_map = job.get("aux") or {}
    aux_cache: dict[Any, Any] = {}

    read_roots = [str(job_dir), str(Path(__file__).resolve().parents[2])]
    read_roots += [sys.prefix, sys.base_prefix, str(Path(pandas.__file__).resolve().parent.parent)]

    step_results: list[dict[str, Any]] = []
    job_logs: list[str] = []
    sandbox_installed = False
    started_job = time.perf_counter()
    split_document = next(
        (item for item in job.get("steps") or [] if item.get("type") == "split"),
        None,
    )

    for document in job.get("steps") or []:
        started = time.perf_counter()
        before = {split: table.row_count for split, table in frames.items()}
        names_before = {split: list(table.names) for split, table in frames.items()}
        if document.get("type") == "python" and not sandbox_installed:
            # Coverage writes its data file next to the tests, outside the job
            # directory; only the gate's own child gets that extra allowance.
            extra = [os.getcwd()] if os.environ.get("FD_PYTHON_COVERAGE") == "1" else []
            pyscript.install_audit_hook(str(job_dir), read_roots, allow_write=extra)
            sandbox_installed = True
        split_criteria: dict[str, Any] | None = None
        split_outputs: list[str] = []
        if document.get("type") == "split":
            entries, state, split_criteria, split_outputs = _apply_split(
                document, frames, seed
            )
            # The split replaces the single frame instead of extending it.
            frames = {
                name: entry[0] for name, entry in entries.items()
            }
        else:
            if document.get("type") == "python":
                entries, state = _apply_script(document, frames, label, seed)
            elif document.get("type") == "pandas":
                entries, state = _apply_pandas(document, frames)
            elif document.get("type") == "builtin" and document.get("name") == "merge_aux":
                entries, state = _apply_merge(
                    document, frames, job_dir, aux_map, aux_cache
                )
            else:
                entries, state = _apply_builtin(
                    document, frames, label, roles, seed, split_document
                )
            for split, (table, _meta, _logs) in entries.items():
                frames[split] = table

        first = next(iter(entries.values()))
        document_meta = first[1]
        entry = {
            "index": int(document.get("index", 0)),
            "notes": list(document_meta.get("notes") or []),
            "updates": dict(document_meta.get("updates") or {}),
            "removed": list(document_meta.get("removed") or []),
            "state": pyscript.serialize(state),
            "per_split": {
                split: {
                    "before": before.get(split, sum(before.values())),
                    "after": frames[split].row_count,
                }
                for split in frames
            },
            "outputs": split_outputs,
            "rows_before": sum(before.values()),
            "rows_produced": sum(table.row_count for table in frames.values()),
            "added": {
                split: [
                    name
                    for name in frames[split].names
                    if name not in names_before.get(split, [])
                ]
                for split in frames
            },
            "logs": list(first[2] if len(first) > 2 else []),
            "duration_ms": int((time.perf_counter() - started) * 1000),
        }
        if split_criteria is not None:
            entry["split"] = split_criteria
        job_logs.extend(entry["logs"])
        step_results.append(entry)

    for split, table in frames.items():
        if table.row_count > pyscript.MAX_ROWS:
            raise resource_limit(
                f"split '{split}' has {table.row_count} row(s)",
                f"script_max_rows is {pyscript.MAX_ROWS}",
            )
        fdtab.write_table(job_dir / f"out-{split}.jsonl", table)

    return {
        "ok": True,
        "steps": step_results,
        "frames": list(frames),
        "logs": job_logs,
        "duration_ms": int((time.perf_counter() - started_job) * 1000),
    }


def main(argv: list[str]) -> int:
    job_path = Path(argv[1])
    result_path = Path(argv[2])
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
        document = execute(job)
    except CommandError as error:
        document = _error(error.code, error.message, error.detail or "")
    except MemoryError:
        document = _error(ErrorCode.kResourceLimitExceeded, "the preprocessing job ran out of memory")
    except Exception as exc:  # noqa: BLE001 - the parent needs a reason, never a traceback
        document = _error(ErrorCode.kInternal, "the python worker failed", f"{type(exc).__name__}: {exc}")
    result_path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return 0 if document.get("ok") else 1


if __name__ == "__main__":  # pragma: no cover - executed in the child process
    sys.exit(main(sys.argv))
