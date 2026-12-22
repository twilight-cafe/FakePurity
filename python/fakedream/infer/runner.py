"""Inference: score a split or an uploaded file with one or more models.

Design notes that matter for clients:

* ``table=train|verify|test`` exports the hand-off table to ``infer/data/<hash>.csv``
  first, so a split and an uploaded file travel the same read/encode/predict/write path;
* an uploaded file is pushed through the recorded preprocessing steps (using the state
  learned on the training split) and then through the window the model was trained with;
* ``teacher_forcing`` decides whether the window's past labels are real answers or the
  model's own predictions;
* voting is by **label name**, never by class id, because two models may order their
  vocabularies differently.
"""

from __future__ import annotations

import csv
import io
import json
import pickle
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.columns import from_json, label_name
from ..data.handoff import read_meta, read_split
from ..data.schema import validate_table_schema
from ..data.kinds import label_text
from ..data.table import Table, read_table, write_csv
from ..db import Database
from ..errors import inference_failed, invalid, model_load_failed, not_found
from ..hashing import sha256_bytes, sha256_file, sha256_text
from ..layout import WorkspacePaths, ensure_within
from ..preprocess.pipeline import replay_steps
from ..times import now_iso
from ..train.envelope import ModelEnvelope, read_envelope
from ..train.trainer import (
    Encoder,
    build_estimator,
    encode_frame,
    encoders_from_envelope,
    preprocess_plan,
    resolve_algorithm,
    window_layout,
)

VOTING_STRATEGIES = ("single", "majority", "weighted_average")


@dataclass
class ModelHandle:
    digest: str
    record: dict[str, Any]
    envelope: ModelEnvelope
    encoders: list[Encoder]


@dataclass
class InferenceOutcome:
    result_hash: str
    input_hash: str
    input_name: str
    row_count: int
    columns: list[str]
    model_hashes: list[str]
    weights: dict[str, float]
    voting_strategy: str
    path: Path
    predictions: list[str] = field(default_factory=list)
    per_model: dict[str, list[str]] = field(default_factory=dict)
    retrain: Optional[dict[str, Any]] = None


@dataclass
class RetrainBlock:
    index: int
    start: Any
    end: Any
    indices: np.ndarray


@dataclass
class RetrainPlan:
    date_column: Optional[str]
    dates: pd.Series
    blocks: list[RetrainBlock]


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------


def load_models(
    paths: WorkspacePaths,
    database: Database,
    hashes: Optional[Sequence[str]],
) -> list[ModelHandle]:
    if hashes:
        records = []
        for digest in hashes:
            record = database.model(digest)
            if record is None:
                raise not_found(
                    f"model '{digest}' is not in this workspace",
                    "list the models with GET /v1/workspaces/<name>/models",
                )
            if not record["committed"]:
                raise invalid(
                    f"model '{digest}' is not committed",
                    "only saved models may be used for inference; commit it first",
                )
            records.append(record)
    else:
        records = database.models(committed=True)
        if not records:
            raise invalid(
                "this workspace has no committed models",
                "run commit first, or name the models with model_hashes",
            )
    handles: list[ModelHandle] = []
    for record in records:
        path = paths.model_file(record["hash"])
        if not path.is_file():
            raise model_load_failed(
                f"the file of model '{record['hash']}' is missing",
                "retrain the model, or name other models in the request",
            )
        envelope = read_envelope(path)
        encoders = encoders_from_envelope(envelope.columns, envelope.feature_names)
        handles.append(ModelHandle(record["hash"], record, envelope, encoders))
    return handles


class _PickledModel:
    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(matrix), dtype=int)


class _BoosterModel:
    def __init__(self, booster: Any, *, kind: str) -> None:
        self.booster = booster
        self.kind = kind

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.kind == "lightgbm":
            raw = self.booster.predict(matrix)
        else:
            import xgboost as xgb

            raw = self.booster.predict(xgb.DMatrix(matrix))
        array = np.asarray(raw)
        if array.ndim == 1:
            array = np.column_stack([1.0 - array, array])
        return np.asarray(np.argmax(array, axis=1), dtype=int)


_CACHE: dict[str, Any] = {}
_CACHE_LIMIT = 8


def runtime_model(handle: ModelHandle) -> Any:
    cached = _CACHE.get(handle.digest)
    if cached is not None:
        return cached
    envelope = handle.envelope
    if envelope.library == "sklearn":
        estimator: Any = _PickledModel(pickle.loads(envelope.payload))
    elif envelope.library == "lightgbm":
        import lightgbm as lgb

        estimator = _BoosterModel(
            lgb.Booster(model_str=envelope.payload.decode("utf-8")), kind="lightgbm"
        )
    elif envelope.library == "xgboost":
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(bytearray(envelope.payload))
        estimator = _BoosterModel(booster, kind="xgboost")
    else:
        from ..train.torch_models import TorchEstimator

        extra = envelope.extra or {}
        recorded_device = str(extra.get("device", "cpu"))
        if recorded_device == "cuda":
            import torch

            if not torch.cuda.is_available():
                recorded_device = "cpu"
        estimator = TorchEstimator.restore(
            envelope.params,
            envelope.payload,
            device=recorded_device,
            threads=int(extra.get("threads", 1)),
            seed=int(extra.get("seed", 0)),
        )
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[handle.digest] = estimator
    return estimator


# --------------------------------------------------------------------------
# input preparation
# --------------------------------------------------------------------------


def _export_table(paths: WorkspacePaths, table: Table) -> Path:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(table.names)
    for row in table.raw:
        writer.writerow(["" if cell is None else cell for cell in row])
    digest = sha256_text(buffer.getvalue())
    target = paths.infer_input(digest)
    if not target.is_file():
        write_csv(target, table.names, table.raw)
    return target


def resolve_input(
    paths: WorkspacePaths,
    *,
    input_file: Optional[str],
    table: Optional[str],
) -> tuple[Table, str, str, Path]:
    if bool(input_file) == bool(table):
        raise invalid(
            "provide exactly one of input_file and table",
            "input_file scores a CSV; table scores a split of the hand-off database",
        )
    if table:
        if table not in ("train", "verify", "test"):
            raise invalid(f"'{table}' is not a split name", "use train, verify or test")
        if not paths.handoff.is_file():
            raise not_found(
                "this workspace has no hand-off database",
                "run preprocess first, or pass input_file",
            )
        source = read_split(paths.handoff, table)
        path = _export_table(paths, source)
        return source, f"handoff:{table}", sha256_file(path), path
    assert input_file is not None
    candidate = Path(input_file)
    if not candidate.is_absolute():
        raise invalid(
            f"input_file '{input_file}' must be an absolute path",
            "relative paths are ambiguous; use the path you received from an upload",
        )
    resolved = ensure_within(paths.root, candidate)
    allowed = [paths.sub("infer/data").resolve(), paths.sub("data").resolve()]
    if not any(root == resolved.parent or root in resolved.parents for root in allowed):
        raise invalid(
            "input_file must live in this workspace's data/ or infer/data directory",
            "upload it first with POST /v1/workspaces/<name>/files?target=infer/data",
        )
    if not resolved.is_file():
        raise not_found(f"input_file '{input_file}' does not exist")
    digest = sha256_file(resolved)
    from ..uploads import lookup as lookup_upload

    display = lookup_upload(paths, digest, resolved.name)
    return read_table(resolved, description="inference input"), display, digest, resolved


def prepare_source(
    paths: WorkspacePaths,
    source: Table,
    *,
    from_table: bool,
    job_id: str,
    tmp_dir: Path,
    timeout_seconds: int,
    logger: Optional[Any] = None,
    cancel: Optional[threading.Event] = None,
    plan: Optional[dict[str, Any]] = None,
) -> tuple[Table, dict[str, Any]]:
    meta = (
        plan
        if plan is not None
        else (read_meta(paths.handoff) if paths.handoff.is_file() else {})
    )
    if not from_table and meta.get("schema"):
        validate_table_schema(
            source, meta.get("schema") or {}, description="the inference input"
        )
    if not from_table and meta.get("steps"):
        source = replay_steps(
            source,
            meta.get("steps") or [],
            workspace=paths,
            tmp_dir=tmp_dir / "replay",
            timeout_seconds=timeout_seconds,
            seed=int(meta.get("seed", 0)),
            label=meta.get("label"),
            columns=from_json(meta.get("columns") or []),
            job_id=job_id,
            logger=logger,
            cancel=cancel,
        )
    return source, meta


def _plan_signature(plan: dict[str, Any]) -> str:
    return sha256_text(
        json.dumps(plan, sort_keys=True, ensure_ascii=False, default=str)
    )


def _stored_plan(handle: ModelHandle) -> Optional[dict[str, Any]]:
    extra = handle.envelope.extra or {}
    candidate = extra.get("preprocess")
    return candidate if isinstance(candidate, dict) and candidate else None


def _model_plan(
    handle: ModelHandle, fallback: dict[str, Any]
) -> dict[str, Any]:
    return _stored_plan(handle) or fallback


def _plan_window(plan: dict[str, Any], *, from_table: bool) -> int:
    if from_table:
        return 1
    steps = plan.get("steps") or []
    has_window_flow = any(
        isinstance(step, dict)
        and str(step.get("type")) == "builtin"
        and str(step.get("name")) == "window"
        for step in steps
    )
    # A replayed window flow has already collapsed the rows, so the prediction
    # matrix must not apply the window a second time.
    if has_window_flow:
        return 1
    return int(plan.get("window", 1))


# --------------------------------------------------------------------------
# window + predict
# --------------------------------------------------------------------------


def window_matrix(
    table: Table,
    *,
    window: int,
    label_column: Optional[str],
    label_values: Optional[Sequence[str]],
    with_label_history: bool,
) -> pd.DataFrame:
    rows = table.row_count
    data: dict[str, Any] = {}
    base_columns = [name for name in table.names if name != label_column]
    for name in base_columns:
        column = table.frame[name]
        if window <= 1:
            data[name] = np.asarray(column) if rows else []
            continue
        for position in range(window):
            indices = np.clip(
                np.arange(rows) - (window - 1 - position), 0, max(0, rows - 1)
            )
            data[f"{name}_w{position}"] = np.asarray(column)[indices] if rows else []
    if with_label_history and label_column:
        if label_values is None and label_column not in table.names:
            raise invalid(
                f"the input has no '{label_column}' column, so the window has no history",
                "include the label column, or run inference with teacher_forcing=false",
            )
        for position in range(window - 1):
            indices = np.clip(
                np.arange(rows) - (window - 1 - position), 0, max(0, rows - 1)
            )
            if label_values is not None and len(label_values):
                sequence = list(label_values)
                if len(sequence) < rows:
                    sequence = sequence + [sequence[-1]] * (rows - len(sequence))
                values = np.asarray(sequence, dtype=object)[indices]
            else:
                values = np.asarray(table.frame[label_column], dtype=object)[indices]
            data[f"{label_column}_w{position}"] = values
    return pd.DataFrame(data)


def predict_with_model(
    handle: ModelHandle,
    table: Table,
    *,
    window: int,
    teacher_forcing: bool,
    label_values: Optional[Sequence[str]],
    logger: Optional[Any] = None,
    should_cancel: Optional[Callable[[], None]] = None,
) -> list[str]:
    if should_cancel is not None:
        should_cancel()
    envelope = handle.envelope
    labels = envelope.labels
    label_column = envelope.extra.get("label") if envelope.extra else None
    if label_column is None and envelope.columns:
        label_column = label_name(from_json(envelope.columns))
    has_history = any(
        label_column and name.startswith(f"{label_column}_w")
        for name in envelope.feature_names
    )
    # Without real past labels (teacher_forcing off, or a file that simply has no
    # label column) the only honest history is the model's own earlier answers.
    if window > 1 and has_history and (not teacher_forcing or label_values is None):
        return _autoregressive(
            handle,
            table,
            window=window,
            label_column=label_column,
            should_cancel=should_cancel,
        )
    matrix = window_matrix(
        table,
        window=window,
        label_column=label_column if has_history else None,
        label_values=label_values if teacher_forcing else None,
        with_label_history=bool(has_history),
    )
    predicted = runtime_model(handle).predict(_encode_matrix(handle, matrix))
    if should_cancel is not None:
        should_cancel()
    return [_label_at(labels, code) for code in predicted]


def _autoregressive(
    handle: ModelHandle,
    table: Table,
    *,
    window: int,
    label_column: Optional[str],
    should_cancel: Optional[Callable[[], None]] = None,
) -> list[str]:
    """Score a windowed model without labels, feeding its own answers back.

    The feature windows are built once; only the label-history columns change per
    row.  A slot that reaches before the first row has no history at all and is
    filled with the first label of the vocabulary — the documented placeholder —
    not with the first prediction.
    """

    envelope = handle.envelope
    labels = envelope.labels
    seed = labels[0] if labels else ""
    base = window_matrix(
        table,
        window=window,
        label_column=label_column,
        label_values=None,
        with_label_history=False,
    )
    predictions: list[str] = []
    for index in range(table.row_count):
        if should_cancel is not None:
            should_cancel()
        row = base.iloc[[index]].copy()
        for position in range(window - 1):
            source = index - (window - 1 - position)
            row[f"{label_column}_w{position}"] = seed if source < 0 else predictions[source]
        predicted = runtime_model(handle).predict(_encode_matrix(handle, row))
        predictions.append(_label_at(labels, int(predicted[0])))
    return predictions


def _encode_matrix(handle: ModelHandle, matrix: pd.DataFrame) -> np.ndarray:
    envelope = handle.envelope
    missing = [name for name in envelope.feature_names if name not in matrix.columns]
    if missing:
        raise invalid(
            "the input is missing feature columns this model needs: "
            + ", ".join(sorted(missing)),
            "check the file against the hand-off column mapping",
        )
    ordered = matrix.reindex(columns=envelope.feature_names)
    encoded = encode_frame(
        Table(
            list(ordered.columns),
            {name: "numeric" for name in ordered.columns},
            ordered.reset_index(drop=True),
            [],
        ),
        handle.encoders,
        split="input",
    )
    # A cell spelled "inf" is not a number at read time, but the model re-tags
    # the column numeric and pandas turns it back into infinity (as does a
    # finite float64 too large for the float32 matrix).  Every estimator
    # refuses to predict on it, and that ValueError used to reach the client as
    # a 500 instead of a rejected input.
    non_finite = [
        name
        for position, name in enumerate(envelope.feature_names)
        if not bool(np.isfinite(encoded[:, position]).all())
    ]
    if non_finite:
        raise inference_failed(
            "the input has a value that is not finite: " + ", ".join(non_finite),
            "each feature must be a finite number",
        )
    return encoded


def _label_at(labels: Sequence[str], code: int) -> str:
    return labels[code] if 0 <= int(code) < len(labels) else str(code)


# --------------------------------------------------------------------------
# voting
# --------------------------------------------------------------------------


def resolve_weights(weights: Any, handles: Sequence[ModelHandle]) -> dict[str, float]:
    hashes = [handle.digest for handle in handles]
    if weights is None:
        resolved: dict[str, float] = {}
        for handle in handles:
            metrics = handle.record.get("metrics") or {}
            value = 1.0
            for split in ("test", "verify"):
                candidate = (metrics.get(split) or {}).get("accuracy")
                if isinstance(candidate, (int, float)):
                    value = float(candidate)
                    break
            resolved[handle.digest] = value
        return resolved
    if isinstance(weights, dict):
        resolved = {}
        for digest in hashes:
            if digest not in weights:
                raise invalid(
                    f"weights has no entry for model '{digest}'",
                    "give a weight for every model in the request",
                )
            resolved[digest] = _weight_number(weights[digest])
        return resolved
    if isinstance(weights, list):
        if len(weights) != len(hashes):
            raise invalid(
                "weights must have one entry per model",
                f"{len(weights)} weights for {len(hashes)} models",
            )
        return {digest: _weight_number(raw) for digest, raw in zip(hashes, weights)}
    raise invalid("weights must be a list or an object keyed by model hash")


def _weight_number(raw: Any) -> float:
    if isinstance(raw, bool):
        raise invalid("a weight must be a number", repr(raw))
    try:
        value = float(raw)
    except OverflowError as exc:
        # An unbounded JSON integer no longer fits a float.
        raise invalid("a weight must be a finite number", repr(raw)) from exc
    except (TypeError, ValueError) as exc:
        raise invalid("a weight must be a number", repr(raw)) from exc
    if not np.isfinite(value):
        # ``nan`` compares false against everything, so a model weighted ``nan``
        # would silently never win; ``inf`` would always win.
        raise invalid("a weight must be a finite number", repr(raw))
    if value < 0:
        raise invalid("a weight must not be negative", str(value))
    return value


def vote(
    per_model: dict[str, list[str]],
    hashes: Sequence[str],
    strategy: str,
    weights: dict[str, float],
) -> list[str]:
    if strategy not in VOTING_STRATEGIES:
        raise invalid(
            f"voting strategy '{strategy}' is unknown",
            "use " + ", ".join(VOTING_STRATEGIES),
        )
    length = len(per_model[hashes[0]])
    if strategy == "single":
        return list(per_model[hashes[0]])
    weighted = strategy == "weighted_average" and any(
        weights.get(digest, 0.0) > 0 for digest in hashes
    )
    result: list[str] = []
    for row in range(length):
        scores: dict[str, float] = {}
        for digest in hashes:
            label = per_model[digest][row]
            scores[label] = scores.get(label, 0.0) + (
                float(weights.get(digest, 0.0)) if weighted else 1.0
            )
        best_label = per_model[hashes[0]][row]
        best_score = -1.0
        for digest in hashes:
            label = per_model[digest][row]
            if scores[label] > best_score:
                best_score = scores[label]
                best_label = label
        result.append(best_label)
    return result


# --------------------------------------------------------------------------
# retraining while scoring
# --------------------------------------------------------------------------


def _window_parts(name: str) -> tuple[str, int]:
    """Split ``<base>_<position>`` names produced by the window flow."""

    base, separator, position = name.rpartition("_")
    if separator and position.isdigit():
        try:
            return base, int(position)
        except ValueError:
            # CPython refuses int(str) beyond 4300 digits; such a name is a
            # column, not a window position.
            return name, -1
    return name, -1


def _retrain_date_column(table: Table) -> Optional[str]:
    for name in table.names:
        if name.strip().lower() == "date":
            return name
    # A windowed table turns ``date`` into ``date_0 .. date_{n-1}``.  Position
    # ``n-1`` is the current row of the window, so that is the date to group by.
    windowed_date: list[tuple[int, str]] = []
    for name in table.names:
        base, position = _window_parts(name)
        if position >= 0 and base.strip().lower() == "date":
            windowed_date.append((position, name))
    if windowed_date:
        return max(windowed_date)[1]
    datetime_columns = [
        name for name in table.names if table.kinds.get(name) == "datetime"
    ]
    if len(datetime_columns) == 1:
        return datetime_columns[0]
    if not datetime_columns:
        return None
    bases: dict[str, list[int]] = {}
    for name in datetime_columns:
        base, position = _window_parts(name)
        if position >= 0:
            bases.setdefault(base, []).append(position)
    if len(bases) == 1:
        base, positions = next(iter(bases.items()))
        return f"{base}_{max(positions)}"
    raise invalid(
        "rolling retraining has more than one possible date column",
        "keep a column named 'date' or exactly one datetime column in the test split; "
        "a window keeps date columns as <name>_0 .. <name>_{n-1}",
    )


def _retrain_block_label(block: RetrainBlock) -> str:
    if isinstance(block.start, pd.Timestamp):
        return f"{block.start:%Y-%m-%d}..{block.end:%Y-%m-%d}"
    return f"row {int(block.start) + 1}..{int(block.end) + 1}"


def _retrain_dates(table: Table, column: str) -> pd.Series:
    if column not in table.names:
        raise invalid(
            f"the inference input has no date column '{column}'",
            "keep the date column through preprocessing or disable rolling retraining",
        )
    parsed = pd.to_datetime(
        table.frame[column], errors="coerce", format="mixed", utc=True
    )
    parsed = parsed.dt.tz_localize(None).reset_index(drop=True)
    missing = int(parsed.isna().sum())
    if missing:
        raise invalid(
            f"{missing} row(s) in the inference input have no readable date",
            f"fix the date column '{column}' or disable rolling retraining",
        )
    return parsed


def plan_retraining(table: Table, every_days: int) -> RetrainPlan:
    if every_days < 1:
        raise invalid("retrain_every_days must be at least 1")
    column = _retrain_date_column(table)
    if column is None:
        # Without dates, every N rows form one block in their existing order.
        if table.row_count == 0:
            raise invalid("the inference input has no rows to retrain against")
        dates = pd.Series(range(table.row_count), dtype="int64")
        blocks: list[RetrainBlock] = []
        position = 0
        while position < table.row_count:
            end = min(position + every_days, table.row_count)
            blocks.append(
                RetrainBlock(
                    index=len(blocks),
                    start=position,
                    end=end - 1,
                    indices=np.arange(position, end),
                )
            )
            position = end
        return RetrainPlan(date_column=None, dates=dates, blocks=blocks)
    dates = _retrain_dates(table, column)
    unique = sorted(set(dates))
    if not unique:
        raise invalid("the inference input has no rows to retrain against")
    step = pd.Timedelta(days=every_days)
    blocks: list[RetrainBlock] = []
    position = 0
    while position < len(unique):
        start = pd.Timestamp(unique[position])
        stop = start + step
        end = position + 1
        while end < len(unique) and pd.Timestamp(unique[end]) < stop:
            end += 1
        block_dates = {pd.Timestamp(value) for value in unique[position:end]}
        mask = dates.isin(block_dates).to_numpy()
        blocks.append(
            RetrainBlock(
                index=len(blocks),
                start=start,
                end=pd.Timestamp(unique[end - 1]),
                indices=np.flatnonzero(mask),
            )
        )
        position = end
    return RetrainPlan(date_column=column, dates=dates, blocks=blocks)


def _model_label_column(handle: ModelHandle) -> Optional[str]:
    extra = handle.envelope.extra or {}
    candidate = extra.get("label")
    if isinstance(candidate, str) and candidate:
        return candidate
    return label_name(from_json(handle.envelope.columns))


def _retrain_supported(handle: ModelHandle) -> None:
    envelope = handle.envelope
    if envelope.library == "torch":
        raise invalid(
            "rolling retraining does not support torch models yet",
            "use a sklearn, lightgbm or xgboost model, or disable rolling retraining",
        )
    if envelope.library == "sklearn" and envelope.algorithm == "previous":
        raise invalid(
            "rolling retraining does not support the previous-label model",
            "choose another model or disable rolling retraining",
        )


def _retrain_estimator(handle: ModelHandle, seed: int, threads: int):
    _retrain_supported(handle)
    envelope = handle.envelope
    extra = envelope.extra or {}
    saved_seed = int(extra.get("seed", seed))
    saved_threads = int(extra.get("threads", threads))
    saved_device = str(extra.get("device", "cpu"))
    spec, resolved, resolved_device = resolve_algorithm(
        envelope.library,
        envelope.algorithm,
        envelope.params,
        device=saved_device,
    )
    columns = from_json(envelope.columns)
    layout, channels = window_layout(columns, envelope.feature_names)
    return build_estimator(
        spec,
        resolved,
        seed=saved_seed,
        threads=saved_threads,
        window=1,
        device=resolved_device,
        layout=layout,
        channels=channels,
        labels=envelope.labels,
    )


def _retrain_rows(
    handle: ModelHandle,
    input_table: Table,
    plan: RetrainPlan,
    history: dict[str, Table],
    history_dates: dict[str, pd.Series],
    block: RetrainBlock,
    include_train: bool,
    include_verify: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    label_column = _model_label_column(handle)
    if label_column is None:
        raise invalid(
            "the model has no label column description",
            "retrain the model or disable rolling retraining",
        )
    mapping = {label: index for index, label in enumerate(handle.envelope.labels)}
    sources: list[tuple[str, Table, pd.Series]] = []
    if include_train:
        sources.append(("train", history["train"], history_dates["train"]))
    if include_verify:
        sources.append(("verify", history["verify"], history_dates["verify"]))
    # Earlier labeled rows of the scored table are known by the time a block starts.
    sources.append(("test", input_table, plan.dates))
    frames: list[pd.DataFrame] = []
    codes: list[int] = []
    for split, table, dates in sources:
        if label_column not in table.names:
            raise invalid(
                f"the '{split}' history has no label column '{label_column}'",
                "rolling retraining needs true labels in the input and history",
            )
        if plan.date_column is None and split != "test":
            # History splits have no shared timeline with the scored rows.  Use
            # all of the selected history instead of arbitrarily taking only
            # its first N rows relative to a row-order test block.
            selected = np.arange(table.row_count)
        else:
            selected = np.flatnonzero((dates < block.start).to_numpy())
        labels = table.frame[label_column].reset_index(drop=True)
        keep: list[int] = []
        for index in selected:
            text = label_text(labels.iloc[int(index)])
            if not text:
                continue
            code = mapping.get(text)
            if code is None:
                raise invalid(
                    f"label '{text}' is not in the model vocabulary",
                    "the input and the model were trained on different label sets",
                )
            keep.append(int(index))
            codes.append(int(code))
        if keep:
            frames.append(table.frame.iloc[keep].reset_index(drop=True))
    if not frames:
        return None, None
    matrix = _encode_matrix(handle, pd.concat(frames, ignore_index=True))
    return matrix, np.asarray(codes, dtype=np.int64)


def _retrain_predictions(
    handle: ModelHandle,
    input_table: Table,
    plan: RetrainPlan,
    history: dict[str, Table],
    history_dates: dict[str, pd.Series],
    *,
    include_train: bool,
    include_verify: bool,
    seed: int,
    threads: int,
    should_cancel: Optional[Callable[[], None]] = None,
    on_block: Optional[Callable[[int, int, RetrainBlock], None]] = None,
) -> list[str]:
    predictions: list[Optional[str]] = [None] * input_table.row_count
    for block in plan.blocks:
        if should_cancel is not None:
            should_cancel()
        matrix, codes = _retrain_rows(
            handle,
            input_table,
            plan,
            history,
            history_dates,
            block,
            include_train,
            include_verify,
        )
        block_frame = input_table.frame.iloc[block.indices]
        usable = (
            matrix is not None
            and codes is not None
            and len(set(int(value) for value in codes)) == len(handle.envelope.labels)
        )
        if usable:
            estimator = _retrain_estimator(handle, seed, threads)
            estimator.fit(matrix, codes)
            predicted = estimator.predict(_encode_matrix(handle, block_frame))
        else:
            # No history or missing classes: the committed model is the only
            # honest predictor for this block.
            predicted = runtime_model(handle).predict(_encode_matrix(handle, block_frame))
        labels = [_label_at(handle.envelope.labels, int(value)) for value in predicted]
        for position, label in zip(block.indices, labels):
            predictions[int(position)] = label
        if should_cancel is not None:
            should_cancel()
        if on_block is not None:
            on_block(block.index + 1, len(plan.blocks), block)
    if any(value is None for value in predictions):
        raise invalid(
            "rolling retraining left some rows without a prediction",
            "check the date column and the test split",
        )
    return [str(value) for value in predictions]


def _retrain_context(
    paths: WorkspacePaths,
    table: Table,
    every_days: int,
    include_train: bool,
    include_verify: bool,
) -> tuple[RetrainPlan, dict[str, Table], dict[str, pd.Series]]:
    if every_days < 1:
        raise invalid("retrain_every_days must be at least 1")
    if not include_train and not include_verify:
        raise invalid(
            "rolling retraining needs at least one fixed split",
            "select the train split, the verify split, or both",
        )
    plan = plan_retraining(table, every_days)
    history: dict[str, Table] = {}
    history_dates: dict[str, pd.Series] = {}
    for split, include in (("train", include_train), ("verify", include_verify)):
        if not include:
            continue
        history[split] = read_split(paths.handoff, split)
        if plan.date_column is None:
            history_dates[split] = pd.Series(
                range(history[split].row_count), dtype="int64"
            )
        else:
            history_dates[split] = _retrain_dates(history[split], plan.date_column)
    return plan, history, history_dates


# --------------------------------------------------------------------------
# the whole run
# --------------------------------------------------------------------------


def run(
    *,
    paths: WorkspacePaths,
    database: Database,
    input_file: Optional[str] = None,
    table: Optional[str] = None,
    model_hashes: Optional[Sequence[str]] = None,
    voting_strategy: str = "single",
    weights: Any = None,
    teacher_forcing: bool = True,
    retrain_every_days: int = 0,
    retrain_include_train: bool = True,
    retrain_include_verify: bool = True,
    job_id: str = "",
    tmp_dir: Optional[Path] = None,
    timeout_seconds: int = 60,
    logger: Optional[Any] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
    cancel: Optional[threading.Event] = None,
    should_cancel: Optional[Callable[[], None]] = None,
) -> InferenceOutcome:
    def checkpoint() -> None:
        if should_cancel is not None:
            should_cancel()

    def announce(message: str) -> None:
        if logger is not None:
            logger(message)

    checkpoint()
    if voting_strategy not in VOTING_STRATEGIES:
        raise invalid(
            f"voting strategy '{voting_strategy}' is unknown",
            "use " + ", ".join(VOTING_STRATEGIES),
        )
    handles = load_models(paths, database, model_hashes)
    announce(f"inference: loaded {len(handles)} committed model(s)")
    checkpoint()
    source, input_name, input_hash, source_path = resolve_input(
        paths, input_file=input_file, table=table
    )
    announce(f"inference: scoring {input_name} ({source.row_count} row(s))")
    # New models carry their own recipe, so raw inference does not depend on the
    # current hand-off at all.  Only table inference, or an old model without a
    # plan, needs to read it.
    needs_current_plan = bool(table) or any(
        _stored_plan(handle) is None for handle in handles
    )
    current_meta = (
        read_meta(paths.handoff)
        if needs_current_plan and paths.handoff.is_file()
        else {}
    )
    current_plan = preprocess_plan(current_meta) if current_meta else {}
    base_tmp_dir = tmp_dir or paths.tmp_job_dir(job_id or "infer")
    prepared_by_plan: dict[str, Table] = {}
    entries: list[tuple[ModelHandle, Table, dict[str, Any]]] = []
    for handle in handles:
        checkpoint()
        plan = _model_plan(handle, current_plan)
        if table:
            # The selected split was produced by the workspace's current recipe;
            # applying another recipe to it is impossible without the raw data.
            if _plan_signature(plan) != _plan_signature(current_plan):
                raise invalid(
                    f"model '{handle.digest[:12]}' was trained with a different "
                    "preprocessing recipe",
                    "upload the raw data instead of a hand-off table, or retrain "
                    "on the current recipe",
                )
            prepared = source
        else:
            signature = _plan_signature(plan)
            prepared = prepared_by_plan.get(signature)
            if prepared is None:
                prepared, _ = prepare_source(
                    paths,
                    source,
                    from_table=False,
                    job_id=f"{job_id or 'infer'}-{signature[:12]}",
                    tmp_dir=base_tmp_dir / signature[:12],
                    timeout_seconds=timeout_seconds,
                    logger=logger,
                    cancel=cancel,
                    plan=plan,
                )
                prepared_by_plan[signature] = prepared
        if "model_prediction" in prepared.names:
            raise invalid(
                "the input already has a 'model_prediction' column",
                "results are appended, so an existing prediction column would be overwritten",
            )
        entries.append((handle, prepared, plan))
    checkpoint()
    per_model: dict[str, list[str]] = {}
    result_table = entries[0][1]
    retrain_plan: Optional[RetrainPlan] = None
    retrain_history: dict[str, Table] = {}
    retrain_history_dates: dict[str, pd.Series] = {}
    retrain_summary: Optional[dict[str, Any]] = None
    if retrain_every_days > 0:
        if input_file is not None or table != "test":
            raise invalid(
                "rolling retraining scores a labeled hand-off test split",
                "use table=test, or set retrain_every_days=0",
            )
        retrain_plan, retrain_history, retrain_history_dates = _retrain_context(
            paths,
            result_table,
            retrain_every_days,
            retrain_include_train,
            retrain_include_verify,
        )
        for handle in handles:
            _retrain_supported(handle)
            if _model_label_column(handle) not in result_table.names:
                raise invalid(
                    "rolling retraining needs the test split to contain the label column",
                    "score a labeled hand-off split, or disable rolling retraining",
                )
        retrain_summary = {
            "every_days": retrain_every_days,
            "include_train": retrain_include_train,
            "include_verify": retrain_include_verify,
            "date_column": retrain_plan.date_column or "",
            "blocks": len(retrain_plan.blocks),
        }
        location = (
            f"on '{retrain_plan.date_column}'"
            if retrain_plan.date_column is not None
            else "in row order"
        )
        announce(
            f"inference: rolling retraining every {retrain_every_days} day(s) "
            f"in {len(retrain_plan.blocks)} block(s) {location}"
        )
    work_total = len(entries) * (
        len(retrain_plan.blocks) if retrain_plan is not None else 1
    )
    work_done = 0

    def advance(message: str) -> None:
        nonlocal work_done
        work_done += 1
        if progress is not None:
            progress(work_done, work_total, message)

    for index, (handle, prepared, plan) in enumerate(entries):
        checkpoint()
        announce(
            f"inference: model {index + 1}/{len(entries)} "
            f"{handle.envelope.algorithm} ({handle.digest[:12]}) started"
        )
        if retrain_plan is not None:
            per_model[handle.digest] = _retrain_predictions(
                handle,
                prepared,
                retrain_plan,
                retrain_history,
                retrain_history_dates,
                include_train=retrain_include_train,
                include_verify=retrain_include_verify,
                seed=0,
                threads=1,
                should_cancel=should_cancel,
                on_block=lambda completed, total, block: advance(
                    f"model {index + 1}/{len(entries)} retrain block "
                    f"{completed}/{total} · {_retrain_block_label(block)}"
                    f" · {len(block.indices)} row(s)"
                ),
            )
            checkpoint()
            continue
        label = plan.get("label")
        label_values: Optional[list[str]] = None
        if teacher_forcing and label and label in prepared.names:
            label_values = [label_text(value) for value in prepared.frame[label]]
        per_model[handle.digest] = predict_with_model(
            handle,
            prepared,
            window=_plan_window(plan, from_table=bool(table)),
            teacher_forcing=teacher_forcing,
            label_values=label_values,
            logger=logger,
            should_cancel=should_cancel,
        )
        advance(
            f"model {index + 1}/{len(entries)} {handle.envelope.algorithm} "
            f"· {len(per_model[handle.digest])} row(s)"
        )
        checkpoint()
    if (
        len({_plan_signature(plan) for _handle, _table, plan in entries}) > 1
        and voting_strategy != "single"
    ):
        raise invalid(
            "models trained with different preprocessing recipes cannot vote together",
            "use voting_strategy=single, or infer models trained with the same recipe together",
        )
    if len({len(values) for values in per_model.values()}) != 1:
        raise invalid(
            "the models' preprocessing plans produced different row counts",
            "use models trained with the same recipe, or infer them separately",
        )
    resolved_weights = resolve_weights(weights, handles)
    hashes = [handle.digest for handle in handles]
    predictions = vote(per_model, hashes, voting_strategy, resolved_weights)
    checkpoint()
    columns = list(result_table.names) + ["model_prediction"]
    rows = [list(row) + [predictions[index]] for index, row in enumerate(result_table.raw)]
    digest = sha256_bytes(_csv_bytes(columns, rows))
    result_path = paths.infer_result(digest)
    if not result_path.is_file():
        write_csv(result_path, columns, rows)
    announce(
        f"inference: {voting_strategy} vote over {len(hashes)} model(s), "
        f"wrote {result_path.name}"
    )
    timestamp = now_iso()
    for handle in handles:
        checkpoint()
        database.insert_inference(
            {
                "result_hash": digest,
                "model_hash": handle.digest,
                "input_hash": input_hash,
                "input_name": input_name,
                "job_id": job_id,
                "row_count": len(rows),
                "columns_json": json.dumps(columns, ensure_ascii=False),
                "weights_json": json.dumps(
                    {"strategy": voting_strategy, "weights": resolved_weights},
                    sort_keys=True,
                ),
                "created_at": timestamp,
            }
        )
    return InferenceOutcome(
        result_hash=digest,
        input_hash=input_hash,
        input_name=input_name,
        row_count=len(rows),
        columns=columns,
        model_hashes=hashes,
        weights=resolved_weights,
        voting_strategy=voting_strategy,
        path=result_path,
        predictions=predictions,
        per_model=per_model,
        retrain=retrain_summary,
    )


def _csv_bytes(columns: Sequence[str], rows: Sequence[Sequence[Optional[str]]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if cell is None else cell for cell in row])
    return buffer.getvalue().encode("utf-8")
