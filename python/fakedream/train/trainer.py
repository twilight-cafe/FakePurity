"""Training orchestration: encode, fit, score three splits, persist.

Every call records a microsecond-resolution ``trained_at`` time and a unique
``training_id`` in the envelope meta before hashing.  Repeating a training run
therefore creates a new model instead of overwriting the previous one.

One code path serves ``train`` and ``hyper-search``: the search only chooses
parameters, then calls :func:`train_one` with them, so a searched model and a
typed request use the same envelope, scoring and persistence rules.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.columns import (
    ROLE_FEATURE,
    ROLE_LABEL,
    ColumnSpec,
    from_json,
    label_name,
    to_json,
)
from ..data.handoff import read_meta, read_split, table_names
from ..data.kinds import label_text
from ..data.table import Table
from ..layout import replace_with_retry, temporary_path
from ..db import Database
from ..errors import invalid, not_found, training_failed
from ..layout import WorkspacePaths
from ..times import now
from .adapters import (
    ConstantEstimator,
    LightGBMEstimator,
    PreviousEstimator,
    SklearnEstimator,
    XGBoostEstimator,
)
from .envelope import ModelEnvelope, write_model
from .metrics import compute
from .specs import AlgorithmSpec, get_algorithm
from .torch_models import TorchEstimator, resolve_device

SPLITS = ("train", "verify", "test")
UNKNOWN_POLICIES = ("error", "unknown", "ignore", "other")
PREPROCESS_PLAN_FORMAT = "fakedream-preprocess/1"


def preprocess_plan(meta: dict[str, Any]) -> dict[str, Any]:
    """The part of a hand-off that a model must replay on new raw data.

    This document is stored in the model envelope, so a model keeps the recipe
    it was trained with even after the workspace is preprocessed again.
    ``source_job`` is deliberately not part of the recipe: a re-run with the
    same steps should still compare equal.
    """

    return {
        "format": PREPROCESS_PLAN_FORMAT,
        "steps": meta.get("steps") or [],
        "seed": int(meta.get("seed", 0)),
        "label": str(meta.get("label") or ""),
        "columns": meta.get("columns") or [],
        "window": int(meta.get("window", 1)),
        "window_flow": bool(meta.get("window_flow", False)),
        "schema": meta.get("schema") or {},
        "on_unknown": str(meta.get("on_unknown") or "error"),
        "unknown_value": int(meta.get("unknown_value", -1)),
    }


@dataclass
class Dataset:
    frames: dict[str, Table]
    columns: list[ColumnSpec]
    label: str
    labels: list[str]
    window: int
    feature_columns: list[str]
    meta: dict[str, Any] = field(default_factory=dict)
    on_unknown: str = "error"
    unknown_value: float = -1.0
    weight_column: Optional[str] = None

    @property
    def rows(self) -> dict[str, int]:
        return {split: table.row_count for split, table in self.frames.items()}

    @property
    def feature_kinds(self) -> dict[str, str]:
        return {column.name: column.kind for column in self.columns}


@dataclass
class TrainingOutcome:
    library: str
    algorithm: str
    params: dict[str, Any]
    resolved: dict[str, Any]
    digest: str
    bytes: int
    path: Path
    metrics: dict[str, Any]
    evaluations: list[dict[str, Any]]
    labels: list[str]
    features: list[str]
    rows: dict[str, int]
    duration_ms: int
    columns: list[dict[str, Any]]
    created_at: str

def load_dataset(paths: WorkspacePaths) -> Dataset:
    if not paths.handoff.is_file():
        raise not_found(
            "this workspace has no hand-off database",
            "run preprocess before training",
        )
    meta = read_meta(paths.handoff)
    raw_columns = meta.get("columns") or []
    if not raw_columns:
        raise training_failed(
            "the hand-off database has no column mapping",
            "run preprocess again to rebuild it",
        )
    columns = from_json(raw_columns)
    label = label_name(columns) or str(meta.get("label", ""))
    if not label:
        raise invalid(
            "the hand-off database has no label column",
            "run preprocess with label=<column>",
        )
    available = table_names(paths.handoff)
    missing = [split for split in ("train", "verify") if split not in available]
    if missing:
        raise training_failed(
            "the hand-off database is missing split(s): " + ", ".join(missing),
            "run preprocess again with a split flow that outputs train and verify",
        )
    frames = {split: read_split(paths.handoff, split) for split in SPLITS if split in available}
    labels: set[str] = set()
    for split, table in frames.items():
        if label not in table.names:
            raise training_failed(
                f"the '{split}' table has no label column '{label}'",
                "the hand-off database is inconsistent; re-run preprocess",
            )
        missing_rows = sum(1 for value in table.frame[label] if _label_missing(value))
        if missing_rows:
            raise training_failed(
                f"the '{split}' split has {missing_rows} row(s) without a label",
                f"every row needs a value in '{label}'; drop or fill those rows"
                " with a preprocessing step such as filter, dropna or fill_missing",
            )
        labels.update(label_text(value) for value in table.frame[label])
    ordered = sorted(labels)
    features = [
        column.name
        for column in columns
        if column.role == ROLE_FEATURE and column.name in frames["train"].names
    ]
    if not features:
        raise invalid(
            "the hand-off database has no feature columns",
            "mark fewer columns as id/ignored when you run preprocess",
        )
    on_unknown = str(meta.get("on_unknown") or "error")
    if on_unknown not in UNKNOWN_POLICIES:
        raise training_failed(
            f"the hand-off has an unknown on_unknown policy '{on_unknown}'",
            "re-run preprocess with " + ", ".join(UNKNOWN_POLICIES),
        )
    weight_column = next(
        (
            column.name
            for column in columns
            if column.encoding == "weight" and column.name in frames["train"].names
        ),
        None,
    )
    return Dataset(
        frames=frames,
        columns=columns,
        label=label,
        labels=ordered,
        window=int(meta.get("window", 1)),
        feature_columns=features,
        meta=meta,
        on_unknown=on_unknown,
        unknown_value=float(meta.get("unknown_value", -1)),
        weight_column=weight_column,
    )


# --------------------------------------------------------------------------
# feature encoding
# --------------------------------------------------------------------------


@dataclass
class Encoder:
    name: str
    kind: str
    mapping: dict[str, int] = field(default_factory=dict)
    handle_unknown: str = "error"
    unknown_value: float = -1.0

    def to_document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "mapping": self.mapping,
            "handle_unknown": self.handle_unknown,
            "unknown_value": self.unknown_value,
        }


def fit_encoders(dataset: Dataset) -> list[Encoder]:
    train = dataset.frames["train"]
    encoders: list[Encoder] = []
    for name in dataset.feature_columns:
        kind = dataset.feature_kinds.get(name, "text")
        encoder = Encoder(
            name=name,
            kind=kind,
            handle_unknown=dataset.on_unknown,
            unknown_value=float(dataset.unknown_value),
        )
        if kind in ("category", "text"):
            values = sorted({_cell(value) for value in train.frame[name]})
            encoder.mapping = {value: index for index, value in enumerate(values)}
            if dataset.on_unknown == "other":
                encoder.mapping["__other__"] = len(encoder.mapping)
        encoders.append(encoder)
    return encoders


def _label_missing(value: Any) -> bool:
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - exotic objects
        return False


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S") if value.time().isoformat() != "00:00:00" else value.strftime("%Y-%m-%d")
    return label_text(value)


def _unknown_code(encoder: Encoder) -> float:
    """The code an unseen value receives under the hand-off's policy."""

    if encoder.handle_unknown == "ignore":
        return 0.0
    return float(encoder.unknown_value)


def _example(values: Sequence[Any], limit: int = 3) -> str:
    samples = [repr(value) for value in list(values)[:limit]]
    return ", ".join(samples)


def encode_frame(table: Table, encoders: Sequence[Encoder], *, split: str) -> np.ndarray:
    columns: dict[str, np.ndarray] = {}
    for encoder in encoders:
        if encoder.name not in table.names:
            raise invalid(
                f"the '{split}' table has no feature column '{encoder.name}'",
                "the hand-off database is inconsistent; re-run preprocess",
            )
        series = table.frame[encoder.name]
        if encoder.kind == "numeric":
            converted = pd.to_numeric(series, errors="coerce")
            missing = series.map(_label_missing).to_numpy(dtype=bool)
            bad = converted.isna().to_numpy(dtype=bool) & ~missing
            if bad.any() and encoder.handle_unknown == "error":
                raise training_failed(
                    f"column '{encoder.name}' in the {split} split has "
                    f"{int(bad.sum())} non-numeric value(s)",
                    f"examples: {_example(series[bad])}; the training split accepted "
                    "this column as numeric. Set on_unknown=ignore to coerce those "
                    "cells, or fix the column with a cast step",
                )
            values = np.array(converted.to_numpy(dtype=float), copy=True)
            values[np.isnan(values)] = 0.0
            if bad.any():
                values[bad] = _unknown_code(encoder)
            columns[encoder.name] = values
        elif encoder.kind == "boolean":
            columns[encoder.name] = np.asarray(
                [1.0 if bool(value) else 0.0 for value in series], dtype=float
            )
        elif encoder.kind == "datetime":
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            missing = series.map(_label_missing).to_numpy(dtype=bool)
            bad = parsed.isna().to_numpy(dtype=bool) & ~missing
            if bad.any() and encoder.handle_unknown == "error":
                raise training_failed(
                    f"column '{encoder.name}' in the {split} split has "
                    f"{int(bad.sum())} value(s) that are not dates",
                    f"examples: {_example(series[bad])}; set on_unknown=ignore to "
                    "coerce them, or cast the column earlier",
                )
            replacement = _unknown_code(encoder) if bad.any() else 0.0
            ordinal = [
                0.0
                if is_missing
                else (value.toordinal() if pd.notna(value) else replacement)
                for value, is_missing in zip(parsed, missing)
            ]
            columns[encoder.name] = np.asarray(ordinal, dtype=float)
        else:
            codes: list[float] = []
            for value in series:
                key = _cell(value)
                code = encoder.mapping.get(key)
                if code is None:
                    if encoder.handle_unknown == "error":
                        raise training_failed(
                            f"column '{encoder.name}' in the {split} split has a value "
                            "the training split never saw",
                            f"value: {key!r}; add it to the training split, encode the "
                            "column earlier, or set on_unknown=unknown/ignore",
                        )
                    if encoder.handle_unknown == "other":
                        code = encoder.mapping.get("__other__")
                    if code is None:
                        code = _unknown_code(encoder)
                codes.append(float(code))
            columns[encoder.name] = np.asarray(codes, dtype=float)
    matrix = pd.DataFrame(columns)
    return matrix.to_numpy(dtype=np.float32)


@dataclass(frozen=True)
class Prepared:
    """One dataset, encoded once: the matrices and truths every trial reuses."""

    encoders: list[Encoder]
    matrices: dict[str, np.ndarray]
    truths: dict[str, np.ndarray]
    weights: dict[str, Optional[np.ndarray]] = field(default_factory=dict)


def prepare(dataset: Dataset) -> Prepared:
    """Encode the feature matrices and the label vectors of every split.

    A search evaluates dozens of parameter sets over the same hand-off, so this
    runs once per search instead of once per trial.  Encoding is pure Python and
    holds the GIL, so a thread pool makes it slower rather than faster (measured:
    68 ms single-threaded against 72 ms with four workers on 20k x 13); the win
    comes from not repeating it, not from parallelising it.
    """

    encoders = fit_encoders(dataset)
    matrices = {
        split: encode_frame(dataset.frames[split], encoders, split=split)
        for split in dataset.frames
    }
    truths = {split: encode_labels(dataset, split) for split in dataset.frames}
    weights = {
        split: _sample_weights(dataset, split) for split in dataset.frames
    } if dataset.weight_column else {}
    return Prepared(
        encoders=encoders, matrices=matrices, truths=truths, weights=weights
    )


def _sample_weights(dataset: Dataset, split: str) -> np.ndarray:
    column = dataset.weight_column
    table = dataset.frames[split]
    if column is None or column not in table.names:  # pragma: no cover - guarded above
        return np.ones(table.row_count, dtype=float)
    values = pd.to_numeric(table.frame[column], errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, 1.0)
    return np.maximum(values, 0.0)


def encode_labels(dataset: Dataset, split: str) -> np.ndarray:
    table = dataset.frames[split]
    index = {label: position for position, label in enumerate(dataset.labels)}
    values: list[int] = []
    for value in table.frame[dataset.label]:
        text = label_text(value)
        position = index.get(text)
        if position is None:
            raise training_failed(
                f"the {split} split contains the label '{text}', which never appears in training",
                "the label vocabulary is the union of the three splits; check the split",
            )
        values.append(position)
    return np.asarray(values, dtype=np.int64)


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------


def window_layout(
    columns: Sequence[ColumnSpec], features: Sequence[str]
) -> tuple[list[tuple[int, int]], int]:
    """Map each feature column onto (position in the window, channel)."""

    by_name = {column.name: column for column in columns}
    channels: list[str] = []
    layout: list[tuple[int, int]] = []
    for name in features:
        column = by_name[name]
        base = column.base_name or column.name
        if base not in channels:
            channels.append(base)
        position = column.window_position if column.window_position >= 0 else 0
        layout.append((position, channels.index(base)))
    return layout, len(channels)


def build_estimator(
    spec: AlgorithmSpec,
    params: dict[str, Any],
    *,
    seed: int,
    threads: int,
    window: int,
    device: str,
    layout: Optional[list[tuple[int, int]]] = None,
    channels: int = 0,
    labels: Sequence[str] = (),
    previous_column: Optional[int] = None,
):
    if spec.library == "sklearn":
        if spec.name == "constant":
            return ConstantEstimator(
                spec.name, params, seed=seed, threads=threads, labels=labels
            )
        if spec.name == "previous":
            if previous_column is None:
                raise training_failed(
                    "the persistence model needs the label history",
                    "run preprocess with window >= 2 and label_history on, "
                    "so the previous label is one of the features",
                )
            return PreviousEstimator(
                spec.name,
                params,
                seed=seed,
                threads=threads,
                labels=labels,
                column=previous_column,
            )
        return SklearnEstimator(spec.name, params, seed=seed, threads=threads)
    if spec.library == "lightgbm":
        return LightGBMEstimator(spec.name, params, seed=seed, threads=threads)
    if spec.library == "xgboost":
        return XGBoostEstimator(spec.name, params, seed=seed, threads=threads)
    if spec.library == "torch":
        return TorchEstimator(
            spec.name,
            params,
            seed=seed,
            threads=threads,
            window=window,
            device=device,
            layout=layout,
            channels=channels,
        )
    raise training_failed(f"library '{spec.library}' has no adapter")


def resolve_algorithm(
    library: str,
    algorithm: str,
    params: Optional[dict[str, Any]],
    *,
    device: str,
) -> tuple[AlgorithmSpec, dict[str, Any], str]:
    """Validate a request once; rolling retraining reuses the same resolution."""

    spec = get_algorithm(library, algorithm)
    resolved = spec.validate(params or {})
    preference = device
    if spec.library == "torch":
        # an explicit algorithm parameter wins; the command level device is the
        # fallback, and only when both say "auto" do we pick the best device
        preference = str(resolved.get("device") or device)
        if preference == "auto":
            preference = device
        resolved_device = resolve_device(preference)
    else:
        resolved_device = "cpu"
    return spec, resolved, resolved_device


def estimator_for(
    dataset: Dataset,
    spec: AlgorithmSpec,
    resolved: dict[str, Any],
    *,
    seed: int,
    threads: int,
    device: str,
):
    """Build a fresh estimator for one fit of the same dataset."""

    layout, channels = window_layout(dataset.columns, dataset.feature_columns)
    previous_column = None
    if spec.library == "sklearn" and spec.name == "previous":
        previous_column = _previous_label_column(dataset)
    return build_estimator(
        spec,
        resolved,
        seed=seed,
        threads=threads,
        window=dataset.window,
        device=device,
        layout=layout,
        channels=channels,
        labels=dataset.labels,
        previous_column=previous_column,
    )


def _previous_label_column(dataset: Dataset) -> Optional[int]:
    """Position of the feature that holds the label of the row before."""

    if dataset.window < 2:
        return None
    wanted = f"{dataset.label}_w{dataset.window - 2}"
    try:
        return dataset.feature_columns.index(wanted)
    except ValueError:
        return None


def _probability_matrix(raw: Any, labels: Sequence[int], count: int) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if isinstance(raw, tuple):
        matrix, classes = raw
    else:
        matrix = np.asarray(raw, dtype=float)
        if matrix.ndim != 2:
            return None
        classes = list(range(matrix.shape[1]))
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        return None
    if matrix.shape[1] == count and len(classes) == count:
        return matrix
    padded = np.zeros((matrix.shape[0], count), dtype=float)
    for position, class_index in enumerate(classes):
        if 0 <= int(class_index) < count and position < matrix.shape[1]:
            padded[:, int(class_index)] = matrix[:, position]
    totals = padded.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return padded / totals


def train_one(
    dataset: Dataset,
    *,
    library: str,
    algorithm: str,
    params: dict[str, Any],
    seed: int,
    threads: int,
    device: str,
    paths: WorkspacePaths,
    is_best: bool = False,
    search_job: str = "",
    prepared: Optional[Prepared] = None,
    should_cancel: Optional[Callable[[], None]] = None,
) -> TrainingOutcome:
    if should_cancel is not None:
        should_cancel()
    spec, resolved, resolved_device = resolve_algorithm(
        library, algorithm, params, device=device
    )
    started = time.perf_counter()
    bundle = prepared if prepared is not None else prepare(dataset)
    encoders = bundle.encoders
    matrices = bundle.matrices
    truths = bundle.truths
    if truths["train"].size == 0:
        raise training_failed(
            "the training split is empty",
            "preprocess produced no training rows; check the window and the split",
        )
    present = set(int(value) for value in np.unique(truths["train"]))
    missing = [dataset.labels[index] for index in range(len(dataset.labels)) if index not in present]
    if missing:
        raise training_failed(
            "the training split is missing classes: " + ", ".join(missing),
            "the label vocabulary is the union of all splits; keep every class in train",
        )
    layout, channels = window_layout(dataset.columns, dataset.feature_columns)
    estimator = estimator_for(
        dataset,
        spec,
        resolved,
        seed=seed,
        threads=threads,
        device=resolved_device,
    )
    estimator.fit(
        matrices["train"],
        truths["train"],
        sample_weight=bundle.weights.get("train") if bundle.weights else None,
    )
    if should_cancel is not None:
        should_cancel()
    payload_kind, payload = estimator.export()

    evaluations: list[dict[str, Any]] = []
    metric_documents: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for split in dataset.frames:
        if should_cancel is not None:
            should_cancel()
        predicted = estimator.predict(matrices[split])
        probabilities = _probability_matrix(
            estimator.predict_proba(matrices[split]), list(range(len(dataset.labels))), len(dataset.labels)
        )
        predictions[split] = predicted
        metric_documents[split] = compute(
            truths[split], predicted, dataset.labels, probabilities
        )
        for row, (truth, guess) in enumerate(zip(truths[split], predicted)):
            confidence = (
                float(probabilities[row, int(guess)]) if probabilities is not None else None
            )
            evaluations.append(
                {
                    "split": split,
                    "row": row,
                    "label_index": int(truth),
                    "predicted_index": int(guess),
                    "label": dataset.labels[int(truth)],
                    "predicted": dataset.labels[int(guess)],
                    "correct": bool(int(truth) == int(guess)),
                    "confidence": confidence,
                }
            )

    columns_document: list[dict[str, Any]] = []
    for column in dataset.columns:
        entry = column.to_json()
        if column.role == ROLE_FEATURE:
            encoder = next((item for item in encoders if item.name == column.name), None)
            if encoder is not None:
                entry["encoding"] = _encoding_label(encoder.kind)
                entry["params"] = {
                    "encoder": encoder.kind,
                    "mapping": encoder.mapping,
                    "handle_unknown": encoder.handle_unknown,
                    "unknown_value": encoder.unknown_value,
                }
        columns_document.append(entry)

    trained_at = now().isoformat(timespec="microseconds")
    envelope = ModelEnvelope(
        library=library,
        algorithm=algorithm,
        params=resolved,
        columns=columns_document,
        labels=list(dataset.labels),
        feature_names=list(dataset.feature_columns),
        payload_kind=payload_kind,
        payload=payload,
        window=dataset.window,
        extra={
            "seed": seed,
            "threads": threads,
            "device": resolved_device,
            "window": dataset.window,
            "label": dataset.label,
            "layout": [list(item) for item in layout],
            "channels": channels,
            "preprocess": preprocess_plan(dataset.meta),
            # Time keeps identical data/parameters from hashing to the same
            # file; the random id also covers clock values that repeat within
            # one microsecond.
            "trained_at": trained_at,
            "training_id": secrets.token_hex(8),
        },
    )
    path = paths.model_file(envelope.digest)
    digest, size = write_model(path, envelope)
    duration = int((time.perf_counter() - started) * 1000)
    metrics_document = {
        **metric_documents,
        "labels": list(dataset.labels),
    }
    _write_evaluations(paths, digest, evaluations)
    return TrainingOutcome(
        library=library,
        algorithm=algorithm,
        params=resolved,
        resolved={
            "seed": seed,
            "threads": threads,
            "device": resolved_device,
            "parameters": resolved,
        },
        digest=digest,
        bytes=size,
        path=path,
        metrics=metrics_document,
        evaluations=evaluations,
        labels=list(dataset.labels),
        features=list(dataset.feature_columns),
        rows=dataset.rows,
        duration_ms=duration,
        columns=columns_document,
        created_at=trained_at,
    )


def _encoding_label(kind: str) -> str:
    if kind == "category" or kind == "text":
        return "ordinal"
    if kind == "datetime":
        return "ordinal-date"
    return "passthrough"


def encoders_from_envelope(columns: Sequence[dict[str, Any]], features: Sequence[str]) -> list[Encoder]:
    """Rebuild the feature encoders a model was trained with."""

    wanted = list(features)
    by_name = {column.get("name"): column for column in columns}
    encoders: list[Encoder] = []
    for name in wanted:
        column = by_name.get(name)
        if column is None:
            raise training_failed(
                f"the model has no description for feature '{name}'",
                "the model file is inconsistent",
            )
        params = column.get("params") or {}
        kind = params.get("encoder", column.get("kind", "text"))
        mapping = params.get("mapping") or {}
        encoders.append(
            Encoder(
                name=name,
                kind=kind,
                mapping=dict(mapping),
                handle_unknown=str(params.get("handle_unknown") or "error"),
                unknown_value=float(params.get("unknown_value", -1.0)),
            )
        )
    return encoders


def _write_evaluations(paths: WorkspacePaths, digest: str, rows: list[dict[str, Any]]) -> None:
    target = paths.evaluation_file(digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(target)
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    replace_with_retry(temporary, target)


def persist(
    database: Database,
    paths: WorkspacePaths,
    outcome: TrainingOutcome,
    *,
    job_id: str,
    applied_job: str,
    is_best: bool,
    search_job: str = "",
) -> None:
    database.ensure_schema()
    database.upsert_model(
        {
            "hash": outcome.digest,
            "library": outcome.library,
            "algorithm": outcome.algorithm,
            "applied_job": applied_job,
            "trained_job": job_id,
            "params_json": json.dumps(outcome.params, sort_keys=True, ensure_ascii=False),
            "metrics_json": json.dumps(outcome.metrics, sort_keys=True, ensure_ascii=False),
            "columns_json": json.dumps(outcome.columns, sort_keys=True, ensure_ascii=False),
            "labels_json": json.dumps(outcome.labels, ensure_ascii=False),
            "is_best": is_best,
            "search_job": search_job,
            "created_at": outcome.created_at,
            "file_bytes": outcome.bytes,
        }
    )
