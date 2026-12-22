"""Unit tests for the two baseline models: constant and previous-row."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.columns import ROLE_FEATURE, ROLE_LABEL, ColumnSpec
from fakedream.data.handoff import write_handoff
from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.layout import Layout, WorkspacePaths
from fakedream.train.adapters import ConstantEstimator, PreviousEstimator
from fakedream.train.trainer import build_estimator, load_dataset, train_one
from fakedream.train.specs import get_algorithm

LABELS = ["down", "up"]


def _constant(params: dict[str, str] | None = None) -> ConstantEstimator:
    estimator = ConstantEstimator("constant", params or {}, seed=0, threads=1, labels=LABELS)
    estimator.fit(np.zeros((4, 2)), np.asarray([0, 1, 1, 1]))
    return estimator


def _previous(column: int = 0, params: dict[str, str] | None = None) -> PreviousEstimator:
    estimator = PreviousEstimator(
        "previous", params or {}, seed=0, threads=1, labels=LABELS, column=column
    )
    estimator.fit(np.zeros((4, 2)), np.asarray([0, 1, 1, 1]))
    return estimator


def test_constant_answers_the_majority_label() -> None:
    estimator = _constant()
    matrix = np.zeros((3, 2))
    assert list(estimator.predict(matrix)) == [1, 1, 1]
    proba, classes = estimator.predict_proba(matrix)
    assert classes == [0, 1]
    assert proba.tolist() == [[0.0, 1.0]] * 3
    kind, payload = estimator.export()
    assert kind == "sklearn"
    restored = pickle.loads(payload)
    assert list(restored.predict(matrix)) == [1, 1, 1]


def test_constant_answers_the_named_label() -> None:
    estimator = _constant({"value": "down"})
    assert list(estimator.predict(np.zeros((2, 2)))) == [0, 0]


def test_constant_rejects_a_label_the_handoff_does_not_have() -> None:
    estimator = ConstantEstimator(
        "constant", {"value": "sideways"}, seed=0, threads=1, labels=LABELS
    )
    with pytest.raises(CommandError):
        estimator.fit(np.zeros((2, 2)), np.asarray([0, 1]))


def test_previous_repeats_the_history_column() -> None:
    estimator = _previous()
    matrix = np.asarray([[0.0], [1.0], [np.nan]], dtype=np.float32)
    assert list(estimator.predict(matrix)) == [0, 1, 1]  # the last row falls back
    proba, classes = estimator.predict_proba(matrix)
    assert classes == [0, 1]
    assert proba.tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    kind, payload = estimator.export()
    assert kind == "sklearn"
    assert list(pickle.loads(payload).predict(matrix)) == [0, 1, 1]


def test_previous_reads_the_column_it_was_given() -> None:
    estimator = _previous(column=1)
    matrix = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    assert list(estimator.predict(matrix)) == [1, 0]


def test_previous_names_its_fallback() -> None:
    estimator = _previous(params={"fallback": "down"})
    assert list(estimator.predict(np.asarray([[np.nan]], dtype=np.float32))) == [0]


def test_previous_rejects_an_unknown_fallback() -> None:
    estimator = PreviousEstimator(
        "previous", {"fallback": "sideways"}, seed=0, threads=1, labels=LABELS, column=0
    )
    with pytest.raises(CommandError):
        estimator.fit(np.zeros((2, 1)), np.asarray([0, 1]))


def test_the_catalogue_describes_both_baselines() -> None:
    constant = get_algorithm("sklearn", "constant")
    previous = get_algorithm("sklearn", "previous")
    assert [spec.name for spec in constant.params] == ["value"]
    assert [spec.name for spec in previous.params] == ["fallback"]
    assert constant.validate({"value": "up"}) == {"value": "up"}


def test_build_estimator_refuses_previous_without_a_history_column() -> None:
    spec = get_algorithm("sklearn", "previous")
    with pytest.raises(CommandError):
        build_estimator(
            spec,
            {},
            seed=0,
            threads=1,
            window=1,
            device="cpu",
            labels=LABELS,
            previous_column=None,
        )


def _windowed_paths(tmp_path: Path, rows: int = 12) -> WorkspacePaths:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")

    labels = ["up" if (index // 2) % 2 == 0 else "down" for index in range(rows)]
    previous = ["up"] + labels[:-1]
    frame = pd.DataFrame(
        {
            "x_w0": [float(index) for index in range(rows)],
            "x_w1": [float(index) + 0.5 for index in range(rows)],
            "label_w0": previous,
            "label": labels,
        }
    )
    kinds = {
        "x_w0": "numeric",
        "x_w1": "numeric",
        "label_w0": "category",
        "label": "category",
    }
    table = Table(list(frame.columns), kinds, frame, [])
    columns = [
        ColumnSpec(0, "x_w0", ROLE_FEATURE, "numeric", base_name="x", window_position=0),
        ColumnSpec(1, "x_w1", ROLE_FEATURE, "numeric", base_name="x", window_position=1),
        ColumnSpec(
            2,
            "label_w0",
            ROLE_FEATURE,
            "category",
            encoding="ordinal",
            base_name="label",
            window_position=0,
        ),
        ColumnSpec(3, "label", ROLE_LABEL, "category"),
    ]
    meta = {
        "source_job": "job-1",
        "window": 2,
        "label": "label",
        "columns": [column.to_json() for column in columns],
        "steps": [],
    }
    write_handoff(paths.handoff, {"train": table, "verify": table, "test": table}, meta)
    return paths


def test_train_one_trains_a_persistence_model(tmp_path: Path) -> None:
    paths = _windowed_paths(tmp_path)
    dataset = load_dataset(paths)
    outcome = train_one(
        dataset,
        library="sklearn",
        algorithm="previous",
        params={},
        seed=0,
        threads=1,
        device="cpu",
        paths=paths,
    )
    assert outcome.digest
    assert outcome.features[2] == "label_w0"
    # The series runs in pairs, so copying the previous label is right on every
    # row that continues a run and wrong on the five rows that switch.
    assert outcome.metrics["test"]["accuracy"] == pytest.approx(7 / 12)
    assert {row["predicted"] for row in outcome.evaluations} == {"up", "down"}
    assert outcome.evaluations[0]["label"] == "up"
    assert outcome.evaluations[0]["predicted"] == "up"


def test_train_one_trains_a_constant_model(tmp_path: Path) -> None:
    paths = _windowed_paths(tmp_path)
    dataset = load_dataset(paths)
    outcome = train_one(
        dataset,
        library="sklearn",
        algorithm="constant",
        params={"value": "down"},
        seed=0,
        threads=1,
        device="cpu",
        paths=paths,
    )
    assert {row["predicted"] for row in outcome.evaluations} == {"down"}
    assert outcome.metrics["test"]["accuracy"] == pytest.approx(0.5)


def test_previous_needs_a_window_with_label_history(tmp_path: Path) -> None:
    paths = _windowed_paths(tmp_path)
    dataset = load_dataset(paths)
    dataset.window = 1
    with pytest.raises(CommandError) as error:
        train_one(
            dataset,
            library="sklearn",
            algorithm="previous",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )
    assert "label history" in error.value.message

    dataset.window = 2
    dataset.feature_columns = ["x_w0", "x_w1"]
    with pytest.raises(CommandError):
        train_one(
            dataset,
            library="sklearn",
            algorithm="previous",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )
