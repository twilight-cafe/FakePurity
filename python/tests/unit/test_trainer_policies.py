"""Unknown-value policies, schema checks and sample weights in training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.columns import ColumnSpec, assign_columns
from fakedream.data.handoff import write_handoff
from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.layout import Layout
from fakedream.train import trainer
from fakedream.train.adapters import SklearnEstimator, XGBoostEstimator
from fakedream.train.torch_models import TorchEstimator


def frame_of() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "symbol": ["a", "b", "a", "b", "a", "b"],
            "when": pd.to_datetime(["2024-01-01"] * 6),
            "label": ["up", "down", "up", "down", "up", "down"],
        }
    )


def dataset_of(
    policy: str = "error", unknown_value: float = -1.0, with_weight: bool = False
) -> trainer.Dataset:
    frame = frame_of()
    kinds = {
        "close": "numeric",
        "symbol": "category",
        "when": "datetime",
        "label": "category",
    }
    if with_weight:
        frame["sample_weight"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        kinds["sample_weight"] = "numeric"
    table = Table(list(frame.columns), kinds, frame, [])
    columns = assign_columns(
        table.names, table.kinds, label="label", ignored=["sample_weight"] if with_weight else ()
    )
    if with_weight:
        for column in columns:
            if column.name == "sample_weight":
                column.encoding = "weight"
    labels = sorted({str(value) for value in frame["label"]})
    return trainer.Dataset(
        frames={"train": table, "verify": table, "test": table},
        columns=columns,
        label="label",
        labels=labels,
        window=1,
        feature_columns=[
            column.name
            for column in columns
            if column.role == "feature" and column.name != "sample_weight"
        ],
        on_unknown=policy,
        unknown_value=unknown_value,
        weight_column="sample_weight" if with_weight else None,
    )


def table_of(values: dict[str, list[object]], kinds: dict[str, str]) -> Table:
    frame = pd.DataFrame(values)
    return Table(list(frame.columns), kinds, frame, [])


def test_encoder_document_round_trip_and_fit_policy():
    dataset = dataset_of(policy="unknown", unknown_value=-5.0)
    encoders = trainer.fit_encoders(dataset)
    by_name = {encoder.name: encoder for encoder in encoders}
    assert by_name["symbol"].mapping == {"a": 0, "b": 1}
    assert by_name["symbol"].handle_unknown == "unknown"
    assert by_name["symbol"].unknown_value == -5.0
    document = by_name["symbol"].to_document()
    assert document["handle_unknown"] == "unknown"
    rebuilt = trainer.encoders_from_envelope(
        [{"name": "symbol", "kind": "category", "params": document}], ["symbol"]
    )
    assert rebuilt[0].handle_unknown == "unknown"
    assert rebuilt[0].unknown_value == -5.0
    with pytest.raises(CommandError):
        trainer.encoders_from_envelope([], ["absent"])


def test_other_policy_uses_a_reserved_other_code():
    dataset = dataset_of(policy="other")
    encoders = trainer.fit_encoders(dataset)
    symbol = next(encoder for encoder in encoders if encoder.name == "symbol")
    assert symbol.mapping["__other__"] == 2
    table = table_of({"symbol": ["z"]}, {"symbol": "category"})
    answer = trainer.encode_frame(table, [symbol], split="verify")
    assert answer[:, 0].tolist() == [2.0]
    bare = trainer.Encoder(
        "symbol", "category", mapping={"a": 0}, handle_unknown="other"
    )
    assert trainer.encode_frame(table, [bare], split="verify")[:, 0].tolist() == [-1.0]


def test_numeric_kind_mismatch_honours_each_policy():
    table = table_of({"x": ["1", "bad", None]}, {"x": "numeric"})
    encoder = trainer.Encoder("x", "numeric", handle_unknown="error")
    with pytest.raises(CommandError) as failure:
        trainer.encode_frame(table, [encoder], split="verify")
    assert "non-numeric" in failure.value.message
    ignored = trainer.Encoder("x", "numeric", handle_unknown="ignore")
    assert trainer.encode_frame(table, [ignored], split="verify")[:, 0].tolist() == [1.0, 0.0, 0.0]
    unknown = trainer.Encoder("x", "numeric", handle_unknown="unknown", unknown_value=-9.0)
    assert trainer.encode_frame(table, [unknown], split="verify")[:, 0].tolist() == [1.0, -9.0, 0.0]


def test_datetime_kind_mismatch_honours_each_policy():
    table = table_of({"d": ["2024-01-01", "nope", None]}, {"d": "datetime"})
    error = trainer.Encoder("d", "datetime", handle_unknown="error")
    with pytest.raises(CommandError) as failure:
        trainer.encode_frame(table, [error], split="verify")
    assert "not dates" in failure.value.message
    ignored = trainer.Encoder("d", "datetime", handle_unknown="ignore")
    assert trainer.encode_frame(table, [ignored], split="verify")[:, 0].tolist() == [
        float(pd.Timestamp("2024-01-01").toordinal()),
        0.0,
        0.0,
    ]


def test_category_unknown_policies_and_missing_feature():
    train = table_of({"g": ["b"]}, {"g": "category"})
    encoder = trainer.Encoder("g", "category", mapping={"a": 0}, handle_unknown="error")
    with pytest.raises(CommandError) as failure:
        trainer.encode_frame(train, [encoder], split="train")
    unknown = trainer.Encoder(
        "g", "category", mapping={"a": 0}, handle_unknown="unknown", unknown_value=7.0
    )
    assert trainer.encode_frame(train, [unknown], split="train")[:, 0].tolist() == [7.0]
    ignored = trainer.Encoder(
        "g", "category", mapping={"a": 0}, handle_unknown="ignore"
    )
    assert trainer.encode_frame(train, [ignored], split="train")[:, 0].tolist() == [0.0]
    with pytest.raises(CommandError):
        trainer.encode_frame(train, [trainer.Encoder("absent", "numeric")], split="train")


def test_prepare_computes_sample_weights():
    dataset = dataset_of(with_weight=True)
    prepared = trainer.prepare(dataset)
    assert prepared.weights["train"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    bad = dataset_of(with_weight=True)
    bad.frames["train"].frame["sample_weight"] = [1.0, np.nan, np.inf, -2.0, 3.0, 4.0]
    assert trainer._sample_weights(bad, "train").tolist() == [1.0, 1.0, 1.0, 0.0, 3.0, 4.0]


def test_weighted_estimators_fit_with_sample_weight():
    matrix = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    answers = np.asarray([0, 0, 0, 1, 1, 1])
    weights = np.asarray([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    sklearn_model = SklearnEstimator("logistic_regression", {}, seed=0, threads=1)
    sklearn_model.fit(matrix, answers, sample_weight=weights)
    assert sklearn_model.predict(matrix).shape == (6,)
    xgboost_model = XGBoostEstimator("gbdt", {"n_estimators": 2}, seed=0, threads=1)
    xgboost_model.fit(matrix, answers, sample_weight=weights)
    assert xgboost_model.predict(matrix).shape == (6,)
    torch_model = TorchEstimator(
        "lstm",
        {"epochs": 1, "batch_size": 2, "patience": 0, "hidden_size": 4},
        seed=0,
        threads=1,
        window=1,
        device="cpu",
    )
    torch_model.fit(matrix, answers, sample_weight=weights)
    assert torch_model.predict(matrix).shape == (6,)


def test_load_dataset_rejects_an_unknown_policy(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "demo")
    frame = frame_of()
    table = table_of(
        {name: list(frame[name]) for name in frame.columns},
        {
            "close": "numeric",
            "symbol": "category",
            "when": "datetime",
            "label": "category",
        },
    )
    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns], "on_unknown": "nope"},
    )
    with pytest.raises(CommandError) as failure:
        trainer.load_dataset(paths)
    assert "on_unknown" in failure.value.message


def test_prepare_source_checks_the_inference_schema(tmp_path: Path):
    from fakedream.infer.runner import prepare_source

    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "demo")
    table = table_of({"close": [1.0], "symbol": ["A"]}, {"close": "numeric", "symbol": "category"})
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "schema": {"required": ["close"], "kinds": {}, "allow_extra": True}},
    )
    prepare_source(
        paths,
        table,
        from_table=False,
        job_id="infer",
        tmp_dir=tmp_path / "tmp",
        timeout_seconds=60,
    )
    with pytest.raises(CommandError) as failure:
        prepare_source(
            paths,
            table_of({"symbol": ["A"]}, {"symbol": "category"}),
            from_table=False,
            job_id="infer",
            tmp_dir=tmp_path / "tmp",
            timeout_seconds=60,
        )
    assert "required column" in failure.value.message


def test_load_dataset_marks_a_weight_column(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "demo")
    dataset = dataset_of(with_weight=True)
    table = dataset.frames["train"]
    columns = dataset.columns
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    loaded = trainer.load_dataset(paths)
    assert loaded.weight_column == "sample_weight"
    assert "sample_weight" not in loaded.feature_columns
