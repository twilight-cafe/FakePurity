"""Unit tests for training: metrics, model envelopes, adapters, torch and the trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.config import load_config
from fakedream.core import WorkspaceService
from fakedream.data.columns import assign_columns
from fakedream.data.handoff import write_handoff
from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.events import EventHub
from fakedream.hashing import sha256_file
from fakedream.layout import Layout, WorkspacePaths
from fakedream.logsetup import configure_logging
from fakedream.train import metrics as metrics_module
from fakedream.train.adapters import (
    LightGBMEstimator,
    SklearnEstimator,
    XGBoostEstimator,
    _parse_floats,
    _parse_ints,
)
from fakedream.train.envelope import ModelEnvelope, read_envelope, write_model
from fakedream.train.specs import catalog, get_algorithm
from fakedream.train.torch_models import TorchEstimator, resolve_device, torch_available
from fakedream.train.trainer import (
    Encoder,
    build_estimator,
    encode_frame,
    encoders_from_envelope,
    encode_labels,
    fit_encoders,
    load_dataset,
    persist,
    train_one,
)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def test_metrics_compute_with_probabilities():
    truth = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]
    proba = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.6, 0.4]])
    result = metrics_module.compute(truth, predicted, ["no", "yes"], proba)
    assert result["rows"] == 4
    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"] == [[2, 0], [1, 1]]
    assert result["log_loss"] is not None
    assert result["roc_auc_ovr"] is not None
    assert result["labels"] == ["no", "yes"]


def test_metrics_without_probabilities():
    result = metrics_module.compute([0, 1], [0, 1], ["a", "b"], None)
    assert result["log_loss"] is None
    assert result["roc_auc_ovr"] is None


def test_metrics_handles_degenerate_inputs():
    single = metrics_module.compute([0], [0], ["a", "b"], np.array([[1.0, 0.0]]))
    assert single["balanced_accuracy"] == 1.0
    assert single["roc_auc_ovr"] is None
    empty = metrics_module.compute([], [], ["a"], None)
    assert empty["rows"] == 0
    assert empty["accuracy"] is None
    mismatched = metrics_module.compute(
        [0, 1], [0, 1], ["a", "b"], np.array([[1.0], [0.0]])
    )
    assert mismatched["log_loss"] is None
    inverse = metrics_module.compute([0, 1], [1, 0], ["a", "b"], None)
    assert inverse["mcc"] == -1.0


# --------------------------------------------------------------------------
# envelope
# --------------------------------------------------------------------------


def _envelope(tmp_path: Path) -> tuple[Path, ModelEnvelope]:
    envelope = ModelEnvelope(
        library="sklearn",
        algorithm="knn",
        params={"n_neighbors": 3},
        columns=[{"name": "x", "role": "feature"}],
        labels=["a", "b"],
        feature_names=["x"],
        payload_kind="sklearn",
        payload=b"payload",
        window=1,
        extra={"seed": 1},
    )
    return tmp_path / "model.model", envelope


def test_envelope_round_trip(tmp_path: Path):
    path, envelope = _envelope(tmp_path)
    digest, size = write_model(path, envelope)
    assert digest == sha256_file(path)
    assert size == path.stat().st_size
    loaded = read_envelope(path)
    assert loaded.payload == b"payload"
    assert loaded.labels == ["a", "b"]
    assert loaded.digest == digest


def test_envelope_errors(tmp_path: Path):
    path, envelope = _envelope(tmp_path)
    with pytest.raises(CommandError):
        read_envelope(path)
    write_model(path, envelope)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(CommandError):
        read_envelope(path)
    path.write_text(json.dumps({"format": "nope"}), encoding="utf-8")
    with pytest.raises(CommandError):
        read_envelope(path)
    path.write_text(json.dumps({"format": "fakedream-model/1"}), encoding="utf-8")
    with pytest.raises(CommandError) as caught:
        read_envelope(path)
    assert "not migrated" in (caught.value.detail or "")
    path.write_text(
        json.dumps({"format": "fakedream-model/2", "payload_kind": "weird"}), encoding="utf-8"
    )
    with pytest.raises(CommandError):
        read_envelope(path)
    path.write_text(
        json.dumps({"format": "fakedream-model/2", "payload_kind": "sklearn"}), encoding="utf-8"
    )
    with pytest.raises(CommandError):
        read_envelope(path)


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------


def _data(rows: int = 60, classes: int = 2):
    rng = np.random.RandomState(0)
    features = rng.rand(rows, 3)
    labels = (features[:, 0] * classes).astype(int) % classes
    return features, labels


def test_parse_helpers():
    assert _parse_floats("0.1,0.2", "x") == [0.1, 0.2]
    assert _parse_floats("", "x") is None
    with pytest.raises(CommandError):
        _parse_floats("a", "x")
    assert _parse_ints("1,2", "x") == [1, 2]
    assert _parse_ints("", "x") == []
    with pytest.raises(CommandError):
        _parse_ints("a", "x")


def test_sklearn_estimators():
    features, labels = _data()
    variants = {
        "logistic_regression": {"penalty": "l1", "solver": "liblinear", "class_weight": "balanced"},
        "knn": {"metric": "manhattan", "n_neighbors": 3},
        "decision_tree": {"max_depth": 3, "criterion": "entropy"},
        "random_forest": {"n_estimators": 5, "max_features": "all", "bootstrap": False},
        "extra_trees": {"n_estimators": 5},
        "gradient_boosting": {"n_estimators": 5},
        "naive_bayes": {"class_prior": "0.5,0.5"},
        "mlp": {"hidden_sizes": "4,2", "early_stopping": True, "max_iter": 10},
        "svm": {"kernel": "linear", "gamma": 0.5, "C": 0.5},
    }
    for algorithm, params in variants.items():
        estimator = SklearnEstimator(algorithm, params, seed=0, threads=2)
        estimator.fit(features, labels)
        predicted = estimator.predict(features)
        assert len(predicted) == len(labels)
        proba = estimator.predict_proba(features)
        assert proba is not None
        kind, payload = estimator.export()
        assert kind == "sklearn" and payload

    elastic = SklearnEstimator(
        "logistic_regression",
        {"penalty": "elasticnet", "solver": "saga", "max_iter": 50},
        seed=0,
        threads=1,
    )
    elastic.fit(features, labels)
    unpenalised = SklearnEstimator(
        "logistic_regression", {"penalty": "none"}, seed=0, threads=1
    )
    unpenalised.fit(features, labels)
    assert unpenalised._model.get_params()["penalty"] is None

    with pytest.raises(CommandError) as diverged:
        SklearnEstimator("nope", {}, seed=0, threads=1).fit(features, labels)
    assert "not implemented" in diverged.value.message

    multiclass = SklearnEstimator("logistic_regression", {}, seed=0, threads=1)
    features3, labels3 = _data(classes=3)
    multiclass.fit(features3, labels3)
    assert multiclass.predict(features3).shape[0] == len(labels3)


def test_sklearn_estimator_passes_sample_weight():
    features, labels = _data()
    weights = np.zeros(len(labels), dtype=float)
    weights[labels == 1] = 1.0
    estimator = SklearnEstimator("decision_tree", {"max_depth": 3}, seed=0, threads=1)
    estimator.fit(features, labels, sample_weight=weights)
    assert set(estimator.predict(features)) <= {1}


def test_sklearn_rejects_non_finite_coefficients(monkeypatch):
    class Diverged:
        coef_ = np.array([[np.nan]])
        intercept_ = np.array([0.0])

        def fit(self, features, labels, sample_weight=None):
            return self

    monkeypatch.setattr(SklearnEstimator, "_build", lambda self, n_classes: Diverged())
    estimator = SklearnEstimator("logistic_regression", {}, seed=0, threads=1)
    with pytest.raises(CommandError) as failure:
        estimator.fit(np.zeros((2, 1)), np.array([0, 1]))
    assert "non-finite coefficients" in failure.value.message
    assert "scale" in (failure.value.detail or "")


def test_logistic_regression_learns_after_standardisation():
    rows = 200
    huge = np.linspace(0.0, 1e12, rows)
    parity = np.arange(rows) % 2
    raw = np.column_stack([huge, parity.astype(float)])
    # This is what the built-in preprocess ``scale`` step (method=standard)
    # produces before the trainer sees the matrix.
    features = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    labels = parity.astype(int)
    estimator = SklearnEstimator(
        "logistic_regression",
        {"C": 10.0, "max_iter": 500, "tol": 1e-4, "class_weight": "balanced"},
        seed=0,
        threads=1,
    )
    estimator.fit(features, labels)
    assert float(np.mean(estimator.predict(features) == labels)) > 0.9


def test_lightgbm_estimator():
    features, labels = _data()
    for algorithm, params in (
        ("gbdt", {"n_estimators": 5, "num_leaves": 4, "subsample": 0.8, "class_weight": "balanced"}),
        ("dart", {"n_estimators": 5, "drop_rate": 0.2}),
    ):
        estimator = LightGBMEstimator(algorithm, params, seed=1, threads=2)
        estimator.fit(features, labels)
        proba, classes = estimator.predict_proba(features)
        assert proba.shape[1] == 2
        assert classes == [0, 1]
        assert estimator.predict(features).shape[0] == len(labels)
        kind, payload = estimator.export()
        assert kind == "lgbm_text" and payload

    features3, labels3 = _data(classes=3)
    estimator = LightGBMEstimator("gbdt", {"n_estimators": 5}, seed=1, threads=1)
    estimator.fit(features3, labels3)
    assert estimator.predict_proba(features3)[0].shape[1] == 3


def test_lightgbm_dart_keeps_num_leaves():
    # ``dart`` declares num_leaves in the algorithm catalogue; it used to be set
    # only in the gbdt branch, so every dart model trained with 31 leaves.
    features, labels = _data()
    estimator = LightGBMEstimator(
        "dart", {"n_estimators": 5, "num_leaves": 4}, seed=1, threads=1
    )
    estimator.fit(features, labels)
    assert int(estimator._booster.params["num_leaves"]) == 4


def test_xgboost_estimator():
    features, labels = _data()
    estimator = XGBoostEstimator("gbdt", {"n_estimators": 5, "max_depth": 2}, seed=1, threads=2)
    estimator.fit(features, labels)
    assert estimator.predict(features).shape[0] == len(labels)
    kind, payload = estimator.export()
    assert kind == "xgb_json"

    features3, labels3 = _data(classes=3)
    multiclass = XGBoostEstimator("gbdt", {"n_estimators": 5}, seed=1, threads=1)
    multiclass.fit(features3, labels3)
    assert multiclass.predict_proba(features3)[0].shape[1] == 3


# --------------------------------------------------------------------------
# torch
# --------------------------------------------------------------------------


def test_torch_devices():
    assert torch_available() is True
    assert resolve_device("cpu") == "cpu"
    if not __import__("torch").cuda.is_available():
        with pytest.raises(CommandError):
            resolve_device("cuda")
    assert resolve_device("auto") in ("cpu", "cuda")


@pytest.mark.parametrize("algorithm", ["lstm", "gru", "transformer", "mamba", "xlstm"])
def test_torch_algorithms_fit_and_round_trip(algorithm, tmp_path: Path):
    rng = np.random.RandomState(0)
    features = rng.rand(24, 4).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    params = {
        "epochs": 1,
        "hidden_size": 4,
        "num_layers": 1,
        "batch_size": 8,
        "device": "cpu",
        "nhead": 2,
        "state_size": 2,
        "heads": 1,
    }
    estimator = TorchEstimator(algorithm, params, seed=0, threads=1, window=1, device="cpu")
    estimator.fit(features, labels)
    predicted = estimator.predict(features)
    assert predicted.shape[0] == len(labels)
    kind, payload = estimator.export()
    assert kind == "torch"
    restored = TorchEstimator.restore(params, payload, device="cpu", threads=1, seed=0)
    assert np.array_equal(restored.predict(features), predicted)
    assert estimator.predict_proba(features).shape[1] == 2

    path = tmp_path / f"{algorithm}.bin"
    path.write_bytes(payload)
    assert path.stat().st_size > 0


def test_torch_errors():
    with pytest.raises(CommandError):
        TorchEstimator("nope", {}, seed=0, threads=1)
    with pytest.raises(CommandError):
        TorchEstimator.restore({}, b"not json", device="cpu")
    estimator = TorchEstimator("lstm", {"epochs": 1, "hidden_size": 2}, seed=0, threads=1, window=2)
    with pytest.raises(CommandError):
        estimator.fit(np.zeros((4, 3), dtype=np.float32), np.zeros(4, dtype=int))


# --------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------


def _workspace(tmp_path: Path) -> tuple[WorkspacePaths, WorkspaceService]:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    service = WorkspaceService(layout, config, EventHub())
    return service.create("demo", "d"), service


def _write_handoff(paths: WorkspacePaths, rows: int = 30, classes: int = 2, label: str = "label") -> None:
    rng = np.random.RandomState(1)
    frame = pd.DataFrame(
        {
            "x": rng.rand(rows),
            "y": rng.rand(rows),
            "cat": ["a" if index % 2 else "b" for index in range(rows)],
            "when": pd.date_range("2024-01-01", periods=rows, freq="D"),
            label: ["c" + str(index % classes) for index in range(rows)],
        }
    )
    kinds = {
        "x": "numeric",
        "y": "numeric",
        "cat": "category",
        "when": "datetime",
        label: "category",
    }
    table = Table(list(frame.columns), kinds, frame, [])
    columns = assign_columns(table.names, kinds, label=label, ids=["when"])
    meta = {
        "source_job": "job-1",
        "window": 1,
        "label": label,
        "columns": [column.to_json() for column in columns],
        "steps": [],
    }
    write_handoff(paths.handoff, {"train": table, "verify": table, "test": table}, meta)


def test_load_dataset_and_encoders(tmp_path: Path):
    paths, service = _workspace(tmp_path)
    with pytest.raises(CommandError):
        load_dataset(paths)
    _write_handoff(paths)
    dataset = load_dataset(paths)
    assert dataset.label == "label"
    assert dataset.labels == ["c0", "c1"]
    assert dataset.rows["train"] == 30

    encoders = fit_encoders(dataset)
    assert {encoder.name for encoder in encoders} == {"x", "y", "cat"}
    matrix = encode_frame(dataset.frames["train"], encoders, split="train")
    assert matrix.shape == (30, 3)
    assert encode_labels(dataset, "train").shape == (30,)
    documents = [encoder.to_document() for encoder in encoders]
    rebuilt = encoders_from_envelope(
        [
            {"name": "x", "role": "feature", "kind": "numeric", "params": {"encoder": "numeric"}},
            {"name": "y", "role": "feature", "kind": "numeric", "params": {"encoder": "numeric"}},
            {
                "name": "cat",
                "role": "feature",
                "kind": "category",
                "params": {"encoder": "category", "mapping": {"a": 0, "b": 1}},
            },
        ],
        ["x", "y", "cat"],
    )
    assert len(rebuilt) == 3
    with pytest.raises(CommandError):
        encoders_from_envelope(documents, ["absent"])

    broken = dataset.frames["train"].frame.drop(columns=["x"])
    table = Table(list(broken.columns), dataset.frames["train"].kinds, broken, [])
    with pytest.raises(CommandError):
        encode_frame(table, encoders, split="train")

    unseen = dataset.frames["train"].frame.copy()
    unseen["cat"] = ["zzz"] * len(unseen)
    table = Table(list(unseen.columns), dataset.frames["train"].kinds, unseen, [])
    with pytest.raises(CommandError):
        encode_frame(table, encoders, split="train")

    unknown_label = dataset.frames["train"].frame.copy()
    unknown_label["label"] = ["nope"] * len(unknown_label)
    table = Table(list(unknown_label.columns), dataset.frames["train"].kinds, unknown_label, [])
    dataset.frames["train"] = table
    with pytest.raises(CommandError):
        encode_labels(dataset, "train")
    _write_handoff(paths)


def test_train_one_persists_and_scores(tmp_path: Path):
    paths, service = _workspace(tmp_path)
    _write_handoff(paths)
    dataset = load_dataset(paths)
    outcome = train_one(
        dataset,
        library="sklearn",
        algorithm="logistic_regression",
        params={},
        seed=0,
        threads=2,
        device="cpu",
        paths=paths,
    )
    assert outcome.digest
    assert outcome.metrics["train"]["rows"] == 30
    assert outcome.evaluations
    assert (paths.evaluation_file(outcome.digest)).is_file()
    database = service.database(paths)
    persist(database, paths, outcome, job_id="job-1", applied_job="p0", is_best=True)
    row = database.model(outcome.digest)
    assert row["is_best"] == 1
    assert row["library"] == "sklearn"

    again = train_one(
        dataset,
        library="sklearn",
        algorithm="logistic_regression",
        params={},
        seed=0,
        threads=2,
        device="cpu",
        paths=paths,
    )
    # The envelope stamps the training time and a unique run id, so an
    # identical request creates a second model instead of overwriting the first.
    assert again.digest != outcome.digest
    assert read_envelope(outcome.path).extra["trained_at"] == outcome.created_at
    assert read_envelope(again.path).extra["training_id"] != read_envelope(
        outcome.path
    ).extra["training_id"]


def test_train_one_errors(tmp_path: Path):
    paths, _ = _workspace(tmp_path)
    _write_handoff(paths)
    dataset = load_dataset(paths)
    with pytest.raises(CommandError):
        train_one(
            dataset,
            library="sklearn",
            algorithm="nope",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )
    with pytest.raises(CommandError):
        train_one(
            dataset,
            library="sklearn",
            algorithm="knn",
            params={"absent": 1},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )

    single = load_dataset(paths)
    frame = single.frames["train"].frame.copy()
    frame["label"] = "c0"
    single.frames["train"] = Table(list(frame.columns), single.frames["train"].kinds, frame, [])
    single.labels = ["c0", "c1"]
    with pytest.raises(CommandError):
        train_one(
            single,
            library="sklearn",
            algorithm="knn",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )

    empty = load_dataset(paths)
    empty.frames["train"] = Table(
        list(empty.frames["train"].names), empty.frames["train"].kinds, empty.frames["train"].frame.iloc[0:0], []
    )
    with pytest.raises(CommandError):
        train_one(
            empty,
            library="sklearn",
            algorithm="knn",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )

    with pytest.raises(CommandError):
        build_estimator(
            __import__("fakedream.train.specs", fromlist=["AlgorithmSpec"]).AlgorithmSpec(
                "nope", "nope", ""
            ),
            {},
            seed=0,
            threads=1,
            window=1,
            device="cpu",
        )


def test_specs_catalog():
    document = catalog()
    assert document["task"] == "classification"
    assert ("sklearn", "logistic_regression") in {
        (item["library"], item["algorithm"]) for item in document["combinations"]
    }
    spec = get_algorithm("torch", "lstm")
    assert spec.device_aware is True
    resolved = spec.validate({"epochs": 3})
    assert resolved["epochs"] == 3
    assert resolved["hidden_size"] == 32
    assert spec.defaults()["optimizer"] == "adam"
    with pytest.raises(CommandError):
        get_algorithm("nope", "nope")
    with pytest.raises(CommandError):
        spec.validate({"nope": 1})

    # KNeighborsClassifier cannot reweight classes, so advertising class_weight
    # trained a "balanced" model exactly like "none"; it is now rejected.
    knn = get_algorithm("sklearn", "knn")
    assert "class_weight" not in {param.name for param in knn.params}
    with pytest.raises(CommandError) as inert:
        knn.validate({"class_weight": "balanced"})
    assert "unknown parameter 'class_weight'" in inert.value.message


def test_build_estimator_dispatch(tmp_path: Path):
    for library, algorithm in (
        ("sklearn", "knn"),
        ("lightgbm", "gbdt"),
        ("xgboost", "gbdt"),
        ("torch", "lstm"),
    ):
        spec = get_algorithm(library, algorithm)
        estimator = build_estimator(
            spec, {}, seed=0, threads=1, window=1, device="cpu"
        )
        assert estimator is not None


def test_probability_matrix_padding():
    raw = (np.array([[0.3, 0.7]]), [0, 2])
    padded = __import__("fakedream.train.trainer", fromlist=["_probability_matrix"])._probability_matrix(
        raw, [0, 1, 2], 3
    )
    assert padded is not None
    assert padded.shape == (1, 3)
    assert pytest.approx(padded.sum()) == 1.0
    flat = __import__("fakedream.train.trainer", fromlist=["_probability_matrix"])._probability_matrix(
        np.array([0.5]), [0, 1], 2
    )
    assert flat is None
    zero = __import__("fakedream.train.trainer", fromlist=["_probability_matrix"])._probability_matrix(
        (np.zeros((1, 2)), [0, 1]), [0, 1], 2
    )
    assert zero is not None and float(zero.sum()) == 0.0
