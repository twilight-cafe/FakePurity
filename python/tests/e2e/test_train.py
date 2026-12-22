"""End-to-end tests for training: catalogue, libraries, determinism, errors."""

from __future__ import annotations

import json

from conftest import SPLIT_BY_PART, prepare_workspace, upload_dataset


def _ready(client, **kwargs):
    prepare_workspace(client, **kwargs)


def test_train_catalog_and_logistic_regression(client):
    data = client.ok("train", workspace="demo", action="catalog")
    names = {(item["library"], item["algorithm"]) for item in data["combinations"]}
    assert ("sklearn", "logistic_regression") in names
    assert ("sklearn", "lmt") in names
    assert ("sklearn", "lmt_leaf") in names
    assert ("torch", "mamba") in names
    assert data["task"] == "classification"
    assert "seed" in data["reserved_params"]

    _ready(client)
    result = client.ok(
        "train", workspace="demo", library="sklearn", algorithm="logistic_regression", seed=3
    )
    model = result["models"][0]
    assert model["metrics"]["train"]["rows"] > 0
    assert model["metrics"]["verify"]["confusion_matrix"]
    assert model["labels"] == ["down", "up"]
    assert model["hash"]
    status, payload, _ = client.get("/v1/workspaces/demo/models")
    assert payload["data"]["count"] == 1
    digest = model["hash"]
    status, payload, _ = client.get(
        f"/v1/workspaces/demo/models/{digest}/evaluation", split="test"
    )
    assert payload["data"]["has_evaluation"] is True
    assert payload["data"]["total"] == model["metrics"]["test"]["rows"]


def test_train_tree_and_boosting_models(client):
    _ready(client)
    result = client.ok(
        "train",
        workspace="demo",
        algorithms=[
            {"library": "sklearn", "algorithm": "random_forest", "params": {"n_estimators": 20}},
            {"library": "sklearn", "algorithm": "extra_trees", "params": {"n_estimators": 20}},
            {"library": "sklearn", "algorithm": "decision_tree", "params": {"max_depth": 4}},
            {"library": "sklearn", "algorithm": "gradient_boosting", "params": {"n_estimators": 10}},
            {"library": "sklearn", "algorithm": "knn", "params": {"n_neighbors": 3}},
            {"library": "sklearn", "algorithm": "naive_bayes"},
            {"library": "sklearn", "algorithm": "svm", "params": {"C": 0.5}},
            {"library": "lightgbm", "algorithm": "gbdt", "params": {"n_estimators": 20, "num_leaves": 5}},
            {"library": "lightgbm", "algorithm": "dart", "params": {"n_estimators": 10}},
            {"library": "xgboost", "algorithm": "gbdt", "params": {"n_estimators": 10, "max_depth": 3}},
        ],
    )
    assert len(result["models"]) == 10
    for model in result["models"]:
        assert model["metrics"]["verify"]["rows"] == 15
        assert model["hash"]
    status, payload, _ = client.get("/v1/workspaces/demo/models", algorithm="gbdt")
    assert payload["data"]["matched"] == 2


def test_train_neural_models(client):
    _ready(client)
    result = client.ok(
        "train",
        workspace="demo",
        algorithms=[
            {"library": "sklearn", "algorithm": "mlp", "params": {"hidden_sizes": "8,4", "max_iter": 50}},
            {"library": "torch", "algorithm": "lstm", "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"}},
            {"library": "torch", "algorithm": "gru", "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"}},
            {"library": "torch", "algorithm": "transformer", "params": {"epochs": 2, "hidden_size": 8, "nhead": 2, "device": "cpu"}},
        ],
    )
    assert len(result["models"]) == 4
    assert all(model["metrics"]["train"]["rows"] == 45 for model in result["models"])


def test_train_mamba_and_xlstm(client):
    _ready(client)
    result = client.ok(
        "train",
        workspace="demo",
        algorithms=[
            {"library": "torch", "algorithm": "mamba", "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"}},
            {"library": "torch", "algorithm": "xlstm", "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"}},
        ],
    )
    assert {model["algorithm"] for model in result["models"]} == {"mamba", "xlstm"}
    status, payload, _ = client.get("/v1/workspaces/demo/models", algorithm="mamba")
    assert payload["data"]["matched"] == 1


LABEL_HISTORY_SCRIPT = """def run(ctx, df):
    df = df.copy()
    df['prev_label'] = df['next_day_up'].shift(1)
    return df
"""


def test_train_twenty_two_models_covers_every_catalog_algorithm(client):
    """One batch on the existing fixture data: every algorithm plus one variant.

    The catalogue currently has 21 algorithms.  ``previous`` needs the label of
    the row before, so the window recipe adds that history explicitly:
    ``prev_label_1`` becomes ``next_day_up_w0`` after the two-row window.
    Twenty-two fits are requested so this e2e case also covers a second
    parameterisation of the same algorithm.
    """

    client.workspace("wide")
    upload_dataset(client, "wide")
    split = {
        "by": "column",
        "column": "part",
        "assign": {"train": "train", "verify": "verify", "test": "test"},
    }
    client.ok(
        "preprocess",
        workspace="wide",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {
                "type": "python",
                "name": "label_history",
                "source": LABEL_HISTORY_SCRIPT,
            },
            {"type": "window", "params": {"n": 2}},
            {
                "type": "pandas",
                "op": "rename_columns",
                "params": {"mapping": {"prev_label_1": "next_day_up_w0"}},
            },
            {"type": "split", "params": {"split": split}},
        ],
    )

    catalog = client.ok("train", workspace="wide", action="catalog")
    declared = {
        (entry["library"], entry["algorithm"]) for entry in catalog["combinations"]
    }
    assert len(declared) == 21

    result = client.ok(
        "train",
        workspace="wide",
        algorithms=[
            {"library": "sklearn", "algorithm": "logistic_regression"},
            {
                "library": "sklearn",
                "algorithm": "lmt",
                "params": {"max_depth": 3, "min_samples_leaf": 3},
            },
            {
                "library": "sklearn",
                "algorithm": "lmt_leaf",
                "params": {"max_depth": 3, "min_samples_leaf": 3},
            },
            {"library": "sklearn", "algorithm": "knn", "params": {"n_neighbors": 3}},
            {"library": "sklearn", "algorithm": "decision_tree", "params": {"max_depth": 4}},
            {"library": "sklearn", "algorithm": "random_forest", "params": {"n_estimators": 20}},
            {"library": "sklearn", "algorithm": "extra_trees", "params": {"n_estimators": 20}},
            {
                "library": "sklearn",
                "algorithm": "gradient_boosting",
                "params": {"n_estimators": 10},
            },
            {"library": "sklearn", "algorithm": "naive_bayes"},
            {
                "library": "sklearn",
                "algorithm": "mlp",
                "params": {"hidden_sizes": "8,4", "max_iter": 50},
            },
            {"library": "sklearn", "algorithm": "svm", "params": {"C": 0.5}},
            {"library": "sklearn", "algorithm": "constant", "params": {"value": "up"}},
            {"library": "sklearn", "algorithm": "previous"},
            {
                "library": "lightgbm",
                "algorithm": "gbdt",
                "params": {"n_estimators": 20, "num_leaves": 5},
            },
            {"library": "lightgbm", "algorithm": "dart", "params": {"n_estimators": 10}},
            {
                "library": "xgboost",
                "algorithm": "gbdt",
                "params": {"n_estimators": 10, "max_depth": 3},
            },
            {
                "library": "torch",
                "algorithm": "lstm",
                "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"},
            },
            {
                "library": "torch",
                "algorithm": "gru",
                "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"},
            },
            {
                "library": "torch",
                "algorithm": "transformer",
                "params": {"epochs": 2, "hidden_size": 8, "nhead": 2, "device": "cpu"},
            },
            {
                "library": "torch",
                "algorithm": "mamba",
                "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"},
            },
            {
                "library": "torch",
                "algorithm": "xlstm",
                "params": {"epochs": 2, "hidden_size": 8, "device": "cpu"},
            },
            {
                "library": "sklearn",
                "algorithm": "random_forest",
                "params": {"n_estimators": 31},
            },
        ],
    )

    models = result["models"]
    assert len(models) == 22
    assert len({model["hash"] for model in models}) == 22
    assert {(model["library"], model["algorithm"]) for model in models} == declared
    for model in models:
        assert model["metrics"]["train"]["rows"] > 0
        assert model["metrics"]["verify"]["rows"] > 0
        assert model["metrics"]["test"]["rows"] > 0
    forest_hashes = {
        model["hash"] for model in models if model["algorithm"] == "random_forest"
    }
    assert len(forest_hashes) == 2

    status, payload, _ = client.get("/v1/workspaces/wide/models")
    assert payload["data"]["count"] == 22


def test_scale_step_standardises_before_logistic_regression(client):
    """Scaling is a preprocessing step now, fitted on train and replayed later."""

    client.workspace("scaled")
    lines = ["date,symbol,turnover,ret,next_day_up,part"]
    for index in range(30):
        part = "train" if index < 18 else ("verify" if index < 24 else "test")
        label = "up" if index % 2 == 0 else "down"
        ret = 0.1 if label == "up" else -0.1
        lines.append(
            f"2024-01-{index + 1:02d},AAA,{10**12 + index * 10**9},{ret},{label},{part}"
        )
    status, payload, _ = client.upload(
        "scaled", ("\n".join(lines) + "\n").encode("utf-8"), name="extreme.csv"
    )
    assert status == 201, payload

    client.ok(
        "preprocess",
        workspace="scaled",
        source="extreme.csv",
        label="next_day_up",
        ids=["symbol"],
        ignored=["date"],
        steps=[
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "column",
                        "column": "part",
                        "assign": {"train": "train", "verify": "verify", "test": "test"},
                    }
                },
            },
            {"type": "scale", "params": {"columns": ["turnover", "ret"], "method": "standard"}},
        ],
    )
    result = client.ok(
        "train", workspace="scaled", library="sklearn", algorithm="logistic_regression"
    )
    verify = result["models"][0]["metrics"]["verify"]
    assert verify["balanced_accuracy"] > 0.9
    matrix = verify["confusion_matrix"]
    assert matrix[0][1] == 0 and matrix[1][0] == 0


def test_date_features_keep_their_numeric_kind_through_window_and_scale(client):
    """Continuous date features must not become new categories in verify."""

    client.workspace("dated")
    upload_dataset(client, "dated")
    data = client.ok(
        "preprocess",
        workspace="dated",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "cast", "params": {"mapping": {"date": "datetime"}}},
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "date_diff", "params": {}},
            {"type": "window", "params": {"n": 2}},
            {"type": "scale", "params": {"columns": ["date_ordinal_0"], "method": "standard"}},
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    kinds = {column["name"]: column["kind"] for column in data["columns"]}
    assert kinds["date_ordinal_0"] == "numeric"
    result = client.ok(
        "train",
        workspace="dated",
        library="sklearn",
        algorithm="random_forest",
        params={"n_estimators": 10},
    )
    assert result["models"][0]["metrics"]["verify"]["rows"] > 0


def test_train_validation_errors(client):
    _ready(client)
    status, payload = client.command(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        params={"nope": 1},
    )
    assert status == 400 and "nope" in payload["error"]["message"]

    status, payload = client.command("train", workspace="demo", library="sklearn", algorithm="nope")
    assert status == 400 and "not known" in payload["error"]["message"]

    status, payload = client.command("train", workspace="demo")
    assert status == 400 and "library" in payload["error"]["message"]

    status, payload = client.command(
        "train", workspace="demo", algorithms=[{"library": "sklearn"}]
    )
    assert status == 400

    status, payload = client.command(
        "train", workspace="demo", library="torch", algorithm="lstm", device="cuda"
    )
    # A machine with CUDA trains; a CPU-only one must report the missing device
    # with the contract's 409 rather than silently falling back to the CPU.
    assert status in (200, 409)
    if status == 409:
        assert payload["error"]["code"] == "kAlgorithmUnavailable"

    status, payload = client.command("train", workspace="ghost", library="sklearn", algorithm="knn")
    assert status == 404

    client.workspace("empty")
    status, payload = client.command(
        "train", workspace="empty", library="sklearn", algorithm="knn"
    )
    assert status == 404 and payload["error"]["code"] == "kNotFound"

    # ``device`` is torch-only; a cuda request on a CPU trainer must say so instead
    # of dropping the request silently.  Bind warnings are merged, not replaced.
    status, payload = client.command(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        device="cuda",
        unexpected=True,
    )
    assert status == 200
    warnings = payload["data"]["warnings"]
    assert any("device=cuda" in warning and "cpu" in warning for warning in warnings)
    assert any("unexpected" in warning for warning in warnings)

    # JSON accepts NaN/Infinity and Python integers are unbounded; a value the
    # algorithm cannot turn into a parameter must be a 400, not a 500.
    status, payload = client.command(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        params={"C": 10**400},
    )
    assert status == 400 and "finite number" in payload["error"]["message"]

    status, payload = client.command(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        params={"C": float("nan")},
    )
    assert status == 400 and "finite number" in payload["error"]["message"]

    # numpy's RandomState only accepts 0 .. 2**32-1; a larger seed used to crash
    # inside the sklearn fit and be reported as a training failure.
    status, payload = client.command(
        "train", workspace="demo", library="sklearn", algorithm="decision_tree", seed=2**32
    )
    assert status == 400 and "4294967295" in payload["error"]["message"]


def test_repeated_training_creates_a_distinct_model(client):
    _ready(client)
    first = client.ok(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        seed=5,
        params={"C": 0.5},
    )
    second = client.ok(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        seed=5,
        params={"C": 0.5},
    )
    first_hash = first["models"][0]["hash"]
    second_hash = second["models"][0]["hash"]
    assert first_hash != second_hash
    status, payload, _ = client.get("/v1/workspaces/demo/models")
    assert payload["data"]["count"] == 2
    hashes = {row["hash"] for row in payload["data"]["models"]}
    assert hashes == {first_hash, second_hash}
