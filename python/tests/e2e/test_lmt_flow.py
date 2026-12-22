"""End-to-end training and inference for both logistic model tree variants."""

from __future__ import annotations

from conftest import prepare_workspace


def test_lmt_catalog_lists_both_variants_and_every_parameter(client):
    catalog = client.ok("train", workspace="demo", action="catalog")
    combinations = {
        (entry["library"], entry["algorithm"]): entry
        for entry in catalog["combinations"]
    }
    shared = {
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "criterion",
        "C",
        "penalty",
        "solver",
        "max_iter",
        "tol",
        "class_weight",
    }
    path = combinations[("sklearn", "lmt")]
    leaf = combinations[("sklearn", "lmt_leaf")]
    assert {param["name"] for param in path["params"]} == shared
    assert {param["name"] for param in leaf["params"]} == shared | {"leaf_smoothing"}
    path_params = {param["name"]: param for param in path["params"]}
    leaf_params = {param["name"]: param for param in leaf["params"]}
    for params in (path_params, leaf_params):
        assert params["max_depth"]["minimum"] == 0
        assert params["max_depth"]["default"] == 4
        assert params["penalty"]["choices"] == ["l2", "l1", "elasticnet", "none"]
        assert params["solver"]["choices"] == [
            "lbfgs",
            "liblinear",
            "saga",
            "newton-cg",
        ]
        assert params["class_weight"]["choices"] == ["none", "balanced"]
    assert leaf_params["leaf_smoothing"]["default"] == 0.0
    assert leaf_params["leaf_smoothing"]["minimum"] == 0.0
    assert leaf_params["leaf_smoothing"]["maximum"] == 100.0


def test_lmt_hyper_search_grid_and_random_persist_the_best(client):
    prepare_workspace(client)
    grid = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="lmt",
        strategy="grid",
        trials=24,
        seed=4,
        space={
            "max_depth": {"min": 0, "max": 2, "step": 1},
            "min_samples_split": {"choices": [10, 40]},
            "min_samples_leaf": {"choices": [5, 20]},
            "criterion": {"choices": ["log_loss"]},
            "C": {"choices": [0.1]},
            "penalty": {"choices": ["l2", "none"]},
            "solver": {"choices": ["lbfgs"]},
            "max_iter": {"choices": [100]},
            "tol": {"choices": [1e-4]},
            "class_weight": {"choices": ["none"]},
        },
    )
    lmt_params = {
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "criterion",
        "C",
        "penalty",
        "solver",
        "max_iter",
        "tol",
        "class_weight",
    }
    assert {dim["name"] for dim in grid["space"]["dimensions"]} == lmt_params
    grid_dimensions = {
        dimension["name"]: dimension for dimension in grid["space"]["dimensions"]
    }
    assert grid_dimensions["max_depth"]["min"] == 0
    assert grid_dimensions["max_depth"]["step"] == 1
    assert grid_dimensions["penalty"]["choices"] == ["l2", "none"]
    assert grid["strategy"] == "grid"
    assert grid["trials"] == 24
    assert all(row["error"] == "" for row in grid["history"])
    assert {row["params"]["max_depth"] for row in grid["history"]} == {0, 1, 2}
    assert {row["params"]["penalty"] for row in grid["history"]} == {"l2", "none"}
    assert grid["model"]["algorithm"] == "lmt"
    assert grid["model"]["is_best"] is True

    random_run = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="lmt_leaf",
        strategy="random",
        trials=4,
        seed=8,
        space={
            "max_depth": {"min": 1, "max": 2, "step": 1},
            "min_samples_split": {"choices": [40]},
            "min_samples_leaf": {"choices": [20]},
            "criterion": {"choices": ["log_loss"]},
            "C": {"choices": [0.1]},
            "penalty": {"choices": ["l2"]},
            "solver": {"choices": ["lbfgs"]},
            "max_iter": {"choices": [100]},
            "tol": {"choices": [1e-4]},
            "class_weight": {"choices": ["none"]},
            "leaf_smoothing": {"min": 0.0, "max": 1.0, "step": 0.5},
        },
    )
    assert {
        dim["name"] for dim in random_run["space"]["dimensions"]
    } == lmt_params | {"leaf_smoothing"}
    leaf_dimensions = {
        dimension["name"]: dimension for dimension in random_run["space"]["dimensions"]
    }
    assert leaf_dimensions["leaf_smoothing"]["min"] == 0.0
    assert leaf_dimensions["leaf_smoothing"]["max"] == 1.0
    assert random_run["strategy"] == "random"
    assert random_run["trials"] == 4
    assert all(row["error"] == "" for row in random_run["history"])
    assert all(
        row["params"]["leaf_smoothing"] in (0.0, 0.5, 1.0)
        for row in random_run["history"]
    )
    assert random_run["model"]["algorithm"] == "lmt_leaf"
    assert random_run["model"]["is_best"] is True

    status, payload, _ = client.get("/v1/workspaces/demo/models", is_best="1")
    assert payload["data"]["matched"] == 2
    hashes = {row["hash"] for row in payload["data"]["models"]}
    assert {grid["model"]["hash"], random_run["model"]["hash"]} <= hashes
    assert all(row["file"]["exists"] is True for row in payload["data"]["models"])


def test_lmt_variants_train_commit_and_infer(client):
    prepare_workspace(client)
    data = client.ok(
        "train",
        workspace="demo",
        algorithms=[
            {
                "library": "sklearn",
                "algorithm": "lmt",
                "params": {"max_depth": 3, "min_samples_leaf": 3, "C": 0.5},
            },
            {
                "library": "sklearn",
                "algorithm": "lmt_leaf",
                "params": {"max_depth": 3, "min_samples_leaf": 3, "leaf_smoothing": 1.0},
            },
        ],
    )
    assert [model["algorithm"] for model in data["models"]] == ["lmt", "lmt_leaf"]
    for model in data["models"]:
        assert model["metrics"]["train"]["rows"] == 45
        assert model["metrics"]["verify"]["rows"] == 15
        assert model["hash"]

    committed = client.ok(
        "commit",
        workspace="demo",
        mode="hashes",
        model_hashes=[model["hash"] for model in data["models"]],
    )
    assert len(committed["committed"]) == 2
    inferred = client.ok("infer", workspace="demo", table="test")
    assert inferred["row_count"] == 15
    assert inferred["columns"][-1] == "model_prediction"
