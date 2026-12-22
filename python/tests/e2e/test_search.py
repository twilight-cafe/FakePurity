"""End-to-end tests for hyper-parameter search."""

from __future__ import annotations

from conftest import prepare_workspace


def _ready(client, name="demo"):
    prepare_workspace(client, name=name)


def test_search_random_and_grid(client):
    _ready(client)
    random_run = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="random",
        trials=5,
        metric="f1_macro",
        seed=2,
        space={"n_neighbors": {"min": 1, "max": 9, "step": 1}},
    )
    assert random_run["trials"] == 5
    assert random_run["best"]["score"] is not None
    assert random_run["model"]["is_best"] is True
    assert len(random_run["history"]) == 5

    grid_run = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        strategy="grid",
        trials=8,
        space={"C": {"choices": [0.1, 1.0, 10.0]}},
    )
    assert grid_run["strategy"] == "grid"
    assert 1 <= grid_run["trials"] <= 8
    assert grid_run["space"]["dimensions"][0]["choices"] == [0.1, 1.0, 10.0]

    status, payload, _ = client.get("/v1/workspaces/demo/models", is_best="1")
    assert payload["data"]["matched"] >= 2
    status, payload, _ = client.get("/v1/workspaces/demo/search")
    assert payload["data"]["count"] >= 1
    assert payload["data"]["trials"][0]["strategy"] in ("random", "grid")


def test_search_annealing_families(client):
    _ready(client)
    for strategy in ("annealing", "annealing-multi", "perpetual-csa", "quantum-annealing"):
        result = client.ok(
            "hyper-search",
            workspace="demo",
            library="lightgbm",
            algorithm="gbdt",
            strategy=strategy,
            trials=3,
            seed=1,
            options={"chains": 2, "t0": 0.4, "gamma": 0.5, "tunneling": 0.8},
            space={
                "n_estimators": {"min": 5, "max": 20, "step": 5},
                "learning_rate": {"min": 0.01, "max": 0.5, "log": True},
                "num_leaves": {"min": 2, "max": 8, "step": 2},
            },
        )
        assert result["trials"] == 3
        assert result["best"]["score"] is not None
        assert result["model"]["hash"]


def test_search_quantum_keeps_every_trial(client):
    _ready(client)
    result = client.ok(
        "hyper-search",
        workspace="demo",
        library="lightgbm",
        algorithm="gbdt",
        strategy="quantum-annealing",
        trials=3,
        seed=7,
        options={"gamma": 0.6, "gamma_min": 1e-6, "tunneling": 0.85},
        space={"n_estimators": {"min": 5, "max": 20, "step": 5}},
    )
    assert result["strategy"] == "quantum-annealing"
    assert result["space"]["strategy"] == "quantum-annealing"
    assert len(result["history"]) == 3
    assert result["model"]["is_best"] is True
    assert result["best"]["trial"] in (0, 1, 2)


def test_search_bayesian_tpe(client):
    _ready(client)
    first = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        strategy="bayesian",
        trials=8,
        seed=3,
        space={"C": {"min": 0.01, "max": 10, "log": True}},
    )
    assert first["strategy"] == "bayesian"
    assert first["space"]["strategy"] == "bayesian"
    assert len(first["history"]) == 8
    assert first["best"]["score"] is not None
    assert first["model"]["is_best"] is True
    again = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        strategy="bayesian",
        trials=8,
        seed=3,
        space={"C": {"min": 0.01, "max": 10, "log": True}},
    )
    assert [row["params"] for row in first["history"]] == [
        row["params"] for row in again["history"]
    ]


def test_search_catalog_and_errors(client):
    _ready(client)
    catalog = client.ok("hyper-search", workspace="demo", action="catalog")
    assert "bayesian" in catalog["strategies"]
    assert "perpetual-csa" in catalog["strategies"]
    assert "quantum-annealing" in catalog["strategies"]
    assert catalog["algorithms"]

    status, payload = client.command(
        "hyper-search", workspace="demo", library="sklearn", algorithm="knn", strategy="nope"
    )
    assert status == 400 and "strategy" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search", workspace="demo", library="sklearn", algorithm="knn", options={"nope": 1}
    )
    assert status == 400 and "option" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        space={"absent": {"min": 1, "max": 2}},
    )
    assert status == 400 and "absent" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        space={"n_neighbors": {"choices": []}},
    )
    assert status == 400

    status, payload = client.command("hyper-search", workspace="demo", library="sklearn")
    assert status == 400

    status, payload = client.command(
        "hyper-search", workspace="demo", library="sklearn", algorithm="knn", metric="nope"
    )
    assert status == 400

    # Weights are only meaningful for a target_weighted_* metric; silently
    # ignoring the option would make a request look weighted when it was not.
    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        metric="balanced_accuracy",
        target_weighting={"alpha": 0.5},
    )
    assert status == 400 and "target_weighted" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        metric="target_weighted_accuracy",
        target_weighting={"alpha": 2},
    )
    assert status == 400 and "alpha" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        options={"chains": "four"},
    )
    assert status == 400 and "chains" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        options={"gamma": -1},
    )
    assert status == 400 and "gamma" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        options={"gamma": 0, "gamma_min": 1},
    )
    assert status == 400 and "gamma_min" in payload["error"]["message"]

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        options={"tunneling": 2},
    )
    assert status == 400 and "tunneling" in payload["error"]["message"]

    # numpy's RandomState only accepts 0 .. 2**32-1; a larger seed used to crash
    # while the search built its sampler.
    status, payload = client.command(
        "hyper-search", workspace="demo", library="sklearn", algorithm="knn", seed=2**32
    )
    assert status == 400 and "4294967295" in payload["error"]["message"]

    # JSON integers have no bound, so 10**400 arrives as an int that float()
    # cannot convert; that used to reach the sampler and surface as a 500.
    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        options={"t0": 10**400},
    )
    assert status == 400 and "finite" in payload["error"]["message"]

    # NaN passes every ``< 0`` comparison in the validator and Infinity never
    # converges, so both must be refused at the entry point.
    for bad in (float("nan"), float("inf"), float("-inf")):
        status, payload = client.command(
            "hyper-search",
            workspace="demo",
            library="sklearn",
            algorithm="knn",
            options={"t0": bad},
        )
        assert status == 400 and "finite" in payload["error"]["message"]


def test_search_target_weighted_metric_persists_the_winner(client):
    _ready(client)
    result = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        strategy="grid",
        trials=2,
        metric="target_weighted_balanced_accuracy",
        target_weighting={"alpha": 0.72, "max_weight": 5.0},
        space={"C": {"choices": [0.5, 1.0]}},
    )
    assert result["metric"] == "target_weighted_balanced_accuracy"
    assert result["best"]["score"] is not None
    assert result["model"]["is_best"] is True
    # The winner is persisted like any other searched model; its stored metric
    # block stays the unweighted one reported by `train`.
    status, payload, _ = client.get("/v1/workspaces/demo/models", is_best="1")
    assert status == 200
    assert payload["data"]["matched"] >= 1


def test_search_reports_ignored_cuda(client):
    _ready(client)
    result = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        strategy="grid",
        trials=1,
        space={"C": {"choices": [1.0]}},
        device="cuda",
    )
    assert any("device=cuda" in warning for warning in result["warnings"])
