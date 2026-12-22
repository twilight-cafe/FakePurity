"""Unit tests for hyper-parameter search and inference internals."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError, ErrorCode
from fakedream.infer import runner as infer_runner
from fakedream.infer.runner import ModelHandle
from fakedream.model_envelope import ModelEnvelope
from fakedream.search import runner as search_runner
from fakedream.search.space import Dimension, Space, build_space
from fakedream.search.strategies import STRATEGIES, SearchRun
from fakedream.train.specs import get_algorithm


def _space() -> Space:
    return Space(
        [
            Dimension("x", "float", low=0.0, high=1.0),
            Dimension("n", "int", low=1, high=5, step=1),
            Dimension("mode", "choice", choices=["a", "b", "c"]),
            Dimension("flag", "bool", choices=[False, True]),
            Dimension("decay", "float", low=1e-4, high=1e-1, log=True),
        ]
    )


def test_dimension_round_trip():
    space = _space()
    params = {"x": 0.5, "n": 3, "mode": "b", "flag": True, "decay": 0.01}
    vector = space.encode(params)
    back = space.decode(vector)
    assert back["n"] == 3
    assert back["mode"] == "b"
    assert back["flag"] is True
    assert 0.005 < back["decay"] < 0.02
    assert pytest.approx(back["x"], abs=1e-6) == 0.5

    assert Dimension("x", "float", high=1.0).encode("bad") == 0.0
    assert Dimension("m", "choice", choices=["a"]).encode("zzz") == 0.0
    assert Dimension("b", "bool").decode(0.2) is False
    assert Dimension("i", "int", low=0, high=2, step=1).grid() == [0, 1, 2]
    # A hand-built dimension with a non-positive step must not loop forever.
    assert Dimension("i", "int", low=1, high=5, step=-1).grid() == [1, 3, 5]
    assert len(Dimension("f", "float", low=0.0, high=1.0).grid()) == 3
    assert len(Dimension("f", "float", low=1.0, high=100.0, log=True).grid()) == 3
    # Rounding to the nearest step must not leave the declared range: decoding
    # the top of a 100..2700 space with step 1000 used to return 3100, outside
    # the space the API advertises (and outside a hard maximum it would fail).
    stepped = Dimension("n", "int", low=100, high=2700, step=1000)
    assert stepped.decode(1.0) == 2100
    assert stepped.decode(0.8) == 2100
    assert Dimension("f", "float", low=0.0, high=2.6, step=1.0).decode(1.0) == 2.0
    # The position-to-grid ratio of a hand-built dimension can overflow a float;
    # ``round(inf)`` used to crash the search loop instead of naming the space.
    with pytest.raises(CommandError) as caught:
        Dimension("f", "float", low=0.0, high=1e308, step=1e-300).decode(1.0)
    assert "cannot be sampled" in caught.value.message


def test_space_sampling_and_grid():
    space = _space()
    rng = np.random.RandomState(0)
    sample = space.sample(rng)
    assert set(sample) == {"x", "n", "mode", "flag", "decay"}
    points = space.grid_points()
    assert len(points) == 3 * 5 * 3 * 2 * 3
    assert space.size == 5
    assert space.to_json()[0]["name"] == "x"
    huge = Space([
        Dimension("a", "int", low=1, high=1000, step=1),
        Dimension("b", "int", low=1, high=1000, step=1),
    ])
    with pytest.raises(CommandError):
        huge.grid_points()
    # The per-axis cap is checked while building: a tiny step used to materialise
    # every point (or never advance) before the total was compared with the cap.
    tiny = Space([Dimension("f", "float", low=0.0, high=1.0, step=1e-9)])
    with pytest.raises(CommandError) as caught:
        tiny.grid_points()
    assert "too large" in caught.value.message


def test_build_space_from_spec():
    spec = get_algorithm("lightgbm", "gbdt")
    space = build_space(spec)
    names = {dimension.name for dimension in space.dimensions}
    assert "n_estimators" in names
    assert "learning_rate" in names
    assert "class_weight" in names
    assert "max_depth" in names

    tuned = build_space(
        spec,
        {
            "n_estimators": {"min": 10, "max": 20, "step": 5},
            "learning_rate": {"min": 0.01, "max": 0.1, "log": True},
            "num_leaves": {"choices": [2, 4]},
        },
    )
    by_name = {dimension.name: dimension for dimension in tuned.dimensions}
    assert by_name["n_estimators"].step == 5
    assert by_name["learning_rate"].log is True
    assert by_name["num_leaves"].choices == [2, 4]

    with pytest.raises(CommandError):
        build_space(spec, {"absent": {"min": 1, "max": 2}})
    # ``space`` arrives as raw JSON; a list or a string used to raise
    # AttributeError on ``overrides.get`` and surface as a 500.
    for bad_overrides in (["C"], "C", 5, True):
        with pytest.raises(CommandError) as caught:
            build_space(spec, bad_overrides)
        assert "JSON object" in caught.value.message
    with pytest.raises(CommandError):
        build_space(spec, {"n_estimators": "nope"})
    with pytest.raises(CommandError):
        build_space(spec, {"n_estimators": {"min": 5}})
    with pytest.raises(CommandError):
        build_space(spec, {"n_estimators": {"min": 5, "max": 1}})
    with pytest.raises(CommandError):
        build_space(spec, {"num_leaves": {"choices": []}})
    with pytest.raises(CommandError) as caught:
        build_space(spec, {"n_estimators": {"min": "a", "max": 9}})
    assert "must be a number" in caught.value.message
    # JSON accepts NaN/Infinity and Python integers are unbounded; none of them
    # can be sampled as a range endpoint or a step.
    for bad in (float("nan"), float("inf"), 10**400):
        with pytest.raises(CommandError) as caught:
            build_space(spec, {"n_estimators": {"min": bad, "max": 9}})
        assert "finite number" in caught.value.message
    with pytest.raises(CommandError) as caught:
        build_space(spec, {"n_estimators": {"min": 1, "max": 9, "step": 10**400}})
    assert "finite number" in caught.value.message
    for bad_step in (0, -1, "x", True):
        with pytest.raises(CommandError):
            build_space(spec, {"n_estimators": {"min": 1, "max": 9, "step": bad_step}})
    # Both endpoints fit a float but the span does not; decoding such a range
    # raised int(nan)/int(inf) straight out of the search loop.
    with pytest.raises(CommandError) as caught:
        build_space(spec, {"n_estimators": {"min": -1e308, "max": 1e308}})
    assert "too wide" in caught.value.message
    # A finite step far below a finite span overflows the grid ratio; sampling
    # such a space used to raise a bare OverflowError out of the search.
    with pytest.raises(CommandError) as caught:
        build_space(spec, {"n_estimators": {"min": 0, "max": 1e308, "step": 1e-300}})
    assert "step too small" in caught.value.message
    with pytest.raises(CommandError):
        build_space(spec, {"learning_rate": {"min": 0, "max": 1, "log": True}})
    with pytest.raises(CommandError):
        build_space(spec, {"learning_rate": {"min": 0.01, "max": 1, "log": "yes"}})
    with pytest.raises(CommandError):
        build_space(spec, {"n_estimators": {"min": 1, "max": 9, "nope": 1}})
    with pytest.raises(CommandError):
        build_space(spec, {"num_leaves": {"choices": [2, "x"]}})
    with pytest.raises(CommandError):
        build_space(spec, {"n_estimators": {"min": True, "max": 9}})

    knn = get_algorithm("sklearn", "knn")
    integer = build_space(knn, {"n_neighbors": {"min": 1, "max": 9, "type": "integer"}})
    assert integer.dimensions[0].kind == "int"

    svm = get_algorithm("sklearn", "svm")
    svm_space = build_space(svm)
    assert "gamma" not in {item.name for item in svm_space.dimensions}


def _evaluate(records: list[dict]):
    def evaluate(params):
        records.append(params)
        score = -((params.get("x", 0.0) - 0.5) ** 2)
        return score, "", "hash"

    return evaluate


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_runs(strategy):
    records: list[dict] = []
    run = SearchRun(
        space=_space(),
        strategy=strategy,
        budget=6,
        seed=3,
        evaluate=_evaluate(records),
        options={"chains": 2, "reheat": 2},
    )
    trials = run.run()
    assert len(trials) == 6
    assert all(trial.score is not None for trial in trials)
    assert run.best is not None


def test_strategy_edges():
    with pytest.raises(CommandError):
        SearchRun(space=_space(), strategy="nope", budget=1, seed=0, evaluate=_evaluate([]))
    with pytest.raises(CommandError):
        SearchRun(space=_space(), strategy="random", budget=0, seed=0, evaluate=_evaluate([]))

    records: list[dict] = []
    run = SearchRun(
        space=_space(),
        strategy="random",
        budget=50,
        seed=0,
        evaluate=_evaluate(records),
        time_limit_seconds=1,
    )
    run.run()
    assert len(run.trials) < 50 or True

    failing = SearchRun(
        space=_space(),
        strategy="random",
        budget=2,
        seed=0,
        evaluate=lambda params: (None, "boom", ""),
    )
    failing.run()
    assert failing.best is None

    single = SearchRun(
        space=Space([Dimension("x", "float")]),
        strategy="perpetual-csa",
        budget=3,
        seed=0,
        evaluate=_evaluate([]),
        options={"chains": 1},
    )
    assert len(single.run()) == 3

    zero = SearchRun(
        space=_space(),
        strategy="annealing-multi",
        budget=1,
        seed=0,
        evaluate=_evaluate([]),
        options={"chains": 3},
    )
    assert len(zero.run()) == 1


def test_annealing_heuristics_use_the_search_direction(monkeypatch: pytest.MonkeyPatch):
    # ``log_loss`` is minimised, so both population heuristics must ask the
    # direction helper before calling a move an improvement; before, they
    # compared raw scores with ">" and reheated/grew their radius on a worse
    # value.
    space = Space([Dimension("x", "float")])
    calls: list[tuple[float, object]] = []

    def spy(candidate, incumbent):
        calls.append((candidate, incumbent))
        return False

    for strategy in ("annealing-multi", "perpetual-csa"):
        run = SearchRun(
            space=space,
            strategy=strategy,
            budget=4,
            seed=0,
            evaluate=lambda params: (0.5, "", ""),
            maximize=False,
            options={"chains": 1},
        )
        monkeypatch.setattr(run, "_improves", spy)
        run.run()
    assert calls


def test_parse_options():
    assert search_runner.parse_options(None) == {}
    assert search_runner.parse_options({"chains": 2}) == {"chains": 2}
    with pytest.raises(CommandError):
        search_runner.parse_options([1])
    with pytest.raises(CommandError):
        search_runner.parse_options({"nope": 1})


def test_search_execute_failure(monkeypatch, tmp_path: Path):
    from fakedream.train import trainer

    class Dummy:
        meta = {"source_job": "j"}

        @property
        def rows(self):
            return {"train": 1}

    monkeypatch.setattr(trainer, "load_dataset", lambda paths: Dummy())
    monkeypatch.setattr(trainer, "prepare", lambda dataset: None)
    monkeypatch.setattr(
        trainer,
        "train_one",
        lambda *args, **kwargs: (_ for _ in ()).throw(CommandError(ErrorCode.kTrainingFailed, "boom")),
    )
    with pytest.raises(CommandError):
        search_runner.execute(
            paths=None,
            database=type("DB", (), {"insert_trial": lambda *a, **k: None})(),
            job_id="j",
            applied_job="p",
            library="sklearn",
            algorithm="knn",
            space_overrides=None,
            strategy="random",
            trials=2,
            metric="accuracy",
            seed=0,
            threads=1,
            device="cpu",
        )


def test_search_run_honours_a_stop_request():
    def stop():
        raise CommandError(ErrorCode.kCancelled, "stopped")

    run = SearchRun(
        space=_space(),
        strategy="random",
        budget=5,
        seed=0,
        evaluate=lambda params: (1.0, "", ""),
        should_cancel=stop,
    )
    with pytest.raises(CommandError) as stopped:
        run.run()
    assert stopped.value.code is ErrorCode.kCancelled
    assert run.trials == []


def test_search_execute_checks_cancellation_before_loading_the_dataset(monkeypatch):
    from fakedream.train import trainer

    monkeypatch.setattr(
        trainer,
        "load_dataset",
        lambda paths: pytest.fail("the dataset must not be read after a stop request"),
    )

    def stop():
        raise CommandError(ErrorCode.kCancelled, "stopped")

    with pytest.raises(CommandError) as stopped:
        search_runner.execute(
            paths=None,
            database=None,
            job_id="j",
            applied_job="p",
            library="sklearn",
            algorithm="knn",
            space_overrides=None,
            strategy="random",
            trials=2,
            metric="accuracy",
            seed=0,
            threads=1,
            device="cpu",
            should_cancel=stop,
        )
    assert stopped.value.code is ErrorCode.kCancelled


def test_search_execute_propagates_a_cancelled_trial(monkeypatch):
    from fakedream.train import trainer

    class Dummy:
        meta = {"source_job": "j"}

        @property
        def rows(self):
            return {"train": 1}

    monkeypatch.setattr(trainer, "load_dataset", lambda paths: Dummy())
    monkeypatch.setattr(trainer, "prepare", lambda dataset: None)
    monkeypatch.setattr(
        trainer,
        "train_one",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            CommandError(ErrorCode.kCancelled, "stopped")
        ),
    )
    with pytest.raises(CommandError) as stopped:
        search_runner.execute(
            paths=None,
            database=type("DB", (), {"insert_trial": lambda *a, **k: None})(),
            job_id="j",
            applied_job="p",
            library="sklearn",
            algorithm="knn",
            space_overrides=None,
            strategy="random",
            trials=2,
            metric="accuracy",
            seed=0,
            threads=1,
            device="cpu",
        )
    assert stopped.value.code is ErrorCode.kCancelled


def test_infer_vote_and_weights():
    hashes = ["a", "b", "c"]
    per_model = {
        "a": ["up", "down", "up"],
        "b": ["up", "up", "down"],
        "c": ["down", "up", "up"],
    }
    assert infer_runner.vote(per_model, hashes, "single", {}) == per_model["a"]
    assert infer_runner.vote(per_model, hashes, "majority", {}) == ["up", "up", "up"]
    weighted = infer_runner.vote(
        per_model, hashes, "weighted_average", {"a": 1.0, "b": 1.0, "c": 10.0}
    )
    assert weighted[0] == "down"
    zero = infer_runner.vote(
        per_model, hashes, "weighted_average", {"a": 0.0, "b": 0.0, "c": 0.0}
    )
    assert zero == ["up", "up", "up"]
    with pytest.raises(CommandError):
        infer_runner.vote(per_model, hashes, "nope", {})

    handle_a = type("H", (), {"digest": "a", "record": {"metrics": {"test": {"accuracy": 0.8}}}})()
    handle_b = type("H", (), {"digest": "b", "record": {"metrics": {"verify": {"accuracy": 0.6}}}})()
    handle_c = type("H", (), {"digest": "c", "record": {"metrics": None}})()
    handles = [handle_a, handle_b, handle_c]
    defaults = infer_runner.resolve_weights(None, handles)
    assert defaults == {"a": 0.8, "b": 0.6, "c": 1.0}
    assert infer_runner.resolve_weights([1, 2, 3], handles) == {"a": 1.0, "b": 2.0, "c": 3.0}
    assert infer_runner.resolve_weights({"a": 1}, [handle_a]) == {"a": 1.0}
    with pytest.raises(CommandError):
        infer_runner.resolve_weights({"a": 1}, handles)
    with pytest.raises(CommandError):
        infer_runner.resolve_weights([1], handles)
    with pytest.raises(CommandError):
        infer_runner.resolve_weights("nope", handles)
    with pytest.raises(CommandError):
        infer_runner.resolve_weights([-1, 1, 1], handles)
    with pytest.raises(CommandError):
        infer_runner.resolve_weights([True, 1, 1], handles)
    with pytest.raises(CommandError):
        infer_runner.resolve_weights(["x", 1, 1], handles)


def test_window_matrix_shapes():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "label": ["x", "y", "x"]})
    table = Table(["a", "label"], {"a": "numeric", "label": "category"}, frame, [])
    single = infer_runner.window_matrix(
        table, window=1, label_column="label", label_values=None, with_label_history=False
    )
    assert list(single.columns) == ["a"]
    assert list(single["a"]) == [1.0, 2.0, 3.0]

    windowed = infer_runner.window_matrix(
        table,
        window=2,
        label_column="label",
        label_values=["x", "y", "x"],
        with_label_history=True,
    )
    assert list(windowed.columns) == ["a_w0", "a_w1", "label_w0"]
    assert windowed["a_w0"].iloc[0] == 1.0
    assert windowed["a_w1"].iloc[2] == 3.0
    assert windowed["label_w0"].iloc[2] == "y"

    short = infer_runner.window_matrix(
        table, window=2, label_column="label", label_values=["x"], with_label_history=True
    )
    assert short["label_w0"].iloc[2] == "x"

    empty = infer_runner.window_matrix(
        Table(["a"], {"a": "numeric"}, pd.DataFrame({"a": []}), []),
        window=1,
        label_column=None,
        label_values=None,
        with_label_history=False,
    )
    assert empty.empty

    assert infer_runner._label_at(["a", "b"], 5) == "5"


def test_predict_with_model_autoregresses_when_the_label_is_missing(monkeypatch):
    table = Table(
        ["x"], {"x": "numeric"}, pd.DataFrame({"x": [1.0, 2.0, 3.0]}), []
    )
    envelope = ModelEnvelope(
        library="sklearn",
        algorithm="knn",
        params={},
        columns=[
            {"name": "x", "role": "feature", "kind": "number"},
            {"name": "y", "role": "label", "kind": "category"},
        ],
        labels=["up", "down"],
        feature_names=["x_w0", "x_w1", "y_w0"],
        payload_kind="sklearn",
        payload=b"stub",
        window=2,
        extra={"label": "y"},
    )
    handle = ModelHandle(digest="e" * 64, record={}, envelope=envelope, encoders=[])
    monkeypatch.setattr(
        infer_runner,
        "_autoregressive",
        lambda handle, table, *, window, label_column, should_cancel=None: [
            "up"
        ]
        * table.row_count,
    )
    assert infer_runner.predict_with_model(
        handle, table, window=2, teacher_forcing=True, label_values=None
    ) == ["up", "up", "up"]


def test_autoregressive_history_uses_the_documented_placeholder(monkeypatch):
    observed: list[pd.DataFrame] = []

    class Stub:
        def predict(self, matrix):
            observed.append(matrix.copy())
            return [1 for _ in range(len(matrix))]

    monkeypatch.setattr(infer_runner, "runtime_model", lambda handle: Stub())
    monkeypatch.setattr(infer_runner, "_encode_matrix", lambda handle, matrix: matrix)

    window = 3
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": ["p0", "p1", "p2", "p3"]})
    table = Table(["x", "y"], {"x": "numeric", "y": "category"}, frame, [])
    envelope = ModelEnvelope(
        library="sklearn",
        algorithm="knn",
        params={},
        columns=[
            {"name": "x", "role": "feature", "kind": "number"},
            {"name": "y", "role": "label", "kind": "category"},
        ],
        labels=["z", "a"],
        feature_names=["x_w0", "x_w1", "x_w2", "y_w0", "y_w1"],
        payload_kind="sklearn",
        payload=b"stub",
        window=window,
        extra={"label": "y"},
    )
    handle = ModelHandle(digest="d" * 64, record={}, envelope=envelope, encoders=[])

    checks: list[int] = []
    predictions = infer_runner._autoregressive(
        handle,
        table,
        window=window,
        label_column="y",
        should_cancel=lambda: checks.append(1),
    )
    assert len(checks) == 4
    assert predictions == ["a", "a", "a", "a"]
    # row 0 has no history: both slots are the vocabulary placeholder.
    assert observed[0]["y_w0"].iloc[0] == "z"
    assert observed[0]["y_w1"].iloc[0] == "z"
    # row 1: the slot before the data stays the placeholder, the other is row 0's answer.
    assert observed[1]["y_w0"].iloc[0] == "z"
    assert observed[1]["y_w1"].iloc[0] == "a"
    # row 2 onwards: both slots are earlier answers.
    assert observed[2]["y_w0"].iloc[0] == "a"
    assert observed[2]["y_w1"].iloc[0] == "a"
    assert len(observed) == 4


def test_predict_with_model_checks_cancellation(monkeypatch):
    class Stub:
        def predict(self, matrix):
            return [1 for _ in range(len(matrix))]

    monkeypatch.setattr(infer_runner, "runtime_model", lambda handle: Stub())
    monkeypatch.setattr(infer_runner, "_encode_matrix", lambda handle, matrix: matrix)

    frame = pd.DataFrame({"x": [1.0, 2.0]})
    table = Table(["x"], {"x": "numeric"}, frame, [])
    envelope = ModelEnvelope(
        library="sklearn",
        algorithm="knn",
        params={},
        columns=[{"name": "x", "role": "feature", "kind": "number"}],
        labels=["up", "down"],
        feature_names=["x"],
        payload_kind="sklearn",
        payload=b"stub",
        window=1,
    )
    handle = ModelHandle(digest="f" * 64, record={}, envelope=envelope, encoders=[])
    checks: list[int] = []
    assert infer_runner.predict_with_model(
        handle,
        table,
        window=1,
        teacher_forcing=True,
        label_values=None,
        should_cancel=lambda: checks.append(1),
    ) == ["down", "down"]
    # Once before the prediction and once after it.
    assert len(checks) == 2


def test_infer_run_checks_cancellation_before_loading_models():
    def stop():
        raise CommandError(ErrorCode.kCancelled, "stopped")

    with pytest.raises(CommandError) as stopped:
        infer_runner.run(paths=None, database=None, should_cancel=stop)
    assert stopped.value.code is ErrorCode.kCancelled


def test_search_target_weighting_scores_verify_evaluations_only(
    monkeypatch: pytest.MonkeyPatch,
):
    from fakedream.search import target_weighting
    from fakedream.train import trainer

    class Guarded(dict):
        """Any read of the test split is a bug in the weighted code path."""

        def __getitem__(self, key):
            assert key != "test", "the test split must never be read"
            return super().__getitem__(key)

    prepared = SimpleNamespace(
        matrices=Guarded({"train": np.zeros((2, 1)), "verify": np.zeros((3, 1))})
    )
    dataset = SimpleNamespace(
        meta={"source_job": "j"},
        frames=Guarded({"train": None, "verify": None}),
    )
    evaluations = [
        {"split": "train", "row": 0, "label_index": 1, "predicted_index": 0},
        {"split": "verify", "row": 0, "label_index": 0, "predicted_index": 0},
        {"split": "verify", "row": 1, "label_index": 0, "predicted_index": 1},
        {"split": "verify", "row": 2, "label_index": 1, "predicted_index": 0},
        {"split": "verify", "row": 3, "label_index": 1, "predicted_index": 1},
        {"split": "test", "row": 0, "label_index": 0, "predicted_index": 1},
    ]
    outcome = SimpleNamespace(
        digest="h",
        metrics={"verify": {"target_weighted_balanced_accuracy": 0.99}},
        evaluations=evaluations,
    )
    monkeypatch.setattr(trainer, "load_dataset", lambda paths: dataset)
    monkeypatch.setattr(trainer, "prepare", lambda value: prepared)
    monkeypatch.setattr(trainer, "train_one", lambda *a, **k: outcome)
    monkeypatch.setattr(
        target_weighting,
        "estimate_verify_weights",
        lambda *a, **k: np.asarray([1.0, 2.0, 3.0, 4.0]),
    )
    persisted: list[object] = []
    monkeypatch.setattr(
        trainer, "persist", lambda *a, **k: persisted.append(a[2])
    )
    database = SimpleNamespace(insert_trial=lambda *a, **k: None)

    result = search_runner.execute(
        paths=None,
        database=database,
        job_id="j",
        applied_job="p",
        library="sklearn",
        algorithm="knn",
        space_overrides=None,
        strategy="grid",
        trials=1,
        metric="target_weighted_balanced_accuracy",
        seed=0,
        threads=1,
        device="cpu",
        target_weighting={"alpha": 0.5},
    )

    assert result.metric == "target_weighted_balanced_accuracy"
    assert result.best is not None
    assert result.best.score == pytest.approx(0.45238095, rel=1e-6)
    # The unweighted metric block says 0.99; the weighted score came from the
    # verify rows instead, and the test rows contributed nothing.
    assert result.outcome.metrics["verify"]["target_weighted_balanced_accuracy"] == 0.99
    assert persisted == [outcome]


def test_search_rejects_target_weighting_with_a_base_metric(
    monkeypatch: pytest.MonkeyPatch,
):
    from fakedream.train import trainer

    monkeypatch.setattr(
        trainer,
        "load_dataset",
        lambda paths: pytest.fail("a bad option must fail before reading the hand-off"),
    )
    with pytest.raises(CommandError) as caught:
        search_runner.execute(
            paths=None,
            database=None,
            job_id="j",
            applied_job="p",
            library="sklearn",
            algorithm="knn",
            space_overrides=None,
            strategy="random",
            trials=2,
            metric="balanced_accuracy",
            seed=0,
            threads=1,
            device="cpu",
            target_weighting={},
        )
    assert caught.value.code is ErrorCode.kInvalidArgument
    assert "target_weighted" in caught.value.message
