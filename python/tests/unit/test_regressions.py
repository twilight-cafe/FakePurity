"""Regression tests for defects found during the code review.

Each test here pins one concrete bug: a range that made search fail or crawl, a
metric that was optimised in the wrong direction, response fields that went missing,
a view that reported the wrong job, date filters that cut a day short, windowed
inference that crashed without a label column, target encoding that produced NaNs,
missing labels that became a class called "nan", and a few smaller issues.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import SPLIT_BY_PART, prepare_workspace, upload_dataset
from fakedream.commands.handlers import _better_record
from fakedream.data.columns import assign_columns
from fakedream.data.handoff import read_meta, read_split, write_handoff
from fakedream.data.split import _windowed_column, _value_key, split_table
from fakedream.data.window import apply_window
from fakedream.errors import CommandError, ErrorCode
from fakedream.http.server import MAX_JSON_BODY, Request, _Handler
from fakedream.http.server import _Handler
from fakedream.infer import runner as infer_runner
from fakedream.preprocess.builtin import table_from_frame
from fakedream.preprocess import steps as step_rules


def apply_builtin(name, table, params, *, label=None):
    """Fit and apply one built-in step, the shape the old adapter offered."""

    state = step_rules.fit_step(name, table, params, label=label)
    produced, _ = step_rules.apply_step(name, table, params, state)
    return produced, state
from fakedream.preprocess.pipeline import Pipeline, StepSpec, parse_steps
from fakedream.search.runner import parse_options
from fakedream.search.space import build_space
from fakedream.search.strategies import STRATEGIES, SearchRun
from fakedream.train.adapters import LightGBMEstimator
from fakedream.train.envelope import ModelEnvelope, read_envelope, write_model
from fakedream.train.specs import get_algorithm
from fakedream.train.torch_models import TorchEstimator
from fakedream.train.trainer import load_dataset

SORT = {"type": "sort", "params": {"by": ["date"]}}
SPLIT = {"type": "split", "params": {"split": SPLIT_BY_PART}}
SPLIT_RANDOM = {
    "type": "split",
    "params": {"split": {"by": "random", "train": 0.8, "verify": 0.2}},
}


def _upload(client, workspace: str, name: str, text: str) -> None:
    status, payload, _ = client.upload(
        workspace, text.encode("utf-8"), name=name
    )
    assert status == 201, payload


# --------------------------------------------------------------------------
# hyper-parameter search
# --------------------------------------------------------------------------


def test_default_search_space_is_centred_on_the_default():
    knn = {item.name: item for item in build_space(get_algorithm("sklearn", "knn")).dimensions}
    assert (knn["n_neighbors"].low, knn["n_neighbors"].high) == (1.0, 20.0)

    logistic = {
        item.name: item
        for item in build_space(get_algorithm("sklearn", "logistic_regression")).dimensions
    }
    assert logistic["max_iter"].high <= 800
    assert logistic["C"].high <= 10.0

    lstm = {item.name: item for item in build_space(get_algorithm("torch", "lstm")).dimensions}
    assert lstm["epochs"].high <= 240
    assert lstm["hidden_size"].high <= 128


def test_log_loss_is_minimised():
    space = build_space(
        get_algorithm("sklearn", "knn"), {"n_neighbors": {"min": 1, "max": 5, "step": 1}}
    )
    scores = iter([3.0, 1.0, 2.0])
    run = SearchRun(
        space=space,
        strategy="random",
        budget=3,
        seed=0,
        evaluate=lambda params: (next(scores), "", ""),
        maximize=False,
    )
    trials = run.run()
    assert len(trials) == 3
    assert run.best is not None and run.best.score == 1.0

    anneal = SearchRun(
        space=space,
        strategy="annealing",
        budget=3,
        seed=1,
        evaluate=lambda params: (float(params["n_neighbors"]), "", ""),
        maximize=False,
    )
    assert anneal.run()
    assert anneal.best is not None and anneal.best.score == min(
        trial.score for trial in anneal.trials
    )


@pytest.mark.parametrize(
    "options, needle",
    [
        ({"chains": "four"}, "chains"),
        ({"reheat": 0}, "reheat"),
        ({"t0": "warm"}, "t0"),
        ({"cooling": 2.0}, "cooling"),
        ({"radius_max": 0}, "radius_max"),
        ({"tmin": -1}, "tmin"),
        ({"radius_min": 0.5, "radius_max": 0.1}, "radius_max"),
    ],
)
def test_search_options_are_validated(options: dict, needle: str):
    with pytest.raises(CommandError) as error:
        parse_options(options)
    assert needle in error.value.message


def test_valid_search_options_are_normalised():
    cleaned = parse_options(
        {
            "t0": 1,
            "tmin": 0.0,
            "cooling": 0.9,
            "chains": 2,
            "reheat": 3,
            "coupling": 0.25,
            "radius_min": 0.1,
            "radius_max": 0.5,
        }
    )
    assert cleaned == {
        "t0": 1.0,
        "tmin": 0.0,
        "cooling": 0.9,
        "chains": 2,
        "reheat": 3,
        "coupling": 0.25,
        "radius_min": 0.1,
        "radius_max": 0.5,
    }
    assert parse_options(None) == {}
    with pytest.raises(CommandError):
        parse_options([("t0", 1)])
    with pytest.raises(CommandError):
        parse_options({"nope": 1})
    assert set(STRATEGIES) >= {"perpetual-csa"}


def test_hyper_search_and_infer_return_job_context(client):
    prepare_workspace(client)
    search = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="random",
        trials=2,
        space={"n_neighbors": {"min": 1, "max": 5, "step": 2}},
    )
    assert search["job_id"]
    assert search["log_path"].endswith(".ndjson")
    assert isinstance(search["duration_ms"], int)

    client.ok("commit", workspace="demo", mode="all")
    result = client.ok("infer", workspace="demo", table="test")
    assert result["job_id"]
    assert result["log_path"].startswith("log/")
    assert isinstance(result["duration_ms"], int)


def test_search_view_reports_the_newest_job(client):
    prepare_workspace(client)
    client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="random",
        trials=5,
        seed=1,
        space={"n_neighbors": {"min": 1, "max": 9, "step": 2}},
    )
    newest = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="random",
        trials=2,
        seed=2,
        space={"n_neighbors": {"min": 1, "max": 9, "step": 2}},
    )
    status, payload, _ = client.get("/v1/workspaces/demo/search")
    assert status == 200
    assert payload["data"]["job_id"] == newest["job_id"]
    assert payload["data"]["count"] == 2


def test_commit_best_prefers_the_search_winner():
    winner = {"hash": "a", "is_best": 1, "metrics": {"verify": {"accuracy": 0.5}}}
    luckier = {"hash": "b", "is_best": 0, "metrics": {"verify": {"accuracy": 0.9}}}
    assert _better_record(winner, luckier) is True
    assert _better_record(luckier, winner) is False
    faster = {"hash": "c", "is_best": 0, "metrics": {"verify": {"accuracy": 0.95}}}
    assert _better_record(faster, luckier) is True
    assert _better_record(luckier, faster) is False


# --------------------------------------------------------------------------
# views
# --------------------------------------------------------------------------


def test_history_date_filters_cover_the_whole_end_day(client):
    client.workspace("times")
    lines = ["date,value,label,part"]
    for index in range(30):
        day = index // 2 + 1
        hour = 0 if index % 2 == 0 else 12
        part = "train" if index < 18 else ("verify" if index < 24 else "test")
        lines.append(
            f"2024-01-{day:02d} {hour:02d}:00:00,{index},"
            f"{'up' if index % 2 else 'down'},{part}"
        )
    _upload(client, "times", "times.csv", "\n".join(lines) + "\n")
    client.ok(
        "preprocess",
        workspace="times",
        source="times.csv",
        label="label",
        steps=[SORT, SPLIT],
    )

    status, payload, _ = client.get(
        "/v1/history",
        workspace="times",
        start_date="2024-01-01",
        end_date="2024-01-02",
    )
    assert status == 200, payload
    assert payload["data"]["total"] == 4

    status, payload, _ = client.get(
        "/v1/history",
        workspace="times",
        start_date="2024-01-01",
        end_date="2024-01-02T00:00:00",
    )
    assert status == 200, payload
    assert payload["data"]["total"] == 3

    status, payload, _ = client.get("/v1/history", workspace="times", start_date="nope")
    assert status == 400 and "start_date" in payload["error"]["message"]
    status, payload, _ = client.get("/v1/history", workspace="times", end_date="13/40/2024")
    assert status == 400 and "end_date" in payload["error"]["message"]


# --------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------


def _part_dataset(rows: int, train: int, verify: int) -> str:
    lines = ["date,value,label,part"]
    for index in range(rows):
        part = "train" if index < train else ("verify" if index < train + verify else "test")
        lines.append(
            f"2024-01-{index + 1:02d},{index},"
            f"{'up' if index % 2 else 'down'},{part}"
        )
    return "\n".join(lines) + "\n"


def test_window_longer_than_the_dataset_is_rejected(client):
    client.workspace("tiny")
    _upload(client, "tiny", "tiny.csv", _part_dataset(15, 5, 5))
    status, payload = client.command(
        "preprocess",
        workspace="tiny",
        source="tiny.csv",
        label="label",
        steps=[SORT, {"type": "window", "params": {"n": 16}}, SPLIT],
    )
    assert status == 422, payload
    assert payload["error"]["code"] == "kPreprocessFailed"
    assert "at least 16" in payload["error"]["message"]


def test_window_flow_rejects_a_tag_parameter(client):
    client.workspace("dst")
    _upload(client, "dst", "dst.csv", _part_dataset(12, 7, 2))
    status, payload = client.command(
        "preprocess",
        workspace="dst",
        source="dst.csv",
        label="label",
        steps=[SORT, {"type": "window", "params": {"n": 4, "tag": "label"}}, SPLIT],
    )
    assert status == 400, payload
    assert "tag" in payload["error"]["message"]


def test_apply_window_rejects_a_short_prefix():
    frame = pd.DataFrame({"a": [1.0, 2.0], "label": ["up", "down"]})
    table = table_from_frame(frame, {"a": "numeric", "label": "category"})
    with pytest.raises(CommandError) as error:
        apply_window(
            table,
            features=["a"],
            label="label",
            window=4,
            prefix=table,
        )
    assert error.value.code is ErrorCode.kPreprocessFailed
    assert "warm-up" in error.value.message


# --------------------------------------------------------------------------
# labels and encoding
# --------------------------------------------------------------------------


def test_missing_labels_are_rejected_instead_of_becoming_a_class(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "x": [float(index) for index in range(6)],
            "label": ["up", "", None, "down", "up", "down"],
        }
    )
    table = table_from_frame(frame, {"x": "numeric", "label": "category"})
    columns = assign_columns(table.names, table.kinds, label="label")
    from fakedream.layout import Layout

    layout = Layout(tmp_path / "fd")
    workspace = layout.workspace("w")
    workspace.handoff.parent.mkdir(parents=True)
    write_handoff(
        workspace.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    with pytest.raises(CommandError) as error:
        load_dataset(workspace)
    assert "without a label" in error.value.message
    assert error.value.code is ErrorCode.kTrainingFailed


def test_target_encoding_accepts_categorical_labels(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "seg": ["a", "b", "a", "b", "a", "b"],
            "label": ["up", "down", "up", "down", "up", "down"],
            "part": ["train"] * 4 + ["verify", "test"],
        }
    )
    table = table_from_frame(
        frame, {"seg": "category", "label": "category", "part": "category"}
    )
    columns = assign_columns(table.names, table.kinds, label="label")
    pipeline = Pipeline(
        job_id="t",
        seed=0,
        label="label",
        columns=columns,
        workspace=None,
        tmp_dir=tmp_path,
        timeout_seconds=60,
    )
    result = pipeline.run(
        {"input": table},
        parse_steps(
            [
                {
                    "type": "split",
                    "params": {
                        "split": {
                            "by": "column",
                            "column": "part",
                            "assign": {
                                "train": "train",
                                "verify": "verify",
                                "test": "test",
                            },
                        }
                    },
                },
                {"type": "encode", "params": {"columns": ["seg"], "method": "target"}},
            ]
        ),
    )
    encoded = result.frames["train"].frame["seg"]
    assert not encoded.isna().any()
    # smoothing keeps the values strict probabilities, but the order is preserved:
    # "a" always wins, so it must encode above "b"
    assert encoded.between(0.0, 1.0).all()
    assert encoded.iloc[0] > encoded.iloc[1]

    categorical = table_from_frame(
        pd.DataFrame({"g": ["a", "a", "b", "b"], "label": ["up", "down", "down", "up"]}),
        {"g": "category", "label": "category"},
    )
    encoded, _ = apply_builtin(
        "encode",
        categorical,
        {"columns": ["g"], "method": "target", "smoothing": 0.0},
        label="label",
    )
    assert encoded.frame["g"].between(0.0, 1.0).all()
    assert encoded.frame["g"].iloc[0] == encoded.frame["g"].iloc[1]

    numeric = table_from_frame(
        pd.DataFrame({"g": ["a", "a", "b"], "label": [1.0, 0.0, None]}),
        {"g": "category", "label": "numeric"},
    )
    numeric_encoded, _ = apply_builtin(
        "encode",
        numeric,
        {"columns": ["g"], "method": "target", "smoothing": 0.0},
        label="label",
    )
    assert 0.0 <= numeric_encoded.frame["g"].iloc[0] <= 1.0

    empty = table_from_frame(
        pd.DataFrame({"g": ["a", "b"], "label": [None, None]}),
        {"g": "category", "label": "category"},
    )
    empty_encoded, _ = apply_builtin(
        "encode",
        empty,
        {"columns": ["g"], "method": "target", "smoothing": 0.0},
        label="label",
    )
    assert list(empty_encoded.frame["g"]) == [0.0, 0.0]


def test_script_fit_on_split_records_the_train_state(tmp_path: Path):
    script = (
        "def run(ctx, df):\n"
        "    if 'mean' not in ctx.state:\n"
        "        ctx.state['mean'] = float(df['close'].mean())\n"
        "    produced = df.copy()\n"
        "    produced['centered'] = df['close'] - ctx.state['mean']\n"
        "    return produced\n"
    )
    train = table_from_frame(
        pd.DataFrame({"close": [1.0, 2.0, 3.0]}), {"close": "numeric"}
    )
    verify = table_from_frame(
        pd.DataFrame({"close": [10.0, 11.0, 12.0]}), {"close": "numeric"}
    )
    pipeline = Pipeline(
        job_id="t",
        seed=0,
        label=None,
        columns=[],
        workspace=None,
        tmp_dir=tmp_path,
        timeout_seconds=60,
    )
    result = pipeline.run(
        {"train": train, "verify": verify},
        [
            StepSpec(
                index=0,
                type="python",
                name="centered",
                params={},
                fit_on="split",
                source=script,
                source_name="inline.py",
            )
        ],
    )
    # each split is transformed with its own mean ...
    assert result.frames["verify"].frame["centered"].mean() == pytest.approx(0.0)
    # ... while the recorded state is the training one, so inference replays train
    assert result.specs[0].state == {"mean": 2.0}

def test_datetime_split_keys_match_the_dates_people_type():
    frame = pd.DataFrame(
        {
            "day": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-02 00:00:00",
                    "2024-01-02 12:00:00",
                    "2024-01-03 00:00:00",
                ]
            ),
            "v": [1.0, 2.0, 3.0, 4.0],
        }
    )
    table = table_from_frame(frame, {"day": "datetime", "v": "numeric"})
    result = split_table(
        table,
        {
            "by": "column",
            "column": "day",
            "assign": {
                "2024-01-01": "train",
                "2024-01-02": "verify",
                "2024-01-02T12:00:00": "test",
                "2024-01-03": "train",
            },
        },
    )
    assert result.counts == {"train": 2, "verify": 1, "test": 1}
    assert _value_key(pd.Timestamp("2024-01-01")) == "2024-01-01"
    assert _value_key(pd.Timestamp("2024-01-01 09:30:00")) == "2024-01-01T09:30:00"


def test_handoff_survives_quoted_column_names(tmp_path: Path):
    frame = pd.DataFrame({'a"b': [1.0, 2.0], "label": ["up", "down"]})
    table = table_from_frame(frame, {'a"b': "numeric", "label": "category"})
    columns = assign_columns(table.names, table.kinds, label="label")
    path = tmp_path / "quoted.sqlite"
    write_handoff(
        path,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    restored = read_split(path, "train")
    assert restored.names == ['a"b', "label"]
    assert read_meta(path)["label"] == "label"


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------


def test_window_matrix_explains_a_missing_label_column():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    table = table_from_frame(frame, {"a": "numeric"})
    with pytest.raises(CommandError) as error:
        infer_runner.window_matrix(
            table,
            window=3,
            label_column="label",
            label_values=None,
            with_label_history=True,
        )
    assert "no 'label' column" in error.value.message

    with_label = table_from_frame(
        pd.DataFrame({"a": [1.0, 2.0, 3.0], "label": ["up", "down", "up"]}),
        {"a": "numeric", "label": "category"},
    )
    matrix = infer_runner.window_matrix(
        with_label,
        window=3,
        label_column="label",
        label_values=None,
        with_label_history=True,
    )
    assert list(matrix["label_w1"]) == ["up", "up", "down"]


def test_windowed_inference_works_without_a_label_column(client):
    prepare_workspace(client, window=3, bootstrap="train")
    trained = client.ok("train", workspace="demo", library="sklearn", algorithm="logistic_regression")
    client.ok(
        "commit",
        workspace="demo",
        mode="hashes",
        model_hashes=[trained["models"][0]["hash"]],
    )

    rows = "\n".join(
        f"2024-03-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index}"
        for index in range(6)
    )
    payload = ("date,symbol,open,close,volume\n" + rows + "\n").encode()
    status, uploaded, _ = client.upload("demo", payload, target="infer/data", name="nolanel.csv")
    assert status == 201, uploaded
    guess = client.ok("infer", workspace="demo", input_file=uploaded["data"]["path"], teacher_forcing=False)
    assert guess["row_count"] == 4
    fallback = client.ok("infer", workspace="demo", input_file=uploaded["data"]["path"], teacher_forcing=True)
    assert fallback["row_count"] == 4
    status, page, _ = client.get(f"/v1/workspaces/demo/inferences/{fallback['result_hash']}")
    assert {row["model_prediction"] for row in page["data"]["rows"]} <= {"up", "down"}


def test_connection_resets_do_not_escape_the_handler(monkeypatch):
    from http.server import BaseHTTPRequestHandler

    handler = object.__new__(_Handler)
    handler.close_connection = False

    def reset(self):
        raise ConnectionResetError("client went away")

    monkeypatch.setattr(BaseHTTPRequestHandler, "handle_one_request", reset)
    _Handler.handle_one_request(handler)
    assert handler.close_connection is True




def test_torch_model_falls_back_to_cpu_when_cuda_is_gone(tmp_path: Path, monkeypatch):
    features = np.random.RandomState(0).rand(12, 1).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    estimator = TorchEstimator(
        "lstm",
        {"epochs": 1, "hidden_size": 4},
        seed=0,
        threads=1,
        window=1,
        device="cpu",
    )
    estimator.fit(features, labels)
    kind, payload = estimator.export()
    envelope = ModelEnvelope(
        library="torch",
        algorithm="lstm",
        params={"epochs": 1, "hidden_size": 4},
        columns=[],
        labels=["down", "up"],
        feature_names=["x"],
        payload_kind=kind,
        payload=payload,
        extra={"device": "cuda", "threads": 1, "seed": 0},
    )
    path = tmp_path / "torch.model"
    digest, _ = write_model(path, envelope)
    handle = infer_runner.ModelHandle(digest, {}, read_envelope(path), [])

    import torch

    infer_runner._CACHE.clear()
    for index in range(infer_runner._CACHE_LIMIT):
        infer_runner._CACHE[f"cached-{index}"] = object()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    restored = infer_runner.runtime_model(handle)
    assert restored.device == "cpu"
    # the cache stays bounded and now holds the freshly loaded model
    assert len(infer_runner._CACHE) == infer_runner._CACHE_LIMIT
    assert digest in infer_runner._CACHE


def test_lightgbm_fit_failures_are_wrapped():
    estimator = LightGBMEstimator(
        "gbdt", {"n_estimators": 2, "num_leaves": -5}, seed=0, threads=1
    )
    features = np.random.RandomState(0).rand(10, 2)
    labels = (features[:, 0] > 0.5).astype(int)
    with pytest.raises(CommandError) as error:
        estimator.fit(features, labels)
    assert error.value.code is ErrorCode.kTrainingFailed
    assert "lightgbm" in error.value.message


# --------------------------------------------------------------------------
# third review round: CSV shape, names, script step naming, weights and filters
# --------------------------------------------------------------------------


def test_inline_script_source_keeps_its_display_name():
    inline = parse_steps(
        [
            {
                "type": "python",
                "source": "def run(ctx, df):\n    return df\n",
                "source_name": "centered.py",
            },
            SPLIT_RANDOM,
        ]
    )[0]
    assert inline.source_name == "centered.py"
    assert inline.source.startswith("def run")

    # A bare source_name still points at a stored script, and naming both a
    # stored script and inline code stays an error.
    stored = parse_steps(
        [{"type": "python", "source_name": "step.py"}, SPLIT_RANDOM]
    )[0]
    assert stored.source_name == "step.py" and stored.source == ""
    with pytest.raises(CommandError):
        parse_steps([{"type": "python", "source": "x", "script": "y.py"}])


@pytest.mark.parametrize("raw", ["nan", "inf", float("nan"), float("inf"), 10**400])
def test_non_finite_weights_are_rejected(raw):
    # A nan weight compares false against every score, so that model would never
    # win; an inf weight would always win.
    with pytest.raises(CommandError) as error:
        infer_runner._weight_number(raw)
    assert "finite" in error.value.message


def test_commit_filter_rejects_an_unknown_metric():
    from fakedream.commands.handlers import _matches

    record = {"metrics": {"test": {"accuracy": 0.9}}}
    assert _matches(record, "test.accuracy > 0.5") is True
    with pytest.raises(CommandError) as error:
        _matches(record, "test.accuraci > 0.5")
    assert "unknown metric" in error.value.message
    assert "accuracy" in (error.value.detail or "")


def test_null_arguments_fall_back_to_their_defaults():
    from fakedream.commands.handlers import SPECS
    from fakedream.spec import coerce_document

    spec = next(candidate for candidate in SPECS if candidate.name == "preprocess")
    values, warnings = coerce_document(
        spec.options,
        {"seed": None, "delimiter": None, "max_rows": None},
        context="preprocess",
        strict=False,
    )
    assert warnings == []
    assert values["seed"] == 0 and values["max_rows"] == 0
    # A null delimiter means "infer it from the extension", not the string "None".
    assert "delimiter" not in values


# --------------------------------------------------------------------------
# third review round: a damaged file must not take the workspace down
# --------------------------------------------------------------------------


def test_a_corrupt_workspace_file_does_not_hide_the_list(service):
    client, _setup, _config, layout = service
    client.workspace("good")
    client.workspace("broken")
    metadata = layout.root / "workspaces" / "broken" / "meta" / "workspace.json"
    metadata.write_text("{not json", encoding="utf-8")

    status, payload, _ = client.get("/v1/workspaces")
    assert status == 200
    rows = {row["name"]: row for row in payload["data"]["workspaces"]}
    assert {"good", "broken"} <= set(rows)
    assert rows["broken"]["has_metadata"] is False

    # Reading the workspace rebuilds the document instead of failing forever.
    status, payload, _ = client.get("/v1/workspaces/broken")
    assert status == 200
    assert payload["data"]["has_metadata"] is True
    assert json.loads(metadata.read_text(encoding="utf-8"))["name"] == "broken"


def test_corrupt_settings_read_as_empty_and_can_be_saved_again(service):
    client, _setup, _config, layout = service
    name = client.workspace("settings-broken")
    target = layout.root / "workspaces" / name / "meta" / "settings.json"
    target.write_text('{"half":', encoding="utf-8")

    data = client.ok("settings", workspace=name, action="get")
    assert data["settings"] == {}
    assert data["exists"] is False
    assert "unreadable" in data["text"]

    saved = client.ok("settings", workspace=name, action="set", document={"a": 1})
    assert saved["settings"] == {"a": 1}


def test_a_corrupt_database_keeps_the_database_error_code(service):
    client, _setup, _config, layout = service
    name = client.workspace("db-broken")
    (layout.root / "workspaces" / name / "meta" / "fakedream.db").write_bytes(b"garbage")

    status, payload, _ = client.get(f"/v1/workspaces/{name}/models")
    # kDatabaseError is a 500 by contract, but it must not degrade to kInternal.
    assert status == 500
    assert payload["error"]["code"] == "kDatabaseError"
    assert "not usable" in payload["error"]["message"]


def test_stale_split_artifacts_are_removed_and_never_reused(service):
    client, _setup, _config, layout = service
    name = client.workspace("split-broken")
    upload_dataset(client, name)
    client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[SORT, SPLIT],
    )
    preprocessed = layout.root / "workspaces" / name / "preprocessed"
    stale_state = preprocessed / "split.json"
    stale_staged = preprocessed / "staged.sqlite"
    stale_state.write_text("{not json", encoding="utf-8")
    stale_staged.write_bytes(b"not a database")

    # A new run starts from the upload, never from the damaged stage: it succeeds
    # and removes both old artefacts.
    client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[SORT, SPLIT],
    )
    assert not stale_state.exists()
    assert not stale_staged.exists()


def test_an_oversized_body_closes_the_connection():
    # The body is never read, so the next bytes on the socket would be parsed as
    # a request line; the connection must be declared closed instead.
    handler = object.__new__(_Handler)
    handler.close_connection = False
    handler.path = "/v1/command"
    handler.headers = {"Content-Length": str(MAX_JSON_BODY + 1)}

    with pytest.raises(CommandError) as error:
        _Handler._read_body(handler)
    assert error.value.code is ErrorCode.kResourceLimitExceeded
    assert handler.close_connection is True


def test_a_timed_out_body_closes_without_answering(monkeypatch):
    handler = object.__new__(_Handler)
    handler.close_connection = False
    handler.path = "/v1/command"
    handler.headers = {}

    def timing_out(self):
        # What ``rfile`` raises once the socket timeout fires.
        raise OSError("cannot read from timed out object")

    monkeypatch.setattr(_Handler, "_read_body", timing_out)
    _Handler._dispatch(handler, "POST")
    assert handler.close_connection is True


def test_a_deeply_nested_body_is_a_parse_error():
    # ``json`` recurses per nesting level: a body deep enough raises
    # RecursionError, which used to escape as a 500 instead of a parse error.
    request = Request(
        method="POST",
        path="/v1/command",
        query={},
        headers={},
        body=("[" * 3000 + "]" * 3000).encode("utf-8"),
    )
    with pytest.raises(CommandError) as error:
        request.json()
    assert error.value.code is ErrorCode.kParseError


def test_an_over_long_digit_suffix_is_not_a_window_position():
    # A renamed column can end in more than CPython's 4300-digit int(str) limit;
    # parsing it as a window position used to raise a bare ValueError (a 500).
    suffix = "date_" + "9" * 5000
    frame = pd.DataFrame({suffix: [1.0, 2.0]})
    table = table_from_frame(frame, {suffix: "numeric"})
    assert _windowed_column(table, "date") == "date"
    assert infer_runner._window_parts(suffix) == (suffix, -1)
    assert infer_runner._window_parts("close_3") == ("close", 3)
