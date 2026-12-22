"""The last branches: malformed inputs, defensive paths and rare library states."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.commands.handlers import cmd_workspace
from fakedream.config import load_config
from fakedream.core import WorkspaceService
from fakedream.data.columns import ColumnSpec, assign_columns
from fakedream.data.handoff import write_handoff
from fakedream.data.split import split_table
from fakedream.data.table import Table, read_csv_table, read_sqlite_meta
from fakedream.errors import CommandError, ErrorCode
from fakedream.events import EventHub
from fakedream.infer import runner as infer_runner
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging
from fakedream.preprocess import pipeline as pipeline_module
from fakedream.preprocess.pipeline import Pipeline, parse_steps
from fakedream.search import runner as search_runner
from fakedream.train import metrics as metrics_module
from fakedream.train import trainer as trainer_module
from fakedream.train.envelope import read_envelope
from fakedream.train.trainer import load_dataset, train_one
from conftest import SPLIT_BY_PART, prepare_workspace


def _service(tmp_path: Path) -> tuple[WorkspaceService, object]:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    service = WorkspaceService(layout, config, EventHub())
    return service, service.create("demo", "d")


def test_split_empty_part_and_columns_roles():
    table = Table(
        ["part"],
        {"part": "category"},
        pd.DataFrame({"part": ["a", "b"]}),
        [],
    )
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "column", "column": "part", "assign": {"a": "train", "b": "verify", "c": "test"}},
        )

    table = Table(
        ["a", "b", "c"],
        {"a": "numeric", "b": "category", "c": "text"},
        pd.DataFrame({"a": [1.0], "b": ["x"], "c": ["y"]}),
        [],
    )
    columns = assign_columns(table.names, table.kinds, ignored=["c"])
    assert columns[2].role == "ignored"


def test_table_io_errors(tmp_path: Path):
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(CommandError):
        read_csv_table(binary)

    meta = tmp_path / "meta.sqlite"
    connection = sqlite3.connect(meta)
    connection.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    connection.execute("INSERT INTO meta VALUES ('raw', 'not-json')")
    connection.commit()
    connection.close()
    assert read_sqlite_meta(meta)["raw"] == "not-json"

    broken = tmp_path / "broken.sqlite"
    broken.write_text("x", encoding="utf-8")
    real_connect = sqlite3.connect

    class Failing:
        def __init__(self) -> None:
            self.description = [("a",)]

        def execute(self, *args, **kwargs):
            raise sqlite3.Error("boom")

        def close(self) -> None:
            return None

    import fakedream.data.table as table_module

    original = table_module.sqlite_table_names
    table_module.sqlite_table_names = lambda path: ["t"]
    table_module.sqlite3.connect = lambda *args, **kwargs: Failing()
    try:
        from fakedream.data.table import read_sqlite_table

        with pytest.raises(CommandError):
            read_sqlite_table(broken, table="t")
    finally:
        table_module.sqlite3.connect = real_connect
        table_module.sqlite_table_names = original


def test_load_dataset_errors(tmp_path: Path):
    service, paths = _service(tmp_path)
    table = Table(["x"], {"x": "numeric"}, pd.DataFrame({"x": [1.0, 2.0]}), [])
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "columns": [{"ordinal": 0, "name": "x", "role": "feature", "kind": "numeric"}]},
    )
    with pytest.raises(CommandError):
        load_dataset(paths)

    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {
            "window": 1,
            "label": "y",
            "columns": [
                {"ordinal": 0, "name": "x", "role": "feature", "kind": "numeric"},
                {"ordinal": 1, "name": "y", "role": "label", "kind": "category"},
            ],
        },
    )
    with pytest.raises(CommandError):
        load_dataset(paths)

    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {
            "window": 1,
            "label": "x",
            "columns": [
                {"ordinal": 0, "name": "x", "role": "id", "kind": "numeric"},
                {"ordinal": 1, "name": "y", "role": "ignored", "kind": "text"},
            ],
        },
    )
    with pytest.raises(CommandError):
        load_dataset(paths)


def test_probability_and_metrics_edge_cases():
    from fakedream.train.trainer import _probability_matrix

    assert _probability_matrix((np.array([0.5]), [0, 1]), [0, 1], 2) is None

    three_class = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])
    assert metrics_module._roc_auc(np.array([0, 1]), three_class, [0, 1, 2]) is None

    negative = np.array([[-0.5, 1.5], [0.5, 0.5]])
    assert metrics_module._log_loss(np.array([0, 1]), negative, [0, 1]) is None
    single_class = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert metrics_module._roc_auc(np.array([0, 0]), single_class, [0, 1]) is None


def test_envelope_rejects_bad_format(tmp_path: Path):
    path = tmp_path / "m.model"
    document = {
        "format": "other",
        "host": "python",
        "library": "sklearn",
        "algorithm": "knn",
        "params": {},
        "columns": [],
        "labels": [],
        "features": [],
        "window": 1,
        "engine": {"name": "fakedream", "version": "2.1.0", "runtime": "python"},
        "payload": {"kind": "sklearn", "encoding": "base64", "sha256": "0" * 64},
        "payload_bytes": "",
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError):
        read_envelope(path)
    document["format"] = "fakedream-model/1"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError) as caught:
        read_envelope(path)
    assert "not migrated" in (caught.value.detail or "")
    document["format"] = "fakedream-model/2"
    document["payload"]["kind"] = "nope"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError):
        read_envelope(path)


def test_pipeline_python_partial_frames(tmp_path: Path):
    service, paths = _service(tmp_path)
    table = Table(
        ["close", "label"],
        {"close": "numeric", "label": "category"},
        pd.DataFrame({"close": [1.0, 2.0], "label": ["a", "b"]}),
        [],
    )
    base = assign_columns(table.names, table.kinds, label="label")
    pipeline = Pipeline(
        job_id="j",
        seed=0,
        label="label",
        columns=base,
        workspace=paths,
        tmp_dir=tmp_path / "tmp",
        timeout_seconds=60,
    )
    specs = parse_steps(
        [
            {
                "type": "split",
                "params": {"split": {"by": "random", "train": 0.5, "verify": 0.5}},
            },
            {
                "type": "python",
                "source": "def run(ctx, df):\n    return df.drop(columns=['close'])\n",
            },
        ]
    )
    result = pipeline.run({"input": table}, specs)
    assert result.reports[0]["notes"]
    assert set(result.frames) == {"train", "verify"}


def test_replay_without_steps_returns_the_input_table(tmp_path: Path) -> None:
    table = Table(["x"], {"x": "numeric"}, pd.DataFrame({"x": [1.0]}), [])
    assert (
        pipeline_module.replay_steps(
            table,
            [],
            workspace=None,
            tmp_dir=tmp_path,
            timeout_seconds=5,
            seed=0,
            label=None,
            columns=[],
        )
        is table
    )


def test_replay_rejects_an_unknown_builtin(tmp_path: Path) -> None:
    table = Table(["x"], {"x": "numeric"}, pd.DataFrame({"x": [1.0]}), [])
    with pytest.raises(CommandError) as caught:
        pipeline_module.replay_steps(
            table,
            [{"type": "builtin", "name": "nope", "params": {}}],
            workspace=None,
            tmp_dir=tmp_path,
            timeout_seconds=5,
            seed=0,
            label=None,
            columns=[],
        )
    assert caught.value.code is ErrorCode.kInvalidArgument


def test_resolve_script_source_is_a_noop_without_code() -> None:
    spec = pipeline_module.StepSpec(index=0, type="python", name="empty", params={})
    pipeline_module.resolve_script_source(spec, None)
    assert spec.source == ""
    assert spec.source_name == ""


def test_search_runner_generic_failure(monkeypatch):
    class Dummy:
        meta = {"source_job": "j"}

    monkeypatch.setattr(trainer_module, "load_dataset", lambda paths: Dummy())
    monkeypatch.setattr(trainer_module, "prepare", lambda dataset: None)
    monkeypatch.setattr(
        trainer_module,
        "train_one",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("kaput")),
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
            trials=1,
            metric="accuracy",
            seed=0,
            threads=1,
            device="cpu",
        )


def test_torch_cuda_guard_and_early_stopping(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from fakedream.train.torch_models import resolve_device

    with pytest.raises(CommandError):
        resolve_device("cuda")
    assert resolve_device("auto") == "cpu"

    rng = np.random.RandomState(0)
    features = rng.rand(20, 3).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    from fakedream.train.torch_models import TorchEstimator

    estimator = TorchEstimator(
        "lstm",
        {"epochs": 8, "hidden_size": 4, "patience": 1, "batch_size": 4},
        seed=0,
        threads=1,
        device="cpu",
    )
    estimator.fit(features, labels)
    assert estimator.predict(features).shape[0] == 20


def test_torch_reaches_the_cuda_branches_when_a_device_is_reported(monkeypatch):
    import torch

    from fakedream.train.torch_models import TorchEstimator, resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    assert resolve_device("cuda") == "cuda"

    rng = np.random.RandomState(1)
    features = rng.rand(20, 3).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    estimator = TorchEstimator(
        "lstm",
        {"epochs": 1, "hidden_size": 4, "patience": 1, "batch_size": 4},
        seed=0,
        threads=1,
        device="cpu",
    )
    estimator.fit(features, labels)
    assert estimator.predict(features).shape[0] == 20


def test_config_override_none(tmp_path: Path):
    config = load_config(data_root=tmp_path, env={}, overrides={"server.port": None})
    assert config["server.port"] == 8899


def test_core_tmp_file_ignored(tmp_path: Path):
    service, paths = _service(tmp_path)
    (paths.root / ".tmp-escaping").write_text("x", encoding="utf-8")
    (paths.sub("data") / ".tmp-partial").write_text("x", encoding="utf-8")
    inventory = service.inventory("demo")
    assert inventory["blocking_files"] == 0


def test_infer_runtime_models(tmp_path: Path):
    service, paths = _service(tmp_path)
    frame = pd.DataFrame(
        {
            "close": np.linspace(1, 20, 30),
            "volume": np.arange(30, dtype=float),
            "label": ["up" if index % 2 else "down" for index in range(30)],
        }
    )
    table = Table(list(frame.columns), {"close": "numeric", "volume": "numeric", "label": "category"}, frame, [])
    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = load_dataset(paths)
    database = service.database(paths)
    for library, algorithm, params in (
        ("lightgbm", "gbdt", {"n_estimators": 3}),
        ("xgboost", "gbdt", {"n_estimators": 3}),
        ("torch", "lstm", {"epochs": 1, "hidden_size": 4, "device": "cpu"}),
    ):
        outcome = train_one(
            dataset,
            library=library,
            algorithm=algorithm,
            params=params,
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )
        from fakedream.train.trainer import persist

        persist(database, paths, outcome, job_id="j", applied_job="p", is_best=False)
        database.commit_models([outcome.digest], "now")
    handles = infer_runner.load_models(paths, database, None)
    for handle in handles:
        runtime = infer_runner.runtime_model(handle)
        predictions = infer_runner.predict_with_model(
            handle, table, window=1, teacher_forcing=True, label_values=None
        )
        assert runtime is not None
        assert len(predictions) == table.row_count


def test_handler_remaining_branches(client):
    client.workspace("demo")
    status, payload = client.command(
        "preprocess",
        workspace="demo",
        action="plan",
        steps=[{"type": "sort", "params": {"by": ["x"]}}],
    )
    assert status == 400

    status, payload = client.command(
        "train",
        workspace="demo",
        algorithms=[{"library": "sklearn", "algorithm": "knn", "params": []}],
    )
    assert status == 400

    from conftest import upload_dataset

    upload_dataset(client, "demo")
    client.ok(
        "preprocess",
        workspace="demo",
        source="prices.csv",
        label="next_day_up",
        steps=[
            {"type": "sort", "params": {"by": ["date"]}},
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    status, payload = client.command("train", workspace="demo", library="sklearn", algorithm="knn", params=None)
    assert status == 200

    status, payload = client.command("commit", workspace="ghost")
    assert status == 404

    client.workspace("fresh")
    status, payload = client.command("commit", workspace="fresh")
    assert status == 400

    status, payload = client.command(
        "commit",
        workspace="demo",
        mode="filter",
        filter_expression="accuracy > 1e",
    )
    assert status == 400

    status, payload = client.command(
        "infer", workspace="demo", table="train", voting_strategy="nope"
    )
    assert status == 400


def test_infer_input_guards_and_voting(tmp_path: Path):
    service, paths = _service(tmp_path)
    inside_meta = paths.root / "meta" / "outside.csv"
    inside_meta.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(CommandError) as error:
        infer_runner.resolve_input(paths, input_file=str(inside_meta), table=None)
    assert "data/" in error.value.message

    missing = paths.sub("data") / "absent.csv"
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=str(missing), table=None)

    with pytest.raises(CommandError) as error:
        infer_runner.run(
            paths=paths,
            database=service.database(paths),
            table="train",
            voting_strategy="nope",
        )
    assert "voting strategy" in error.value.message


def test_predict_missing_feature_message(tmp_path: Path):
    service, paths = _service(tmp_path)
    frame = pd.DataFrame({"a": [1.0, 2.0], "label": ["up", "down"]})
    table = Table(["a", "label"], {"a": "numeric", "label": "category"}, frame, [])
    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = load_dataset(paths)
    outcome = train_one(
        dataset,
        library="sklearn",
        algorithm="logistic_regression",
        params={},
        seed=0,
        threads=1,
        device="cpu",
        paths=paths,
    )
    from fakedream.train.trainer import persist

    persist(service.database(paths), paths, outcome, job_id="j", applied_job="p", is_best=False)
    service.database(paths).commit_models([outcome.digest], "now")
    handles = infer_runner.load_models(paths, service.database(paths), [outcome.digest])
    stripped = Table(["label"], {"label": "category"}, pd.DataFrame({"label": ["up", "down"]}), [])
    with pytest.raises(CommandError) as error:
        infer_runner.predict_with_model(
            handles[0], stripped, window=1, teacher_forcing=True, label_values=None
        )
    assert "missing feature" in error.value.message


def test_adapter_predict_proba_absent():
    class Bare:
        def predict(self, matrix):
            return np.zeros(len(matrix), dtype=int)

    estimator = __import__("fakedream.train.adapters", fromlist=["SklearnEstimator"]).SklearnEstimator(
        "knn", {}, seed=0, threads=1
    )
    estimator._model = Bare()
    assert estimator.predict_proba(np.zeros((2, 1))) is None
    assert estimator.algorithm == "knn"


def test_xgboost_fit_failure():
    from fakedream.train.adapters import XGBoostEstimator

    features = np.random.RandomState(0).rand(10, 2)
    labels = (features[:, 0] > 0.5).astype(int)
    estimator = XGBoostEstimator("gbdt", {"n_estimators": 2, "max_depth": -5}, seed=0, threads=1)
    with pytest.raises(CommandError):
        estimator.fit(features, labels)


def test_xlstm_head_adjustment():
    from fakedream.train.torch_models import TorchEstimator

    rng = np.random.RandomState(0)
    features = rng.rand(12, 2).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    estimator = TorchEstimator(
        "xlstm",
        {"epochs": 1, "hidden_size": 6, "heads": 4, "num_layers": 1},
        seed=0,
        threads=1,
        device="cpu",
    )
    estimator.fit(features, labels)
    assert estimator._model.blocks[0].heads == 3


def test_number_param_value_error():
    with pytest.raises(CommandError):
        from fakedream.spec import ParamSpec

        ParamSpec("a", "number").coerce("abc")














def test_commit_before_training(client):
    prepare_workspace(client)
    status, payload = client.command("commit", workspace="demo")
    assert status == 400
    assert "no models" in payload["error"]["message"]


def test_roc_auc_multiclass_error():
    truth = np.array([0, 1, 2])
    proba = np.array([[np.nan, 0.5, 0.5], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    assert metrics_module._roc_auc(truth, proba, [0, 1, 2]) is None


def test_command_spec_bind_none():
    from fakedream.commands.spec import CommandSpec

    spec = CommandSpec(name="x", summary="y")
    values, warnings = spec.bind(None)
    assert values == {} and warnings == []








def test_number_param_rejects_boolean():
    from fakedream.spec import ParamSpec

    with pytest.raises(CommandError):
        ParamSpec("a", "number").coerce(True)




def test_infer_label_fallback_without_extra(tmp_path: Path):
    service, paths = _service(tmp_path)
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "label": ["up", "down", "up", "down"]})
    table = Table(["a", "label"], {"a": "numeric", "label": "category"}, frame, [])
    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = load_dataset(paths)
    outcome = train_one(
        dataset,
        library="sklearn",
        algorithm="logistic_regression",
        params={},
        seed=0,
        threads=1,
        device="cpu",
        paths=paths,
    )
    from fakedream.train.trainer import persist

    persist(service.database(paths), paths, outcome, job_id="j", applied_job="p", is_best=False)
    service.database(paths).commit_models([outcome.digest], "now")
    handle = infer_runner.load_models(paths, service.database(paths), [outcome.digest])[0]
    handle.envelope.extra.pop("label", None)
    predictions = infer_runner.predict_with_model(
        handle, table, window=1, teacher_forcing=True, label_values=None
    )
    assert len(predictions) == 4


def test_torch_layout_mismatch():
    from fakedream.train.torch_models import TorchEstimator

    estimator = TorchEstimator(
        "lstm",
        {"epochs": 1, "hidden_size": 4},
        seed=0,
        threads=1,
        window=1,
        device="cpu",
        layout=[(0, 0)],
        channels=1,
    )
    features = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(CommandError):
        estimator.fit(features, np.zeros(4, dtype=int))




