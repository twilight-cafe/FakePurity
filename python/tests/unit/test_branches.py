"""Targeted tests for the remaining branches: edge handling, not new features."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream import cli
from fakedream.commands.handlers import AppContext, _current_columns
from fakedream.config import load_config
from fakedream.core import WorkspaceService, job_scope
from fakedream.data.columns import ColumnSpec, assign_columns
from fakedream.data.handoff import write_handoff
from fakedream.data.table import Table, read_table
from fakedream.errors import CommandError
from fakedream.events import EventHub
from fakedream.http import routes as routes_module
from fakedream.http.routes import build_router
from fakedream.http.server import Request, Response
from fakedream.infer import runner as infer_runner
from fakedream.layout import Layout, WorkspacePaths
from fakedream.logsetup import configure_logging
from fakedream.preprocess import builtin as builtin_module
from fakedream.preprocess import datefeatures
from fakedream.preprocess.builtin import BUILTIN_STEPS, Step, StepContext, get_step, table_from_frame
from fakedream.preprocess.pipeline import Pipeline, apply_columns, parse_steps, replay_steps
from fakedream.search.space import Dimension, Space, build_space
from fakedream.search.strategies import SearchRun, Trial, grid_search, random_search
from fakedream.train import trainer as trainer_module
from fakedream.train.specs import AlgorithmSpec, get_algorithm
from fakedream.train.trainer import Dataset, train_one, load_dataset, persist


def _service(tmp_path: Path) -> tuple[WorkspaceService, WorkspacePaths]:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    service = WorkspaceService(layout, config, EventHub())
    return service, service.create("demo", "d")


def _frame_table(rows: int = 12, with_label: bool = True) -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=rows, freq="D"),
            "flag": [True, False] * (rows // 2),
            "close": [100.0 + index for index in range(rows)],
            "symbol": ["A" if index % 2 else "B" for index in range(rows)],
        }
    )
    if with_label:
        frame["label"] = ["up" if index % 2 else "down" for index in range(rows)]
    kinds = {
        "date": "datetime",
        "flag": "boolean",
        "close": "numeric",
        "symbol": "category",
    }
    if with_label:
        kinds["label"] = "category"
    return table_from_frame(frame, kinds)


def _apply(name: str, table: Table, params=None, label="label"):
    step = get_step(name)
    from fakedream.spec import coerce_document

    values, _ = coerce_document(step.params, params or {}, context=name, strict=True)
    messages: list[str] = []
    ctx = StepContext(
        job_id="t",
        params=values,
        seed=0,
        label=label,
        columns=[],
        logger=messages.append,
    )
    state = step.fit(ctx, table) if step.fittable else {}
    out = step.transform(ctx, table, state)
    return out, state, messages


def test_step_base_and_logging():
    base = Step()
    table = _frame_table()
    assert base.fit(StepContext("j", {}, 0, None, []), table) == {}
    with pytest.raises(NotImplementedError):
        base.transform(StepContext("j", {}, 0, None, []), table, {})
    out, _, messages = _apply("cast", table, {"mapping": {"close": "boolean"}})
    assert out.table.kinds["close"] == "boolean"
    out, _, _ = _apply("scale", table, {"columns": ["close"]})
    assert messages == []


def test_fill_missing_and_encoder_guards():
    table = _frame_table()
    out, _, _ = _apply("fill_missing", table, {"columns": ["close"], "method": "mean"})
    assert out.table.row_count == table.row_count
    out, _, _ = _apply("fill_missing", table, {})
    assert out.table.row_count == table.row_count

    flipped = _frame_table()
    flipped.frame["note"] = [None] * 12
    flipped.names.append("note")
    flipped.kinds["note"] = "text"
    out, _, _ = _apply("fill_missing", flipped, {"columns": ["note"], "method": "constant", "value": "x"})
    assert out.table.frame["note"].iloc[0] == "x"

    frame = pd.DataFrame({"close": [1.0, 2.0], "label": ["a", "b"]})
    table = Table(list(frame.columns), {"close": "numeric", "label": "category"}, frame, [])
    out, _, _ = _apply("scale", table, {"columns": ["close"]}, label="label")
    assert out.table.row_count == 2

    grown = Table(
        ["close", "label"],
        {"close": "numeric", "label": "category"},
        pd.DataFrame({"close": [1.0], "label": ["a"]}),
        [],
    )
    state = {"columns": {"absent": {"center": 0.0, "scale": 1.0}}, "method": "standard", "bounds": {}}
    step = get_step("scale")
    ctx = StepContext("j", {"columns": ["close"], "method": "standard"}, 0, "label", [])
    outcome = step.transform(ctx, grown, state)
    assert outcome.table.row_count == 1

    clip_state = {"bounds": {"absent": {"lower": 0.0, "upper": 1.0}}, "method": "iqr"}
    clip = get_step("clip_outliers")
    clip_ctx = StepContext("j", {"columns": ["close"], "method": "iqr", "factor": 1.5}, 0, "label", [])
    assert clip.transform(clip_ctx, grown, clip_state).table.row_count == 1

    encode_state = {"method": "onehot", "columns": {"absent": {"categories": [], "prior": 0.0}}}
    encode = get_step("encode")
    encode_ctx = StepContext(
        "j",
        {"columns": ["close"], "method": "onehot", "max_categories": 5, "smoothing": 1.0, "drop_first": False},
        0,
        "label",
        [],
    )
    assert encode.transform(encode_ctx, grown, encode_state).table.row_count == 1


def test_encode_guess_label_and_missing():
    table = _frame_table()
    step = get_step("encode")
    ctx = StepContext(
        "j",
        {"columns": ["symbol"], "method": "target", "max_categories": 5, "smoothing": 1.0, "drop_first": False},
        0,
        None,
        [],
    )
    state = step.fit(ctx, table)
    assert "symbol" in state["columns"]

    from fakedream.preprocess.builtin import _guess_label

    renamed = Table(
        ["target"],
        {"target": "category"},
        pd.DataFrame({"target": ["a"]}),
        [],
    )
    assert _guess_label(renamed) == "target"
    assert _guess_label(grown_table := Table(["x"], {"x": "numeric"}, pd.DataFrame({"x": [1.0]}), [])) is None
    assert grown_table.names == ["x"]


def test_datefeature_branches():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "when": [pd.Timestamp("2024-01-01"), None],
        }
    )
    assert datefeatures.require_datetime(frame["date"], "date").equals(frame["date"])
    from fakedream.preprocess.datefeatures import _ordinal_seconds

    assert np.isnan(_ordinal_seconds(None))
    assert _ordinal_seconds(pd.Timestamp("2024-01-01")) > 0
    assert _ordinal_seconds(pd.Timestamp("2024-01-01").to_pydatetime()) > 0
    import datetime as dt

    assert _ordinal_seconds(dt.date(2024, 1, 1)) > 0
    assert _ordinal_seconds("2024-01-01") > 0
    assert np.isnan(_ordinal_seconds("nope"))

    bad = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", None])})
    with pytest.raises(CommandError):
        datefeatures.holiday_flags(bad, "date", country="CN")


def test_pipeline_edge_branches(tmp_path: Path):
    service, paths = _service(tmp_path)
    table = _frame_table()
    base = assign_columns(table.names, table.kinds, label="label")
    split = {
        "type": "split",
        "params": {"split": {"by": "random", "train": 0.6, "verify": 0.2, "test": 0.2}},
    }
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
        [split, {"type": "select", "params": {"columns": ["close", "label"]}}]
    )
    result = pipeline.run({"input": table}, specs)
    assert set(result.frames) == {"train", "verify", "test"}

    columns = apply_columns(base, {"train": table}, {}, ["close"])
    assert all(column.name != "close" for column in columns)

    empty_spec = parse_steps(
        [{"type": "python", "source": "def run(ctx, df):\n    return df\n"}, split]
    )[0]
    empty_spec.source = ""
    with pytest.raises(CommandError):
        replay_steps(
            table,
            [empty_spec.to_meta()],
            workspace=paths,
            tmp_dir=tmp_path / "replay",
            timeout_seconds=60,
            seed=0,
            label="label",
            columns=base,
        )


def test_pipeline_document_serializes_the_handoff(tmp_path: Path):
    from fakedream.commands.handlers import _pipeline_document

    _, paths = _service(tmp_path)
    assert _pipeline_document(paths) == {}
    paths.handoff.parent.mkdir(parents=True, exist_ok=True)
    paths.handoff.write_bytes(b"")
    assert _pipeline_document(paths) == {}


def test_current_columns_reads_the_handoff(tmp_path: Path):
    _service_value, paths = _service(tmp_path)
    assert _current_columns(paths) == []

    table = _frame_table()
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table},
        {
            "window": 1,
            "label": "label",
            "columns": [
                {"ordinal": 0, "name": "close", "role": "feature", "kind": "numeric"}
            ],
        },
    )
    assert _current_columns(paths) == [
        {"name": "close", "kind": "numeric", "role": "feature"}
    ]


def test_infer_booster_models(tmp_path: Path):
    service, paths = _service(tmp_path)
    frame = pd.DataFrame(
        {
            "close": np.linspace(1, 20, 40),
            "volume": np.arange(40, dtype=float),
            "label": ["up" if index % 2 else "down" for index in range(40)],
        }
    )
    table = Table(list(frame.columns), {"close": "numeric", "volume": "numeric", "label": "category"}, frame, [])
    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns], "source_job": "j"},
    )
    dataset = load_dataset(paths)
    database = service.database(paths)
    for library, algorithm, params in (
        ("lightgbm", "gbdt", {"n_estimators": 5}),
        ("xgboost", "gbdt", {"n_estimators": 5}),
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
        persist(database, paths, outcome, job_id="j", applied_job="p", is_best=False)
        database.commit_models([outcome.digest], "now")
    handles = infer_runner.load_models(paths, database, None)
    assert len(handles) == 3
    predictions = infer_runner.predict_with_model(
        handles[0],
        table,
        window=1,
        teacher_forcing=True,
        label_values=None,
    )
    assert len(predictions) == table.row_count
    assert infer_runner.runtime_model(handles[0]) is infer_runner.runtime_model(handles[0])


def test_infer_input_errors(tmp_path: Path):
    service, paths = _service(tmp_path)
    (paths.sub("data") / "a.csv").write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=None, table="nope")
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=None, table="train")
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file="relative.csv", table=None)
    outside = tmp_path / "outside.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=str(outside), table=None)


def test_routes_edge_branches(client, service):
    _, setup, _, _ = service
    status, payload, _ = client.request("POST", "/v1/command", json_body={})
    assert status == 400
    status, payload, _ = client.request("POST", "/v1/workspaces", json_body=[1])
    assert status == 400
    status, payload, _ = client.request("POST", "/v1/workspaces", json_body={})
    assert status == 400

    client.workspace("edge")
    status, payload, _ = client.get("/v1/workspaces/edge/dataset")
    assert status == 400
    status, payload, _ = client.get("/v1/workspaces/edge/dataset", name="a.csv", rows="abc")
    assert status == 400

    context: AppContext = setup["context"]
    service_obj = context.service
    paths = service_obj.create("partial", "")
    (paths.sub("data") / "a.csv").write_text("a\n1\n", encoding="utf-8")
    table = read_table(paths.sub("data") / "a.csv")
    write_handoff(paths.handoff, {"train": table}, {"columns": [{"ordinal": 0, "name": "a", "role": "feature", "kind": "numeric"}]})
    router = build_router(context)
    handler, params, _ = router.match("GET", "/v1/workspaces/partial/handoff")
    request = Request("GET", "/v1/workspaces/partial/handoff", {"table": ["test"]}, {}, b"")
    request.params = params
    with pytest.raises(CommandError):
        handler(request)

    status, payload, _ = client.get("/v1/history", workspace="partial")
    assert status == 200

    no_columns = service_obj.create("nocol", "")
    (no_columns.sub("data") / "a.csv").write_text("a\n1\n", encoding="utf-8")
    write_handoff(no_columns.handoff, {"train": table}, {"window": 1})
    status, payload, _ = client.get("/v1/history", workspace="nocol")
    assert status == 500

    no_dates = service_obj.create("nodates", "")
    write_handoff(
        no_dates.handoff,
        {"train": table},
        {"columns": [{"ordinal": 0, "name": "a", "role": "feature", "kind": "numeric"}], "label": ""},
    )
    status, payload, _ = client.get(
        "/v1/history", workspace="nodates", start_date="2024-01-01"
    )
    assert status == 400


def test_history_partial_tables(client, service):
    _, setup, _, _ = service
    context = setup["context"]
    paths = context.service.create("hist", "")
    frame = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-01-02"]), "v": [1.0, 2.0]})
    table = Table(["when", "v"], {"when": "datetime", "v": "numeric"}, frame, [])
    write_handoff(
        paths.handoff,
        {"train": table},
        {"columns": [{"ordinal": 0, "name": "when", "role": "feature", "kind": "datetime"}], "label": ""},
    )
    status, payload, _ = client.get("/v1/history", workspace="hist")
    assert status == 200 and payload["data"]["total"] == 2

    empty_frame = pd.DataFrame({"when": pd.Series([], dtype="datetime64[ns]"), "v": pd.Series([], dtype="float64")})
    empty = Table(["when", "v"], {"when": "datetime", "v": "numeric"}, empty_frame, [])
    write_handoff(
        paths.handoff,
        {"train": empty},
        {"columns": [{"ordinal": 0, "name": "when", "role": "feature", "kind": "datetime"}], "label": ""},
    )
    status, payload, _ = client.get("/v1/history", workspace="hist")
    assert payload["data"]["start_date"] == ""

    model_paths = context.service.create("models", "")
    database = context.service.database(model_paths)
    database.ensure_schema()
    database.upsert_model(
        {
            "hash": "a" * 64,
            "library": "sklearn",
            "algorithm": "knn",
            "created_at": "now",
        }
    )
    status, payload, _ = client.get(f"/v1/workspaces/models/models/{'a' * 64}/evaluation")
    assert payload["data"]["has_evaluation"] is False


def test_core_edge_branches(tmp_path: Path):
    service, paths = _service(tmp_path)
    paths.metadata.unlink()
    assert service._read_metadata(paths) == {}
    service.create("demo", "again", if_exists=True)
    assert service.context("demo")["description"] in ("d", "again")

    service.database(paths).ensure_schema()
    (paths.root / "meta" / "fakedream.db-wal").write_text("x", encoding="utf-8")
    assert service.inventory("demo")["blocking_files"] == 0

    with job_scope(
        service=service, name="demo", operation="train", action="run", params={}
    ) as job:
        pass
    row = service.database(paths).job(job.job_id)
    assert row["status"] == "succeeded"


def test_layout_edge_branches(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    with pytest.raises(CommandError):
        from fakedream.layout import validate_workspace_name

        validate_workspace_name("name ")
    target = paths.sub("data") / "a.csv"
    target.write_text("a\n", encoding="utf-8")
    assert layout.require_within(paths.root, target) == target.resolve()
    import shutil

    shutil.rmtree(paths.sub("data"))
    assert layout.list_datasets(paths) == []
    shutil.rmtree(layout.workspaces_dir)
    assert layout.workspace_names() == []


def test_strategy_edge_branches():
    space = Space([Dimension("x", "float")])
    recorded: list[Trial] = []

    def evaluate(params):
        recorded.append(Trial(0, params))
        return 0.0, "", ""

    run = SearchRun(space=space, strategy="annealing", budget=1, seed=0, evaluate=evaluate)
    run.trials.append(Trial(0, {}, score=1.0))
    run._anneal_single()
    assert len(run.trials) == 1

    coupled = SearchRun(
        space=space, strategy="annealing-multi", budget=1, seed=0, evaluate=evaluate, options={"chains": 2}
    )
    coupled.trials.append(Trial(0, {}, score=1.0))
    coupled._coupled_annealing()
    assert len(coupled.trials) == 1

    reheating = SearchRun(
        space=space,
        strategy="annealing-multi",
        budget=4,
        seed=0,
        evaluate=lambda params: (5.0, "", ""),
        options={"chains": 2, "reheat": 1, "cooling": 0.5},
    )
    reheating.run()
    assert len(reheating.trials) == 4

    perpetual = SearchRun(
        space=space,
        strategy="perpetual-csa",
        budget=1,
        seed=0,
        evaluate=evaluate,
        options={"chains": 2},
    )
    perpetual.trials.append(Trial(0, {}, score=1.0))
    perpetual._perpetual_csa()
    assert len(perpetual.trials) == 1

    accept = SearchRun(space=space, strategy="annealing", budget=1, seed=0, evaluate=evaluate)
    assert accept._accept(None, None, 1.0) is False
    assert accept._accept(1.0, 2.0, 0.0) is True
    assert accept._accept(2.0, 1.0, 0.0) is False
    assert accept._accept(1.0, None, 1.0) is False

    assert random_search(space, 1, 0, evaluate)
    assert grid_search(space, 1, 0, evaluate)


def test_space_edge_branches():
    spec = get_algorithm("torch", "lstm")
    space = build_space(spec)
    booleans = [item for item in space.dimensions if item.kind == "bool"]
    assert booleans and booleans[0].choices == [False, True]

    free = AlgorithmSpec("x", "y", "free-form", (), False)
    from fakedream.spec import ParamSpec

    free.params = (ParamSpec("name", "string", default="a"),)
    with pytest.raises(CommandError):
        build_space(free)


def test_trainer_branch_paths(tmp_path: Path):
    service, paths = _service(tmp_path)
    with pytest.raises(CommandError):
        load_dataset(paths)

    frame = pd.DataFrame({"x": [1.0, 2.0], "label": ["a", "b"]})
    table = Table(["x", "label"], {"x": "numeric", "label": "category"}, frame, [])
    write_handoff(paths.handoff, {"train": table}, {"window": 1, "label": "label"})
    with pytest.raises(CommandError):
        load_dataset(paths)

    write_handoff(
        paths.handoff,
        {"train": table},
        {"window": 1, "label": "label", "columns": [{"name": "x", "role": "id", "kind": "numeric"}]},
    )
    with pytest.raises(CommandError):
        load_dataset(paths)

    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = load_dataset(paths)
    assert dataset.feature_kinds["x"] == "numeric"
    assert is_rebuildable(dataset)

    from fakedream.train.trainer import Encoder, encode_frame

    encoder = Encoder("x", "boolean", {})
    table_bool = Table(["x"], {"x": "boolean"}, pd.DataFrame({"x": [True, False]}), [])
    matrix = encode_frame(table_bool, [encoder], split="train")
    assert matrix.shape == (2, 1)

    timestamps = Table(
        ["x"], {"x": "datetime"}, pd.DataFrame({"x": pd.to_datetime(["2024-01-01", None])}), []
    )
    matrix = encode_frame(timestamps, [Encoder("x", "datetime", {})], split="train")
    assert matrix.shape == (2, 1)

    from fakedream.train.trainer import _probability_matrix

    assert _probability_matrix(None, [0, 1], 2) is None
    assert _probability_matrix(np.zeros(2), [0, 1], 2) is None


def is_rebuildable(dataset: Dataset) -> bool:
    return dataset.label == "label" and dataset.labels == ["a", "b"]


def test_cli_edge_branches(tmp_path: Path, capsys, monkeypatch):
    assert cli.default_data_root().name == "fd_data"
    assert cli.start(["--port", "abc"]) == 2
    assert cli.start(["--version"]) == 0
    capsys.readouterr()

    assert cli.main(["--version"]) == 0

    class FakeServer:
        def __init__(self, *args, **kwargs):
            self.port = 1234
            self.host = "127.0.0.1"
            self._thread = self

        def start(self):
            return None

        def join(self):
            raise KeyboardInterrupt

        def stop(self):
            return None

    monkeypatch.setattr(cli, "Server", FakeServer)
    assert cli.start(["--port", "0", "--data-root", str(tmp_path / "fd_data")]) == 0


def test_a_command_without_args_is_dispatched_with_an_empty_object(client) -> None:
    """`args` is optional; its absence must not turn into a rejected request."""

    status, payload, _ = client.post("/v1/command", {"name": "version"})
    assert status == 200
    assert payload["ok"] is True
    assert payload["data"]["version"] == "2.1.0"

    status, payload, _ = client.post("/v1/command", {"name": "version", "args": None})
    assert status == 200

    status, payload, _ = client.post("/v1/command", {"name": "version", "args": []})
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
