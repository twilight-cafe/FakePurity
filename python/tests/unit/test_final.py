"""Final branch coverage: coercion, disk edge cases, HTTP writer paths and trainers."""

from __future__ import annotations

import io
import base64
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.commands.handlers import AppContext
from fakedream.config import load_config
from fakedream.core import WorkspaceService
from fakedream.data.split import split_table
from fakedream.data.table import Table, read_csv_table, read_sqlite_table, read_sqlite_meta, write_sqlite
from fakedream.errors import CommandError, ErrorCode
from fakedream.events import EventHub
from fakedream.http.server import App, Request, Response, Router, Server, _Handler
from fakedream.infer import runner as infer_runner
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging
from fakedream.preprocess import builtin as builtin_module
from fakedream.preprocess.builtin import StepContext
from fakedream.preprocess import datefeatures
from fakedream.search.strategies import SearchRun, Trial
from fakedream.search.space import Dimension, Space, build_space
from fakedream.spec import ParamSpec
from fakedream.train import metrics as metrics_module
from fakedream.train.adapters import LightGBMEstimator, XGBoostEstimator
from fakedream.train.envelope import ModelEnvelope, read_envelope, write_model
from fakedream.train.specs import AlgorithmSpec, get_algorithm
from fakedream.train.torch_models import TorchEstimator, resolve_device


def test_spec_edge_coercions():
    with pytest.raises(CommandError):
        ParamSpec("a", "number").coerce(None)
    assert ParamSpec("a", "boolean").coerce("false") is False
    assert ParamSpec("a", "boolean").coerce("0") is False
    assert ParamSpec("a", "string-list").coerce(("x", "y")) == ["x", "y"]
    choices = ParamSpec("a", "string-list", choices=("x", "y"))
    assert choices.coerce(["x", "y"]) == ["x", "y"]
    with pytest.raises(CommandError):
        choices.coerce(["x", "z"])
    with pytest.raises(CommandError):
        choices.coerce("z")
    aliased = ParamSpec("a", "string-list", choices=("x", "y"), aliases={"z": "x"})
    assert aliased.coerce(["z", "y"]) == ["x", "y"]
    assert aliased.to_json()["aliases"] == {"z": "x"}


def test_split_edge_cases(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "part": ["a", "b", "c", "a"],
            "flag": [True, False, True, None],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    table = Table(list(frame.columns), {"part": "category", "flag": "boolean", "value": "numeric"}, frame, [])
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "column", "column": "part", "assign": {"a": "train", "b": "verify"}},
            default_seed=0,
        )
    extra = pd.DataFrame({"part": ["a", "b", "c", "z"]})
    extra_table = Table(["part"], {"part": "category"}, extra, [])
    dropped = split_table(
        extra_table,
        {
            "by": "column",
            "column": "part",
            "assign": {"a": "train", "b": "verify", "c": "test"},
            "drop_unknown": True,
        },
    )
    assert dropped.criteria["dropped_values"] == {"z": 1}

    nulls = Table(["part"], {"part": "category"}, pd.DataFrame({"part": [None, "b", "c"]}), [])
    result = split_table(
        nulls,
        {
            "by": "column",
            "column": "part",
            "assign": {"": "train", "b": "verify", "c": "test"},
        },
    )
    assert result.counts["train"] == 1

    floats = Table(["part"], {"part": "numeric"}, pd.DataFrame({"part": [1.0, 2.0, 3.0]}), [])
    result = split_table(
        floats,
        {"by": "column", "column": "part", "assign": {"1": "train", "2": "verify", "3": "test"}},
    )
    assert result.counts["train"] == 1

    from fakedream.data.split import _value_key

    assert _value_key(True) == "true"
    assert _value_key(None) == ""
    assert _value_key(float("nan")) == ""
    assert _value_key(2.0) == "2"

    tiny = Table(["v"], {"v": "numeric"}, pd.DataFrame({"v": [1.0, 2.0, 3.0]}), [])
    forced = split_table(tiny, {"by": "random", "train": 0.34, "verify": 0.33, "test": 0.33}, default_seed=1)
    assert sum(forced.counts.values()) == 3

    with pytest.raises(CommandError):
        split_table(tiny, {"by": "random", "train": 2, "verify": 2, "test": 2})

    two_rows = Table(["v"], {"v": "numeric"}, pd.DataFrame({"v": [1.0, 2.0]}), [])
    with pytest.raises(CommandError):
        split_table(two_rows, {"by": "random", "train": 0, "verify": 1, "test": 1})


def test_table_raw_text_and_errors(tmp_path: Path):
    from fakedream.data.table import _raw_text

    assert _raw_text(True) == "true"
    assert _raw_text(b"bytes") == "bytes"
    assert _raw_text(None) is None
    assert _raw_text(2.0) == "2"

    missing = tmp_path / "absent.csv"
    with pytest.raises(CommandError):
        read_csv_table(missing)
    broken = tmp_path / "broken.sqlite"
    with pytest.raises(CommandError):
        read_sqlite_table(broken)

    single = tmp_path / "single.sqlite"
    connection = sqlite3.connect(single)
    connection.execute("CREATE TABLE only (a INTEGER)")
    connection.executemany("INSERT INTO only VALUES (?)", [(1,), (2,), (3,)])
    connection.commit()
    connection.close()
    assert read_sqlite_table(single).row_count == 3
    assert read_sqlite_table(single, max_rows=2).row_count == 2

    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_text("not a database", encoding="utf-8")
    with pytest.raises(CommandError):
        read_sqlite_table(corrupt, table="x")

    assert read_sqlite_meta(missing) == {}
    assert read_sqlite_meta(corrupt) == {}

    frame = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    table = Table(list(frame.columns), {"a": "numeric", "b": "text"}, frame, [])
    target = tmp_path / "round.sqlite"
    write_sqlite(target, {"train": table}, {"k": 1})
    (tmp_path / f".tmp-{target.name}").write_text("stale", encoding="utf-8")
    write_sqlite(target, {"train": table}, {"k": 2})
    assert read_sqlite_meta(target)["k"] == 2
    # Every write uses its own temporary name, so a leftover from a crash is not
    # mistaken for this write's scratch file; the startup sweep removes it.
    assert list(tmp_path.glob(f".tmp-{target.name}.*")) == []


def test_infer_error_branches(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    service = WorkspaceService(layout, config, EventHub())
    paths = service.create("demo", "d")
    database = service.database(paths)
    database.ensure_schema()
    with pytest.raises(CommandError):
        infer_runner.load_models(paths, database, None)

    database.upsert_model(
        {"hash": "a" * 64, "library": "sklearn", "algorithm": "knn", "created_at": "now", "committed": 1}
    )
    database.commit_models(["a" * 64], "now")
    with pytest.raises(CommandError):
        infer_runner.load_models(paths, database, None)

    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=None, table="bad")
    with pytest.raises(CommandError):
        infer_runner.resolve_input(paths, input_file=str(tmp_path / "absent.csv"), table=None)

    with pytest.raises(CommandError):
        infer_runner.vote({"a": ["x"]}, ["a"], "nope", {})


def test_predict_with_missing_columns(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    service = WorkspaceService(layout, config, EventHub())
    paths = service.create("demo", "d")
    frame = pd.DataFrame({"a": [1.0, 2.0], "label": ["up", "down"]})
    table = Table(["a", "label"], {"a": "numeric", "label": "category"}, frame, [])
    from fakedream.data.columns import assign_columns
    from fakedream.data.handoff import write_handoff

    columns = assign_columns(table.names, table.kinds, label="label")
    write_handoff(
        paths.handoff,
        {"train": table, "verify": table, "test": table},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = infer_source = None
    from fakedream.train.trainer import load_dataset, persist, train_one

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
    persist(service.database(paths), paths, outcome, job_id="j", applied_job="p", is_best=False)
    service.database(paths).commit_models([outcome.digest], "now")
    handles = infer_runner.load_models(paths, service.database(paths), [outcome.digest])
    stripped = Table(["label"], {"label": "category"}, pd.DataFrame({"label": ["up", "down"]}), [])
    with pytest.raises(CommandError):
        infer_runner.predict_with_model(
            handles[0],
            stripped,
            window=1,
            teacher_forcing=True,
            label_values=None,
        )


def test_http_writer_paths(tmp_path: Path):
    class Writer:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.chunks: list[bytes] = []

        def write(self, data: bytes) -> None:
            if self.fail:
                raise BrokenPipeError
            self.chunks.append(data)

        def flush(self) -> None:
            return None

    class Stub:
        def __init__(self, fail: bool = False) -> None:
            self.wfile = Writer(fail)
            self.sent: list[tuple] = []
            self.close_connection = False

        def send_response(self, status: int) -> None:
            self.sent.append(("status", status))

        def send_header(self, key: str, value: str) -> None:
            self.sent.append((key, value))

        def end_headers(self) -> None:
            self.sent.append(("end", None))

        def _chunk(self, payload: bytes) -> None:
            self.wfile.write(payload)
            if not payload:
                return

    request = Request("GET", "/", {}, {}, b"")
    stub = Stub()
    _Handler._write(stub, "GET", request, Response(body=b"hello"))
    assert any(item[0] == "Content-Length" for item in stub.sent)

    broken = Stub(fail=True)
    _Handler._write(broken, "GET", request, Response(body=b"hello"))

    streaming = Stub()
    _Handler._write(
        streaming,
        "GET",
        request,
        Response(stream=lambda write: write(b"line\n")),
    )
    assert streaming.wfile.chunks == [b"line\n", b""]

    framing = Stub()
    _Handler._chunk(framing, b"")
    assert framing.wfile.chunks == [b"0\r\n\r\n"]

    assert Request("POST", "/", {}, {}, b"").json() == {}


def test_server_unhandled_exception(runtime: Path):
    data_root = runtime / "fd_data"
    config = load_config(data_root=data_root, env={}, overrides={})
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="critical", log_file=None, console=False)
    router = Router()

    def explode(request: Request) -> Response:
        raise RuntimeError("boom")

    router.get("/v1/boom", explode)
    app = App(router, None, None)
    server = Server(app, "127.0.0.1", 0, logger=logger)
    server.start()
    try:
        import http.client

        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        connection.request("GET", "/v1/boom")
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 500
        assert payload["error"]["code"] == "kInternal"
        connection.close()
    finally:
        server.stop()


def test_server_serve_forever(runtime: Path):
    from fakedream.cli import _prepare

    data_root = runtime / "fd_data"
    config = load_config(data_root=data_root, env={}, overrides={})
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="off", log_file=None, console=False)
    setup = _prepare(config, layout, logger, 2)
    server = Server(setup["app"], "127.0.0.1", 0, logger=logger)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.stop()
    thread.join(timeout=5)
    assert thread.is_alive() is False


def test_strategy_accept_paths():
    space = Space([Dimension("x", "float")])
    run = SearchRun(space=space, strategy="annealing", budget=1, seed=0, evaluate=lambda p: (1.0, "", ""))
    assert run._accept(None, 1.0, 1.0) is True
    assert run._accept(1.0, None, 1.0) is False
    assert run._accept(2.0, 1.0, 0.0) is False

    perpetual = SearchRun(
        space=space,
        strategy="perpetual-csa",
        budget=6,
        seed=1,
        evaluate=lambda p: (0.5, "", ""),
        options={"chains": 2, "radius_max": 0.5, "radius_min": 0.1},
    )
    perpetual.run()
    assert len(perpetual.trials) == 6


def test_builtin_edges(monkeypatch):
    table = pd.DataFrame({"a": [1.0, 2.0]})
    from fakedream.preprocess.builtin import table_from_frame, get_step

    converted = table_from_frame(table, {"a": "numeric"})
    messages: list[str] = []
    ctx = StepContext("j", {}, 0, None, [], logger=messages.append)
    ctx.log("hello")
    assert messages == ["hello"]

    fill = get_step("fill_missing")
    state = {"columns": {"a": {"value": 0.0, "numeric": True}}, "method": "mean"}
    step_ctx = StepContext("j", {"columns": ["a"], "method": "mean"}, 0, None, [])
    outcome = fill.transform(step_ctx, converted, state)
    assert outcome.table.row_count == 2

    narrowed = Table(["b"], {"b": "numeric"}, pd.DataFrame({"b": [1.0]}), [])
    outcome = fill.transform(step_ctx, narrowed, state)
    assert outcome.table.row_count == 1


def test_datefeature_parsed_path():
    series = pd.Series(["2024-01-01", "2024-01-02"])
    parsed = datefeatures.require_datetime(series, "date")
    assert parsed.dtype.kind == "M"


def test_trainer_cell_and_empty(tmp_path: Path):
    from fakedream.train.trainer import _cell, _probability_matrix

    assert _cell(None) == ""
    assert _cell(pd.Timestamp("2024-01-01")) == "2024-01-01"
    assert _cell(pd.Timestamp("2024-01-01 03:04:05")) == "2024-01-01 03:04:05"

    single = _probability_matrix(np.array([0.2, 0.8]), [0, 1], 2)
    assert single is None

    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    service = WorkspaceService(layout, config, EventHub())
    paths = service.create("demo", "d")
    from fakedream.data.columns import assign_columns
    from fakedream.data.handoff import write_handoff
    from fakedream.train.trainer import load_dataset, train_one

    empty = Table(
        ["a", "label"],
        {"a": "numeric", "label": "category"},
        pd.DataFrame({"a": pd.Series(dtype="float64"), "label": pd.Series(dtype="object")}),
        [],
    )
    columns = assign_columns(["a", "label"], {"a": "numeric", "label": "category"}, label="label")
    write_handoff(
        paths.handoff,
        {"train": empty, "verify": empty, "test": empty},
        {"window": 1, "label": "label", "columns": [column.to_json() for column in columns]},
    )
    dataset = load_dataset(paths)
    with pytest.raises(CommandError):
        train_one(
            dataset,
            library="sklearn",
            algorithm="knn",
            params={},
            seed=0,
            threads=1,
            device="cpu",
            paths=paths,
        )


def test_metrics_padding_and_multiclass():
    truth = [0, 1, 2]
    predicted = [0, 1, 2]
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    result = metrics_module.compute(truth, predicted, ["a", "b", "c"], proba)
    assert result["roc_auc_ovr"] is not None
    assert metrics_module._safe(float("nan")) is None
    assert metrics_module._safe(None) is None

    padded = metrics_module.compute(
        [0, 1], [0, 1], ["a", "b", "c"], np.array([[0.6, 0.4], [0.2, 0.8]])
    )
    assert padded["rows"] == 2


def test_adapters_predict_paths():
    rng = np.random.RandomState(0)
    features = rng.rand(20, 2)
    labels = (features[:, 0] > 0.5).astype(int)
    light = LightGBMEstimator("gbdt", {"n_estimators": 3}, seed=0, threads=1)
    light.fit(features, labels)
    assert light.predict(features).shape[0] == 20
    proba, classes = light.predict_proba(features)
    assert proba.shape[1] == 2

    xgb = XGBoostEstimator("gbdt", {"n_estimators": 3}, seed=0, threads=1)
    xgb.fit(features, labels)
    assert xgb.predict(features).shape[0] == 20


def test_envelope_error_variants(tmp_path: Path):
    path = tmp_path / "m.model"
    envelope = ModelEnvelope(
        library="sklearn",
        algorithm="knn",
        params={},
        columns=[],
        labels=["a"],
        feature_names=["x"],
        payload_kind="sklearn",
        payload=b"x",
    )
    write_model(path, envelope)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["payload_bytes"] = base64.b64encode(b"tampered").decode("ascii")
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError) as caught:
        read_envelope(path)
    assert "digest" in caught.value.message

    document = json.loads(write_model(path, envelope) and path.read_text(encoding="utf-8"))
    document["payload"]["kind"] = "tensors"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError) as caught:
        read_envelope(path)
    assert "unknown payload kind" in caught.value.message

    document = json.loads(write_model(path, envelope) and path.read_text(encoding="utf-8"))
    document.pop("payload")
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CommandError):
        read_envelope(path)


def test_torch_optimizers_and_errors():
    rng = np.random.RandomState(0)
    features = rng.rand(12, 2).astype(np.float32)
    labels = (features[:, 0] > 0.5).astype(int)
    for optimizer in ("adamw", "sgd"):
        estimator = TorchEstimator(
            "lstm",
            {"epochs": 1, "hidden_size": 4, "optimizer": optimizer, "batch_size": 4, "patience": 1},
            seed=0,
            threads=1,
            device="cpu",
        )
        estimator.fit(features, labels)
        assert estimator.predict(features).shape[0] == 12

    with pytest.raises(CommandError):
        TorchEstimator.restore({}, b"{bad", device="cpu")
    transformer = TorchEstimator(
        "transformer", {"hidden_size": 6, "nhead": 4, "epochs": 1}, seed=0, threads=1, device="cpu"
    )
    transformer.fit(features, labels)
    assert transformer.predict(features).shape[0] == 12


def test_space_boolean_dimension():
    spec = get_algorithm("torch", "gru")
    space = build_space(spec)
    kinds = {dimension.name: dimension.kind for dimension in space.dimensions}
    assert kinds["bidirectional"] in ("bool", "choice")
