"""Unit tests for the HTTP layer and the remaining command branches."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from fakedream.cli import _prepare
from fakedream.commands.handlers import (
    _metrics_of,
    _matches,
    _metric_of,
    cmd_commit,
    cmd_workspace,
    cmd_infer,
    AppContext,
)
from fakedream.config import load_config
from fakedream.data.columns import ColumnSpec, assign_columns
from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.http.routes import _decode, _json_value, _optional_flag, _read_csv_rows
from fakedream.http.server import App, Request, Response, Router, Server, json_response, ok, parse_page
from fakedream.layout import Layout, WorkspacePaths
from fakedream.logsetup import configure_logging
from fakedream.times import now_iso
from conftest import Client, prepare_workspace


def _request(query: str = "", path: str = "/x", method: str = "GET", body: bytes = b"") -> Request:
    from urllib.parse import parse_qs

    return Request(method, path, parse_qs(query, keep_blank_values=True), {}, body)


def test_page_parsing():
    assert parse_page(_request()) == (0, 100)
    assert parse_page(_request("offset=5&limit=10")) == (5, 10)
    assert parse_page(_request("page=2&page_size=10")) == (10, 10)
    assert parse_page(_request("page=3")) == (200, 100)
    with pytest.raises(CommandError):
        parse_page(_request("page=1&offset=1"))
    with pytest.raises(CommandError):
        parse_page(_request("limit=1000"), max_limit=500)
    with pytest.raises(CommandError):
        parse_page(_request("page_size=1000"), max_limit=500)
    with pytest.raises(CommandError):
        parse_page(_request("offset=abc"))
    with pytest.raises(CommandError):
        parse_page(_request("offset=-1"))
    with pytest.raises(CommandError):
        parse_page(_request("limit=0"))
    assert parse_page(_request("offset=0")) == (0, 100)


def test_router_and_not_allowed():
    router = Router()
    router.get("/v1/things/:name", lambda request: ok({"name": request.params["name"]}))
    router.post("/v1/things", lambda request: ok({"created": True}))
    router.delete("/v1/things/:name", lambda request: ok({"deleted": True}))
    app = App(router, None, None)

    response = app.handle(_request(path="/v1/things/demo"))
    assert response.status == 200
    assert json.loads(response.body)["data"]["name"] == "demo"

    response = app.handle(_request(path="/v1/things/demo", method="POST"))
    assert response.status == 405
    assert "Allow" in response.headers

    response = app.handle(_request(path="/v1/things", method="PUT"))
    assert response.status == 405

    response = app.handle(_request(path="/v1/unknown"))
    assert response.status == 404

    response = app.handle(_request(path="/v1/things", method="OPTIONS"))
    assert response.status == 204
    assert response.headers["Access-Control-Allow-Origin"] == "*"

    def boom(request: Request) -> Response:
        raise CommandError(__import__("fakedream.errors", fromlist=["ErrorCode"]).ErrorCode.kNotFound, "nope")

    router.get("/v1/boom", boom)
    response = app.handle(_request(path="/v1/boom"))
    assert response.status == 404


def test_static_fallback(tmp_path: Path):
    root = tmp_path / "static"
    root.mkdir()
    (root / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    (root / "app.css").write_text("body{}", encoding="utf-8")
    (root / "nested").mkdir()
    (root / "nested" / "index.html").write_text("<html>nested</html>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")

    app = App(Router(), root, None)
    response = app.handle(_request(path="/"))
    assert response.status == 200
    assert b"ok" in response.body

    response = app.handle(_request(path="/app.css"))
    assert response.content_type.startswith("text/css")

    response = app.handle(_request(path="/nested"))
    assert b"nested" in response.body

    response = app.handle(_request(path="/../secret.txt"))
    assert response.status == 404

    response = app.handle(_request(path="/missing.js"))
    assert response.status == 404

    # A percent-encoded NUL used to reach ``os.stat`` as a ValueError (a 500).
    response = app.handle(_request(path="/bad\x00name"))
    assert response.status == 404

    app_without = App(Router(), None, None)
    assert app_without.handle(_request(path="/")).status == 404
    app_missing = App(Router(), tmp_path / "absent", None)
    assert app_missing.handle(_request(path="/")).status == 404


def test_route_helpers(tmp_path: Path):
    assert _optional_flag(None) is None
    assert _optional_flag("1") is True
    assert _optional_flag("off") is False
    with pytest.raises(CommandError):
        _optional_flag("maybe")

    assert _decode("") is None
    assert _decode('{"a":1}') == {"a": 1}
    assert _decode("{") is None

    import numpy as np
    import pandas as pd

    assert _json_value(None) is None
    assert _json_value(float("nan")) is None
    assert _json_value(True) is True
    assert _json_value(1) == 1
    assert _json_value("x") == "x"
    assert _json_value(pd.Timestamp("2024-01-01")).startswith("2024-01-01")
    assert _json_value(np.int64(3)) == 3
    assert _json_value(object()) .startswith("<object")

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert _read_csv_rows(empty) == ([], [])
    broken = tmp_path / "broken.csv"
    broken.write_text("a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(CommandError):
        _read_csv_rows(broken)


def test_json_response_helpers():
    response = json_response({"a": 1}, status=201)
    assert response.status == 201
    assert json.loads(response.body)["a"] == 1
    assert json.loads(ok({"b": 2}).body)["ok"] is True


def test_server_body_errors(runtime: Path):
    data_root = runtime / "fd_data"
    config = load_config(data_root=data_root, env={}, overrides={})
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="error", log_file=None, console=False)
    setup = _prepare(config, layout, logger, 2)
    server = Server(setup["app"], "127.0.0.1", 0, logger=logger, access_log=True)
    server.start()
    try:
        def raw(payload: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", server.port), timeout=10) as connection:
                connection.sendall(payload)
                chunks = []
                while True:
                    data = connection.recv(4096)
                    if not data:
                        return b"".join(chunks)
                    chunks.append(data)

        bad = raw(b"POST /v1/command HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: abc\r\n\r\n")
        assert b"400" in bad.split(b"\r\n", 1)[0]
        negative = raw(b"POST /v1/command HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: -5\r\n\r\n")
        assert b"400" in negative.split(b"\r\n", 1)[0]
        huge = raw(b"POST /v1/command HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: 999999999\r\n\r\n")
        assert b"429" in huge.split(b"\r\n", 1)[0]
        unknown_route = raw(b"GET /nope HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        assert b"404" in unknown_route.split(b"\r\n", 1)[0]
    finally:
        server.stop()


def test_events_disabled_and_heartbeat(runtime: Path):
    data_root = runtime / "fd_data"
    config_file = runtime / "config.json"
    config_file.write_text(json.dumps({"server": {"events_enabled": False}}), encoding="utf-8")
    config = load_config(data_root=data_root, config_path=config_file, env={}, overrides={})
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="error", log_file=None, console=False)
    setup = _prepare(config, layout, logger, 2)
    server = Server(setup["app"], "127.0.0.1", 0, logger=logger)
    server.start()
    try:
        import http.client

        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        connection.request("GET", "/v1/events")
        response = connection.getresponse()
        assert response.status == 501
        connection.close()
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        connection.request("HEAD", "/v1/events")
        response = connection.getresponse()
        assert response.status == 501
        connection.close()

        live = runtime / "config2.json"
        live.write_text(json.dumps({"server": {"heartbeat_seconds": 1}}), encoding="utf-8")
        config2 = load_config(data_root=data_root, config_path=live, env={}, overrides={})
        setup2 = _prepare(config2, layout, logger, 2)
        server2 = Server(setup2["app"], "127.0.0.1", 0, logger=logger)
        server2.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", server2.port, timeout=10)
            connection.request("GET", "/v1/events")
            response = connection.getresponse()
            assert json.loads(response.readline())["event"] == "ready"
            line = json.loads(response.readline())
            assert line["event"] in ("log", "progress", "heartbeat", "result")
            connection.close()
        finally:
            server2.stop()
    finally:
        server.stop()


def test_config_set_keeps_environment_layer(runtime: Path):
    data_root = runtime / "fd_data"
    config = load_config(
        data_root=data_root,
        env={
            "FAKEDREAM_TOOL_THREADS": "7",
            "FAKEDREAM_TRAIN_DEVICE": "cpu",
            "FAKEDREAM_SANDBOX_TIMEOUT_SECONDS": "30",
        },
    )
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="error", log_file=None, console=False)
    setup = _prepare(config, layout, logger, 2)
    server = Server(setup["app"], "127.0.0.1", 0, logger=logger)
    server.start()
    try:
        client = Client(server.port)
        status, payload = client.command("config-set", set=["logging.level=debug"])
        assert status == 200, payload
        for key, expected in (
            ("tool.threads", 7),
            ("train.device", "cpu"),
            ("sandbox.timeout_seconds", 30),
        ):
            status, payload = client.command("config", key=key)
            assert payload["data"]["value"] == expected
            assert payload["data"]["source"] == "environment"
        status, payload = client.command("config", key="logging.level")
        assert payload["data"]["value"] == "debug"
        assert payload["data"]["source"] == "file"
    finally:
        server.stop()


def test_metric_helpers():
    record = {"metrics_json": json.dumps({"verify": {"accuracy": 0.4}})}
    assert _metric_of(record) == 0.4
    assert _metric_of({"metrics_json": "{bad"}) == -1.0
    assert _metrics_of({"metrics": {"a": 1}}) == {"a": 1}
    assert _metrics_of({}) == {}
    assert _metrics_of({"metrics_json": "[1]"}) == {}

    assert _matches({"metrics_json": json.dumps({"test": {"accuracy": 0.9}})}, "test.accuracy > 0.5")
    assert not _matches({"metrics_json": json.dumps({"test": {"accuracy": 0.1}})}, "test.accuracy > 0.5")
    assert not _matches({"metrics_json": "{}"}, "accuracy > 0.5")
    with pytest.raises(CommandError):
        _matches({}, "garbage")
    with pytest.raises(CommandError):
        _matches({}, "accuracy > xyz")
    assert not _matches({"metrics_json": json.dumps({"verify": {"accuracy": float("nan")}})}, "accuracy > 0")
