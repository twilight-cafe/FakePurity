"""Command-level conformance: the Python host replays every contract fixture.

Each fixture declares the status, the ``ok`` flag and the error code it expects,
so a divergence names the fixture instead of pointing at the harness.  Running
the same requests against the real host is what keeps ``contract/`` honest:
the JSON documents are the specification, the server is the implementation, and
this suite is the comparison.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "contract" / "fixtures"
COMMANDS_DIR = FIXTURES / "commands"
ERRORS_DIR = FIXTURES / "errors"
CONTRACT = ROOT / "contract"


def python_command() -> list[str]:
    return [
        sys.executable,
        "-m",
        "fakedream",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--no-log-file",
    ]


@contextmanager
def serve(data_root: Path) -> Iterator[str]:
    """Start the Python host on an ephemeral port and yield its base URL."""

    command = python_command() + ["--data-root", str(data_root)]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "python")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    try:
        line = process.stdout.readline()
        if not line:
            stderr = process.stderr.read() if process.stderr else ""
            pytest.fail(f"python host did not start: {stderr[:400]}")
        banner = json.loads(line)
        yield f"http://127.0.0.1:{banner['port']}"
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            process.kill()


def post(base: str, path: str, body) -> tuple[int, dict]:
    payload = body if isinstance(body, str) else json.dumps(body)
    request = urllib.request.Request(
        base + path,
        data=payload.encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    return _send(request)


def get(base: str, path: str) -> tuple[int, dict]:
    return _send(urllib.request.Request(base + path, method="GET"))


def _send(request: urllib.request.Request) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def dispatch(base: str, fixture: dict) -> tuple[int, dict]:
    return post(base, "/v1/command", {"name": fixture["command"], "args": fixture["args"]})


def upload(base: str, workspace: str, entry: dict) -> None:
    data = (FIXTURES / entry["path"]).read_bytes()
    query = urllib.parse.urlencode({"target": entry["target"], "name": entry["name"]})
    request = urllib.request.Request(
        f"{base}/v1/workspaces/{workspace}/files?{query}",
        data=data,
        headers={"content-type": "application/octet-stream"},
        method="POST",
    )
    status, document = _send(request)
    assert status in (200, 201), f"upload failed: {status} {document}"


def instantiate(fixture: dict) -> dict:
    """Give every fixture its own workspace so parametrised runs cannot collide."""

    original = fixture.get("workspace")
    if not original:
        return fixture
    replacement = f"{original}-{uuid.uuid4().hex[:8]}"

    def rename(value):
        if isinstance(value, dict):
            return {key: rename(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rename(item) for item in value]
        return replacement if value == original else value

    return rename(fixture)


def prepare(base: str, fixture: dict) -> None:
    workspace = fixture.get("workspace")
    if workspace:
        status, document = post(base, "/v1/workspaces", {"name": workspace})
        assert status in (200, 201), f"workspace create failed: {status} {document}"
        for entry in fixture.get("files", []):
            upload(base, workspace, entry)
    for step in fixture.get("setup", []):
        status, document = post(
            base, "/v1/command", {"name": step["command"], "args": step["args"]}
        )
        assert status == 200, f"setup '{step['command']}' failed: {status} {document}"
        assert document["ok"] is True, document


def check(fixture: dict, status: int, document: dict, where: str) -> None:
    expect = fixture["expect"]
    assert status == expect["status"], f"{where}: status {status} != {expect['status']}"
    assert document["ok"] is expect["ok"], where
    if expect["ok"]:
        data = document["data"]
        for key, value in expect.get("contains", {}).items():
            assert data[key] == value, f"{where}: data.{key} = {data[key]!r}"
        for key in expect.get("has", []):
            assert key in data, f"{where}: data has no '{key}'"
        for key in expect.get("non_empty", []):
            assert data[key], f"{where}: data.{key} is empty"
    else:
        error = document["error"]
        assert error["code"] == expect["error"], f"{where}: {error['code']}"
        if "message" in expect:
            assert error["message"] == expect["message"], f"{where}: {error['message']!r}"


def command_fixtures() -> list[Path]:
    return sorted(COMMANDS_DIR.glob("*/*.json"))


def fixture_id(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


@pytest.fixture(scope="module")
def python_base(tmp_path_factory) -> Iterator[str]:
    with serve(tmp_path_factory.mktemp("python-conformance")) as base:
        yield base


@pytest.mark.parametrize("path", command_fixtures(), ids=fixture_id)
def test_the_host_matches_every_command_fixture(path: Path, python_base: str) -> None:
    fixture = instantiate(json.loads(path.read_text(encoding="utf-8")))
    prepare(python_base, fixture)
    status, document = dispatch(python_base, fixture)
    check(fixture, status, document, fixture_id(path))


TRIGGERED = sorted(
    path
    for path in ERRORS_DIR.glob("*.json")
    if "request" in json.loads(path.read_text(encoding="utf-8"))
)


@pytest.mark.parametrize("path", TRIGGERED, ids=lambda path: path.stem)
def test_error_triggers_return_the_declared_code(path: Path, python_base: str) -> None:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    request = fixture["request"]
    if request["method"] == "GET":
        status, document = get(python_base, request["path"])
    else:
        status, document = post(python_base, request["path"], request["body"])
    assert status == fixture["http"], f"{path.stem}: {status}"
    assert document["ok"] is False
    assert document["error"]["code"] == fixture["code"]
    assert document["error"]["number"] == fixture["number"]


def test_version_negotiates_the_model_format(python_base: str) -> None:
    status, document = get(python_base, "/v1/version")
    assert status == 200
    data = document["data"]
    assert data["api"] == "1"
    assert data["model_format"] == "fakedream-model/2"
    assert data["abi"] == 1


def test_the_live_command_catalog_matches_commands_json(python_base: str) -> None:
    status, live = get(python_base, "/v1/commands")
    assert status == 200
    declared = json.loads((CONTRACT / "commands.json").read_text(encoding="utf-8"))
    live_commands = {item["name"]: item for item in live["data"]["commands"]}
    declared_commands = {item["name"]: item for item in declared["commands"]}
    assert sorted(live_commands) == sorted(declared_commands)
    assert live["data"]["aliases"] == declared["aliases"]
    for name, declared_command in declared_commands.items():
        live_command = live_commands[name]
        assert live_command["synopsis"] == declared_command["synopsis"], name
        assert live_command["scope_workspace"] is declared_command["scope_workspace"], name
        assert [option["name"] for option in live_command["options"]] == [
            option["name"] for option in declared_command["options"]
        ], name


def test_an_unknown_route_is_a_404_envelope(python_base: str) -> None:
    status, document = get(python_base, "/v1/nope")
    assert status == 404
    assert document["ok"] is False
    assert document["error"]["code"] == "kNotFound"


def test_health_reports_a_ready_server(python_base: str) -> None:
    status, document = get(python_base, "/v1/health")
    assert status == 200
    assert document["data"]["status"] == "ok"


def test_a_fresh_server_starts_quickly(python_base: str) -> None:
    started = time.perf_counter()
    status, _ = get(python_base, "/v1/health")
    assert status == 200
    assert time.perf_counter() - started < 30


def head(base: str, path: str) -> tuple[int, dict]:
    request = urllib.request.Request(base + path, method="HEAD")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, {
            key.lower(): value for key, value in response.getheaders()
        }


def test_workspace_listing_has_the_documented_shape(python_base: str) -> None:
    post(python_base, "/v1/workspaces", {"name": "fx-listing"})
    status, document = get(python_base, "/v1/workspaces")
    assert status == 200
    names = [item["name"] for item in document["data"]["workspaces"]]
    assert "default" in names and "fx-listing" in names
    required = {
        "name",
        "description",
        "path",
        "has_metadata",
        "exists",
        "counts",
        "has_handoff",
        "has_database",
        "stage",
        "is_default",
        "directories",
    }
    assert set(document["data"]["workspaces"][0]) == required


def test_help_text_covers_the_train_command(python_base: str) -> None:
    status, document = get(python_base, "/v1/help?command=train")
    assert status == 200
    assert "train" in document["data"]["text"].lower()


def test_history_without_a_handoff_reports_the_documented_error(python_base: str) -> None:
    status, document = get(python_base, "/v1/history")
    assert status == 400
    assert document["error"]["code"] == "kInvalidArgument"
    post(python_base, "/v1/workspaces", {"name": "fx-history"})
    status, document = get(python_base, "/v1/history?workspace=fx-history")
    assert status == 404
    assert document["error"]["code"] == "kNotFound"


def test_event_stream_announces_ndjson(python_base: str) -> None:
    status, headers = head(python_base, "/v1/events")
    assert status == 200
    assert "ndjson" in headers["content-type"]
