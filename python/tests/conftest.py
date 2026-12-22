"""Test fixtures: a real HTTP server inside the test process.

Running the server in-process keeps line coverage honest (the code under test is the
same code the process runs) while still exercising real sockets, real HTTP framing and
the real router.
"""

from __future__ import annotations

import http.client
import io
import json
import shutil
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pytest

from fakedream.cli import _prepare
from fakedream.config import load_config
from fakedream.http.server import Server, _match
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging

RUNTIME = Path(__file__).resolve().parent / ".runtime"

# --------------------------------------------------------------------------
# Coverage of the public surface, recorded while the suite runs
# --------------------------------------------------------------------------
# ``test_parameter_matrix.py`` asserts behaviour; these two records prove that
# *every* declared option and *every* route was actually touched at least once.
# The check runs at session finish (see ``pytest_sessionfinish``) so test order
# does not matter and a new option cannot be added without a test.
RECORDED_OPTIONS: dict[str, set[str]] = defaultdict(set)
RECORDED_REQUESTS: list[tuple[str, str]] = []
DECLARED_ROUTES: set[tuple[str, str]] = set()



class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        json_body: Any = None,
        headers: Optional[dict[str, str]] = None,
    ) -> tuple[int, Any, dict[str, str]]:
        RECORDED_REQUESTS.append((method.upper(), path.split("?", 1)[0]))
        merged = dict(headers or {})
        payload = body
        if json_body is not None:
            payload = json.dumps(json_body).encode("utf-8")
            merged.setdefault("Content-Type", "application/json")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        connection.request(method, path, body=payload, headers=merged)
        response = connection.getresponse()
        raw = response.read()
        content_type = response.getheader("Content-Type", "")
        parsed: Any
        if raw and "json" in content_type:
            parsed = json.loads(raw.decode("utf-8"))
        else:
            parsed = raw
        headers_out = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, parsed, headers_out

    def get(self, path: str, **params: Any) -> tuple[int, Any, dict[str, str]]:
        if params:
            from urllib.parse import urlencode

            path = f"{path}?{urlencode(params)}"
        return self.request("GET", path)

    def post(self, path: str, json_body: Any = None) -> tuple[int, Any, dict[str, str]]:
        return self.request("POST", path, json_body=json_body)

    def delete(self, path: str) -> tuple[int, Any, dict[str, str]]:
        return self.request("DELETE", path)

    def upload(
        self,
        workspace: str,
        data: bytes,
        *,
        target: str = "data",
        name: Optional[str] = None,
        overwrite: bool = False,
    ) -> tuple[int, Any, dict[str, str]]:
        from urllib.parse import urlencode

        query = {"target": target}
        if name:
            query["name"] = name
        if overwrite:
            query["overwrite"] = "1"
        return self.request(
            "POST",
            f"/v1/workspaces/{workspace}/files?{urlencode(query)}",
            body=data,
            headers={"Content-Type": "application/octet-stream"},
        )

    # -- convenience -----------------------------------------------------
    def command(self, command_name: str, **args: Any) -> tuple[int, Any]:
        RECORDED_OPTIONS[command_name].update(args)
        status, payload, _ = self.post("/v1/command", {"command": command_name, "args": args})
        return status, payload

    def ok(self, command_name: str, **args: Any) -> dict[str, Any]:
        status, payload = self.command(command_name, **args)
        assert status == 200, f"{command_name} failed: {payload}"
        assert payload["ok"] is True, payload
        return payload["data"]

    def workspace(self, name: str = "demo") -> str:
        status, payload, _ = self.post("/v1/workspaces", {"name": name})
        assert status == 201, payload
        return name


@pytest.fixture()
def runtime() -> Path:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path = RUNTIME / uuid.uuid4().hex
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture()
def service(runtime: Path):
    data_root = runtime / "fd_data"
    config = load_config(data_root=data_root, env={}, overrides={})
    layout = Layout(config.data_root)
    layout.ensure()
    logger = configure_logging(level="error", log_file=None, console=False)
    setup = _prepare(config, layout, logger, 4)
    for method, parts, _handler in setup["app"].router._routes:  # noqa: SLF001 - the coverage gate needs the table
        DECLARED_ROUTES.add((method, "/" + "/".join(parts)))
    server = Server(setup["app"], "127.0.0.1", 0, logger=logger)
    server.start()
    client = Client(server.port)
    try:
        yield client, setup, config, layout
    finally:
        server.stop()


@pytest.fixture()
def client(service) -> Client:
    return service[0]


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------


def dataset_csv(
    *,
    rows_per_symbol: int = 25,
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    include_part: bool = True,
) -> str:
    """A small, perfectly predictable price dataset.

    ``part`` assigns the first 60% of days to train, the next 20% to verify and the
    rest to test, so a column split and a random split see the same class balance.
    """

    import math

    lines = ["date,symbol,open,close,volume,next_day_up" + (",part" if include_part else "")]
    for index in range(rows_per_symbol):
        date = f"2024-01-{index + 1:02d}" if index < 31 else f"2024-02-{index - 30:02d}"
        for position, symbol in enumerate(symbols):
            base = 100 + position * 10 + math.sin((index + position) / 2.0) * 6
            close = round(base, 2)
            opened = round(base - 0.4, 2)
            volume = 1000 + index * 10 + position * 7
            label = "up" if math.cos((index + position) / 2.0) > 0 else "down"
            part = "train" if index < rows_per_symbol * 0.6 else (
                "verify" if index < rows_per_symbol * 0.8 else "test"
            )
            row = [date, symbol, f"{opened}", f"{close}", str(volume), label]
            if include_part:
                row.append(part)
            lines.append(",".join(row))
    return "\n".join(lines) + "\n"


def upload_dataset(client: Client, workspace: str = "demo", name: str = "prices.csv") -> str:
    status, payload, _ = client.upload(workspace, dataset_csv().encode("utf-8"), name=name)
    assert status == 201, payload
    return name


SPLIT_BY_PART = {
    "by": "column",
    "column": "part",
    "assign": {"train": "train", "verify": "verify", "test": "test"},
}


def prepare_workspace(
    client: Client,
    *,
    name: str = "demo",
    window: int = 1,
    steps: Optional[list] = None,
    bootstrap: Optional[str] = None,
    label: str = "next_day_up",
) -> dict[str, Any]:
    client.workspace(name)
    upload_dataset(client, name)
    chain = list(steps or [{"type": "sort", "params": {"by": ["date", "symbol"]}}])
    if window is not None and window > 1:
        chain.append({"type": "window", "params": {"n": window}})
    chain.append({"type": "split", "params": {"split": SPLIT_BY_PART}})
    return client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label=label,
        ids=["symbol"],
        steps=chain,
    )


SPLIT_RANDOM = {"by": "random", "train": 0.8, "verify": 0.2}


# --------------------------------------------------------------------------
# Session gate: every declared option and every route must be exercised
# --------------------------------------------------------------------------


def _e2e_directory() -> Path:
    return Path(__file__).resolve().parent / "e2e"


def _path_parts(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.strip("/").split("/") if part)


def missing_surface() -> tuple[dict[str, list[str]], list[str]]:
    """Return the options and routes the suite never touched."""

    from fakedream.commands.handlers import SPECS

    missing_options: dict[str, list[str]] = {}
    for spec in SPECS:
        declared = {param.name for param in spec.positionals}
        declared |= {option.name for option in spec.options}
        unseen = declared - RECORDED_OPTIONS.get(spec.name, set())
        if unseen:
            missing_options[spec.name] = sorted(unseen)

    missing_routes: list[str] = []
    for method, pattern in sorted(DECLARED_ROUTES):
        parts = _path_parts(pattern)
        if not any(
            request_method == method and _match(parts, _path_parts(path)) is not None
            for request_method, path in RECORDED_REQUESTS
        ):
            missing_routes.append(f"{method} {pattern}")
    return missing_options, missing_routes


def pytest_sessionfinish(session, exitstatus) -> None:
    """Fail the run when a declared option or route has no end-to-end coverage.

    Only enforced for a run that collected the whole ``tests/e2e`` directory:
    running a single file on purpose must not report the rest of the surface as
    missing.
    """

    if session.config.option.collectonly:  # a collection run never sends a request
        return

    e2e = _e2e_directory().resolve()
    collected = {
        Path(str(item.path)).name
        for item in session.items
        if Path(str(item.path)).parent.resolve() == e2e
    }
    expected = {path.name for path in e2e.glob("test_*.py")}
    if not expected or not expected <= collected:
        return

    missing_options, missing_routes = missing_surface()
    if not missing_options and not missing_routes:
        return

    lines = ["", "end-to-end surface gate: every declared option and route must be used"]
    for command, options in sorted(missing_options.items()):
        lines.append(f"  {command}: options {', '.join(options)}")
    for route in missing_routes:
        lines.append(f"  route {route}")
    report = "\n".join(lines)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(report, red=True)
    else:  # pragma: no cover - the terminal reporter is present in normal runs
        print(report)
    session.exitstatus = 1
