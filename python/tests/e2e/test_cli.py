"""End-to-end tests for the command line: flags, banner, lock and disabled events."""

from __future__ import annotations

import http.client
import json

from fakedream import VERSION
from fakedream import cli
from fakedream.layout import Layout
from fakedream.locking import FileLock


def test_cli_flags_and_startup(runtime, capsys):
    root = runtime / "fd_data"

    assert cli.start(["--print", "--data-root", str(root), "--no-log-file"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["version"] == VERSION
    assert printed["data_root"] == str(root.resolve())

    assert cli.start(["--version"]) == 0
    assert VERSION in capsys.readouterr().out
    assert cli.start(["--help"]) == 0
    assert "usage: fakedream" in capsys.readouterr().out

    assert cli.start(["serve"]) == 2
    assert "no commands" in capsys.readouterr().err
    assert cli.start(["--host", "0.0.0.0", "--data-root", str(root)]) == 2
    assert cli.start(["--host", "", "--data-root", str(root)]) == 2
    assert cli.start(["--port", "999999", "--data-root", str(root)]) == 2
    assert cli.start(["--config", str(runtime / "absent.json"), "--data-root", str(root)]) == 2
    # ``threading.Timer`` needs a float delay; a megabyte-sized integer used to
    # crash with an OverflowError traceback instead of an argument error.
    assert cli.start(["--serve-for", "1" + "0" * 400, "--data-root", str(root)]) == 2
    assert "serve-for" in capsys.readouterr().err

    broken = runtime / "broken.json"
    broken.write_text("{oops", encoding="utf-8")
    assert cli.start(["--config", str(broken), "--data-root", str(root)]) == 2

    config_file = runtime / "fakedream.json"
    config_file.write_text(
        json.dumps({"server": {"events_enabled": False}, "logging": {"console": False}}),
        encoding="utf-8",
    )

    observed: list[tuple[int, dict]] = []

    def on_ready(banner: dict) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", banner["port"], timeout=10)
        connection.request("GET", "/v1/events")
        response = connection.getresponse()
        observed.append((response.status, json.loads(response.read())))
        connection.close()

    assert (
        cli.start(
            [
                "--port",
                "0",
                "--data-root",
                str(root),
                "--config",
                str(config_file),
                "--no-log-file",
                "--serve-for",
                "150",
            ],
            on_ready=on_ready,
        )
        == 0
    )
    assert observed and observed[0][0] == 501
    assert observed[0][1]["error"]["code"] == "kNotImplemented"

    layout = Layout(root)
    lock = FileLock(layout.lock_file)
    assert lock.acquire() is True
    try:
        assert cli.start(["--port", "0", "--data-root", str(root), "--no-log-file"]) == 3
    finally:
        lock.release()
    assert capsys.readouterr().err
