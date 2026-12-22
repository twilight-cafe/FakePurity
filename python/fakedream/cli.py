"""Command line entry point: ``python -m fakedream``.

The process has no sub-commands.  It starts the HTTP server and stays in the
foreground; every capability lives behind ``POST /v1/command``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

from . import VERSION, build_string
from .commands.handlers import AppContext
from .config import load_config
from .core import WorkspaceService
from .errors import CommandError, ErrorCode, invalid
from .events import EventHub
from .http.routes import build_router
from .http.server import App, Server
from .layout import Layout
from .locking import FileLock
from .logsetup import configure_logging

LOOPBACK = ("127.0.0.1", "::1", "localhost")
DEFAULT_PORT = 8899

HELP_TEXT = """usage: fakedream [options]

FakeDream serves a machine-learning workbench on the loopback interface.
It has no sub-commands; start it and use the HTTP API.

  -H, --host <address>      listen address (127.0.0.1, ::1 or localhost)
  -p, --port <number>       listen port; 0 lets the system choose (default 8899)
  -t, --threads <number>    connection threads (default 4; one is reserved for events)
      --static-root <path>  directory served under / when no API route matches
  -a, --access-log          log every request
      --print               print the effective settings as JSON and exit
      --data-root <path>    where fd_data lives (default: next to the package)
      --config <path>       configuration file (must already exist)
      --log-level <level>   trace|debug|info|warning|error|critical|off
      --no-log-file         do not write logs/fakedream.log
      --serve-for <ms>      stop after this many milliseconds
  -h, --help                show this help and exit
  -v, --version             show the version and exit

examples:
  fakedream --port 8899 --data-root ./fd_data
  fakedream --port 0 --print
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise invalid(f"invalid arguments: {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="fakedream", add_help=False, allow_abbrev=False)
    parser.add_argument("-H", "--host", dest="host")
    parser.add_argument("-p", "--port", dest="port", type=int)
    parser.add_argument("-t", "--threads", dest="threads", type=int)
    parser.add_argument("--static-root", dest="static_root")
    parser.add_argument("-a", "--access-log", dest="access_log", action="store_true")
    parser.add_argument("--print", dest="print_settings", action="store_true")
    parser.add_argument("--data-root", dest="data_root")
    parser.add_argument("--config", dest="config")
    parser.add_argument("--log-level", dest="log_level")
    parser.add_argument("--no-log-file", dest="no_log_file", action="store_true")
    parser.add_argument("--serve-for", dest="serve_for", type=int)
    parser.add_argument("-h", "--help", dest="help", action="store_true")
    parser.add_argument("-v", "--version", dest="version", action="store_true")
    return parser


def default_data_root() -> Path:
    return Path(__file__).resolve().parents[1] / "fd_data"


def parse_arguments(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = build_parser()
    arguments, extras = parser.parse_known_args(list(argv or []))
    if extras:
        raise invalid(
            f"unexpected argument '{extras[0]}'; this build has no commands - "
            "start the server and use the HTTP API"
        )
    if arguments.serve_for is not None:
        try:
            float(arguments.serve_for)
        except OverflowError as exc:
            # ``threading.Timer`` needs a float delay, so an unbounded integer
            # used to escape as an OverflowError traceback after the server was
            # already listening.
            raise invalid(
                "--serve-for is too large to schedule",
                f"{arguments.serve_for} milliseconds cannot become a float",
            ) from exc
    return arguments


def _overrides(arguments: argparse.Namespace) -> dict[str, Any]:
    mapping = {
        "server.host": arguments.host,
        "server.port": arguments.port,
        "server.worker_threads": arguments.threads,
        "server.static_root": arguments.static_root,
        "logging.level": arguments.log_level,
        "data_root": arguments.data_root,
    }
    return {key: value for key, value in mapping.items() if value is not None}


def _validate_host(host: str) -> str:
    if not host:
        raise invalid("the listen address must not be empty")
    if host not in LOOPBACK:
        raise invalid(
            f"refusing to listen on '{host}'",
            "this server is single-machine only; use 127.0.0.1, ::1 or localhost",
        )
    return host


def start(
    argv: Optional[Sequence[str]] = None,
    *,
    on_ready: Optional[Any] = None,
) -> int:
    try:
        arguments = parse_arguments(argv)
    except CommandError as error:
        print(f"error: {error.message}", file=sys.stderr)
        return error.code.exit_code
    if arguments.help:
        print(HELP_TEXT)
        return 0
    if arguments.version:
        print(VERSION)
        return 0

    data_root = Path(arguments.data_root) if arguments.data_root else default_data_root()
    try:
        config = load_config(
            data_root=data_root,
            config_path=Path(arguments.config) if arguments.config else None,
            overrides=_overrides(arguments),
        )
    except CommandError as error:
        print(f"error: {error.message}", file=sys.stderr)
        return error.code.exit_code
    try:
        host = _validate_host(str(config["server.host"]))
    except CommandError as error:
        print(f"error: {error.message}", file=sys.stderr)
        return error.code.exit_code
    port = int(config["server.port"])
    threads = int(config["server.worker_threads"])

    layout = Layout(config.data_root)
    layout.ensure()
    lock = FileLock(layout.lock_file)
    if not lock.acquire():
        print(
            f"error: another fakedream already owns {layout.root}",
            file=sys.stderr,
        )
        return ErrorCode.kConflict.exit_code
    logger = configure_logging(
        level=str(config["logging.level"]),
        log_file=None if arguments.no_log_file else layout.log_file,
        console=bool(config["logging.console"]),
        max_bytes=int(config["logging.max_file_bytes"]),
        max_files=int(config["logging.max_files"]),
    )
    try:
        setup = _prepare(config, layout, logger, threads)
        if arguments.print_settings:
            document = {
                "host": host,
                "port": port,
                "threads": threads,
                "data_root": str(layout.root),
                "static_root": str(config.static_root) if config.static_root else "",
                "config_file": str(config.file_path) if config.file_path else "",
                "version": VERSION,
                "build": build_string(),
                "settings": config.to_json()["settings"],
            }
            print(json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True))
            return 0
        server = Server(
            setup["app"],
            host,
            port,
            logger=logger,
            access_log=bool(arguments.access_log),
        )
        server.start()
        banner = {
            "event": "ready",
            "host": server.host,
            "port": server.port,
            "data_root": str(layout.root),
            "pid": os.getpid(),
            "version": VERSION,
        }
        print(json.dumps(banner, ensure_ascii=False), flush=True)
        logger.info("listening on http://%s:%s", server.host, server.port)
        if on_ready is not None:
            on_ready(banner)
        timer = None
        if arguments.serve_for is not None:
            delay = max(0, int(arguments.serve_for)) / 1000.0
            timer = threading.Timer(delay, server.stop)
            timer.daemon = True
            timer.start()
        try:
            if server._thread is not None:
                server._thread.join()
        except KeyboardInterrupt:
            pass
        finally:
            if timer is not None:
                timer.cancel()
            server.stop()
        return 0
    finally:
        lock.release()


def _prepare(config: Any, layout: Layout, logger: Any, threads: int) -> dict[str, Any]:
    hub = (
        EventHub(
            ring_size=int(config["tool.log_ring_size"]),
            max_subscribers=max(1, threads - 1),
        )
        if config["server.events_enabled"]
        else None
    )
    service = WorkspaceService(layout, config, hub)
    service.recover()
    service.ensure_default()
    context = AppContext(
        layout=layout,
        config=config,
        service=service,
        hub=hub,
        logger=logger,
    )
    app = App(build_router(context), static_root=config.static_root, context=context)
    return {"app": app, "service": service, "hub": hub, "context": context}


def main(argv: Optional[Sequence[str]] = None) -> int:
    return start(argv)


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main(sys.argv[1:]))
