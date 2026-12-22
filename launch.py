#!/usr/bin/env python3
"""Start one FakeDream frontend (and the host it needs), then open it.

Three frontends are available, chosen by the ``ui`` keyword:

* ``dev`` -- ``simple-web/``, the React console on the Vite dev server, which
  reaches the ``python/`` host (``python -m fakedream``) through
  ``fakedream-sdk``;
* ``rel`` -- ``static/``, the V2 static workbench served by the host's
  ``--static-root`` (no Node process);
* ``doc`` -- ``docs/``, the Astro Starlight documentation site on the Astro
  dev server (the host is not needed).

For ``dev``, starting the host and Vite by hand takes two terminals and leaves a
race behind: the console answers before the host has bound its port, so the
first connection fails.  This script owns the order -- start the host, wait for
``GET /v1/health``, start Vite, wait for the dev server, open the console -- and
shuts both down again on Ctrl+C.  ``rel`` only needs the host; ``doc`` only
needs the docs dev server.

The console has no connection form, so the host address travels in the URL
(``/?backend=http://127.0.0.1:8899``); a reload or a bookmark lands on the same
host, and the page goes straight to the first step of the workspace flow.

    python launch.py                          # dev: host 8899, console 5173
    python launch.py rel                      # rel: host 8899 serving static/
    python launch.py doc                      # doc: docs site on 4321
    python launch.py dev --backend-port 9000  # another host, same console
    python launch.py dev --no-browser         # start everything, open nothing
    python launch.py dev -- --access-log      # arguments after ``--`` go to the host

A process that already listens is reused when it identifies itself as ours
(``GET /v1/health`` for the host, ``GET /@vite/client`` for the console, the
static start page for ``rel``, the ``FakeDream`` title for ``doc``) and is left
running on exit; only processes this script started are stopped.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import IO, Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent
PYTHON_DIR = ROOT / "python"
WEB_DIR = ROOT / "simple-web"
SDK_DIR = ROOT / "sdk"
STATIC_DIR = ROOT / "static"
DOCS_DIR = ROOT / "docs"

HOST = "127.0.0.1"
DEFAULT_BACKEND_PORT = 8899
DEFAULT_WEB_PORT = 5173
DEFAULT_DOCS_PORT = 4321

#: The three frontends this launcher can open, in the order shown by ``--help``.
UI_CHOICES = ("dev", "rel", "doc")

#: Readiness probes that only the real thing answers.
HEALTH_PATH = "/v1/health"
VITE_CLIENT_PATH = "/@vite/client"
#: ``static/index.html`` redirects here; a host without ``--static-root`` answers 404.
STATIC_MARKER = b"start-ui/knot/index.html"
#: The Starlight site title; a foreign server on the docs port will not say it.
DOCS_MARKER = b"FakeDream"

#: Output lines kept per child for the "it died before it was ready" report.
TAIL_LINES = 40

#: One lock for the whole console stream: the launcher and one reader thread
#: per child write to it, and a torn line is unreadable.
_OUTPUT_LOCK = threading.Lock()

EXAMPLES = """\
examples:
  python launch.py                       dev: host 8899, console 5173, browser opened
  python launch.py dev                   same as above
  python launch.py rel                   rel: host 8899 serving static/
  python launch.py doc                   doc: docs site on 4321, no host needed
  python launch.py dev --backend-port 9000   a second host on another port
  python launch.py doc --web-port 4400   docs on another port
  python launch.py dev --no-browser      start everything, open nothing
  python launch.py dev -- --access-log   pass the rest of the line to the host

dev opens the React console (simple-web/) through Vite and needs the host;
rel serves the V2 static workbench (static/) from the host's --static-root;
doc starts the Astro dev server for docs/ and does not need the host.

The console has no connection form: it is opened as ?backend=<host> and goes
straight to the first step of the workspace flow.  Ctrl+C stops only the
processes this script started.
"""


class LauncherError(RuntimeError):
    """A prerequisite is missing or a child refused to become ready."""


# ---------------------------------------------------------------------------
# process supervision
# ---------------------------------------------------------------------------


class Child:
    """A supervised child process whose output is echoed with a prefix."""

    def __init__(self, name: str, command: Sequence[str], cwd: Path, env: dict[str, str]) -> None:
        self.name = name
        self.command = list(command)
        self._tail: list[str] = []
        self._lock = threading.Lock()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.process: subprocess.Popen[str] = subprocess.Popen(
            self.command,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        stream = self.process.stdout
        if stream is not None:
            threading.Thread(target=self._pump, args=(stream,), daemon=True).start()

    def _pump(self, stream: IO[str]) -> None:
        try:
            for line in stream:
                text = line.rstrip("\r\n")
                if not text:
                    continue
                with self._lock:
                    self._tail.append(text)
                    del self._tail[:-TAIL_LINES]
                _emit(f"[{self.name}] {text}")
        finally:
            stream.close()

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    @property
    def returncode(self) -> int | None:
        return self.process.poll()

    def tail(self, limit: int = TAIL_LINES) -> str:
        with self._lock:
            lines = list(self._tail[-limit:])
        return "\n".join(f"    {line}" for line in lines)

    def stop(self, grace: float = 8.0) -> None:
        """Ask the child to exit, then escalate: signal, terminate, kill."""

        if not self.running:
            return
        self._ask_to_stop()
        try:
            self.process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
        self.process.terminate()
        try:
            self.process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
        self.process.kill()
        try:
            self.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            # A child the system will not reap must not take the launcher down.
            return

    def _ask_to_stop(self) -> None:
        try:
            if os.name == "nt":
                # The child owns a process group, so Ctrl+C from the console
                # never reaches it; Ctrl+Break is the polite equivalent.
                self.process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self.process.send_signal(signal.SIGINT)
        except (OSError, ValueError):
            self.process.terminate()


def _environment(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(extra)
    return env


def _emit(line: str) -> None:
    with _OUTPUT_LOCK:
        print(line, flush=True)


def _echo(message: str) -> None:
    _emit(f"[launch] {message}")


# ---------------------------------------------------------------------------
# probing
# ---------------------------------------------------------------------------


def _get(url: str, timeout: float) -> tuple[int, bytes] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return int(response.status), response.read()
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return None


def host_is_up(port: int) -> dict[str, Any] | None:
    """Return the health document when a FakeDream host answers on ``port``.

    Every route answers with the ``{"ok": true, "data": …}`` envelope, so the
    payload is unwrapped before it is inspected.
    """

    answer = _get(f"http://{HOST}:{port}{HEALTH_PATH}", 1.5)
    if answer is None:
        return None
    status, body = answer
    if status != 200:
        return None
    try:
        envelope = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(envelope, dict) or envelope.get("ok") is not True:
        return None
    payload = envelope.get("data")
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return None
    return payload


def console_is_up(port: int) -> bool:
    """True when a Vite dev server answers: nothing else serves that path."""

    answer = _get(f"http://{HOST}:{port}{VITE_CLIENT_PATH}", 1.5)
    return answer is not None and answer[0] == 200


def static_ui_is_up(port: int) -> bool:
    """True when the host on ``port`` serves the static workbench at ``/``."""

    answer = _get(f"http://{HOST}:{port}/", 1.5)
    return answer is not None and answer[0] == 200 and STATIC_MARKER in answer[1]


def docs_is_up(port: int) -> bool:
    """True when the Astro dev server for ``docs/`` answers on ``port``."""

    answer = _get(f"http://{HOST}:{port}/", 1.5)
    return answer is not None and answer[0] == 200 and DOCS_MARKER in answer[1]


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((HOST, port)) == 0


def wait_until(
    description: str,
    probe: Callable[[], bool],
    child: Child | None,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe():
            return
        if child is not None and not child.running:
            tail = child.tail()
            detail = f"\n{tail}" if tail else ""
            raise LauncherError(
                f"{description} stopped before it was ready "
                f"(exit code {child.returncode}){detail}"
            )
        time.sleep(0.25)
    raise LauncherError(f"gave up after {timeout:.0f}s waiting for {description}")


# ---------------------------------------------------------------------------
# prerequisites
# ---------------------------------------------------------------------------


def resolve_interpreter(explicit: str | None) -> Path:
    if explicit is not None:
        # Absolute on purpose: the host runs with ``python/`` as its working
        # directory, so a relative interpreter would be resolved against it.
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise LauncherError(f"no interpreter at {candidate}")
        return candidate
    for relative in ("Scripts/python.exe", "bin/python"):
        candidate = ROOT / ".venv" / relative
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def ensure_host_imports(interpreter: Path) -> None:
    probe = subprocess.run(
        [str(interpreter), "-c", "import fakedream"],
        cwd=str(PYTHON_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe.returncode == 0:
        return
    detail = (probe.stderr or probe.stdout).strip()
    requirements = PYTHON_DIR / "requirements.txt"
    raise LauncherError(
        f"{interpreter} cannot import fakedream:\n{detail}\n"
        f"install the host dependencies with\n  {interpreter} -m pip install -r {requirements}"
    )


def resolve_node() -> Path:
    found = shutil.which("node")
    if found is None:
        raise LauncherError("node is not on PATH; install Node 18 or newer to run the console")
    return Path(found)


def resolve_vite() -> Path:
    entry = WEB_DIR / "node_modules" / "vite" / "bin" / "vite.js"
    if not entry.is_file():
        raise LauncherError(
            "the console dependencies are missing; install them once with\n"
            f"  cd {WEB_DIR} && npm ci"
        )
    return entry


def resolve_astro() -> Path:
    """The Astro CLI entry point installed under ``docs/node_modules``."""

    package = DOCS_DIR / "node_modules" / "astro" / "package.json"
    if not package.is_file():
        raise LauncherError(
            "the docs dependencies are missing; install them once with\n"
            f"  cd {DOCS_DIR} && npm ci"
        )
    manifest = json.loads(package.read_text(encoding="utf-8"))
    binary = manifest.get("bin")
    if isinstance(binary, dict):
        binary = binary.get("astro")
    if not isinstance(binary, str):
        raise LauncherError(f"{package} declares no astro binary")
    entry = (package.parent / binary).resolve()
    if not entry.is_file():
        raise LauncherError(f"the astro entry point is missing: {entry}")
    return entry


def ensure_sdk_build() -> None:
    """``simple-web`` links ``fakedream-sdk`` to ``sdk/``; its build must exist."""

    entry = SDK_DIR / "dist" / "index.js"
    if entry.is_file():
        return
    npm = shutil.which("npm")
    if npm is None:
        raise LauncherError(
            "sdk/dist is missing and npm is not on PATH; run `cd sdk && npm ci && npm run build`"
        )
    _echo("sdk/dist is missing; building fakedream-sdk for the console")
    completed = subprocess.run([npm, "run", "build"], cwd=str(SDK_DIR))
    if completed.returncode != 0 or not entry.is_file():
        raise LauncherError(
            "building fakedream-sdk failed; run `cd sdk && npm run build` to see why"
        )


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def host_command(
    interpreter: Path,
    port: int,
    data_root: Path | None,
    extra: Sequence[str],
    static_root: Path | None = None,
) -> list[str]:
    command = [str(interpreter), "-m", "fakedream", "--port", str(port)]
    if static_root is not None:
        command.extend(["--static-root", str(static_root)])
    if data_root is not None:
        command.extend(["--data-root", str(data_root)])
    command.extend(extra)
    return command


def web_command(node: Path, vite: Path, port: int) -> list[str]:
    return [
        str(node),
        str(vite),
        "--host",
        HOST,
        "--port",
        str(port),
        "--strictPort",
        "--clearScreen",
        "false",
    ]


def docs_command(node: Path, astro: Path, port: int) -> list[str]:
    return [
        str(node),
        str(astro),
        "dev",
        "--host",
        HOST,
        "--port",
        str(port),
    ]


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def _check_data_root(health: dict[str, Any], requested: Path | None) -> None:
    running = health.get("data_root")
    if requested is None or not isinstance(running, str) or not running:
        return
    if Path(running) != requested:
        _echo(f"warning: the running host uses {running}, not {requested}")


def _open_browser(url: str) -> None:
    _echo(f"opening {url}")
    try:
        launched = webbrowser.open(url)
    except webbrowser.Error:
        launched = False
    if not launched:
        _echo("the system opened no browser; visit the address above")


def _hold(children: Sequence[Child]) -> str:
    """Block until Ctrl+C or until one of the owned children dies."""

    while True:
        time.sleep(0.3)
        for child in children:
            if not child.running:
                return f"{child.name} stopped with exit code {child.returncode}"


def _stop(children: Sequence[Child]) -> None:
    for child in reversed(list(children)):
        if not child.running:
            continue
        _echo(f"stopping {child.name} ...")
        try:
            child.stop()
        except KeyboardInterrupt:
            # A second Ctrl+C means "stop asking": take the child down now.
            child.process.kill()


def _install_signal_handlers() -> None:
    """Route Ctrl+Break and SIGTERM through the cleanup Ctrl+C already uses.

    Without this the console default applies, and the launcher dies between the
    processes it started, leaving them listening on their ports.
    """

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    for name in ("SIGBREAK", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            signal.signal(number, interrupt)
        except (OSError, ValueError):
            continue


def _finish_launch(children: Sequence[Child], url: str, options: argparse.Namespace) -> int:
    """Open the browser and block until Ctrl+C or until a started child dies."""

    if options.no_browser:
        _echo("skipping the browser (--no-browser)")
    else:
        _open_browser(url)

    if children:
        _echo("Ctrl+C stops the processes this script started.")
    else:
        _echo("everything was already running; Ctrl+C leaves it alone.")

    try:
        reason = _hold(children)
    except KeyboardInterrupt:
        _echo("interrupted")
        return 0
    _echo(f"{reason}; shutting down")
    return 1


def launch(options: argparse.Namespace) -> int:
    if options.ui == "doc":
        return launch_docs(options)
    return launch_workbench(options)


def launch_workbench(options: argparse.Namespace) -> int:
    """Start the host and the frontend it serves: the console (dev) or static (rel)."""

    interpreter = resolve_interpreter(options.python)
    ensure_host_imports(interpreter)

    static_root: Path | None = None
    node: Path | None = None
    vite: Path | None = None
    if options.ui == "rel":
        static_root = STATIC_DIR
        if not static_root.is_dir():
            raise LauncherError(f"the static workbench directory is missing: {static_root}")
    else:
        node = resolve_node()
        vite = resolve_vite()
        ensure_sdk_build()

    backend_port: int = options.backend_port
    data_root = Path(options.data_root).expanduser().resolve() if options.data_root else None
    host_url = f"http://{HOST}:{backend_port}"

    _echo(f"ui      {options.ui} ({'static' if options.ui == 'rel' else 'simple-web'})")
    _echo(f"host    {host_url}")
    if options.ui == "dev":
        _echo(f"console http://{HOST}:{options.web_port}/")

    children: list[Child] = []
    try:
        health = host_is_up(backend_port)
        if health is not None:
            if static_root is not None and not static_ui_is_up(backend_port):
                raise LauncherError(
                    f"the host already on {host_url} does not serve the static workbench; "
                    "stop it or choose another port with --backend-port"
                )
            _echo(f"reusing the host on {host_url} (pid {health.get('pid')})")
            _check_data_root(health, data_root)
        else:
            if port_in_use(backend_port):
                raise LauncherError(
                    f"{HOST}:{backend_port} is taken by another program; "
                    "choose a free port with --backend-port"
                )
            _echo("starting the host ...")
            started = time.monotonic()
            host_child = Child(
                "host",
                host_command(
                    interpreter,
                    backend_port,
                    data_root,
                    options.backend_args,
                    static_root,
                ),
                PYTHON_DIR,
                _environment(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
            )
            children.append(host_child)
            wait_until(
                "the host",
                lambda: host_is_up(backend_port) is not None,
                host_child,
                options.timeout,
            )
            _echo(f"host ready in {time.monotonic() - started:.1f}s")

        if options.ui == "rel":
            if not static_ui_is_up(backend_port):
                raise LauncherError(
                    f"the host on {host_url} is not serving the static workbench at /"
                )
            url = f"{host_url}/"
        else:
            assert node is not None and vite is not None
            web_port: int = options.web_port
            console_url = f"http://{HOST}:{web_port}/"
            if console_is_up(web_port):
                _echo(f"reusing the console on {console_url}")
            else:
                if port_in_use(web_port):
                    raise LauncherError(
                        f"{HOST}:{web_port} is taken by another program; "
                        "choose a free port with --web-port"
                    )
                _echo("starting the console ...")
                started = time.monotonic()
                web_child = Child(
                    "web",
                    web_command(node, vite, web_port),
                    WEB_DIR,
                    _environment(),
                )
                children.append(web_child)
                wait_until(
                    "the console",
                    lambda: console_is_up(web_port),
                    web_child,
                    options.timeout,
                )
                _echo(f"console ready in {time.monotonic() - started:.1f}s")
            # The console has no connection form: the address travels in the URL
            # and is remembered, so a reload stays on this host.
            url = f"{console_url}?backend={urllib.parse.quote(host_url, safe='')}"

        return _finish_launch(children, url, options)
    finally:
        _stop(children)


def launch_docs(options: argparse.Namespace) -> int:
    """Start the Astro dev server for ``docs/`` and open it; the host is not needed."""

    node = resolve_node()
    astro = resolve_astro()
    port: int = options.web_port
    url = f"http://{HOST}:{port}/"

    _echo("ui      doc (docs)")
    _echo(f"docs    {url}")

    children: list[Child] = []
    try:
        if docs_is_up(port):
            _echo(f"reusing the docs site on {url}")
        else:
            if port_in_use(port):
                raise LauncherError(
                    f"{HOST}:{port} is taken by another program; "
                    "choose a free port with --web-port"
                )
            _echo("starting the docs site ...")
            started = time.monotonic()
            docs_child = Child("docs", docs_command(node, astro, port), DOCS_DIR, _environment())
            children.append(docs_child)
            wait_until(
                "the docs site",
                lambda: docs_is_up(port),
                docs_child,
                options.timeout,
            )
            _echo(f"docs ready in {time.monotonic() - started:.1f}s")

        return _finish_launch(children, url, options)
    finally:
        _stop(children)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch.py",
        description="Start one FakeDream frontend (and the host it needs), then open it.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "ui",
        nargs="?",
        default="dev",
        choices=UI_CHOICES,
        metavar="{dev,rel,doc}",
        help=(
            "frontend to open: dev = simple-web console, rel = static workbench, "
            "doc = docs site (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--backend-port",
        type=int,
        default=None,
        metavar="PORT",
        help=f"port for the Python host, used by dev and rel (default: {DEFAULT_BACKEND_PORT})",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        metavar="PORT",
        help=(
            f"port for the frontend dev server (default: {DEFAULT_WEB_PORT} for dev, "
            f"{DEFAULT_DOCS_PORT} for doc; rel is served by the host port)"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="PATH",
        help="data root handed to the host, used by dev and rel (default: python/fd_data)",
    )
    parser.add_argument(
        "--python",
        default=None,
        metavar="PATH",
        help=(
            "interpreter that can import fakedream, used by dev and rel "
            "(default: .venv at the repository root)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        metavar="SECONDS",
        help="how long a process may take to become ready (default: %(default)s)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="start everything without opening a browser",
    )
    return parser


def split_passthrough(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Everything after a bare ``--`` belongs to the host."""

    arguments = list(argv)
    if "--" in arguments:
        index = arguments.index("--")
        return arguments[:index], arguments[index + 1 :]
    return arguments, []


def _reject_unused(options: argparse.Namespace, flags: dict[str, str]) -> None:
    """Refuse an option that has no meaning for the selected frontend."""

    for attribute, flag in flags.items():
        if getattr(options, attribute) is not None:
            raise LauncherError(f"{flag} does not apply to '{options.ui}'")


def parse_options(argv: Sequence[str]) -> argparse.Namespace:
    own, passthrough = split_passthrough(argv)
    options = build_parser().parse_args(own)
    for name in ("backend_port", "web_port"):
        value = getattr(options, name)
        if value is not None and not 1 <= value <= 65535:
            raise LauncherError(f"--{name.replace('_', '-')} must be between 1 and 65535")
    if options.ui == "doc":
        _reject_unused(
            options,
            {"backend_port": "--backend-port", "data_root": "--data-root", "python": "--python"},
        )
        if passthrough:
            raise LauncherError("arguments after '--' go to the host, which 'doc' does not start")
    elif options.ui == "rel":
        _reject_unused(options, {"web_port": "--web-port"})

    if options.ui == "dev":
        options.backend_port = options.backend_port or DEFAULT_BACKEND_PORT
        options.web_port = options.web_port or DEFAULT_WEB_PORT
        if options.backend_port == options.web_port:
            raise LauncherError("the host and the console cannot share a port")
    elif options.ui == "rel":
        options.backend_port = options.backend_port or DEFAULT_BACKEND_PORT
        options.web_port = None
    else:
        options.backend_port = None
        options.web_port = options.web_port or DEFAULT_DOCS_PORT
    options.backend_args = passthrough
    return options


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    _install_signal_handlers()
    try:
        return launch(parse_options(arguments))
    except LauncherError as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
