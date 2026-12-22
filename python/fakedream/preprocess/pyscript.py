"""The Python user-script runtime for preprocessing steps.

A script is a module with ``run(ctx, df)``: it receives the split's
:class:`pandas.DataFrame` and a context object, and returns a DataFrame (or
``None`` to keep the frame it was given).  The context carries the step
parameters, the split name, the label column, the seed, a per-run random source
and a ``log`` sink; ``ctx.state`` is a JSON document that travels from the fit
split into the hand-off mapping, exactly as the old Lua context did.

The sandbox is enforced with :func:`sys.addaudithook`: the process may read its
own working directory, the FakeDream package and the Python installation, and it
may write only inside the job directory.  Network, subprocesses, dynamic
libraries and the modules that reach them are refused outright.

The hook is process-global, so it is installed by the worker child (which only
ever runs one job) and never by the parent.  The in-process entry point exists
for tests and for the catalogue's dry runs.
"""

from __future__ import annotations

import ast
import io
import json
import os
import random
import sys
import traceback
from dataclasses import dataclass, field
from functools import partial
from functools import partial
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.kinds import infer_kind
from ..data.table import Table
from ..errors import preprocess_failed, script_rejected
from . import fdtab

SOURCE_BYTES = 256 * 1024
MAX_ROWS = 200_000
MAX_COLUMNS = 1_024
SCRIPT_SECONDS = 60

WRITE_EVENTS = ("wb", "w", "a", "x", "r+", "w+", "a+", "rb+", "wb+")
DENIED_EVENTS = (
    "socket.socket",
    "socket.connect",
    "socket.bind",
    "socket.getaddrinfo",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.dlsym/handle",
    "webbrowser.open",
)
DENIED_IMPORTS = {
    "socket",
    "subprocess",
    "ctypes",
    "multiprocessing",
    "shutil",
    "pickle",
    "shelve",
    "sqlite3",
}


class SandboxViolation(PermissionError):
    """Raised inside the child when a script steps outside its box."""


def _within(path: str, roots: list[str]) -> bool:
    try:
        target = os.path.realpath(path)
    except (OSError, ValueError):
        return False
    for root in roots:
        try:
            if os.path.commonpath([target, os.path.realpath(root)]) == os.path.realpath(root):
                return True
        except ValueError:
            continue
    return False


def _mode_writes(mode: object) -> bool:
    if isinstance(mode, int):
        flags = mode
        return bool(
            flags
            & (
                getattr(os, "O_WRONLY", 1)
                | getattr(os, "O_RDWR", 2)
                | getattr(os, "O_CREAT", 64)
                | getattr(os, "O_APPEND", 1024)
                | getattr(os, "O_TRUNC", 512)
            )
        )
    if isinstance(mode, str):
        return any(token in mode for token in WRITE_EVENTS)
    return True


def check_event(
    event: str,
    args: tuple,
    *,
    write_root: str,
    read_roots: list[str],
    allow_write: Sequence[str] = (),
) -> None:
    """Refuse IO, imports and syscalls a preprocessing script has no business doing."""

    roots = list(read_roots)
    writable = [write_root, *allow_write]
    if event in DENIED_EVENTS:
        raise SandboxViolation(f"the sandbox does not allow {event}")
    if event == "open":
        path = args[0]
        if isinstance(path, bytes):
            path = path.decode("utf-8", "replace")
        if not isinstance(path, (str, os.PathLike)):
            return
        text = os.fspath(path)
        if not text:
            return
        if _mode_writes(args[1]):
            if not _within(text, writable):
                raise SandboxViolation(f"the sandbox only allows writes under {write_root}")
        elif not _within(text, roots + [write_root]):
            raise SandboxViolation(f"the sandbox does not allow reading {text}")
        return
    if event in ("os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.chmod", "os.truncate"):
        for argument in args[:2]:
            if isinstance(argument, str) and not _within(argument, writable):
                raise SandboxViolation(f"the sandbox only allows {event} under {write_root}")
        return
    if event == "import" and args and args[0] in DENIED_IMPORTS:
        raise SandboxViolation(f"the sandbox does not allow importing '{args[0]}'")


def install_audit_hook(
    write_root: str, read_roots: list[str], allow_write: Sequence[str] = ()
) -> None:
    """Register :func:`check_event` on the child's audit stream (once per process)."""

    sys.addaudithook(
        partial(
            check_event,
            write_root=write_root,
            read_roots=list(read_roots),
            allow_write=tuple(allow_write),
        )
    )


def fnv1a(text: str) -> str:
    """FNV-1a 64, the digest ``ctx.hash`` returns (identical to the Lua one)."""

    digest = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        digest ^= byte
        digest = (digest * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


@dataclass
class ScriptContext:
    """What a user script sees as ``ctx``."""

    params: dict[str, Any]
    split: str = "train"
    label: Optional[str] = None
    seed: int = 0
    columns: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)

    def param(self, name: str, default: Any = None) -> Any:
        return self.params.get(name, default)

    def require(self, name: str) -> Any:
        if name not in self.params:
            raise preprocess_failed(f"the step needs the parameter '{name}'")
        return self.params[name]

    def log(self, message: object) -> None:
        self.logs.append(str(message))

    def random(self) -> float:
        return self._random.random()

    def hash(self, text: object) -> str:
        return fnv1a(str(text))


def _check_source(source: str, name: str) -> None:
    if not isinstance(source, str) or not source.strip():
        raise preprocess_failed(
            f"python step '{name}' has no code",
            "store the script again or provide inline source",
        )
    if len(source.encode("utf-8")) > SOURCE_BYTES:
        raise preprocess_failed(
            f"python script '{name}' is too large",
            f"source_bytes is {SOURCE_BYTES}",
        )
    try:
        tree = ast.parse(source, filename=name)
    except SyntaxError as exc:
        raise script_rejected(
            f"python script '{name}' does not compile",
            f"line {exc.lineno}: {exc.msg}",
        ) from exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise script_rejected(
                f"python script '{name}' was rejected",
                "imports are not allowed; use the frame you are given and the helpers "
                "injected into globals (pd, np)",
            )


def _namespace(name: str) -> dict[str, Any]:
    return {
        "__name__": name,
        "__file__": f"<script {name}>",
        "pd": pd,
        "np": np,
    }


def load_entry(source: str, name: str, entry: str):
    _check_source(source, name)
    namespace = _namespace(name)
    exec(compile(source, name, "exec"), namespace)  # noqa: S102 - sandboxed by the caller
    function = namespace.get(entry)
    if function is None or not callable(function):
        raise preprocess_failed(
            f"python script '{name}' has no {entry} function",
            f"define {entry}(ctx, df) and return a DataFrame",
        )
    return function


def _missing(value: Any) -> bool:
    """``pd.isna`` that also answers for a list or an array valued cell."""

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # ``pd.isna([1, 2])`` returns an array, and its truth value is ambiguous;
        # a script may legitimately produce a column of lists or arrays.
        return False


def _kinds_for(table: Table, frame: pd.DataFrame) -> dict[str, str]:
    kinds: dict[str, str] = {}
    for name in frame.columns:
        if name in table.kinds:
            kinds[name] = table.kinds[name]
        else:
            kinds[name] = infer_kind(
                [None if _missing(value) else value for value in frame[name]]
            )
    return kinds


def run_script(
    source: str,
    table: Table,
    params: dict[str, Any],
    *,
    entry: str = "run",
    source_name: str = "inline.py",
    state: Optional[dict[str, Any]] = None,
    split: str = "train",
    label: Optional[str] = None,
    seed: int = 0,
) -> tuple[Table, dict[str, Any], list[str]]:
    """Run one script on one frame and return the new table, state and log lines."""

    function = load_entry(source, source_name, entry)
    context = ScriptContext(
        params=dict(params or {}),
        split=split,
        label=label,
        seed=seed,
        state=dict(state or {}),
    )
    frame = table.frame.copy()
    try:
        produced = function(context, frame)
    except SandboxViolation as exc:
        raise script_rejected(f"python script '{source_name}' left its sandbox", str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - a user script may raise anything
        buffer = io.StringIO()
        traceback.print_exc(file=buffer)
        raise preprocess_failed(
            f"python script '{source_name}' failed: {type(exc).__name__}: {exc}",
            buffer.getvalue().strip().splitlines()[-1] if buffer.getvalue() else "",
        ) from exc
    if produced is None:
        produced = frame
    if not isinstance(produced, pd.DataFrame):
        raise preprocess_failed(
            f"python script '{source_name}' must return a DataFrame",
            f"got {type(produced).__name__}",
        )
    kinds = _kinds_for(table, produced)
    result = fdtab.table_from_frame(produced.reset_index(drop=True), kinds)
    return result, dict(context.state), list(context.logs)


def serialize(value: Any) -> Any:
    """JSON-safe rendering of whatever a script put into its state."""

    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError, RecursionError) as exc:
        # A state document can reference itself (``ctx.state['me'] = ctx.state``)
        # or use a non-string key; ``json.dumps`` then raised out of the worker,
        # which reported it as an internal error instead of a rejected step.
        raise preprocess_failed(
            "the step state is not serialisable as JSON",
            f"{type(exc).__name__}: {exc}",
        ) from exc
