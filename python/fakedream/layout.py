"""Filesystem layout and the single path-safety boundary of the product.

Every path a request can influence is resolved through :class:`Layout`, which
rejects traversal, absolute escapes, symlinks that leave the data root and Windows
device names.  Nothing outside ``fd_data/workspaces/<workspace>/`` is reachable
except the workspace registry directory itself.
"""

from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .errors import invalid, not_found

WORKSPACE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

#: A single name component is 255 bytes on ext4/APFS and 255 UTF-16 units on NTFS;
#: the byte limit is the portable one.
MAX_COMPONENT_BYTES = 255

#: ``MAX_PATH`` is 260 including the terminating NUL, and Windows still applies it
#: unless long paths were enabled machine-wide.
MAX_WINDOWS_PATH = 259

#: ``PATH_MAX`` on Linux, minus the terminating NUL.
MAX_POSIX_PATH = 4095

#: Every framework temporary file carries this prefix; the startup sweep treats
#: it as its own.  An upload must not be allowed to impersonate one.
TEMP_PREFIX = ".tmp-"

#: Directory keys are stable: clients key their inventory views off them.
DIRECTORY_KEYS: tuple[str, ...] = (
    "log",
    "meta",
    "meta/scripts",
    "data",
    "preprocessed",
    "models",
    "evaluations",
    "infer/data",
    "infer/result",
)

PURPOSES: dict[str, str] = {
    "log": "this workspace's run log (NDJSON, one file per job)",
    "meta": "framework bookkeeping (workspace.json, fakedream.db)",
    "meta/scripts": "user preprocessing scripts kept for reproducibility",
    "data": "your datasets; FakeDream only reads here",
    "preprocessed": "split state and the train/verify/test hand-off database",
    "models": "trained models, named by content hash",
    "evaluations": "per-row predictions written when a model is trained",
    "infer/data": "inference inputs, named by content hash",
    "infer/result": "inference results, named by content hash",
}

#: Files the framework owns; they are listed but do not block a delete.
BOOKKEEPING = ("meta/workspace.json", "meta/settings.json", "meta/fakedream.db")


def validate_workspace_name(name: str) -> str:
    if not name or not WORKSPACE_NAME.match(name):
        raise invalid(
            f"workspace name '{name}' is not valid",
            "use 1-64 characters from [A-Za-z0-9_-]",
        )
    lowered = name.lower()
    if lowered in RESERVED_NAMES:
        raise invalid(f"workspace name '{name}' is reserved by the operating system")
    return name


def ensure_within(base: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and guarantee it stays under ``base``."""

    if any(ord(char) < 32 or ord(char) == 127 for char in str(candidate)):
        # ``Path.resolve`` calls ``os.stat``, which raises ValueError for an
        # embedded NUL on POSIX; reject it as bad input instead of a 500.
        raise invalid(f"'{candidate}' contains control characters")
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    if resolved == base_resolved:
        return resolved
    if base_resolved not in resolved.parents:
        raise invalid(
            "path escapes its directory",
            f"{candidate} is outside {base_resolved}",
        )
    return resolved


def ensure_relative(relative: str) -> str:
    """Reject absolute paths and ``..`` segments in a client supplied name."""

    cleaned = relative.replace("\\", "/").strip()
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        raise invalid(f"'{relative}' must be a relative path inside the workspace")
    if any(ord(char) < 32 or ord(char) == 127 for char in cleaned):
        # A NUL byte reaches ``os.stat`` as ValueError on POSIX (a 500).
        raise invalid(f"'{relative}' contains control characters")
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise invalid(f"'{relative}' must not contain '..'")
    return "/".join(parts)


def temporary_path(path: Path) -> Path:
    """A unique sibling for an atomic write.

    Concurrent jobs on one workspace must never share a temporary file: the first
    rename removes it under the second writer.  The ``.tmp-`` prefix is what the
    startup sweep looks for, so leftovers from a crash are still collected.
    """

    token = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    return path.with_name(f"{TEMP_PREFIX}{path.name}.{token}")


def replace_with_retry(source: Path, target: Path, *, timeout: float = 3.0) -> None:
    """Rename ``source`` onto ``target``, waiting out a Windows sharing violation.

    ``os.replace`` fails with ``PermissionError`` while another handle has the
    destination open, which on Windows is *any* concurrent reader (the hand-off
    view, an inference run, the console).  Those readers are short-lived, so a
    bounded retry turns a spurious 500 into a short wait.  On POSIX the first
    attempt always succeeds and no sleep happens.
    """

    deadline = time.monotonic() + timeout
    while True:
        try:
            source.replace(target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` through a sibling temporary file and rename it into place.

    A crash or a full disk leaves the previous file intact instead of a
    half-written JSON document that the next request cannot parse.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    try:
        temporary.write_text(text, encoding="utf-8")
        replace_with_retry(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def safe_filename(name: str) -> str:
    """Take the basename of an uploaded name and validate it."""

    cleaned = name.replace("\\", "/").split("/")[-1].strip()
    if not cleaned or cleaned in (".", ".."):
        raise invalid(f"uploaded file name '{name}' is not usable")
    if any(char in cleaned for char in '<>:"|?*'):
        raise invalid(f"uploaded file name '{name}' contains characters the filesystem rejects")
    if any(ord(char) < 32 or ord(char) == 127 for char in cleaned):
        raise invalid(f"uploaded file name '{name}' contains control characters")
    if cleaned.lower() in RESERVED_NAMES:
        raise invalid(f"uploaded file name '{name}' is reserved by the operating system")
    if cleaned.startswith(TEMP_PREFIX):
        # The startup sweep deletes every ``.tmp-*`` file as a crash leftover;
        # accepting such a name would silently lose the upload on the next start.
        raise invalid(
            f"uploaded file name '{name}' uses the framework's temporary prefix",
            f"names starting with '{TEMP_PREFIX}' are swept at startup; choose another name",
        )
    if cleaned.endswith("."):
        # Windows silently drops the trailing dot, so the name a client reports
        # would not be the name on disk.  Rejecting keeps the two identical.
        raise invalid(
            f"uploaded file name '{name}' ends with a dot",
            "Windows would store it without the dot",
        )
    if len(cleaned.encode("utf-8")) > MAX_COMPONENT_BYTES:
        raise invalid(
            f"uploaded file name '{name}' is too long",
            f"{len(cleaned.encode('utf-8'))} bytes; the limit is {MAX_COMPONENT_BYTES}",
        )
    return cleaned


def ensure_path_fits(path: Path) -> None:
    """Fail before writing when the path (plus its temporary sibling) is too long.

    Windows still applies ``MAX_PATH`` to most processes, and the atomic write
    adds ``.tmp-<name>.<pid>-<token>``; without this check the write raises a bare
    ``FileNotFoundError`` that surfaces as an internal error.
    """

    reserve = len(".tmp-") + 1 + 7 + 1 + 8
    limit = MAX_WINDOWS_PATH if os.name == "nt" else MAX_POSIX_PATH
    name_bytes = len(path.name.encode("utf-8"))
    if name_bytes + reserve > MAX_COMPONENT_BYTES:
        # The temporary sibling adds ``.tmp-`` and a token to the same component;
        # on POSIX the total path check below stays far away from PATH_MAX, so the
        # write itself raised "file name too long" (a 500) instead.
        raise invalid(
            f"the resulting file name is {name_bytes + reserve} bytes long",
            f"a file name plus its temporary sibling may use {MAX_COMPONENT_BYTES} "
            "bytes; use a shorter name",
        )
    projected = len(str(path)) + reserve
    if projected > limit:
        raise invalid(
            f"the resulting path is {projected} characters long",
            f"this data root leaves room for {limit - reserve - len(str(path.parent)) - 1} "
            "characters in a file name; use a shorter name or a shorter data root",
        )


@dataclass(frozen=True)
class WorkspacePaths:
    name: str
    root: Path

    def sub(self, key: str) -> Path:
        return self.root.joinpath(*key.split("/"))

    @property
    def metadata(self) -> Path:
        return self.root / "meta" / "workspace.json"

    @property
    def settings(self) -> Path:
        return self.root / "meta" / "settings.json"

    @property
    def database(self) -> Path:
        return self.root / "meta" / "fakedream.db"

    @property
    def handoff(self) -> Path:
        return self.root / "preprocessed" / "handoff.sqlite"

    @property
    def split_state(self) -> Path:
        return self.root / "preprocessed" / "split.json"

    @property
    def staged(self) -> Path:
        return self.root / "preprocessed" / "staged.sqlite"

    def model_file(self, digest: str) -> Path:
        return self.root / "models" / f"{digest}.model"

    def evaluation_file(self, digest: str) -> Path:
        return self.root / "evaluations" / f"{digest}.jsonl"

    def infer_input(self, digest: str) -> Path:
        return self.root / "infer" / "data" / f"{digest}.csv"

    def infer_result(self, digest: str) -> Path:
        return self.root / "infer" / "result" / f"{digest}.csv"

    def script_file(self, name: str) -> Path:
        return self.root / "meta" / "scripts" / safe_filename(name)

    def log_file(self, job_id: str) -> Path:
        return self.root / "log" / f"{job_id}.ndjson"

    def tmp_job_dir(self, job_id: str) -> Path:
        return self.root / "meta" / "tmp" / job_id


class Layout:
    """Root of the data directory plus workspace lookups."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    # -- bootstrap ------------------------------------------------------
    def ensure(self) -> None:
        for path in (
            self.root,
            self.root / "config",
            self.root / "logs",
            self.root / "workspaces",
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def workspaces_dir(self) -> Path:
        return self.root / "workspaces"

    @property
    def lock_file(self) -> Path:
        return self.root / "fakedream.lock"

    @property
    def log_file(self) -> Path:
        return self.root / "logs" / "fakedream.log"

    @property
    def config_file(self) -> Path:
        return self.root / "config" / "fakedream.json"

    # -- workspaces -----------------------------------------------------
    def workspace(self, name: str) -> WorkspacePaths:
        return WorkspacePaths(validate_workspace_name(name), self.workspaces_dir / name)

    def existing_workspace(self, name: str) -> WorkspacePaths:
        paths = self.workspace(name)
        if not paths.root.exists():
            raise not_found(
                f"workspace '{name}' does not exist",
                "create it first, or list the workspaces with GET /v1/workspaces",
            )
        return paths

    def init_workspace(self, name: str, description: str) -> WorkspacePaths:
        paths = self.workspace(name)
        for key in DIRECTORY_KEYS:
            paths.sub(key).mkdir(parents=True, exist_ok=True)
        (paths.root / "infer" / "data").mkdir(parents=True, exist_ok=True)
        return paths

    def workspace_names(self) -> list[str]:
        if not self.workspaces_dir.exists():
            return []
        names = [
            entry.name
            for entry in self.workspaces_dir.iterdir()
            if entry.is_dir() and WORKSPACE_NAME.match(entry.name)
        ]
        return sorted(names)

    def remove_workspace(self, name: str) -> None:
        paths = self.existing_workspace(name)
        shutil.rmtree(paths.root, ignore_errors=False)

    # -- guarded lookups -------------------------------------------------
    def dataset(self, ws: WorkspacePaths, relative: str) -> Path:
        cleaned = ensure_relative(relative)
        target = ensure_within(ws.sub("data"), ws.sub("data") / cleaned)
        if not target.is_file():
            raise not_found(
                f"dataset '{relative}' does not exist in data/",
                f"looked at {target}",
            )
        return target

    def workspace_file(self, ws: WorkspacePaths, relative: str) -> Path:
        cleaned = ensure_relative(relative)
        target = ensure_within(ws.root, ws.root / cleaned)
        if not target.is_file():
            raise not_found(f"file '{relative}' does not exist in workspace '{ws.name}'")
        return target

    def require_within(self, base: Path, target: Path) -> Path:
        if not target.is_file():
            raise not_found(f"file '{target}' does not exist")
        return ensure_within(base, target)

    def list_datasets(self, ws: WorkspacePaths) -> list[Path]:
        data_dir = ws.sub("data")
        if not data_dir.exists():
            return []
        return sorted(entry for entry in data_dir.iterdir() if entry.is_file())


def is_link(path: Path) -> bool:
    """True for a symlink or a Windows junction.

    ``Path.is_symlink()`` does not recognise a junction point, but both are
    links: following either one would count files that live outside the
    workspace.  ``Path.is_junction`` exists from Python 3.12; older interpreters
    keep the symlink-only behaviour.
    """

    if path.is_symlink():
        return True
    checker = getattr(path, "is_junction", None)
    return bool(checker()) if callable(checker) else False


def has_link(root: Path) -> bool:
    """True when the tree contains a symbolic link or a junction.

    ``os.walk`` treats a junction as an ordinary directory even with
    ``followlinks=False``, so the scan returns as soon as a link is seen instead
    of walking through it.  Copying a workspace must not follow links: a clone
    that descends into one carries files from outside the workspace (or loops
    back into it).
    """

    for current, dirnames, names in os.walk(root):
        directory = Path(current)
        for name in names:
            if is_link(directory / name):
                return True
        for name in dirnames:
            if is_link(directory / name):
                return True
    return False


def _walk_totals(directory: Path) -> tuple[int, int]:
    """Count files and bytes without building the per-file inventory."""

    if is_link(directory) or not directory.is_dir():
        return 0, 0
    files = 0
    total_bytes = 0
    stack = [str(directory)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if not is_link(Path(entry.path)):
                            stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        files += 1
                        total_bytes += entry.stat(follow_symlinks=False).st_size
        except OSError:
            # ``os.walk`` (the inventory path) silently skips a directory it
            # cannot read; the cheap totals must not turn the same condition
            # into a 500 for the workspace list.
            continue
    return files, total_bytes


def directory_totals(paths: WorkspacePaths) -> dict[str, dict[str, object]]:
    """Cheap inventory: the counts the workspace views need, without file lists."""

    summary: dict[str, dict[str, object]] = {}
    for key in DIRECTORY_KEYS:
        directory = paths.sub(key)
        file_count, total_bytes = _walk_totals(directory)
        summary[key] = {
            "path": str(directory),
            "purpose": PURPOSES[key],
            "exists": directory.exists(),
            "file_count": file_count,
            "bytes": total_bytes,
        }
    return summary


def directory_summary(
    paths: WorkspacePaths, keys: Optional[Sequence[str]] = None
) -> dict[str, dict[str, object]]:
    """Inventory of the fixed directories, recursively counted.

    ``keys`` restricts the walk to the directories a caller actually needs,
    which keeps a data-file lookup away from the model and result folders.
    """

    summary: dict[str, dict[str, object]] = {}
    for key in keys or DIRECTORY_KEYS:
        directory = paths.sub(key)
        files: list[dict[str, object]] = []
        total_files = 0
        total_bytes = 0
        if directory.is_dir() and not is_link(directory):
            for current, directories, names in os.walk(directory):
                directories[:] = [
                    name
                    for name in directories
                    if not is_link(Path(current) / name)
                ]
                for name in names:
                    entry = Path(current) / name
                    # A junction is always a directory, so a file can only be a
                    # symlink; checking that is one lstat instead of two.
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    relative = entry.relative_to(paths.root).as_posix()
                    size = entry.stat().st_size
                    files.append(
                        {
                            "name": relative,
                            "bytes": size,
                            "bookkeeping": relative in BOOKKEEPING
                            or relative.endswith((".db-wal", ".db-shm")),
                        }
                    )
                    total_files += 1
                    total_bytes += size
        files.sort(key=lambda item: str(item["name"]))
        summary[key] = {
            "path": str(directory),
            "purpose": PURPOSES[key],
            "exists": directory.exists(),
            "file_count": total_files,
            "bytes": total_bytes,
            "files": files,
            "hidden_files": sum(1 for item in files if item["bookkeeping"]),
        }
    return summary


def count_files(directory: Path) -> int:
    return _walk_totals(directory)[0]


def iter_temporary(paths: WorkspacePaths) -> Iterable[Path]:
    """Crash leftovers the startup sweep removes.

    Link directories are pruned instead of followed: ``rglob`` descends into a
    junction, so the sweep used to delete a ``.tmp-*`` file that lived outside
    the workspace.
    """

    if is_link(paths.root):
        return
    tmp_root = paths.root / "meta" / "tmp"
    for current, dirnames, names in os.walk(paths.root):
        directory = Path(current)
        if directory == tmp_root or tmp_root in directory.parents:
            dirnames[:] = []
            continue
        dirnames[:] = [
            name for name in dirnames if not is_link(directory / name)
        ]
        for name in names:
            if not name.startswith(".tmp-"):
                continue
            entry = directory / name
            if is_link(entry) or not entry.is_file():
                continue
            yield entry
    if tmp_root.exists() and not is_link(tmp_root):
        for child in sorted(tmp_root.iterdir()):
            if not is_link(child):
                yield child


def default_workspace_name(names: Optional[list[str]] = None) -> str:
    return "default" if not names else names[0]
