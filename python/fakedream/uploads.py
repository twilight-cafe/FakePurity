"""Remember the original file name of a content-addressed inference input.

Inference inputs are stored as ``infer/data/<sha256>.csv`` so identical bytes are one
file, but reports should still show the name the user uploaded.  A tiny manifest in
``meta/uploads.json`` bridges the two without touching the data directories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import io_error
from .layout import WorkspacePaths, replace_with_retry, temporary_path


def manifest_path(paths: WorkspacePaths) -> Path:
    return paths.root / "meta" / "uploads.json"


def _read(paths: WorkspacePaths) -> dict[str, str]:
    path = manifest_path(paths)
    if not path.is_file():
        return {}
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(document, dict):
        return {}
    return {str(key): str(value) for key, value in document.items()}


def record(paths: WorkspacePaths, digest: str, name: str) -> None:
    document = _read(paths)
    if document.get(digest) == name:
        return
    document[digest] = name
    path = manifest_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    try:
        temporary.write_text(
            json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        replace_with_retry(temporary, path)
    except OSError as exc:  # pragma: no cover - disk level failure
        raise io_error("cannot record the upload name", str(exc)) from exc


def lookup(paths: WorkspacePaths, digest: str, fallback: str = "") -> str:
    return _read(paths).get(digest, fallback)
