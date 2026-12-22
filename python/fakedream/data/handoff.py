"""The hand-off database: three SQLite tables plus a ``meta`` document.

Both stages of preprocessing write through this module, and training, inference and
the read-only previews read back through it, so there is exactly one definition of
"what the model saw".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from ..errors import not_found
from .table import Table, read_sqlite_meta, read_sqlite_table, write_sqlite

SPLITS: tuple[str, ...] = ("train", "verify", "test")


def write_staged(path: Path, tables: dict[str, Table], meta: dict[str, Any]) -> None:
    write_sqlite(path, tables, meta)


def write_handoff(path: Path, tables: dict[str, Table], meta: dict[str, Any]) -> None:
    write_sqlite(path, tables, meta)


def read_meta(path: Path) -> dict[str, Any]:
    return read_sqlite_meta(path)


def table_names(path: Path) -> list[str]:
    from .table import sqlite_table_names

    if not path.is_file():
        return []
    return [name for name in sqlite_table_names(path) if name in SPLITS]


def read_split(path: Path, name: str) -> Table:
    if not path.is_file():
        raise not_found(
            f"hand-off database '{path.name}' does not exist",
            "run preprocess first",
        )
    available = table_names(path)
    if name not in available:
        raise not_found(
            f"the hand-off database has no '{name}' table",
            "available tables: " + ", ".join(available),
        )
    return read_sqlite_table(path, table=name, description=f"hand-off table '{name}'")


def read_all(path: Path, names: Sequence[str] = SPLITS) -> dict[str, Table]:
    return {name: read_split(path, name) for name in names if name in table_names(path)}


def handoff_columns(path: Path) -> Optional[list[dict[str, Any]]]:
    meta = read_meta(path)
    return meta.get("columns")


def source_job(path: Path) -> str:
    return str(read_meta(path).get("source_job", ""))
