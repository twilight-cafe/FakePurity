"""FD-Tab exchange between pandas tables and the preprocessing worker.

A frame crosses the process boundary as JSON Lines: the first line is
``{"names": [...], "kinds": {...}}`` and every following line is one row array.
JSON keeps the three cell states the FD-Tab contract distinguishes -- nil,
the empty string and a number -- which a CSV cannot represent without a
sentinel.  Empty strings stay ``""``, missing cells stay ``null``.

The module also builds :class:`~fakedream.data.table.Table` objects back from a
record so callers never have to know about the wire format.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import pandas as pd

from ..data.table import Table, cell_text
from ..errors import preprocess_failed

KINDS = ("numeric", "text", "boolean", "datetime", "category")


def _cell_record(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            raise preprocess_failed(
                "a cell is not a finite number",
                "Infinity is rejected at the FD-Tab boundary",
            )
        return value
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, pd.Timestamp):
        return cell_text(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            # ``item()`` only unwraps a size-1 array; a script may hand back a
            # whole array in one cell, and that used to raise out of the worker.
            return str(value)
    return str(value)


def record_from_table(table: Table) -> dict[str, Any]:
    """One frame as the JSON-friendly record the worker reads."""

    names = list(table.names)
    kinds = {name: table.kinds.get(name, "text") for name in names}
    rows: list[list[Any]] = []
    if len(table.frame):
        for row in table.frame.itertuples(index=False, name=None):
            rows.append([_cell_record(value, kinds.get(names[index], "text")) for index, value in enumerate(row)])
    return {"names": names, "kinds": kinds, "rows": rows}


def _coerce(value: Any, kind: str, where: str) -> Any:
    if value is None:
        return None
    if kind == "numeric":
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            if isinstance(value, float) and math.isnan(value):
                return None
            return float(value)
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise preprocess_failed(
                f"{where}: value {value!r} is not numeric",
                "cast the column or fix the script output",
            ) from error
        if math.isnan(number):
            return None
        return number
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value)
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
        raise preprocess_failed(f"{where}: value {value!r} is not boolean")
    if kind == "datetime":
        return str(value)
    return value if isinstance(value, str) else str(value)


def table_from_record(record: dict[str, Any]) -> Table:
    """Validate a record and turn it into a table."""

    if not isinstance(record, dict):
        raise preprocess_failed("a frame record must be an object")
    names = record.get("names")
    rows = record.get("rows")
    if not isinstance(names, list) or not names:
        raise preprocess_failed("a frame needs a non-empty names array")
    if not all(isinstance(name, str) and name for name in names):
        raise preprocess_failed("every column name must be a non-empty string")
    if len(set(names)) != len(names):
        raise preprocess_failed("column names must be unique")
    if not isinstance(rows, list):
        raise preprocess_failed("a frame needs a rows array")
    kinds_in = record.get("kinds")
    if kinds_in is None:
        kinds_in = {}
    if not isinstance(kinds_in, dict):
        raise preprocess_failed("frame kinds must be an object")
    kinds = {}
    for name in names:
        kind = kinds_in.get(name, "text")
        if kind not in KINDS:
            raise preprocess_failed(f"column '{name}' has unknown kind '{kind}'")
        kinds[name] = kind
    cells: list[list[Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, list):
            raise preprocess_failed(f"row {index} is not an array")
        if len(row) > len(names):
            raise preprocess_failed(f"row {index} is wider than the header")
        padded = list(row) + [None] * (len(names) - len(row))
        cells.append(
            [
                _coerce(value, kinds[names[position]], f"row {index}, column '{names[position]}'")
                for position, value in enumerate(padded)
            ]
        )
    frame = pd.DataFrame(cells, columns=names)
    for name, kind in kinds.items():
        if kind == "numeric":
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
        elif kind == "boolean":
            frame[name] = frame[name].map(lambda value: None if value is None else bool(value))
        elif kind == "datetime":
            frame[name] = pd.to_datetime(frame[name], errors="coerce", format="mixed")
    return Table(names, kinds, frame, [])


def write_records(path: Path, record: dict[str, Any]) -> None:
    """Write one frame record as JSON Lines."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        header = {"names": record["names"], "kinds": record["kinds"]}
        handle.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
        for row in record["rows"]:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_records(path: Path) -> dict[str, Any]:
    """Read a frame record written by :func:`write_records`."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            header_line = handle.readline()
            if not header_line:
                raise preprocess_failed(f"frame file '{path.name}' is empty")
            header = json.loads(header_line)
            rows = [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        raise preprocess_failed(f"frame file '{path.name}' cannot be read", str(error)) from error
    except json.JSONDecodeError as error:
        raise preprocess_failed(f"frame file '{path.name}' is not valid JSON Lines", str(error)) from error
    if not isinstance(header, dict):
        raise preprocess_failed(f"frame file '{path.name}' has no header object")
    header["rows"] = rows
    return header


def write_table(path: Path, table: Table) -> None:
    write_records(path, record_from_table(table))


def read_table(path: Path) -> Table:
    return table_from_record(read_records(path))


def table_from_frame(
    frame: pd.DataFrame,
    kinds: dict[str, str],
    *,
    raw: Optional[list[list[Optional[str]]]] = None,
) -> Table:
    """Build a table from a pandas frame, keeping the kinds the caller knows."""

    names = list(frame.columns)
    trimmed = frame.reset_index(drop=True)
    resolved = {name: kinds.get(name, "text") for name in names}
    if raw is None:
        raw = [
            [cell_text(value) for value in row]
            for row in trimmed.itertuples(index=False, name=None)
        ]
    return Table(names, resolved, trimmed, raw)


def frames_equal(left: Table, right: Table) -> bool:
    """Compare name, kind and every cell; used by round-trip tests."""

    if left.names != right.names:
        return False
    if {name: left.kinds.get(name) for name in left.names} != {
        name: right.kinds.get(name) for name in right.names
    }:
        return False
    if left.row_count != right.row_count:
        return False
    for name in left.names:
        for a, b in zip(left.frame[name], right.frame[name]):
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, float) or isinstance(b, float):
                if not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=0.0):
                    return False
            elif a != b:
                return False
    return True


def records_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("names") != right.get("names"):
        return False
    if (left.get("kinds") or {}) != (right.get("kinds") or {}):
        return False
    return left.get("rows") == right.get("rows")
