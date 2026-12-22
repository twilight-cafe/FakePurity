"""Reading and writing tabular datasets without losing their original text.

A :class:`Table` carries two parallel views:

* ``frame`` - a typed :class:`pandas.DataFrame` used by preprocessing and training;
* ``raw`` - the original cell text (``None`` for SQL NULL), used whenever a file is
  written back so inference results can be compared line by line with the input.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import pandas as pd

from ..errors import CommandError, ErrorCode, invalid, io_error, preprocess_failed
from ..layout import replace_with_retry, temporary_path
from .kinds import coerce_value, infer_kind, parse_number

TEXT_SUFFIXES = {".csv", ".tsv", ".tab", ".txt"}
SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}
JSON_SUFFIXES = {".json", ".jsonl", ".ndjson"}
PARQUET_SUFFIXES = {".parquet"}
DELIMITERS = {".tsv": "\t", ".tab": "\t"}

#: Characters ``csv.reader`` cannot use as a delimiter; passing one raises a bare
#: ``ValueError`` that used to surface as an internal error.
RESERVED_DELIMITERS = frozenset({'"', "\r", "\n", "\x00"})

#: Row granularity of the read progress: one event per hundred rows.
PROGRESS_ROWS = 100


def delimiter_for(path: Path, explicit: Optional[str]) -> str:
    if explicit is None:
        return DELIMITERS.get(path.suffix.lower(), ",")
    if len(explicit) != 1:
        raise invalid(
            f"delimiter '{explicit}' must be exactly one character",
            "use a single character such as ',' or ';'",
        )
    if explicit in RESERVED_DELIMITERS:
        raise invalid(
            f"delimiter {explicit!r} cannot be used",
            "the CSV parser reserves the quote character, line breaks and NUL",
        )
    return explicit


def is_sqlite(path: Path) -> bool:
    return path.suffix.lower() in SQLITE_SUFFIXES


def _quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _unique_headers(header: Sequence[str]) -> list[str]:
    """Rename repeated or blank headers so every name is unique.

    The suffix must be checked against the names already emitted, not just
    against the raw header: a sheet with ``a,a,a_1`` used to yield two ``a_1``
    columns, and the dict built from them then merged the cells and doubled the
    row count.

    The next suffix is remembered per base name.  Restarting at 1 for every
    duplicate made a 20k-column header (well inside one upload) cost 76 seconds,
    because each duplicate walked every name the previous ones had taken.
    """

    names: list[str] = []
    used: set[str] = set()
    next_suffix: dict[str, int] = {}
    for index, raw in enumerate(header):
        base = (raw or "").strip() or f"column_{index + 1}"
        name = base
        suffix = next_suffix.get(base, 1)
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        next_suffix[base] = suffix
        used.add(name)
        names.append(name)
    return names


def _raw_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


@dataclass
class Table:
    names: list[str]
    kinds: dict[str, str]
    frame: pd.DataFrame
    raw: list[list[Optional[str]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.frame = self.frame.reindex(columns=self.names)
        if not self.raw and len(self.frame) and self.names:
            self.raw = [
                [cell_text(value) for value in row]
                for row in self.frame.itertuples(index=False, name=None)
            ]

    @property
    def row_count(self) -> int:
        return int(len(self.frame))

    def column_values(self, name: str) -> list[Any]:
        return list(self.frame[name])

    def with_frame(self, frame: pd.DataFrame, kinds: Optional[dict[str, str]] = None) -> "Table":
        return Table(list(frame.columns), dict(kinds or {}), frame, [])

    def fingerprint(self) -> str:
        from ..hashing import sha256_text

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.names)
        for row in self.raw:
            writer.writerow(["" if cell is None else cell for cell in row])
        return sha256_text(buffer.getvalue())


def _coerce_column(
    values: Iterable[Any],
    kind: str,
    name: str,
    description: str,
) -> list[Any]:
    converted: list[Any] = []
    for value in values:
        if value is None or value == "":
            converted.append(None)
            continue
        try:
            converted.append(coerce_value(value, kind))
        except ValueError as exc:
            raise preprocess_failed(
                f"column '{name}' of {description} contains a value that is not {kind}",
                f"{value!r}: {exc}",
            ) from exc
    return converted


def _build_frame(names: list[str], columns: dict[str, list[Any]], kinds: dict[str, str]) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for name in names:
        kind = kinds[name]
        values = columns[name]
        if kind == "numeric":
            data[name] = pd.Series([None if v is None else float(v) for v in values], dtype="float64")
        elif kind == "datetime":
            data[name] = pd.to_datetime(pd.Series(values, dtype="object"), errors="coerce")
        else:
            data[name] = pd.Series(values, dtype="object")
    return pd.DataFrame(data)


def read_csv_table(
    path: Path,
    *,
    delimiter: Optional[str] = None,
    null_token: Optional[str] = None,
    max_rows: int = 0,
    kind: Optional[str] = None,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    if not path.is_file():
        raise CommandError(ErrorCode.kNotFound, f"{description} '{path.name}' does not exist")
    separator = delimiter_for(path, delimiter)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise preprocess_failed(
            f"{description} '{path.name}' is not UTF-8 text",
            "re-encode it as UTF-8, or upload it as a SQLite table",
        ) from exc
    except OSError as exc:
        raise io_error(f"cannot read '{path}'", str(exc)) from exc
    try:
        # A blank line is zero fields, not a row of empty cells.  Keeping it
        # would add a phantom all-null row at the end (or turn a leading blank
        # line into an empty header).
        rows = [
            row
            for row in csv.reader(io.StringIO(text, newline=""), delimiter=separator)
            if row
        ]
    except csv.Error as exc:
        raise preprocess_failed(
            f"{description} '{path.name}' is not valid CSV", str(exc)
        ) from exc
    except ValueError as exc:  # pragma: no cover - delimiter_for rejects these first
        raise invalid(f"delimiter '{separator}' cannot be used", str(exc)) from exc
    if not rows:
        raise preprocess_failed(f"{description} '{path.name}' is empty", "no header row")
    header = _unique_headers(rows[0])
    body = rows[1:]
    if max_rows and max_rows > 0:
        body = body[:max_rows]
    width = len(header)
    for index, row in enumerate(body):
        if len(row) != width:
            if len(row) < width:
                row.extend([""] * (width - len(row)))
            else:
                raise preprocess_failed(
                    f"{description} '{path.name}' has a malformed row",
                    f"row {index + 2} has {len(row)} fields, expected {width}",
                )
    raw: list[list[Optional[str]]] = []
    total = len(body)
    report = _row_reporter(on_rows, total)
    report(0)
    for index, row in enumerate(body, start=1):
        raw.append(
            [None if (null_token is not None and cell == null_token) else cell for cell in row]
        )
        report(index)
    per_column: dict[str, list[Any]] = {name: [] for name in header}
    for row in raw:
        for name, cell in zip(header, row):
            per_column[name].append(cell)
    kinds = {name: infer_kind(per_column[name], kind) for name in header}
    typed = {
        name: _coerce_column(
            per_column[name],
            kinds[name],
            name,
            f"{description} '{path.name}'",
        )
        for name in header
    }
    frame = _build_frame(header, typed, kinds)
    return Table(header, kinds, frame, raw)


def _row_reporter(
    on_rows: Optional[Callable[[int, int], None]],
    total: int,
) -> Callable[[int], None]:
    """Report the first row, every hundredth row and the last row."""

    def report(done: int) -> None:
        if on_rows is None:
            return
        if done == total or done % PROGRESS_ROWS == 0:
            on_rows(done, total)

    return report


def sqlite_table_names(path: Path) -> list[str]:
    try:
        connection = sqlite3.connect(path)
    except sqlite3.Error as exc:  # pragma: no cover - OS level failure
        raise io_error(f"cannot open '{path}'", str(exc)) from exc
    try:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            " ORDER BY name"
        ).fetchall()
    except sqlite3.Error as exc:
        raise preprocess_failed(f"'{path.name}' is not a readable SQLite database", str(exc)) from exc
    finally:
        connection.close()
    return [row[0] for row in rows]


def read_sqlite_table(
    path: Path,
    *,
    table: Optional[str] = None,
    max_rows: int = 0,
    kind: Optional[str] = None,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    if not path.is_file():
        raise CommandError(ErrorCode.kNotFound, f"{description} '{path.name}' does not exist")
    names = sqlite_table_names(path)
    if not names:
        raise preprocess_failed(f"{description} '{path.name}' contains no tables")
    if table is None:
        if len(names) > 1:
            raise invalid(
                f"{description} '{path.name}' contains more than one table",
                "choose one with source_table: " + ", ".join(names),
            )
        table = names[0]
    elif table not in names:
        raise invalid(
            f"table '{table}' does not exist in '{path.name}'",
            "available tables: " + ", ".join(names),
        )
    try:
        connection = sqlite3.connect(path)
    except sqlite3.Error as exc:  # pragma: no cover
        raise io_error(f"cannot open '{path}'", str(exc)) from exc
    try:
        cursor = connection.execute(f"SELECT * FROM {_quote_identifier(table)}")
        header = _unique_headers([column[0] for column in cursor.description])
        rows = cursor.fetchall()
    except sqlite3.Error as exc:
        raise preprocess_failed(f"cannot read table '{table}'", str(exc)) from exc
    finally:
        connection.close()
    if max_rows:
        rows = rows[:max_rows]
    raw: list[list[Optional[str]]] = []
    total = len(rows)
    report = _row_reporter(on_rows, total)
    report(0)
    for index, row in enumerate(rows, start=1):
        raw.append([_raw_text(value) for value in row])
        report(index)
    per_column: dict[str, list[Any]] = {name: [] for name in header}
    for row in rows:
        for name, value in zip(header, row):
            per_column[name].append(value)
    kinds = {name: infer_kind(per_column[name], kind) for name in header}
    typed = {
        name: _coerce_column(
            per_column[name],
            kinds[name],
            name,
            f"{description} '{path.name}' table '{table}'",
        )
        for name in header
    }
    frame = _build_frame(header, typed, kinds)
    return Table(header, kinds, frame, raw)


def _python_cell(value: Any) -> Any:
    """A DataFrame cell as a Python value, with every missing marker as None."""

    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):  # pragma: no cover - exotic numpy scalar
            pass
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):  # a list or another array-like cell
        return value


def table_from_dataframe(
    frame: pd.DataFrame,
    *,
    kind: Optional[str] = None,
    max_rows: int = 0,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    """Build a :class:`Table` from an in-memory DataFrame (DataFrame ingestion)."""

    if not isinstance(frame, pd.DataFrame):
        raise invalid(
            "frame must be a pandas DataFrame", f"got {type(frame).__name__}"
        )
    if max_rows and max_rows > 0:
        frame = frame.iloc[:max_rows]
    if len(frame.columns) == 0:
        raise preprocess_failed(f"{description} has no columns")
    names = _unique_headers([str(column) for column in frame.columns])
    frame = frame.copy()
    frame.columns = names
    per_column = {
        name: [_python_cell(value) for value in frame[name].tolist()] for name in names
    }
    kinds = {name: infer_kind(per_column[name], kind) for name in names}
    typed = {
        name: _coerce_column(per_column[name], kinds[name], name, description)
        for name in names
    }
    built = _build_frame(names, typed, kinds)
    raw = [
        [cell_text(value) for value in row]
        for row in built.itertuples(index=False, name=None)
    ]
    report = _row_reporter(on_rows, len(raw))
    report(0)
    report(len(raw))
    return Table(names, kinds, built, raw)


def read_json_table(
    path: Path,
    *,
    max_rows: int = 0,
    kind: Optional[str] = None,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    if not path.is_file():
        raise CommandError(ErrorCode.kNotFound, f"{description} '{path.name}' does not exist")
    lines = path.suffix.lower() in {".jsonl", ".ndjson"}
    try:
        frame = pd.read_json(path, lines=lines)
    except ImportError as exc:  # pragma: no cover - pandas ships the parser
        raise preprocess_failed(
            f"cannot read {description} '{path.name}'", str(exc)
        ) from exc
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        raise preprocess_failed(
            f"{description} '{path.name}' is not valid JSON", str(exc)
        ) from exc
    if not isinstance(frame, pd.DataFrame):
        raise preprocess_failed(
            f"{description} '{path.name}' is not a table", f"got {type(frame).__name__}"
        )
    return table_from_dataframe(
        frame,
        kind=kind,
        max_rows=max_rows,
        description=description,
        on_rows=on_rows,
    )


def read_parquet_table(
    path: Path,
    *,
    max_rows: int = 0,
    kind: Optional[str] = None,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    if not path.is_file():
        raise CommandError(ErrorCode.kNotFound, f"{description} '{path.name}' does not exist")
    try:
        frame = pd.read_parquet(path)
    except ImportError as exc:
        raise preprocess_failed(
            f"cannot read {description} '{path.name}': Parquet needs an engine",
            "install pyarrow or fastparquet in the host environment",
        ) from exc
    except (OSError, ValueError) as exc:
        raise preprocess_failed(
            f"{description} '{path.name}' is not valid Parquet", str(exc)
        ) from exc
    if not isinstance(frame, pd.DataFrame):  # pragma: no cover - engines return a frame
        raise preprocess_failed(
            f"{description} '{path.name}' is not a table", f"got {type(frame).__name__}"
        )
    return table_from_dataframe(
        frame,
        kind=kind,
        max_rows=max_rows,
        description=description,
        on_rows=on_rows,
    )


def read_table(
    path: Path,
    *,
    source_table: Optional[str] = None,
    delimiter: Optional[str] = None,
    null_token: Optional[str] = None,
    max_rows: int = 0,
    kind: Optional[str] = None,
    description: str = "dataset",
    on_rows: Optional[Callable[[int, int], None]] = None,
) -> Table:
    if is_sqlite(path):
        return read_sqlite_table(
            path,
            table=source_table,
            max_rows=max_rows,
            kind=kind,
            description=description,
            on_rows=on_rows,
        )
    if source_table is not None:
        raise invalid(
            f"source_table is only meaningful for SQLite datasets, '{path.name}' is not one"
        )
    suffix = path.suffix.lower()
    if suffix in JSON_SUFFIXES:
        return read_json_table(
            path,
            max_rows=max_rows,
            kind=kind,
            description=description,
            on_rows=on_rows,
        )
    if suffix in PARQUET_SUFFIXES:
        return read_parquet_table(
            path,
            max_rows=max_rows,
            kind=kind,
            description=description,
            on_rows=on_rows,
        )
    return read_csv_table(
        path,
        delimiter=delimiter,
        null_token=null_token,
        max_rows=max_rows,
        kind=kind,
        description=description,
        on_rows=on_rows,
    )


def cell_text(value: Any) -> Optional[str]:
    """Render one typed cell the way it should appear in an output file."""

    if value is None:
        return None
    if isinstance(value, float):
        return _raw_text(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d %H:%M:%S") if value.time() != _MIDNIGHT else value.strftime("%Y-%m-%d")
    return str(value)


_MIDNIGHT = __import__("datetime").time(0, 0)


def write_csv(
    path: Path,
    names: Sequence[str],
    rows: Iterable[Sequence[Optional[str]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(names)
        for row in rows:
            writer.writerow(["" if cell is None else cell for cell in row])
    replace_with_retry(temporary, path)


def write_sqlite(
    path: Path,
    tables: dict[str, Table],
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    connection = sqlite3.connect(temporary)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        import json

        for key, value in sorted(meta.items()):
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                (key, json.dumps(value, ensure_ascii=False, sort_keys=True)),
            )
        for name, table in tables.items():
            definitions = []
            for column in table.names:
                kind = table.kinds.get(column, "text")
                affinity = "REAL" if kind == "numeric" else "TEXT"
                definitions.append(f"{_quote_identifier(column)} {affinity}")
            connection.execute(
                f"CREATE TABLE {_quote_identifier(name)} ({', '.join(definitions)})"
            )
            placeholders = ",".join("?" for _ in table.names)
            payload = []
            for row in table.raw:
                payload.append(
                    [
                        parse_number(cell) if table.kinds.get(name) == "numeric" and cell not in (None, "") else cell
                        for name, cell in zip(table.names, row)
                    ]
                )
            if payload:
                connection.executemany(
                    f"INSERT INTO {_quote_identifier(name)} VALUES ({placeholders})",
                    payload,
                )
        connection.commit()
    finally:
        connection.close()
    replace_with_retry(temporary, path)


def read_sqlite_meta(path: Path) -> dict[str, Any]:
    import json

    if not path.is_file():
        return {}
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute("SELECT key, value FROM meta").fetchall()
    except sqlite3.Error:
        return {}
    finally:
        connection.close()
    meta: dict[str, Any] = {}
    for key, value in rows:
        try:
            meta[key] = json.loads(value)
        except (TypeError, ValueError):
            meta[key] = value
    return meta


def count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)
