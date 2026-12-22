"""Declarative pandas operations, exposed to users and reused by the pipeline.

A preprocessing step used to be either one of a fixed set of opaque built-ins or
a free-form script.  This module adds the missing middle: a curated catalogue of
pandas calls that a user can compose in the console without writing code.  Every
operation is a thin, documented wrapper around one DataFrame/Series method, so
what the console promises and what pandas does cannot drift apart.

The catalogue is deliberately declarative -- an operation is described by
:class:`~fakedream.spec.ParamSpec` values and executed by a function that
receives a DataFrame -- which keeps the HTTP layer free of ``eval`` and lets the
same description feed the console, request validation and the job documents.

The built-in steps in :mod:`fakedream.preprocess.steps` are pandas recipes with
extra state (fit/transform) and metadata; the primitives they share with the
operations here are :func:`cast_frame`, :func:`translate_expression` and
:func:`cell_text`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from ..data.table import Table
from ..errors import CommandError, invalid
from ..spec import MAX_SEED, ParamSpec, coerce_document
from . import datefeatures, fdtab

KINDS = ("numeric", "text", "boolean", "datetime", "category")
AGGREGATIONS = ("mean", "sum", "min", "max", "count", "median", "std", "var", "first", "last", "nunique")
ROLLING_FUNCTIONS = ("mean", "std", "min", "max", "sum", "median")

#: One taxonomy for the console: the built-in steps and the pandas operations
#: use the same keys, so the library can mix them without a second mapping.
CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("columns", "列与结构", "选择、删除、重命名、新增列和改类型"),
    ("rows", "行与顺序", "过滤、排序、去重、去空和采样"),
    ("missing", "缺失值", "填充和插值"),
    ("numeric", "数值与异常值", "缩放、标准化和数值截断"),
    ("text", "文本清洗", "去空白、大小写和替换"),
    ("datetime", "日期", "解析、日历部件和时间差"),
    ("window", "窗口与滞后", "滚动统计、位移、差分和变化率"),
    ("group", "分组", "分组聚合和每组取样"),
    ("encode", "编码", "独热编码和序号编码"),
    ("select", "特征选择", "方差、相关性和模型选择"),
    ("sample", "采样与权重", "重采样、SMOTE 和样本权重"),
)

#: Operations whose built-in step is the same call with fit/transform state and
#: metadata.  The console shows one card for the pair; the raw operation stays in
#: the catalogue for clients that want the plain pandas semantics.
BUILTIN_EQUIVALENTS: dict[str, str] = {
    "select": "select",
    "drop_columns": "drop",
    "rename_columns": "rename",
    "astype": "cast",
    "sort_values": "sort",
    "drop_duplicates": "dedupe",
    "dropna": "dropna",
    "group_head": "group",
    "fillna": "fill_missing",
    "clip_values": "clip_outliers",
    "encode_categories": "encode",
    "rolling": "date_rolling",
    "dt_parts": "date_calendar",
}


@dataclass
class OpResult:
    """What one operation produced and what the host needs to know about it."""

    frame: pd.DataFrame
    kinds: dict[str, str]
    removed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    updates: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Operation:
    name: str
    category: str
    title: str
    summary: str
    signature: str
    example: str
    params: tuple[ParamSpec, ...]
    apply: Callable[[pd.DataFrame, dict[str, Any], dict[str, str]], OpResult]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "title": self.title,
            "summary": self.summary,
            "signature": self.signature,
            "example": self.example,
            "builtin": BUILTIN_EQUIVALENTS.get(self.name, ""),
            "params": [spec.to_json() for spec in self.params],
        }


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def cell_text(value: Any) -> str:
    """The text a cell shows, with ``None``/``NaN`` becoming an empty string."""

    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def slug(value: Any) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]", "_", cell_text(value))
    return cleaned.strip("_") or "empty"


def translate_expression(text: str) -> str:
    """Accept the spellings people already type: ``&&``, ``||``, ``!``, ``nil``."""

    prepared = text.replace("&&", " and ").replace("||", " or ")
    prepared = re.sub(r"!(?!=)", " not ", prepared)
    prepared = re.sub(r"\bnil\b", "None", prepared)
    prepared = re.sub(r"\btrue\b", "True", prepared)
    prepared = re.sub(r"\bfalse\b", "False", prepared)
    return prepared.strip()


def require_columns(frame: pd.DataFrame, names: Iterable[str]) -> list[str]:
    resolved = list(names)
    for name in resolved:
        if name not in frame.columns:
            raise invalid(
                f"column '{name}' does not exist",
                "available: " + ", ".join(str(column) for column in frame.columns),
            )
    return resolved


def numeric_series(frame: pd.DataFrame, name: str) -> pd.Series:
    require_columns(frame, [name])
    series = frame[name]
    converted = pd.to_numeric(series, errors="coerce")
    if bool((converted.isna() & ~series.isna()).any()):
        raise invalid(f"column '{name}' is not numeric", "cast it to numeric first")
    return converted


def cast_frame(
    frame: pd.DataFrame, kinds: dict[str, str], mapping: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Turn columns into a declared kind, the one rule shared with ``cast``."""

    produced = frame.copy()
    resolved = dict(kinds)
    for name, kind in mapping.items():
        require_columns(produced, [name])
        if kind not in KINDS:
            raise invalid(f"cannot cast '{name}' to unknown kind '{kind}'", "use: " + ", ".join(KINDS))
        series = produced[name]
        if kind == "numeric":
            produced[name] = pd.to_numeric(series, errors="coerce")
        elif kind == "datetime":
            produced[name] = datefeatures.require_datetime(series, name)
        elif kind == "boolean":
            produced[name] = series.map(
                lambda value: None
                if pd.isna(value)
                else cell_text(value).strip().lower() in ("1", "true", "yes", "y")
            )
        elif kind == "text":
            produced[name] = series.map(lambda value: None if pd.isna(value) else cell_text(value))
        resolved[name] = kind
    return produced, resolved


def _column_list(params: dict[str, Any], key: str = "columns") -> list[str]:
    value = params.get(key)
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise invalid(f"{key} needs at least one column")
    seen: list[str] = []
    for name in value:
        text = str(name)
        if text not in seen:
            seen.append(text)
    return seen


def _kind_of(series: Any) -> str:
    if isinstance(series, pd.Series):
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        return "text"
    if isinstance(series, bool):
        return "boolean"
    if isinstance(series, (int, float, np.number)):
        return "numeric"
    return "text"


def _note(frame: pd.DataFrame, before: int, action: str) -> str:
    return f"{action}: kept {len(frame)} of {before} row(s)"


def _reset(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# columns
# ---------------------------------------------------------------------------


def select_columns(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    produced = frame.loc[:, columns].copy()
    return OpResult(produced, {name: kinds.get(name, "text") for name in columns})


def drop_columns(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    keep = [name for name in frame.columns if name not in columns]
    if not keep:
        raise invalid("cannot drop every column", "keep at least one column in the table")
    produced = frame.loc[:, keep].copy()
    return OpResult(
        produced,
        {name: kinds.get(name, "text") for name in keep},
        removed=list(columns),
        notes=[f"dropped {len(columns)} column(s)"],
    )


def rename_columns(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    mapping = params.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise invalid("mapping must be a non-empty object of old name to new name")
    if not all(isinstance(name, str) and name.strip() for name in mapping.values()):
        raise invalid("every new column name must be a non-empty string")
    require_columns(frame, list(mapping))
    renamed = [mapping.get(name, name) for name in frame.columns]
    if len(set(renamed)) != len(renamed):
        raise invalid("renaming would produce duplicate column names")
    produced = frame.rename(columns=dict(mapping))
    resolved = {mapping.get(name, name): kinds.get(name, "text") for name in frame.columns}
    return OpResult(produced, resolved, notes=[f"renamed {len(mapping)} column(s)"])


def assign_column(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    column = str(params.get("column") or "").strip()
    expression = str(params.get("expression") or "").strip()
    if not column:
        raise invalid("assign.column must be a non-empty name")
    if not expression:
        raise invalid("assign.expression must be a non-empty pandas expression")
    try:
        values = frame.eval(translate_expression(expression), engine="python")
    except (KeyError, ValueError, TypeError, NameError) as exc:
        raise invalid(
            f"assign expression could not run: {exc}",
            "use column arithmetic such as close * 2 or close - open",
        ) from exc
    if isinstance(values, pd.DataFrame):
        raise invalid("assign.expression must produce one column, it produced a frame")
    produced = frame.copy()
    produced[column] = values
    resolved = dict(kinds)
    resolved[column] = _kind_of(values)
    return OpResult(produced, resolved, notes=[f"assigned '{column}'"])


def convert_kinds(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    mapping = params.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise invalid("astype.mapping must be a non-empty object of column to kind")
    produced, resolved = cast_frame(frame, kinds, {str(key): str(value) for key, value in mapping.items()})
    return OpResult(produced, resolved, notes=[f"cast {len(mapping)} column(s)"])


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------


def query_rows(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    expression = str(params.get("expression") or "").strip()
    if not expression:
        raise invalid("query.expression must be a non-empty string")
    before = len(frame)
    try:
        produced = frame.query(translate_expression(expression), engine="python")
    except (KeyError, ValueError, TypeError, NameError) as exc:
        raise invalid(
            f"query expression could not run: {exc}",
            "use pandas syntax such as close > 0 and volume > 100",
        ) from exc
    produced = _reset(produced)
    return OpResult(produced, dict(kinds), notes=[_note(produced, before, "query")])


def sort_rows(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    by = require_columns(frame, _column_list(params, "by"))
    ascending = params.get("ascending") is not False
    na_position = str(params.get("na_position") or "last")
    produced = _reset(
        frame.sort_values(
            by=by,
            ascending=ascending,
            na_position=na_position,
            kind="mergesort",
        )
    )
    return OpResult(produced, dict(kinds), notes=[f"sorted by {', '.join(by)}"])


def slice_rows(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    size = int(params.get("n", 5))
    if size < 1:
        raise invalid("slice_rows.n must be at least 1")
    mode = str(params.get("mode") or "head")
    if mode == "sample":
        produced = frame.sample(n=min(size, len(frame)), random_state=int(params.get("seed", 0)))
    elif mode == "tail":
        produced = frame.tail(size)
    else:
        produced = frame.head(size)
    produced = _reset(produced)
    return OpResult(produced, dict(kinds), notes=[f"{mode} {len(produced)} row(s)"])


def drop_duplicates(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    subset = params.get("subset")
    columns = list(frame.columns) if not subset else require_columns(frame, [str(name) for name in subset])
    keep = str(params.get("keep") or "first")
    before = len(frame)
    produced = _reset(frame.drop_duplicates(subset=columns, keep=keep))
    return OpResult(produced, dict(kinds), notes=[_note(produced, before, "drop_duplicates")])


def drop_missing_rows(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    subset = params.get("subset")
    columns = list(frame.columns) if not subset else require_columns(frame, [str(name) for name in subset])
    how = str(params.get("how") or "any")
    before = len(frame)
    produced = _reset(frame.dropna(subset=columns, how=how))
    return OpResult(produced, dict(kinds), notes=[_note(produced, before, "dropna")])


# ---------------------------------------------------------------------------
# missing values
# ---------------------------------------------------------------------------


def fill_missing(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    method = str(params.get("method") or "value")
    produced = frame.copy()
    filled = 0
    for name in columns:
        series = produced[name]
        gaps = series.isna()
        if method == "ffill":
            replacement = series.ffill()
        elif method == "bfill":
            replacement = series.bfill()
        elif method in ("mean", "median"):
            values = numeric_series(produced, name)
            statistic = values.mean() if method == "mean" else values.median()
            replacement = series.fillna(0.0 if pd.isna(statistic) else float(statistic))
        elif method == "mode":
            modes = series.dropna().mode()
            if modes.empty:
                continue
            replacement = series.fillna(modes.iloc[0])
        else:
            value = params.get("value")
            if value is None:
                raise invalid("fillna method=value needs a value")
            filler: Any = value
            if pd.api.types.is_numeric_dtype(series):
                try:
                    filler = float(value)
                except (TypeError, ValueError) as exc:
                    raise invalid(f"column '{name}' is numeric, value must be a number", repr(value)) from exc
            replacement = series.fillna(filler)
        filled += int(gaps.sum())
        produced[name] = replacement
    return OpResult(produced, dict(kinds), notes=[f"filled {filled} missing value(s) with {method}"])


def interpolate_missing(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    method = str(params.get("method") or "linear")
    limit = params.get("limit")
    produced = frame.copy()
    for name in columns:
        numeric_series(produced, name)
        series = produced[name]
        if method == "ffill":
            produced[name] = series.ffill(limit=limit)
        elif method == "bfill":
            produced[name] = series.bfill(limit=limit)
        else:
            produced[name] = series.interpolate(method="linear", limit=limit)
    return OpResult(produced, dict(kinds), notes=[f"interpolated {len(columns)} column(s) ({method})"])


def clip_values(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    lower = params.get("lower")
    upper = params.get("upper")
    if lower is None and upper is None:
        raise invalid("clip_values needs lower, upper or both")
    if lower is not None and upper is not None and float(lower) > float(upper):
        raise invalid("clip_values.lower must not exceed upper")
    produced = frame.copy()
    clipped = 0
    for name in columns:
        values = numeric_series(produced, name)
        below = values < lower if lower is not None else pd.Series(False, index=values.index)
        above = values > upper if upper is not None else pd.Series(False, index=values.index)
        clipped += int(below.sum()) + int(above.sum())
        produced[name] = values.clip(lower=lower, upper=upper)
    return OpResult(produced, dict(kinds), notes=[f"clipped {clipped} value(s)"])


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------


def transform_text(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    method = str(params.get("method") or "strip")
    produced = frame.copy()
    resolved = dict(kinds)
    for name in columns:
        values = produced[name].astype("string")
        if method == "strip":
            produced[name] = values.str.strip()
        elif method == "lower":
            produced[name] = values.str.lower()
        elif method == "upper":
            produced[name] = values.str.upper()
        elif method == "title":
            produced[name] = values.str.title()
        else:
            pattern = params.get("pattern")
            if pattern is None:
                raise invalid("str_transform method=replace needs a pattern")
            produced[name] = values.str.replace(str(pattern), str(params.get("replacement") or ""), regex=False)
        resolved[name] = "text"
    return OpResult(produced, resolved, notes=[f"transformed {len(columns)} text column(s) ({method})"])


# ---------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------


def parse_dates(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    fmt = params.get("format")
    produced = frame.copy()
    resolved = dict(kinds)
    for name in columns:
        parsed = pd.to_datetime(produced[name], errors="coerce", format=str(fmt) if fmt else "mixed")
        if len(parsed) and parsed.isna().all():
            raise invalid(f"column '{name}' cannot be parsed as dates", "check the format or the values")
        produced[name] = parsed
        resolved[name] = "datetime"
    return OpResult(produced, resolved, notes=[f"parsed {len(columns)} date column(s)"])


def date_parts(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    parts = params.get("parts") or ["year", "month", "day", "dayofweek", "week", "quarter"]
    produced = frame.copy()
    resolved = dict(kinds)
    for name in columns:
        added = datefeatures.calendar(produced, name, list(parts))
        for column, values in added.items():
            produced[column] = values
            resolved[column] = "numeric"
    return OpResult(produced, resolved, notes=[f"added calendar parts for {len(columns)} column(s)"])


def date_delta(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    column = str(params.get("column") or "").strip()
    if not column:
        raise invalid("dt_delta.column must be a non-empty name")
    require_columns(frame, [column])
    unit = str(params.get("unit") or "days")
    series = datefeatures.require_datetime(frame[column], column)
    seconds = series.diff().dt.total_seconds()
    values = seconds / 86400.0 if unit == "days" else seconds
    name = f"{column}_delta_{unit}"
    produced = frame.copy()
    produced[name] = values
    resolved = dict(kinds)
    resolved[name] = "numeric"
    return OpResult(produced, resolved, notes=[f"added '{name}'"])


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------


def rolling_features(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    window = int(params.get("window", 3))
    if window < 1:
        raise invalid("rolling.window must be at least 1")
    functions = params.get("functions") or ["mean"]
    min_periods = int(params.get("min_periods", 1))
    exclude_current = params.get("exclude_current") is not False
    produced = frame.copy()
    resolved = dict(kinds)
    for name in columns:
        values = numeric_series(produced, name)
        # The row being predicted must never see itself unless asked to.
        source = values.shift(1) if exclude_current else values
        windowed = source.rolling(window, min_periods=min_periods)
        for function in functions:
            if function not in ("mean", "std", "min", "max", "sum", "median"):
                raise invalid(f"rolling: unknown function '{function}'")
            column = f"{name}_roll{window}_{function}"
            produced[column] = getattr(windowed, function)()
            resolved[column] = "numeric"
    return OpResult(produced, resolved, notes=[f"added rolling feature(s) over {len(columns)} column(s)"])


def shift_features(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    periods = int(params.get("periods", 1))
    if periods < 1:
        raise invalid("shift.periods must be at least 1")
    method = str(params.get("method") or "shift")
    produced = frame.copy()
    resolved = dict(kinds)
    for name in columns:
        values = numeric_series(produced, name)
        if method == "diff":
            column = f"{name}_diff{periods}"
            produced[column] = values.diff(periods)
        elif method == "pct":
            column = f"{name}_pct{periods}"
            produced[column] = values.pct_change(periods, fill_method=None)
        else:
            column = f"{name}_shift{periods}"
            produced[column] = values.shift(periods)
        resolved[column] = "numeric"
    return OpResult(produced, resolved, notes=[f"added {method} feature(s)"])


# ---------------------------------------------------------------------------
# group
# ---------------------------------------------------------------------------


def group_aggregate(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    by = require_columns(frame, _column_list(params, "by"))
    raw = params.get("aggregations")
    if not isinstance(raw, dict) or not raw:
        raise invalid("groupby_agg.aggregations must be a non-empty object of column to function")
    aggregations: dict[str, Any] = {}
    for name, functions in raw.items():
        require_columns(frame, [str(name)])
        values = functions if isinstance(functions, list) else [functions]
        if not values:
            raise invalid(f"groupby_agg has no function for '{name}'")
        for function in values:
            if function not in AGGREGATIONS:
                raise invalid(f"groupby_agg: unknown function '{function}'", "use: " + ", ".join(AGGREGATIONS))
        aggregations[str(name)] = values[0] if len(values) == 1 else [str(item) for item in values]
    dropna = params.get("dropna") is not False
    produced = frame.groupby(by, dropna=dropna, sort=False).agg(aggregations)
    produced.columns = _flatten_columns(produced.columns)
    produced = _reset(produced.reset_index())
    resolved: dict[str, str] = {}
    for name in produced.columns:
        if name in by:
            resolved[name] = kinds.get(name, "text")
        else:
            resolved[name] = _kind_of(produced[name])
    return OpResult(produced, resolved, notes=[f"grouped by {', '.join(by)} into {len(produced)} row(s)"])


def _flatten_columns(columns: Any) -> list[str]:
    if not isinstance(columns, pd.MultiIndex):
        return [str(column) for column in columns]
    names: list[str] = []
    for column in columns:
        parts = [str(part) for part in column if str(part) not in ("", "None")]
        names.append("_".join(parts))
    if len(set(names)) != len(names):
        raise invalid("the aggregation produces duplicate column names", "rename one of the aggregated columns")
    return names


def group_head(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    by = require_columns(frame, _column_list(params, "by"))
    size = int(params.get("size", 1))
    if size < 1:
        raise invalid("group_head.size must be at least 1")
    tail = params.get("tail") is True
    drop_short = params.get("drop_short") is not False
    eligible = frame
    if drop_short:
        sizes = frame.groupby(by, dropna=False, sort=False)[by[0]].transform("size")
        eligible = frame[sizes >= size]
    grouped = eligible.groupby(by, dropna=False, sort=False)
    produced = grouped.tail(size) if tail else grouped.head(size)
    produced = _reset(produced)
    return OpResult(produced, dict(kinds), notes=[_note(produced, len(frame), "group_head")])


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------


def encode_categories(frame: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]) -> OpResult:
    columns = require_columns(frame, _column_list(params))
    method = str(params.get("method") or "ordinal")
    maximum = int(params.get("max_categories", 50))
    if maximum < 1:
        raise invalid("encode_categories.max_categories must be at least 1")
    drop_first = params.get("drop_first") is True
    produced = frame.copy()
    resolved = dict(kinds)
    removed: list[str] = []
    updates: dict[str, dict[str, Any]] = {}
    for name in columns:
        texts = produced[name].astype(object).map(cell_text)
        counts = texts.value_counts()
        categories = sorted(list(counts.index)[:maximum])
        if method == "onehot":
            start = 1 if drop_first else 0
            for category in categories[start:]:
                column = f"{name}_{slug(category)}"
                if column in produced.columns:
                    raise invalid(f"one-hot column '{column}' already exists", "rename the source column")
                produced[column] = (texts == category).astype("float64")
                resolved[column] = "numeric"
                updates[column] = {
                    "encoding": "onehot",
                    "params": {"category": category, "source": name},
                }
            produced = produced.drop(columns=[name])
            resolved.pop(name, None)
            removed.append(name)
        else:
            mapping = {category: float(index) for index, category in enumerate(categories)}
            produced[name] = texts.map(lambda text: mapping.get(text, -1.0))
            resolved[name] = "numeric"
            updates[name] = {"encoding": "ordinal", "params": {"categories": categories}}
    verb = "one-hot" if method == "onehot" else "ordinal"
    return OpResult(
        produced,
        resolved,
        removed=removed,
        notes=[f"{verb} encoded {len(columns)} column(s)"],
        updates=updates,
    )


# ---------------------------------------------------------------------------
# the catalogue
# ---------------------------------------------------------------------------

_OPERATIONS: tuple[Operation, ...] = (
    Operation(
        "select",
        "columns",
        "选择列",
        "keep only the listed columns, in the given order",
        "df[columns]",
        "df[['date', 'close', 'volume']]",
        (ParamSpec("columns", "string-list", required=True, description="columns to keep"),),
        select_columns,
    ),
    Operation(
        "drop_columns",
        "columns",
        "删除列",
        "remove columns from the table",
        "df.drop(columns=columns)",
        "df.drop(columns=['raw_text'])",
        (ParamSpec("columns", "string-list", required=True, description="columns to drop"),),
        drop_columns,
    ),
    Operation(
        "rename_columns",
        "columns",
        "重命名列",
        "rename columns with a {old: new} mapping",
        "df.rename(columns=mapping)",
        "df.rename(columns={'close': 'price'})",
        (ParamSpec("mapping", "json", required=True, description="object of old name to new name"),),
        rename_columns,
    ),
    Operation(
        "assign",
        "columns",
        "新增计算列",
        "add a column from a pandas expression over the existing columns",
        "df.assign(name=df.eval(expr))",
        "column=range, expression=close - open",
        (
            ParamSpec("column", "string", required=True, description="name of the new column"),
            ParamSpec("expression", "string", required=True, description="pandas expression, e.g. close / open - 1"),
        ),
        assign_column,
    ),
    Operation(
        "astype",
        "columns",
        "转换列类型",
        "force the kind of one or more columns",
        "df.astype(mapping)",
        "mapping={'close': 'numeric', 'date': 'datetime'}",
        (ParamSpec("mapping", "json", required=True, description="object of column to kind"),),
        convert_kinds,
    ),
    Operation(
        "query",
        "rows",
        "按条件筛选",
        "keep rows matching a pandas query expression",
        "df.query(expression)",
        "close > 0 and volume >= 1000",
        (ParamSpec("expression", "string", required=True, description="pandas query expression"),),
        query_rows,
    ),
    Operation(
        "sort_values",
        "rows",
        "排序",
        "order rows by one or more columns",
        "df.sort_values(by=by, ascending=ascending)",
        "by=['date', 'symbol'], ascending=False",
        (
            ParamSpec("by", "string-list", required=True, description="sort keys"),
            ParamSpec("ascending", "boolean", default=True, description="ascending order"),
            ParamSpec("na_position", "string", default="last", choices=("first", "last"), description="where missing values go"),
        ),
        sort_rows,
    ),
    Operation(
        "slice_rows",
        "rows",
        "取前几行 / 后几行 / 采样",
        "take the head, the tail or a reproducible sample",
        "df.head(n) / df.tail(n) / df.sample(n)",
        "mode=tail, n=20",
        (
            ParamSpec("n", "integer", default=5, minimum=1, description="how many rows"),
            ParamSpec("mode", "string", default="head", choices=("head", "tail", "sample"), description="which rows"),
            ParamSpec("seed", "integer", default=0, maximum=MAX_SEED, description="sample seed"),
        ),
        slice_rows,
    ),
    Operation(
        "drop_duplicates",
        "rows",
        "去除重复行",
        "drop duplicate rows, keeping the first or the last occurrence",
        "df.drop_duplicates(subset=subset, keep=keep)",
        "subset=['date', 'symbol']",
        (
            ParamSpec("subset", "string-list", description="columns that identify a duplicate; default: all"),
            ParamSpec("keep", "string", default="first", choices=("first", "last"), description="which occurrence to keep"),
        ),
        drop_duplicates,
    ),
    Operation(
        "dropna",
        "rows",
        "删除缺失行",
        "drop rows that contain missing values",
        "df.dropna(subset=subset, how=how)",
        "subset=['close', 'volume'], how=any",
        (
            ParamSpec("subset", "string-list", description="columns to inspect; default: all"),
            ParamSpec("how", "string", default="any", choices=("any", "all"), description="drop when any or all are missing"),
        ),
        drop_missing_rows,
    ),
    Operation(
        "fillna",
        "missing",
        "填充缺失值",
        "fill gaps with a constant or a statistic of the column",
        "df[column].fillna(value)",
        "method=median, columns=['volume']",
        (
            ParamSpec("columns", "string-list", required=True, description="columns to fill"),
            ParamSpec("method", "string", default="value", choices=("value", "ffill", "bfill", "mean", "median", "mode"), description="how to fill"),
            ParamSpec("value", "string", description="the constant used by method=value"),
        ),
        fill_missing,
    ),
    Operation(
        "interpolate",
        "missing",
        "线性插值",
        "interpolate missing values in numeric columns",
        "df[column].interpolate(method=method, limit=limit)",
        "columns=['close'], method=linear",
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("method", "string", default="linear", choices=("linear", "ffill", "bfill"), description="interpolation rule"),
            ParamSpec("limit", "integer", minimum=1, description="maximum consecutive gaps to fill"),
        ),
        interpolate_missing,
    ),
    Operation(
        "clip_values",
        "numeric",
        "截断异常值",
        "clip numeric columns to fixed bounds",
        "df[column].clip(lower=lower, upper=upper)",
        "columns=['close'], lower=0",
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("lower", "number", description="lower bound"),
            ParamSpec("upper", "number", description="upper bound"),
        ),
        clip_values,
    ),
    Operation(
        "str_transform",
        "text",
        "文本清洗",
        "strip, change case or replace text",
        "df[column].str.strip()",
        "columns=['symbol'], method=upper",
        (
            ParamSpec("columns", "string-list", required=True, description="text columns"),
            ParamSpec("method", "string", default="strip", choices=("strip", "lower", "upper", "title", "replace"), description="transformation"),
            ParamSpec("pattern", "string", description="text to replace when method=replace"),
            ParamSpec("replacement", "string", description="replacement text"),
        ),
        transform_text,
    ),
    Operation(
        "to_datetime",
        "datetime",
        "解析日期",
        "parse text columns into datetimes",
        "df[column] = pd.to_datetime(df[column])",
        "columns=['date'], format=%Y-%m-%d",
        (
            ParamSpec("columns", "string-list", required=True, description="columns to parse"),
            ParamSpec("format", "string", description="strptime format; default: let pandas infer"),
        ),
        parse_dates,
    ),
    Operation(
        "dt_parts",
        "datetime",
        "日历部件",
        "expand datetime columns into calendar parts",
        "df[column].dt.year",
        "columns=['date'], parts=['year', 'month', 'dayofweek']",
        (
            ParamSpec("columns", "string-list", required=True, description="datetime columns"),
            ParamSpec(
                "parts",
                "string-list",
                default=["year", "month", "day", "dayofweek", "week", "quarter"],
                choices=datefeatures.CALENDAR_PARTS,
                aliases={"weekday": "dayofweek"},
                description="calendar parts to add",
            ),
        ),
        date_parts,
    ),
    Operation(
        "dt_delta",
        "datetime",
        "日期间隔",
        "add the distance between consecutive dates",
        "df[column].diff().dt.total_seconds()",
        "column=date, unit=days",
        (
            ParamSpec("column", "string", required=True, description="datetime column"),
            ParamSpec("unit", "string", default="days", choices=("days", "seconds"), description="unit of the difference"),
        ),
        date_delta,
    ),
    Operation(
        "rolling",
        "window",
        "滚动统计",
        "add rolling statistics over past rows only",
        "df[column].shift(1).rolling(window)",
        "columns=['close'], window=5, functions=['mean', 'std']",
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("window", "integer", required=True, minimum=1, description="window size"),
            ParamSpec("functions", "string-list", default=["mean"], choices=ROLLING_FUNCTIONS, description="any of mean, std, min, max, sum, median"),
            ParamSpec("min_periods", "integer", default=1, minimum=1, description="minimum observations in a window"),
            ParamSpec("exclude_current", "boolean", default=True, description="use past rows only"),
        ),
        rolling_features,
    ),
    Operation(
        "shift",
        "window",
        "位移 / 差分 / 变化率",
        "add a lagged, differenced or percentage-change copy of a column",
        "df[column].shift(periods)",
        "columns=['close'], method=pct, periods=1",
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("method", "string", default="shift", choices=("shift", "diff", "pct"), description="which transform"),
            ParamSpec("periods", "integer", default=1, minimum=1, description="rows to shift"),
        ),
        shift_features,
    ),
    Operation(
        "groupby_agg",
        "group",
        "分组聚合",
        "aggregate columns per group with pandas groupby",
        "df.groupby(by).agg(aggregations)",
        "by=['symbol'], aggregations={'close': ['mean', 'max']}",
        (
            ParamSpec("by", "string-list", required=True, description="grouping keys"),
            ParamSpec("aggregations", "json", required=True, description="object of column to function or list of functions"),
            ParamSpec("dropna", "boolean", default=True, description="drop groups whose key is missing"),
        ),
        group_aggregate,
    ),
    Operation(
        "group_head",
        "group",
        "每组取样",
        "keep the first or last N rows of every group",
        "df.groupby(by).head(size)",
        "by=['symbol'], size=3, tail=True",
        (
            ParamSpec("by", "string-list", required=True, description="grouping keys"),
            ParamSpec("size", "integer", default=1, minimum=1, description="rows per group"),
            ParamSpec("tail", "boolean", default=False, description="keep the tail instead of the head"),
            ParamSpec("drop_short", "boolean", default=True, description="drop groups shorter than size"),
        ),
        group_head,
    ),
    Operation(
        "encode_categories",
        "encode",
        "类别编码",
        "one-hot or ordinal encode categorical columns",
        "pd.get_dummies(df, columns=columns)",
        "columns=['symbol'], method=onehot",
        (
            ParamSpec("columns", "string-list", required=True, description="categorical columns"),
            ParamSpec("method", "string", default="ordinal", choices=("onehot", "ordinal"), description="encoding scheme"),
            ParamSpec("max_categories", "integer", default=50, minimum=1, maximum=200, description="cap on distinct values"),
            ParamSpec("drop_first", "boolean", default=False, description="drop the first one-hot column"),
        ),
        encode_categories,
    ),
)

OPERATIONS: dict[str, Operation] = {operation.name: operation for operation in _OPERATIONS}


def get_operation(name: str) -> Operation:
    operation = OPERATIONS.get(name)
    if operation is None:
        raise invalid(
            f"unknown pandas operation '{name}'",
            "run preprocess with action=catalog for the list",
        )
    return operation


def operation_catalog() -> dict[str, Any]:
    return {
        "categories": [
            {"key": key, "label": label, "summary": summary}
            for key, label, summary in CATEGORIES
        ],
        "operations": [operation.describe() for operation in _OPERATIONS],
        "contract": {
            "step": {"type": "pandas", "op": "query", "params": {"expression": "close > 0"}},
            "semantics": (
                "each operation is one pandas call on the split's DataFrame; the result "
                "is written back to the same split"
            ),
        },
    }


def apply_op(name: str, table: Table, params: dict[str, Any]) -> tuple[Table, dict[str, Any]]:
    """Validate the parameters, run one operation and adapt it to FD-Tab."""

    operation = get_operation(name)
    values, _ = coerce_document(
        operation.params,
        params,
        context=f"pandas operation '{name}'",
        strict=True,
    )
    try:
        result = operation.apply(table.frame.copy(), values, dict(table.kinds))
    except CommandError:
        raise
    except (KeyError, ValueError, TypeError, IndexError, NameError) as exc:
        raise invalid(f"pandas operation '{name}' failed", f"{type(exc).__name__}: {exc}") from exc
    if len(result.frame.columns) == 0:
        raise invalid(f"pandas operation '{name}' produced no columns", "keep at least one column")
    produced = fdtab.table_from_frame(result.frame, result.kinds)
    return produced, {
        "updates": result.updates,
        "removed": list(result.removed),
        "notes": list(result.notes),
    }


def operation_names() -> list[str]:
    return [operation.name for operation in _OPERATIONS]
