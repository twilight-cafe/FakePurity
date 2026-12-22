"""Built-in preprocessing steps, implemented once in Python.

The steps used to be FD-Lua functions in ``contract/lua/builtin.lua``; they now
run in this module, on the same :class:`~fakedream.data.table.Table` the rest of
the host uses.  Each step keeps the contract the pipeline relies on: it never
mutates its input, it returns the new table plus the metadata (column updates,
removed columns, human notes) that ends up in the hand-off mapping, and a
fittable step learns a JSON-serialisable state on the training split.

The date features themselves live in :mod:`fakedream.preprocess.datefeatures`,
which this module only orchestrates: pick the columns, call the rule, add the
resulting columns.
"""

from __future__ import annotations

import ast
import math
import random
import re
import zlib
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.table import Table
from ..errors import invalid, preprocess_failed
from ..spec import INT64_MAX
from . import datefeatures, fdtab
from . import pandas_ops as pops
from .pandas_ops import translate_expression

CALENDAR_PARTS: tuple[str, ...] = datefeatures.CALENDAR_PARTS
CYCLIC_PERIODS = {"weekday": 7.0, "day": 31.0, "month": 12.0, "year": 365.25, "hour": 24.0}
ROLLING_FUNCTIONS = ("mean", "std", "min", "max", "sum")


@dataclass
class Meta:
    """What a step tells the host about the frame it produced."""

    updates: dict[str, dict[str, Any]] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"updates": self.updates, "removed": self.removed, "notes": self.notes}


@dataclass(frozen=True)
class StepCall:
    """The context a step needs beyond its own parameters.

    ``roles`` maps column name to the role the hand-off assigned, so feature
    selection and sampling can protect the label and ids without knowing the
    whole pipeline.  ``split`` is what lets target encoding use out-of-fold
    statistics on train and the full mapping everywhere else.
    """

    split: str = ""
    label: Optional[str] = None
    roles: dict[str, str] = field(default_factory=dict)
    seed: int = 0

    def protected(self, name: str) -> bool:
        return name == self.label or self.roles.get(name) in ("label", "id")


# ---------------------------------------------------------------------------
# frame helpers
# ---------------------------------------------------------------------------


def _copy(
    table: Table,
    frame: Optional[pd.DataFrame] = None,
    kinds: Optional[dict[str, str]] = None,
) -> Table:
    produced = table.frame.copy() if frame is None else frame
    return fdtab.table_from_frame(produced, dict(table.kinds if kinds is None else kinds))


def _require(table: Table, name: str) -> None:
    if name not in table.names:
        raise invalid(f"column '{name}' does not exist")


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise invalid(f"{label} needs at least one value")
    return list(value)


def _row_offsets(value: Any, label: str) -> list[int]:
    """A raw-JSON list of positive whole-number row offsets.

    ``date_lag.lags`` and ``date_rolling.windows`` are declared as ``json`` so
    the values reach the rule unchecked; ``int('abc')`` used to escape as an
    internal error, and ``int(1.5)`` silently became 1.
    """

    numbers: list[int] = []
    for item in _require_list(value, label):
        if isinstance(item, bool) or (isinstance(item, float) and not item.is_integer()):
            raise invalid(f"{label} values must be whole numbers", repr(item))
        try:
            number = int(item)
        except (TypeError, ValueError) as exc:
            raise invalid(f"{label} values must be whole numbers", repr(item)) from exc
        if number < 1:
            raise invalid(f"{label} values must be at least 1", repr(item))
        if number > INT64_MAX:
            # pandas converts the shift/rolling size to a C int64; a larger
            # Python integer reached it as an OverflowError out of the worker.
            raise invalid(
                f"{label} values must fit in a signed 64-bit integer", repr(item)
            )
        numbers.append(number)
    return numbers


def _missing(series: pd.Series) -> pd.Series:
    mask = series.isna()
    if series.dtype == object:
        mask = mask | (series == "")
    return mask


def _numeric_values(table: Table, name: str) -> pd.Series:
    _require(table, name)
    converted = pd.to_numeric(table.frame[name], errors="coerce")
    invalid_cells = converted.isna() & ~_missing(table.frame[name])
    if bool(invalid_cells.any()):
        raise invalid(f"column '{name}' is not numeric", "pick a numeric column")
    return converted


def _is_numeric(table: Table, name: str) -> bool:
    _require(table, name)
    series = table.frame[name]
    present = series[~_missing(series)]
    if present.empty:
        # An all-empty column cannot prove it is numeric; the declared kind can.
        return table.kinds.get(name) == "numeric"
    return not bool(pd.to_numeric(present, errors="coerce").isna().any())


def _add(frame: pd.DataFrame, kinds: dict[str, str], name: str, values: Any,
         meta: Meta, kind: str = "numeric") -> pd.DataFrame:
    produced = frame.copy()
    produced[name] = values
    kinds[name] = kind
    meta.updates[name] = {"encoding": "passthrough"}
    return produced


def _drop(frame: pd.DataFrame, kinds: dict[str, str], name: str, meta: Meta) -> pd.DataFrame:
    produced = frame.drop(columns=[name])
    kinds.pop(name, None)
    meta.removed.append(name)
    return produced


def _slug(value: Any) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]", "_", str(value))
    cleaned = cleaned.strip("_")
    return cleaned or "empty"


def _cell_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# ---------------------------------------------------------------------------
# filter expressions
# ---------------------------------------------------------------------------

_COMPARE = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)


def _translate(text: str) -> str:
    """Accept the Lua spelling as well: ``&&``, ``||``, ``!``, ``nil``."""

    return translate_expression(text)


class _Expression:
    """A row predicate compiled from a filter expression."""

    def __init__(self, text: str, columns: Iterable[str]) -> None:
        self.columns = set(columns)
        try:
            self.tree = ast.parse(_translate(text), mode="eval")
        except SyntaxError as exc:
            raise invalid("filter expression does not parse", str(exc)) from exc
        self._check(self.tree.body)

    def _check(self, node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            if node.id not in self.columns:
                raise invalid(
                    f"filter expression refers to unknown column '{node.id}'",
                    "columns: " + ", ".join(sorted(self.columns)),
                )
            return
        if isinstance(node, ast.Constant):
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                self._check(value)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub, ast.UAdd)):
            self._check(node.operand)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC):
            self._check(node.left)
            self._check(node.right)
            return
        if isinstance(node, ast.Compare):
            self._check(node.left)
            for comparator in node.comparators:
                self._check(comparator)
            if any(not isinstance(op, _COMPARE) for op in node.ops):
                raise invalid("filter expression uses an unsupported comparison")
            return
        raise invalid(
            f"filter expression uses an unsupported construct ({type(node).__name__})",
            "comparisons, and/or/not and arithmetic are supported",
        )

    def __call__(self, row: pd.Series) -> Any:
        return self._eval(self.tree.body, row)

    def _eval(self, node: ast.AST, row: pd.Series) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return row[node.id]
        if isinstance(node, ast.UnaryOp):
            value = self._eval(node.operand, row)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub):
                return -value
            return +value
        if isinstance(node, ast.BoolOp):
            values = (self._eval(value, row) for value in node.values)
            if isinstance(node.op, ast.And):
                return all(values)
            return any(values)
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left, row)
            right = self._eval(node.right, row)
            operation = {
                ast.Add: lambda a, b: a + b,
                ast.Sub: lambda a, b: a - b,
                ast.Mult: lambda a, b: a * b,
                ast.Div: lambda a, b: a / b,
                ast.Mod: lambda a, b: a % b,
                ast.Pow: lambda a, b: a**b,
            }[type(node.op)]
            return operation(left, right)
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, row)
            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval(comparator, row)
                if not _compare(op, left, right):
                    return False
                left = right
            return True


def _compare(op: ast.cmpop, left: Any, right: Any) -> bool:
    if isinstance(left, float) and math.isnan(left):
        return False
    if isinstance(right, float) and math.isnan(right):
        return False
    if isinstance(left, str) and isinstance(right, (int, float)):
        right = _cell_text(right)
    elif isinstance(right, str) and isinstance(left, (int, float)):
        left = _cell_text(left)
    if isinstance(op, ast.Eq):
        return bool(left == right)
    if isinstance(op, ast.NotEq):
        return bool(left != right)
    if isinstance(op, ast.Lt):
        return bool(left < right)
    if isinstance(op, ast.LtE):
        return bool(left <= right)
    if isinstance(op, ast.Gt):
        return bool(left > right)
    return bool(left >= right)


# ---------------------------------------------------------------------------
# structural steps
# ---------------------------------------------------------------------------


def select(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    values = {"columns": params.get("columns")}
    result = pops.select_columns(table.frame, values, table.kinds)
    return _copy(table, result.frame, result.kinds), Meta()


def drop(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    columns = params.get("columns")
    if bool(params.get("ignore_missing", False)) and isinstance(columns, (list, tuple)):
        present = [name for name in columns if name in table.names]
        if not present:
            meta.notes.append("none of the requested columns were present")
            return _copy(table), meta
        result = pops.drop_columns(table.frame, {"columns": present}, table.kinds)
    else:
        result = pops.drop_columns(table.frame, {"columns": columns}, table.kinds)
    meta.removed.extend(result.removed)
    return _copy(table, result.frame, result.kinds), meta


def mark_ignored(
    table: Table, params: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    """Keep columns in the table but exclude them from model features.

    Date and identifier columns often have to survive the split so inference
    and rolling retraining can still find them, while training must not see
    them as features.  Keeping the row instead of dropping the column is what
    makes that possible.
    """

    names = [str(item) for item in _require_list(params.get("columns"), "mark_ignored.columns")]
    missing = [name for name in names if name not in table.names]
    if missing:
        raise invalid(
            "mark_ignored columns are not in the dataset: " + ", ".join(missing),
            "available columns: " + ", ".join(table.names),
        )
    label = call.label if call is not None else None
    if label and label in names:
        raise invalid(
            "mark_ignored cannot mark the label column", "mark a date or id column instead"
        )
    meta = Meta()
    for name in names:
        meta.updates[name] = {"role": "ignored"}
    meta.notes.append("marked " + ", ".join(names) + " as ignored (kept, never features)")
    return _copy(table, table.frame.copy(), dict(table.kinds)), meta


def rename(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    result = pops.rename_columns(table.frame, {"mapping": params.get("mapping")}, table.kinds)
    return _copy(table, result.frame, result.kinds), Meta()


def cast(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    mapping = params.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise invalid("cast.mapping must be a non-empty object")
    frame, kinds = pops.cast_frame(
        table.frame, table.kinds, {str(name): str(kind) for name, kind in mapping.items()}
    )
    return _copy(table, frame, kinds), Meta()


def sort_rows(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    result = pops.sort_rows(
        table.frame,
        {
            "by": params.get("by"),
            "ascending": params.get("descending") is not True,
            "na_position": "last",
        },
        table.kinds,
    )
    return _copy(table, result.frame, result.kinds), Meta()


def split_random_holdout(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Reassign train/verify by shuffling the two parts; test rows never move.

    The split column is left in place, so a following ``by: column`` split reads
    the rewritten assignment exactly like a source-provided one.
    """

    column = str(params.get("column") or "split")
    _require(table, column)
    train_value = _cell_text(params.get("train_value", "train"))
    verify_value = _cell_text(params.get("verify_value", "valid"))
    test_value = _cell_text(params.get("test_value", "test"))
    if len({train_value, verify_value, test_value}) != 3:
        raise invalid(
            "split_random_holdout needs three distinct labels",
            "train_value, verify_value and test_value must differ",
        )
    seed = params.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise invalid("split_random_holdout.seed must be a non-negative integer")
    if seed > INT64_MAX:
        raise invalid(
            "split_random_holdout.seed must fit in a signed 64-bit integer",
            f"got {seed}",
        )
    texts = [_cell_text(value) for value in table.frame[column]]
    pool = [
        index
        for index, text in enumerate(texts)
        if text == train_value or text == verify_value
    ]
    test_rows = sum(1 for text in texts if text == test_value)
    unknown = sorted(
        {text for text in texts if text not in (train_value, verify_value, test_value)}
    )
    if unknown:
        raise invalid(
            "split_random_holdout found values that are not assigned",
            "unknown: " + ", ".join(unknown),
        )
    train_count = sum(1 for text in texts if text == train_value)
    verify_count = len(pool) - train_count
    if train_count == 0:
        raise invalid("split_random_holdout needs at least one train row")
    if verify_count == 0:
        raise invalid("split_random_holdout needs at least one verify row")
    if test_rows == 0:
        raise invalid("split_random_holdout needs at least one test row")
    random.Random(seed).shuffle(pool)
    labels = list(texts)
    for index in pool[:train_count]:
        labels[index] = train_value
    for index in pool[train_count:]:
        labels[index] = verify_value
    frame = table.frame.copy()
    frame[column] = labels
    meta = Meta(
        notes=[
            f"random holdout kept {test_rows} test row(s); shuffled {len(pool)} row(s) "
            f"into {train_count} train / {verify_count} verify (seed={seed})"
        ]
    )
    return _copy(table, frame), meta


def filter_rows(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    expression = params.get("expression")
    if not isinstance(expression, str) or expression.strip() == "":
        raise invalid("filter.expression must be a non-empty string")
    predicate = _Expression(expression, table.names)
    keep: list[bool] = []
    for _, row in table.frame.iterrows():
        value = predicate(row)
        if not isinstance(value, bool):
            raise invalid("filter expression must produce a boolean mask")
        keep.append(value)
    produced = table.frame.loc[keep].reset_index(drop=True)
    meta.notes.append(f"filter kept {len(produced)} of {len(table.frame)} rows")
    return _copy(table, produced), meta


def dedupe(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    subset = params.get("subset") or list(table.names)
    for name in subset:
        _require(table, name)
    keep = params.get("keep") or "first"
    if keep not in ("first", "last"):
        raise invalid("dedupe.keep must be first or last")
    frame = table.frame.reset_index(drop=True)
    keys = frame.loc[:, list(subset)].astype(object).map(_cell_text)
    duplicated = keys.duplicated(keep=keep)
    produced = frame.loc[~duplicated].reset_index(drop=True)
    meta.notes.append(f"dedupe kept {len(produced)} of {len(frame)} rows")
    return _copy(table, produced), meta


def dropna(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    subset = params.get("subset") or list(table.names)
    for name in subset:
        _require(table, name)
    how = params.get("how") or "any"
    if how not in ("any", "all"):
        raise invalid("dropna.how must be any or all")
    frame = table.frame.reset_index(drop=True)
    masks = pd.concat([_missing(frame[name]) for name in subset], axis=1)
    drop = masks.any(axis=1) if how == "any" else masks.all(axis=1)
    produced = frame.loc[~drop].reset_index(drop=True)
    meta.notes.append(f"dropna kept {len(produced)} of {len(frame)} rows")
    return _copy(table, produced), meta


def group(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    by = _require_list(params.get("by"), "group.by")
    size = int(params.get("size", 1) if params.get("size") is not None else 1)
    if size < 1:
        raise invalid("group.size must be >= 1")
    for name in by:
        _require(table, name)
    frame = table.frame.reset_index(drop=True)
    keys = frame.loc[:, list(by)].astype(object).map(_cell_text).agg("\x1f".join, axis=1)
    counts = keys.value_counts()
    tail = params.get("tail") is not False
    order = range(len(frame) - 1, -1, -1) if tail else range(len(frame))
    taken: dict[str, int] = {}
    chosen: list[int] = []
    for position in order:
        key = keys.iloc[position]
        if int(counts.get(key, 0)) < size:
            continue
        used = taken.get(key, 0)
        if used < size:
            taken[key] = used + 1
            chosen.append(position)
    produced = frame.loc[sorted(chosen)].reset_index(drop=True)
    meta.notes.append(f"group kept {len(produced)} of {len(frame)} rows ({size} per group)")
    return _copy(table, produced), meta


# ---------------------------------------------------------------------------
# sliding window
# ---------------------------------------------------------------------------


def window(
    table: Table, params: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    """Turn every ``n`` consecutive rows into one row of ``<column>_i`` values."""

    raw_n = params.get("n", params.get("window", 1))
    try:
        size = int(raw_n)
    except (TypeError, ValueError) as exc:
        raise invalid("window.n must be an integer", repr(raw_n)) from exc
    if size < 1:
        raise invalid("window.n must be at least 1")
    tag = call.label if call is not None else None
    if not tag:
        raise invalid(
            "window needs the pipeline label column",
            "pass label=<column> to preprocess so the window keeps one label column",
        )
    inference = call is not None and call.split == "infer"
    if tag not in table.names and not inference:
        _require(table, tag)
    if table.row_count < size:
        raise preprocess_failed(
            f"window={size} needs at least {size} rows",
            f"the dataset has {table.row_count} row(s)",
        )
    meta = Meta()
    frame = table.frame.reset_index(drop=True)
    length = table.row_count - size + 1
    data: dict[str, Any] = {}
    kinds: dict[str, str] = {}
    names: list[str] = []
    for name in table.names:
        if name == tag and tag in table.names:
            names.append(name)
            kinds[name] = table.kinds.get(name, "text")
            data[name] = frame[name].iloc[size - 1 :].reset_index(drop=True)
            continue
        for position in range(size):
            column = f"{name}_{position}"
            names.append(column)
            kinds[column] = table.kinds.get(name, "text")
            data[column] = frame[name].iloc[position : position + length].reset_index(drop=True)
            meta.updates[column] = {
                "base_name": name,
                "window_position": position,
            }
    produced = fdtab.table_from_frame(pd.DataFrame(data), kinds)
    meta.notes.append(f"window {size} turned {table.row_count} row(s) into {length}")
    return produced, meta


# ---------------------------------------------------------------------------
# fittable steps
# ---------------------------------------------------------------------------


def _targets_with_gaps(table: Table, params: dict[str, Any], label: str) -> list[str]:
    requested = params.get("columns")
    if isinstance(requested, (list, tuple)) and len(requested) > 0:
        for name in requested:
            _require(table, name)
        return list(requested)
    targets = []
    for name in table.names:
        if bool(_missing(table.frame[name]).any()):
            targets.append(name)
    return targets


FILL_METHODS = (
    "mean",
    "median",
    "mode",
    "constant",
    "ffill",
    "bfill",
    "zero",
)


def _mapping_param(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise invalid(f"{label} must be a JSON object of column to value")
    return {str(key): item for key, item in value.items()}


def fit_fill_missing(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    default_method = params.get("method") or "mean"
    strategies = _mapping_param(params.get("strategies"), "fill_missing.strategies")
    constants = _mapping_param(params.get("constants"), "fill_missing.constants")
    targets = _targets_with_gaps(table, params, "fill_missing")
    for name in list(strategies) + list(constants):
        if name not in targets:
            raise invalid(
                f"fill_missing strategy names a column outside the targets: '{name}'",
                "columns: " + ", ".join(targets) if targets else "no column has gaps",
            )
    state: dict[str, Any] = {"method": default_method, "columns": {}}
    for name in targets:
        method = strategies.get(name, default_method)
        if method not in FILL_METHODS:
            raise invalid(
                f"fill_missing: unknown method '{method}'",
                "use: " + ", ".join(FILL_METHODS),
            )
        numeric = _is_numeric(table, name)
        entry: dict[str, Any] = {"numeric": numeric, "method": method}
        values = _numeric_values(table, name) if numeric else pd.Series(dtype=float)
        if method == "mean" and numeric:
            entry["value"] = float(values.mean()) if not values.dropna().empty else 0.0
        elif method == "median" and numeric:
            entry["value"] = float(values.median()) if not values.dropna().empty else 0.0
        elif method == "mode":
            present = table.frame[name][~_missing(table.frame[name])]
            if present.empty:
                entry["value"] = 0.0 if numeric else ""
            else:
                counts = present.astype(object).map(_cell_text).value_counts()
                entry["value"] = _cell_text(counts.index[0]) if not numeric else float(
                    pd.to_numeric(counts.index[0], errors="coerce")
                )
        elif method == "constant":
            raw = constants.get(name, params.get("value"))
            if raw is None:
                raise invalid("fill_missing method=constant needs a value")
            if not numeric:
                entry["value"] = str(raw)
            else:
                try:
                    entry["value"] = float(raw)
                except (TypeError, ValueError, OverflowError) as exc:
                    # ``constants`` is raw JSON: an unbounded integer no longer
                    # fits a float, and a non-numeric constant is bad input.
                    raise invalid(
                        "fill_missing constant must be a number", repr(raw)
                    ) from exc
                if not math.isfinite(entry["value"]):
                    raise invalid(
                        "fill_missing constant must be a finite number", repr(raw)
                    )
        elif method == "zero":
            entry["value"] = 0.0 if numeric else ""
        state["columns"][name] = entry
    return state


def apply_fill_missing(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    default_method = state.get("method") or params.get("method") or "mean"
    frame = table.frame.copy()
    targets = list((state.get("columns") or {}).keys())
    if not targets:
        targets = _targets_with_gaps(table, params, "fill_missing")
    for name in targets:
        if name not in frame.columns:
            continue
        entry = (state.get("columns") or {}).get(name) or {}
        method = entry.get("method") or default_method
        missing = _missing(frame[name])
        if method == "ffill":
            frame[name] = frame[name].where(~missing, np.nan).ffill()
        elif method == "bfill":
            frame[name] = frame[name].where(~missing, np.nan).bfill()
        else:
            filler = entry.get("value", 0.0 if entry.get("numeric", True) else "")
            if frame[name].dtype == object:
                filler = _cell_text(filler) if not isinstance(filler, str) else filler
            frame[name] = frame[name].where(~missing, filler)
    meta.notes.append(
        f"filled {len(targets)} column(s) with "
        + ", ".join(sorted({(state.get('columns') or {}).get(name, {}).get('method', default_method) for name in targets}))
    )
    return _copy(table, frame), meta


def fit_clip_outliers(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    columns = _require_list(params.get("columns"), "clip_outliers.columns")
    method = params.get("method") or "iqr"
    factor = float(params.get("factor", 1.5))
    bounds: dict[str, dict[str, float]] = {}
    for name in columns:
        values = _numeric_values(table, name).dropna().to_numpy(dtype=float)
        if values.size == 0:
            bounds[name] = {"lower": 0.0, "upper": 0.0}
            continue
        if method == "iqr":
            first, third = np.percentile(values, [25, 75])
            spread = third - first
            lower, upper = first - factor * spread, third + factor * spread
        elif method == "zscore":
            mean = float(values.mean())
            deviation = float(values.std(ddof=1)) if values.size > 1 else 0.0
            lower, upper = mean - factor * deviation, mean + factor * deviation
        elif method == "quantile":
            lower = float(np.quantile(values, float(params.get("lower", 0.01))))
            upper = float(np.quantile(values, float(params.get("upper", 0.99))))
        elif method == "winsorize":
            limit = float(params.get("limits", 0.05))
            if limit < 0 or limit >= 0.5:
                raise invalid("clip_outliers.limits must be in [0, 0.5)")
            lower = float(np.quantile(values, limit))
            upper = float(np.quantile(values, 1.0 - limit))
        else:
            raise invalid(f"clip_outliers: unknown method '{method}'")
        bounds[name] = {"lower": float(lower), "upper": float(upper)}
    return {"bounds": bounds, "method": method}


def apply_clip_outliers(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    frame = table.frame.copy()
    clipped = 0
    for name, bound in (state.get("bounds") or {}).items():
        if name not in frame.columns:
            continue
        values = pd.to_numeric(frame[name], errors="coerce")
        lower = float(bound["lower"])
        upper = float(bound["upper"])
        below = values < lower
        above = values > upper
        clipped += int(below.sum()) + int(above.sum())
        frame[name] = values.where(~below, lower).where(~above, upper)
    meta.notes.append(f"clipped {clipped} value(s)")
    return _copy(table, frame), meta


SCALE_METHODS = ("standard", "minmax", "robust", "log", "power", "rank_gauss")
POWER_METHODS = ("yeo-johnson", "box-cox")


def _power_lambda(values: np.ndarray, method: str) -> float:
    """One Yeo-Johnson/Box-Cox exponent, learned on the training values."""

    if values.size < 2 or float(values.max()) == float(values.min()):
        return 1.0
    from sklearn.preprocessing import PowerTransformer

    transformer = PowerTransformer(method=method, standardize=False)
    try:
        transformer.fit(values.reshape(-1, 1))
    except ValueError as exc:
        raise invalid(f"scale: power transform could not be fitted: {exc}") from exc
    return float(transformer.lambdas_[0])


def _apply_power(values: np.ndarray, method: str, exponent: float) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "box-cox":
            positive = np.where(values > 0, values, 1e-12)
            if exponent == 0:
                return np.log(positive)
            return (np.power(positive, exponent) - 1.0) / exponent
        output = np.empty_like(values, dtype=float)
        positive = values >= 0
        if exponent == 0:
            output[positive] = np.log1p(values[positive])
        else:
            output[positive] = (np.power(values[positive] + 1.0, exponent) - 1.0) / exponent
        negative = ~positive
        if exponent == 2:
            output[negative] = -np.log1p(-values[negative])
        else:
            output[negative] = -(
                np.power(1.0 - values[negative], 2.0 - exponent) - 1.0
            ) / (2.0 - exponent)
        return output


def _apply_rank_gauss(values: np.ndarray, ordered: np.ndarray) -> np.ndarray:
    """Map values through the training ECDF, then to a normal quantile.

    The empirical rank is the drift-resistant replacement the feature report
    recommends for a ratio whose *shape* changes between periods even when its
    scale does not. Values outside the training range keep the extreme quantile
    instead of producing an infinite z-score.
    """

    output = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if not bool(valid.any()):
        return output
    if ordered.size < 2:
        output[valid] = 0.0
        return output
    # Average the ranks of tied training values instead of taking the upper
    # edge; otherwise a repeated value (a binary feature, a clipped tail or a
    # constant column) is mapped to the top of its tie block and the feature
    # loses its centre.
    left = np.searchsorted(ordered, values[valid], side="left")
    right = np.searchsorted(ordered, values[valid], side="right")
    fraction = (left + right) / (2.0 * float(ordered.size))
    edge = 0.5 / float(ordered.size)
    fraction = np.clip(fraction, edge, 1.0 - edge)
    distribution = NormalDist()
    output[valid] = [distribution.inv_cdf(float(value)) for value in fraction]
    return output


def fit_scale(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    columns = _require_list(params.get("columns"), "scale.columns")
    default_method = params.get("method") or "standard"
    strategies = _mapping_param(params.get("strategies"), "scale.strategies")
    for name in strategies:
        if name not in columns:
            raise invalid(
                f"scale strategy names a column outside 'columns': '{name}'",
                "columns: " + ", ".join(columns),
            )
    state: dict[str, Any] = {"method": default_method, "columns": {}}
    for name in columns:
        method = strategies.get(name, default_method)
        if method not in SCALE_METHODS:
            raise invalid(f"scale: unknown method '{method}'", "use: " + ", ".join(SCALE_METHODS))
        values = _numeric_values(table, name).dropna().to_numpy(dtype=float)
        entry: dict[str, Any] = {"method": method}
        if method == "standard":
            center = float(values.mean()) if values.size else 0.0
            spread = float(values.std(ddof=1)) if values.size > 1 else 0.0
        elif method == "minmax":
            center = float(values.min()) if values.size else 0.0
            spread = (float(values.max()) - center) if values.size else 0.0
        elif method == "robust":
            if values.size:
                center = float(np.percentile(values, 50))
                spread = float(np.percentile(values, 75)) - float(np.percentile(values, 25))
            else:
                center, spread = 0.0, 0.0
        elif method == "log":
            center = 0.0
            if values.size and float(values.min()) <= 0:
                center = 1.0 - float(values.min())
            spread = 1.0
        elif method == "rank_gauss":
            center = 0.0
            spread = 1.0
            finite = values[np.isfinite(values)]
            entry["sorted"] = [float(item) for item in np.sort(finite)]
        else:
            power_method = str(params.get("power") or "yeo-johnson")
            if power_method not in POWER_METHODS:
                raise invalid(
                    f"scale: unknown power method '{power_method}'",
                    "use: " + ", ".join(POWER_METHODS),
                )
            if power_method == "box-cox" and values.size and bool((values <= 0).any()):
                raise invalid(
                    "scale: box-cox needs strictly positive values",
                    "use power=yeo-johnson, or log-transform the column first",
                )
            center = 0.0
            spread = 1.0
            entry["power"] = power_method
            entry["lambda"] = _power_lambda(values, power_method)
        entry["center"] = center
        entry["scale"] = spread if spread != 0 else 1.0
        state["columns"][name] = entry
    return state


def apply_scale(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    default_method = state.get("method") or params.get("method") or "standard"
    frame = table.frame.copy()
    methods: set[str] = set()
    for name, entry in (state.get("columns") or {}).items():
        if name not in frame.columns:
            continue
        method = entry.get("method") or default_method
        methods.add(method)
        values = pd.to_numeric(frame[name], errors="coerce")
        numeric = values.to_numpy(dtype=float)
        if method == "log":
            shifted = numeric + float(entry.get("center", 0.0))
            frame[name] = pd.Series(np.log(np.maximum(shifted, 1e-12)), index=frame.index)
        elif method == "power":
            exponent = float(entry.get("lambda", 1.0))
            power_method = str(entry.get("power") or "yeo-johnson")
            transformed = _apply_power(numeric, power_method, exponent)
            transformed[np.isnan(numeric)] = np.nan
            frame[name] = pd.Series(transformed, index=frame.index)
        elif method == "rank_gauss":
            ordered = np.asarray(entry.get("sorted") or [], dtype=float)
            frame[name] = pd.Series(
                _apply_rank_gauss(numeric, ordered), index=frame.index
            )
        else:
            frame[name] = (values - float(entry["center"])) / float(entry["scale"])
        meta.updates[name] = {
            "encoding": method,
            "params": {
                key: entry[key]
                for key in ("center", "scale", "power", "lambda")
                if key in entry
            },
        }
    meta.notes.append(
        f"scaled {len(state.get('columns') or {})} column(s) with "
        + (", ".join(sorted(methods)) if methods else default_method)
    )
    return _copy(table, frame), meta


def _smoothed_targets(
    texts: Sequence[str],
    targets: Sequence[Optional[float]],
    categories: Sequence[str],
    prior: float,
    smoothing: float,
    rows: Sequence[int],
) -> dict[str, float]:
    counts: dict[str, int] = {}
    totals: dict[str, float] = {}
    for index in rows:
        value = targets[index]
        if value is None:
            continue
        text = texts[index]
        if text not in categories:
            continue
        counts[text] = counts.get(text, 0) + 1
        totals[text] = totals.get(text, 0.0) + value
    return {
        category: prior
        if counts.get(category, 0) == 0
        else (totals[category] + prior * smoothing) / (counts[category] + smoothing)
        for category in categories
    }


def _target_values(table: Table, label: str) -> tuple[list[Optional[float]], float]:
    _require(table, label)
    series = table.frame[label]
    texts = series.astype(object).map(_cell_text)
    present = [text for text in texts if text != ""]
    numeric = True
    for text in present:
        try:
            float(text)
        except ValueError:
            numeric = False
            break
    mapping: dict[str, int] = {}
    if not numeric:
        for rank, text in enumerate(sorted(set(present))):
            mapping[text] = rank
    values: list[Optional[float]] = []
    for text in texts:
        if text == "":
            values.append(None)
        elif numeric:
            values.append(float(text))
        else:
            values.append(float(mapping[text]))
    known = [value for value in values if value is not None]
    prior = float(np.mean(known)) if known else 0.0
    return values, prior


def _guess_label(table: Table) -> Optional[str]:
    for name in table.names:
        if name.lower() in ("label", "target", "y", "class"):
            return name
    return None


ENCODE_METHODS = ("ordinal", "onehot", "frequency", "hash", "target")
UNKNOWN_HANDLING = ("error", "unknown", "ignore", "other")


def _other_code(method: str, categories: Sequence[str], counts: dict[str, int], total: int,
                prior: float) -> float:
    if method == "frequency":
        rare = sum(count for category, count in counts.items() if category not in categories)
        return float(rare) / max(1, total)
    if method == "target":
        return prior
    return float(len(categories))


def fit_encode(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    columns = _require_list(params.get("columns"), "encode.columns")
    default_method = params.get("method") or "ordinal"
    strategies = _mapping_param(params.get("strategies"), "encode.strategies")
    for name in strategies:
        if name not in columns:
            raise invalid(
                f"encode strategy names a column outside 'columns': '{name}'",
                "columns: " + ", ".join(columns),
            )
    maximum = int(params.get("max_categories", 50))
    min_frequency = int(params.get("min_frequency", 1))
    smoothing = float(params.get("smoothing", 10.0))
    cv_folds = int(params.get("cv_folds", 5))
    hash_buckets = int(params.get("hash_buckets", 64))
    handle_unknown = str(params.get("handle_unknown") or "unknown")
    if handle_unknown not in UNKNOWN_HANDLING:
        raise invalid(
            f"encode: unknown handle_unknown '{handle_unknown}'",
            "use: " + ", ".join(UNKNOWN_HANDLING),
        )
    unknown_value = float(params.get("unknown_value", -1.0))
    targets: list[Optional[float]] = []
    prior = 0.0
    if any(strategies.get(name, default_method) == "target" for name in columns):
        target_label = label or _guess_label(table)
        if not target_label:
            raise invalid("target encoding needs a label column")
        if target_label not in table.names:
            raise invalid(f"label column '{target_label}' is not in the table")
        targets, prior = _target_values(table, target_label)
    state: dict[str, Any] = {
        "method": default_method,
        "columns": {},
        "handle_unknown": handle_unknown,
        "unknown_value": unknown_value,
        "cv_folds": cv_folds,
    }
    for name in columns:
        _require(table, name)
        method = strategies.get(name, default_method)
        if method not in ENCODE_METHODS:
            raise invalid(
                f"encode: unknown method '{method}'", "use: " + ", ".join(ENCODE_METHODS)
            )
        texts = list(table.frame[name].astype(object).map(_cell_text))
        counts = {category: int(total) for category, total in
                  table.frame[name].astype(object).map(_cell_text).value_counts().items()}
        ordered = list(counts)
        categories = sorted(ordered[:maximum])
        other = handle_unknown == "other"
        if other and min_frequency > 1:
            categories = [
                category for category in categories if counts.get(category, 0) >= min_frequency
            ]
        entry: dict[str, Any] = {
            "method": method,
            "categories": categories,
            "handle_unknown": handle_unknown,
            "unknown_value": unknown_value,
            "other": other,
            "prior": prior,
        }
        if method == "hash":
            entry["buckets"] = hash_buckets
        elif method == "frequency":
            entry["mapping"] = {
                category: float(counts.get(category, 0)) / max(1, len(texts))
                for category in categories
            }
            entry["other_value"] = _other_code(method, categories, counts, len(texts), prior)
        elif method == "target":
            mapping = _smoothed_targets(
                texts, targets, categories, prior, smoothing, range(len(texts))
            )
            entry["mapping"] = mapping
            entry["other_value"] = _other_code(method, categories, counts, len(texts), prior)
            folds = min(cv_folds, len(texts)) if cv_folds > 1 and len(texts) > 1 else 0
            if folds:
                row_folds = [index % folds for index in range(len(texts))]
                fold_mapping: dict[str, list[float]] = {}
                for fold in range(folds):
                    rows = [index for index in range(len(texts)) if row_folds[index] != fold]
                    learned = _smoothed_targets(
                        texts, targets, categories, prior, smoothing, rows
                    )
                    for category, value in learned.items():
                        fold_mapping.setdefault(category, [prior] * folds)[fold] = value
                entry["row_folds"] = row_folds
                entry["fold_mapping"] = fold_mapping
        else:
            entry["mapping"] = {
                category: float(index) for index, category in enumerate(categories)
            }
            entry["other_value"] = _other_code(method, categories, counts, len(texts), prior)
        state["columns"][name] = entry
    return state


def _encode_unknown(entry: dict[str, Any]) -> float:
    if entry.get("handle_unknown") == "ignore":
        return 0.0
    return float(entry.get("unknown_value", -1.0))


def apply_encode(
    table: Table,
    params: dict[str, Any],
    state: dict[str, Any],
    call: Optional["StepCall"] = None,
) -> tuple[Table, Meta]:
    meta = Meta()
    default_method = state.get("method") or params.get("method") or "ordinal"
    drop_first = params.get("drop_first") is True
    split = call.split if call is not None else ""
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name, entry in (state.get("columns") or {}).items():
        if name not in frame.columns:
            continue
        method = entry.get("method") or default_method
        texts = list(frame[name].astype(object).map(_cell_text))
        known = set(entry.get("categories") or [])
        other = bool(entry.get("other"))
        if method == "hash":
            buckets = max(1, int(entry.get("buckets", 64)))
            codes = [zlib.crc32(text.encode("utf-8")) % buckets for text in texts]
            for bucket in range(buckets):
                column = f"{name}_hash_{bucket}"
                frame = _add(
                    frame,
                    kinds,
                    column,
                    np.asarray([1.0 if code == bucket else 0.0 for code in codes]),
                    meta,
                )
                meta.updates[column] = {
                    "encoding": "hash",
                    "params": {"source": name, "bucket": bucket},
                }
            frame = _drop(frame, kinds, name, meta)
            meta.notes.append(f"hash encoded '{name}' into {buckets} column(s)")
            continue
        if method == "onehot":
            categories = list(entry.get("categories") or [])
            first = 1 if drop_first else 0
            for category in categories[first:]:
                generated = (np.asarray(texts, dtype=object) == category).astype("float64")
                column = f"{name}_{_slug(category)}"
                if column in frame.columns:
                    raise invalid(
                        f"one-hot column '{column}' already exists", "rename the source column"
                    )
                frame = _add(frame, kinds, column, generated, meta)
                meta.updates[column] = {
                    "encoding": "onehot",
                    "params": {"category": category, "source": name},
                }
            if other:
                column = f"{name}_other"
                generated = np.asarray([text not in known for text in texts], dtype="float64")
                frame = _add(frame, kinds, column, generated, meta)
                meta.updates[column] = {
                    "encoding": "onehot",
                    "params": {"category": "__other__", "source": name},
                }
            frame = _drop(frame, kinds, name, meta)
            width = len(categories[first:]) + (1 if other else 0)
            meta.notes.append(f"one-hot encoded '{name}' into {width} column(s)")
            continue
        mapping = dict(entry.get("mapping") or {})
        policy = entry.get("handle_unknown") or "unknown"
        missing = [text for text in texts if text not in mapping]
        if missing and policy == "error":
            raise invalid(
                f"encoded column '{name}' has value(s) the training split never saw",
                "examples: " + ", ".join(repr(text) for text in list(dict.fromkeys(missing))[:3])
                + "; set handle_unknown or encode the column earlier",
            )
        if other:
            fallback = float(entry.get("other_value", 0.0))
        elif method == "target":
            fallback = float(entry.get("prior", 0.0))
        else:
            fallback = _encode_unknown(entry)
        if method == "target":
            folds = entry.get("fold_mapping") or {}
            row_folds = entry.get("row_folds") or []
            if split == "train" and folds and len(row_folds) == len(texts):
                values = []
                for index, text in enumerate(texts):
                    series = folds.get(text)
                    if series:
                        values.append(float(series[row_folds[index] % len(series)]))
                    else:
                        values.append(float(entry.get("prior", 0.0)))
            else:
                values = [float(mapping.get(text, fallback)) for text in texts]
            frame[name] = values
            kinds[name] = "numeric"
            meta.updates[name] = {
                "encoding": "target",
                "params": {"mapping": mapping, "prior": float(entry.get("prior", 0.0))},
            }
            meta.notes.append(f"target encoded '{name}'")
        elif method == "frequency":
            frame[name] = [float(mapping.get(text, fallback)) for text in texts]
            kinds[name] = "numeric"
            meta.updates[name] = {
                "encoding": "frequency",
                "params": {"mapping": mapping},
            }
            meta.notes.append(f"frequency encoded '{name}'")
        else:
            frame[name] = [float(mapping.get(text, fallback)) for text in texts]
            kinds[name] = "numeric"
            meta.updates[name] = {
                "encoding": "ordinal",
                "params": {"categories": list(entry.get("categories") or [])},
            }
            meta.notes.append(
                f"ordinal encoded '{name}' with {len(entry.get('categories') or [])} categories"
            )
    return _copy(table, frame, kinds), meta


# ---------------------------------------------------------------------------
# date steps
# ---------------------------------------------------------------------------


def _date_targets(table: Table, params: dict[str, Any], step: str) -> list[str]:
    requested = params.get("columns")
    if isinstance(requested, (list, tuple)) and len(requested) > 0:
        for name in requested:
            _require(table, name)
            if table.kinds.get(name) != "datetime":
                raise invalid(f"'{name}' is not a datetime column", "cast it to datetime first")
        return list(requested)
    targets = [name for name in table.names if table.kinds.get(name) == "datetime"]
    if not targets:
        raise invalid(f"{step} needs at least one datetime column", "cast a column to datetime first")
    return targets


def _date_frame(table: Table, params: dict[str, Any], step: str) -> tuple[pd.DataFrame, list[str], Meta]:
    targets = _date_targets(table, params, step)
    return table.frame.copy(), targets, Meta()


def date_calendar(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    frame, targets, meta = _date_frame(table, params, "date_calendar")
    parts = params.get("parts") or list(CALENDAR_PARTS)
    kinds = dict(table.kinds)
    for name in targets:
        produced = datefeatures.calendar(frame, name, list(parts))
        for column, values in produced.items():
            frame = _add(frame, kinds, column, values, meta)
    meta.notes.append(f"calendar parts for {len(targets)} column(s)")
    return _copy(table, frame, kinds), meta


def date_cyclic(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    frame, targets, meta = _date_frame(table, params, "date_cyclic")
    periods = params.get("periods")
    if periods is None:
        periods = ["weekday", "month", "year"]
    if not isinstance(periods, (list, tuple)) or not periods:
        raise invalid("date_cyclic.periods must be a non-empty list")
    kinds = dict(table.kinds)
    for name in targets:
        series = datefeatures.require_datetime(frame[name], name)
        for period in periods:
            if period in CYCLIC_PERIODS:
                label = str(period)
                fraction = _cyclic_fraction(series, label)
            else:
                try:
                    length = float(period)
                except (TypeError, ValueError, OverflowError):
                    # ``periods`` is raw JSON: an unbounded integer no longer
                    # fits a float and used to escape as an OverflowError.
                    raise invalid(f"unknown period '{period}'") from None
                if not math.isfinite(length) or length <= 0:
                    raise invalid(f"unknown period '{period}'")
                label = "p" + (str(int(length)) if float(length).is_integer() else str(length))
                fraction = _epoch_fraction(series) / length
            phase = 2.0 * math.pi * fraction
            frame = _add(frame, kinds, f"{name}_{label}_sin", np.sin(phase), meta)
            frame = _add(frame, kinds, f"{name}_{label}_cos", np.cos(phase), meta)
    meta.notes.append("added cyclical feature(s)")
    return _copy(table, frame, kinds), meta


def _cyclic_fraction(series: pd.Series, label: str) -> pd.Series:
    if label == "weekday":
        # Monday is 0 in pandas; the shared rule is Sunday is 0.
        return ((series.dt.dayofweek + 1) % 7).astype("float64") / 7.0
    if label == "day":
        return (series.dt.day - 1).astype("float64") / 31.0
    if label == "month":
        return (series.dt.month - 1).astype("float64") / 12.0
    if label == "year":
        return (series.dt.dayofyear - 1).astype("float64") / 365.25
    return (series.dt.hour + series.dt.minute / 60.0 + series.dt.second / 3600.0) / 24.0


def _epoch_fraction(series: pd.Series) -> pd.Series:
    ordinal = series.map(datefeatures._ordinal_seconds).astype("float64")
    return ordinal / 86400.0


def date_fourier(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    frame, targets, meta = _date_frame(table, params, "date_fourier")
    period = float(params.get("period", 365.25)) * 86400.0
    order = int(params.get("order", 3))
    if period <= 0:
        raise invalid("date_fourier needs period > 0")
    if order < 1:
        raise invalid("date_fourier needs order >= 1")
    kinds = dict(table.kinds)
    for name in targets:
        produced = datefeatures.fourier(frame, name, period=period, order=order)
        for column, values in produced.items():
            frame = _add(frame, kinds, column, values, meta)
    meta.notes.append("added Fourier term(s)")
    return _copy(table, frame, kinds), meta


def date_lag(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    columns = _require_list(params.get("columns"), "date_lag.columns")
    lags = _row_offsets(params.get("lags"), "date_lag.lags")
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name in columns:
        _require(table, name)
        if not _is_numeric(table, name):
            raise invalid(f"date_lag needs a numeric column, '{name}' is not numeric")
        values = _numeric_values(table, name)
        for step in lags:
            frame = _add(frame, kinds, f"{name}_lag{step}", values.shift(step), meta)
    meta.notes.append(f"lagged {len(columns)} column(s)")
    return _copy(table, frame, kinds), meta


def date_rolling(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    columns = _require_list(params.get("columns"), "date_rolling.columns")
    windows = _row_offsets(params.get("windows"), "date_rolling.windows")
    functions = params.get("functions") or ["mean"]
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name in columns:
        _require(table, name)
        if not _is_numeric(table, name):
            raise invalid(f"date_rolling needs a numeric column, '{name}' is not numeric")
        values = _numeric_values(table, name)
        for size in windows:
            for operation in functions:
                if operation not in ROLLING_FUNCTIONS:
                    raise invalid(f"date_rolling: unknown function '{operation}'")
                # Past rows only: the row being predicted must never see itself.
                windowed = values.shift(1).rolling(size, min_periods=1)
                computed = getattr(windowed, operation)()
                frame = _add(frame, kinds, f"{name}_roll{size}_{operation}", computed, meta)
    meta.notes.append("added rolling feature(s)")
    return _copy(table, frame, kinds), meta


def _rank_int(value: Any, label: str, *, default: Optional[int] = None, minimum: int = 1) -> int:
    if value is None:
        if default is None:
            raise invalid(f"{label} is required")
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise invalid(f"{label} must be a whole number", repr(value))
    if value < minimum:
        raise invalid(f"{label} must be at least {minimum}", repr(value))
    if value > INT64_MAX:
        # pandas converts the rolling size to a C int64.
        raise invalid(f"{label} must fit in a signed 64-bit integer", repr(value))
    return value


def rolling_rank(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Causal percentile rank of each value inside its trailing window.

    The rank at row ``t`` compares the row's value (or the previous row's when
    ``include_current`` is false) with the window ending at ``t``; rows after
    ``t`` never enter it, so the feature can be built before the split without
    leaking the future.  Missing cells stay missing: pandas ranks the observed
    values of the window and ``min_periods`` counts only those, so a window
    with too few observations yields a gap instead of a fabricated rank.
    """

    meta = Meta()
    columns = _require_list(params.get("columns"), "rolling_rank.columns")
    window = _rank_int(params.get("window"), "rolling_rank.window")
    minimum = _rank_int(
        params.get("min_periods"), "rolling_rank.min_periods", default=1
    )
    if minimum > window:
        raise invalid(
            "rolling_rank.min_periods must not exceed the window",
            f"min_periods={minimum}, window={window}",
        )
    include_current = params.get("include_current", True)
    if not isinstance(include_current, bool):
        raise invalid("rolling_rank.include_current must be a boolean", repr(include_current))
    suffix = params.get("suffix")
    if suffix is None:
        suffix = f"_rank{window}"
    if not isinstance(suffix, str) or suffix == "":
        raise invalid("rolling_rank.suffix must be a non-empty string", repr(suffix))

    frame = table.frame.copy()
    kinds = dict(table.kinds)
    outputs: dict[str, pd.Series] = {}
    for name in columns:
        values = _numeric_values(table, name)
        shifted = values.shift(0 if include_current else 1)
        computed = shifted.rolling(window, min_periods=minimum).rank(
            method="average", pct=True
        )
        output = f"{name}{suffix}"
        if output in table.names or output in outputs:
            raise invalid(
                f"rolling_rank column '{output}' already exists",
                "change suffix or remove the conflicting column",
            )
        outputs[output] = computed
    for output, values in outputs.items():
        frame = _add(frame, kinds, output, values, meta)
        meta.updates[output] = {
            "encoding": "passthrough",
            "params": {
                "base_name": output[: -len(suffix)],
                "window": window,
                "min_periods": minimum,
                "include_current": include_current,
                "suffix": suffix,
            },
        }
    meta.notes.append(f"added {len(outputs)} rolling rank feature(s)")
    return _copy(table, frame, kinds), meta


def date_diff(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    frame, targets, meta = _date_frame(table, params, "date_diff")
    kinds = dict(table.kinds)
    for name in targets:
        produced = datefeatures.differences(frame, name)
        for column, values in produced.items():
            frame = _add(frame, kinds, column, values, meta)
    meta.notes.append("added date difference feature(s)")
    return _copy(table, frame, kinds), meta


def date_holiday(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    frame, targets, meta = _date_frame(table, params, "date_holiday")
    country = str(params.get("country") or "CN")
    kinds = dict(table.kinds)
    holidays = params.get("holidays")
    for name in targets:
        if isinstance(holidays, (list, tuple)) and len(holidays) > 0:
            produced = _holiday_from_list(frame, name, [str(day) for day in holidays])
        else:
            produced = datefeatures.holiday_flags(frame, name, country=country)
        for column, values in produced.items():
            frame = _add(frame, kinds, column, values, meta)
    meta.notes.append("added holiday feature(s)")
    return _copy(table, frame, kinds), meta


def _holiday_from_list(frame: pd.DataFrame, name: str, holidays: Sequence[str]) -> dict[str, pd.Series]:
    series = datefeatures.require_datetime(frame[name], name)
    known = set(holidays)
    days = series.dt.strftime("%Y-%m-%d")
    flags = days.isin(known).astype("float64")
    weekday = series.dt.dayofweek
    workdays = ((flags == 0.0) & (weekday < 5)).astype("float64")
    ordered = sorted(pd.Timestamp(day).date() for day in known)
    distances: list[float] = []
    for value in series:
        day = value.date()
        upcoming = [item for item in ordered if item >= day]
        distances.append(float((upcoming[0] - day).days) if upcoming else float("nan"))
    return {
        f"{name}_is_holiday": flags,
        f"{name}_is_workday": workdays,
        f"{name}_days_to_holiday": pd.Series(distances, index=frame.index, dtype="float64"),
    }


# ---------------------------------------------------------------------------
# missing values, binning, interactions and text
# ---------------------------------------------------------------------------


def missing_indicator(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    meta = Meta()
    requested = params.get("columns")
    if requested:
        columns = _require_list(requested, "missing_indicator.columns")
    else:
        columns = [name for name in table.names if bool(_missing(table.frame[name]).any())]
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name in columns:
        _require(table, name)
        column = f"{name}_is_missing"
        if column in frame.columns:
            raise invalid(f"indicator column '{column}' already exists", "rename the source column")
        frame = _add(frame, kinds, column, _missing(frame[name]).astype("float64"), meta)
    meta.notes.append(f"added {len(columns)} missing indicator(s)")
    return _copy(table, frame, kinds), meta


def fit_model_impute(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    call = call or StepCall(label=label)
    numeric = [
        name
        for name in table.names
        if _is_numeric(table, name) and not call.protected(name)
    ]
    requested = params.get("columns")
    if requested:
        targets = _require_list(requested, "model_impute.columns")
        for name in targets:
            if name not in numeric:
                raise invalid(f"model_impute needs numeric columns, '{name}' is not numeric")
    else:
        targets = [name for name in numeric if bool(_missing(table.frame[name]).any())]
    predictors = [name for name in numeric if name not in targets]
    means: dict[str, float] = {}
    for name in numeric:
        values = _numeric_values(table, name).dropna()
        means[name] = float(values.mean()) if not values.empty else 0.0
    state: dict[str, Any] = {"columns": {}, "means": means}
    for target in targets:
        values = _numeric_values(table, target)
        present = values.notna()
        y = values[present].to_numpy(dtype=float)
        fallback = float(y.mean()) if y.size else 0.0
        entry: dict[str, Any] = {"intercept": fallback, "coefficients": {}, "fallback": fallback}
        if predictors and y.size >= 2 and float(np.unique(y).size) > 1:
            columns = {
                name: _numeric_values(table, name).fillna(means[name]).to_numpy(dtype=float)[
                    present.to_numpy()
                ]
                for name in predictors
            }
            design = np.column_stack([np.ones(len(y))] + [columns[name] for name in predictors])
            try:
                coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
            except np.linalg.LinAlgError as exc:  # pragma: no cover - numpy rarely raises here
                raise invalid(f"model_impute failed for '{target}': {exc}") from exc
            entry["intercept"] = float(coefficients[0])
            entry["coefficients"] = {
                name: float(value) for name, value in zip(predictors, coefficients[1:])
            }
        state["columns"][target] = entry
    return state


def apply_model_impute(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    frame = table.frame.copy()
    means = dict(state.get("means") or {})
    filled = 0
    for target, entry in (state.get("columns") or {}).items():
        if target not in frame.columns:
            continue
        gaps = _missing(frame[target])
        if not gaps.any():
            continue
        coefficients = dict(entry.get("coefficients") or {})
        if coefficients:
            numeric = {
                name: pd.to_numeric(frame[name], errors="coerce").fillna(
                    float(means.get(name, 0.0))
                ).to_numpy(dtype=float)
                for name in coefficients
            }
            prediction = np.full(len(frame), float(entry.get("intercept", 0.0)))
            for name, coefficient in coefficients.items():
                prediction = prediction + coefficient * numeric[name]
            frame.loc[gaps, target] = prediction[gaps.to_numpy()]
        else:
            frame.loc[gaps, target] = float(entry.get("fallback", 0.0))
        filled += int(gaps.sum())
    meta.notes.append(f"model-imputed {filled} value(s)")
    return _copy(table, frame), meta


def fit_bin_numeric(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    columns = _require_list(params.get("columns"), "bin_numeric.columns")
    method = str(params.get("method") or "quantile")
    bins = int(params.get("bins", 5))
    if method not in ("quantile", "uniform"):
        raise invalid(
            f"bin_numeric: unknown method '{method}'", "use quantile or uniform"
        )
    state: dict[str, Any] = {"method": method, "columns": {}}
    for name in columns:
        values = _numeric_values(table, name).dropna().to_numpy(dtype=float)
        if values.size == 0:
            edges = [0.0, 1.0]
        elif method == "uniform":
            edges = [float(value) for value in np.linspace(values.min(), values.max(), bins + 1)]
        else:
            edges = [
                float(value)
                for value in np.quantile(values, np.linspace(0.0, 1.0, bins + 1))
            ]
        unique = sorted(set(edges))
        if len(unique) < 2:
            unique = [unique[0], unique[0] + 1.0]
        state["columns"][name] = {"edges": unique}
    return state


def apply_bin_numeric(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name, entry in (state.get("columns") or {}).items():
        if name not in frame.columns:
            continue
        edges = np.asarray(entry.get("edges") or [0.0, 1.0], dtype=float)
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        output = np.full(len(values), np.nan)
        present = ~np.isnan(values)
        clipped = np.clip(values[present], edges[0], edges[-1])
        codes = np.searchsorted(edges, clipped, side="right") - 1
        output[present] = np.clip(codes, 0, len(edges) - 2)
        frame[name] = output
        kinds[name] = "numeric"
        meta.updates[name] = {
            "encoding": "bin",
            "params": {"edges": [float(value) for value in edges]},
        }
    meta.notes.append(f"binned {len(state.get('columns') or {})} column(s)")
    return _copy(table, frame, kinds), meta


def interaction_features(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    from itertools import combinations_with_replacement

    columns = _require_list(params.get("columns"), "interaction.columns")
    degree = int(params.get("degree", 2))
    if degree < 2:
        raise invalid("interaction.degree must be at least 2", "use 2 or 3")
    include_squares = params.get("include_squares") is not False
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    meta = Meta()
    for name in columns:
        if not _is_numeric(table, name):
            raise invalid(f"interaction needs numeric columns, '{name}' is not numeric")
    for combination in combinations_with_replacement(columns, degree):
        if not include_squares and len(set(combination)) != len(combination):
            continue
        column = "_x_".join(combination)
        if column in frame.columns:
            raise invalid(f"interaction column '{column}' already exists", "rename the source columns")
        values = np.ones(len(frame))
        for name in combination:
            values = values * _numeric_values(table, name).to_numpy(dtype=float)
        frame = _add(frame, kinds, column, values, meta)
    meta.notes.append(f"added {len(meta.updates)} interaction feature(s)")
    return _copy(table, frame, kinds), meta


# ---------------------------------------------------------------------------
# finance / market microstructure features
# ---------------------------------------------------------------------------


def _finance_column(params: dict[str, Any], name: str, default: Optional[str] = None) -> str:
    value = params.get(name, default)
    if not isinstance(value, str) or not value.strip():
        raise invalid(f"financial feature needs a '{name}' column")
    return value.strip()


def _finance_output(params: dict[str, Any], default: str) -> str:
    value = str(params.get("output") or default).strip()
    if not value:
        raise invalid("financial feature needs a non-empty output name")
    return value


def _finance_window(params: dict[str, Any], default: int = 20) -> int:
    try:
        value = int(params.get("window", default))
    except (TypeError, ValueError) as exc:
        raise invalid("financial feature window must be an integer") from exc
    if value < 1:
        raise invalid("financial feature window must be at least 1")
    return value


def _finance_integers(
    params: dict[str, Any], name: str, default: Sequence[int]
) -> list[int]:
    value = params.get(name, default)
    if not isinstance(value, (list, tuple)) or not value:
        raise invalid(f"financial feature needs a non-empty '{name}' list")
    numbers: list[int] = []
    for item in value:
        if isinstance(item, bool):
            raise invalid(f"financial feature '{name}' values must be integers")
        if isinstance(item, float) and not item.is_integer():
            raise invalid(f"financial feature '{name}' values must be integers")
        try:
            number = int(item)
        except (TypeError, ValueError) as exc:
            raise invalid(f"financial feature '{name}' values must be integers") from exc
        if number < 1:
            raise invalid(f"financial feature '{name}' values must be at least 1")
        if number > INT64_MAX:
            # ``series.shift(lag)`` converts the offset to a C int64 inside pandas.
            raise invalid(
                f"financial feature '{name}' values must fit in a signed 64-bit integer"
            )
        numbers.append(number)
    return sorted(set(numbers))


def _finance_prefix(params: dict[str, Any], default: str) -> str:
    value = str(params.get("prefix") or default).strip()
    if not value:
        raise invalid("financial feature needs a non-empty output prefix")
    return value


def _finance_add_many(
    table: Table,
    values: dict[str, Any],
    note: str,
) -> tuple[Table, Meta]:
    """Add several derived columns atomically, rejecting every name collision first."""

    for name in values:
        if name in table.names:
            raise invalid(
                f"financial feature column '{name}' already exists",
                "set prefix=<new prefix> or remove the conflicting column",
            )
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    meta = Meta()
    for name, column in values.items():
        frame = _add(frame, kinds, name, column, meta)
    meta.notes.append(note)
    return _copy(table, frame, kinds), meta


def _safe_divide(numerator: Any, denominator: Any) -> np.ndarray:
    top = np.asarray(numerator, dtype=float)
    bottom = np.asarray(denominator, dtype=float)
    result = np.full(top.shape, np.nan)
    valid = np.isfinite(top) & np.isfinite(bottom) & (bottom != 0)
    result[valid] = top[valid] / bottom[valid]
    return result


def _finance_add(
    table: Table,
    params: dict[str, Any],
    default: str,
    values: Any,
    note: str,
) -> tuple[Table, Meta]:
    output = _finance_output(params, default)
    if output in table.names:
        raise invalid(
            f"financial feature column '{output}' already exists",
            "set output=<new column name>",
        )
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    meta = Meta()
    frame = _add(frame, kinds, output, values, meta)
    meta.notes.append(note)
    return _copy(table, frame, kinds), meta


def _finance_rolling(series: pd.Series, window: int) -> Any:
    return series.rolling(window, min_periods=min(5, window))


# ---------------------------------------------------------------------------
# auxiliary table: feature derivation and date join
# ---------------------------------------------------------------------------


def _merge_int(value: Any, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise invalid(f"{label} must be a whole number", repr(value))
    if value < minimum:
        raise invalid(f"{label} must be at least {minimum}", repr(value))
    return value


def _merge_numeric(frame: pd.DataFrame, name: str, label: str) -> pd.Series:
    if name not in frame.columns:
        raise invalid(f"{label}: column '{name}' does not exist in the auxiliary table")
    converted = pd.to_numeric(frame[name], errors="coerce")
    invalid_cells = converted.isna() & ~frame[name].isna()
    if bool(invalid_cells.any()):
        raise invalid(f"{label}: column '{name}' is not numeric")
    return converted


def _merge_output(spec: dict[str, Any], default: str) -> str:
    output = str(spec.get("output") or default).strip()
    if not output:
        raise invalid("merge_aux feature needs a non-empty output name")
    return output


def _merge_rolling_z(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Z-score over the observed values only.

    The macro table is sparse: M1/M2 exist on release rows, SHIBOR on trading
    rows.  Rolling the full calendar frame would mix frequencies; dropping the
    gaps first keeps a 12-observation window meaning twelve monthly prints.
    """

    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    rolling = valid.rolling(window, min_periods=min_periods)
    values = _safe_divide(
        (valid - rolling.mean()).to_numpy(dtype=float),
        rolling.std().to_numpy(dtype=float),
    )
    produced = pd.Series(np.nan, index=series.index, dtype="float64")
    produced.loc[valid.index] = values
    return produced


def prepare_aux(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Derive requested features on the auxiliary table before any join.

    Feature operations run at the table's native frequency.  This is why the
    join step owns them: a monthly z-score must be computed on the monthly
    rows, not on the daily panel after a forward fill.
    """

    frame = table.frame.copy()
    kinds = dict(table.kinds)
    meta = Meta()
    key = str(params.get("on") or "date")
    if key not in frame.columns:
        raise invalid(f"merge_aux key '{key}' does not exist in the auxiliary table")

    features = params.get("features") or []
    if not isinstance(features, list):
        raise invalid("merge_aux.features must be a list of objects", repr(features))
    for index, spec in enumerate(features):
        if not isinstance(spec, dict):
            raise invalid(f"merge_aux feature {index} must be an object", repr(spec))
        op = str(spec.get("op") or "")
        if op == "rolling_z":
            column = str(spec.get("column") or "")
            window = _merge_int(spec.get("window"), f"merge_aux feature {index}.window")
            minimum = _merge_int(
                spec.get("min_periods", max(1, window // 2)),
                f"merge_aux feature {index}.min_periods",
            )
            if minimum > window:
                raise invalid(
                    f"merge_aux feature {index}.min_periods exceeds its window",
                    f"min_periods={minimum}, window={window}",
                )
            output = _merge_output(spec, f"{column}_z{window}")
            values = _merge_rolling_z(
                _merge_numeric(frame, column, f"merge_aux feature {index}"), window, minimum
            )
        elif op == "moving_mean":
            column = str(spec.get("column") or "")
            window = _merge_int(spec.get("window"), f"merge_aux feature {index}.window")
            minimum = _merge_int(
                spec.get("min_periods", window),
                f"merge_aux feature {index}.min_periods",
            )
            if minimum > window:
                raise invalid(
                    f"merge_aux feature {index}.min_periods exceeds its window",
                    f"min_periods={minimum}, window={window}",
                )
            output = _merge_output(spec, f"{column}_ma{window}")
            values = (
                _merge_numeric(frame, column, f"merge_aux feature {index}")
                .rolling(window, min_periods=minimum)
                .mean()
            )
        elif op == "change":
            column = str(spec.get("column") or "")
            periods = _merge_int(spec.get("periods"), f"merge_aux feature {index}.periods")
            output = _merge_output(spec, f"{column}_chg{periods}")
            series = _merge_numeric(frame, column, f"merge_aux feature {index}")
            valid = series.dropna().diff(periods)
            values = pd.Series(np.nan, index=frame.index, dtype="float64")
            values.loc[valid.index] = valid
        elif op == "combine":
            left = str(spec.get("left") or "")
            right = spec.get("right")
            operator = str(spec.get("operator") or spec.get("op_symbol") or "")
            output = _merge_output(spec, "combined")
            left_values = _merge_numeric(frame, left, f"merge_aux feature {index}")
            if isinstance(right, str):
                right_values = _merge_numeric(frame, right, f"merge_aux feature {index}")
            elif isinstance(right, (int, float)) and not isinstance(right, bool):
                right_values = float(right)
            else:
                raise invalid(
                    f"merge_aux feature {index}.right must be a column or a number", repr(right)
                )
            if operator == "+":
                values = left_values + right_values
            elif operator == "-":
                values = left_values - right_values
            elif operator == "*":
                values = left_values * right_values
            elif operator == "/":
                values = pd.Series(
                    _safe_divide(
                        left_values.to_numpy(dtype=float),
                        right_values.to_numpy(dtype=float)
                        if isinstance(right_values, pd.Series)
                        else np.full(len(frame), right_values),
                    ),
                    index=frame.index,
                )
            else:
                raise invalid(
                    f"merge_aux feature {index}.operator must be one of + - * /", repr(operator)
                )
        else:
            raise invalid(
                f"merge_aux feature {index} has unknown op '{op}'",
                "use rolling_z, moving_mean, change or combine",
            )
        if output in frame.columns:
            raise invalid(
                f"merge_aux feature output '{output}' already exists",
                "choose another output name",
            )
        frame[output] = values
        kinds[output] = "numeric"
        meta.updates[output] = {"encoding": "passthrough"}
    if features:
        meta.notes.append(f"derived {len(features)} auxiliary feature(s)")

    dropped = params.get("drop") or []
    if dropped:
        if not isinstance(dropped, (list, tuple)):
            raise invalid("merge_aux.drop must be a list of columns", repr(dropped))
        missing = [str(name) for name in dropped if str(name) not in frame.columns]
        if missing:
            raise invalid("merge_aux.drop names unknown columns: " + ", ".join(missing))
        frame = frame.drop(columns=[str(name) for name in dropped])
        for name in dropped:
            kinds.pop(str(name), None)

    if params.get("fill") == "ffill":
        for name in frame.columns:
            if name != key:
                frame[name] = frame[name].ffill()
        meta.notes.append("forward-filled the auxiliary table")

    frame = frame.sort_values(key, kind="mergesort").reset_index(drop=True)
    return _copy(table, frame, kinds), meta


def merge_aux_frame(table: Table, aux: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Join a prepared auxiliary table onto the primary frame."""

    key = str(params.get("on") or "date")
    if key not in table.frame.columns:
        raise invalid(f"merge_aux key '{key}' does not exist in the primary table")
    if key not in aux.frame.columns:
        raise invalid(f"merge_aux key '{key}' does not exist in the auxiliary table")
    how = str(params.get("how") or "left")
    if how not in ("left", "asof"):
        raise invalid("merge_aux.how must be 'left' or 'asof'", repr(how))
    direction = str(params.get("direction") or "backward")
    if direction not in ("backward", "forward", "nearest"):
        raise invalid("merge_aux.direction must be backward, forward or nearest", repr(direction))

    requested = params.get("columns") or []
    if requested and not isinstance(requested, (list, tuple)):
        raise invalid("merge_aux.columns must be a list of columns", repr(requested))
    right = aux.frame.copy()
    if requested:
        missing = [str(name) for name in requested if str(name) not in right.columns]
        if missing:
            raise invalid("merge_aux.columns names unknown columns: " + ", ".join(missing))
        right = right[[key] + [str(name) for name in requested]]
    added = [name for name in right.columns if name != key]
    if not added:
        raise invalid("merge_aux would add no columns", "request at least one auxiliary column")
    collisions = [name for name in added if name in table.frame.columns]
    if collisions:
        raise invalid(
            "merge_aux columns already exist in the primary table: " + ", ".join(collisions),
            "rename them in the auxiliary table or drop them first",
        )

    kinds = dict(table.kinds)
    for name in added:
        kinds[name] = aux.kinds.get(name, "numeric")
    try:
        if how == "left":
            produced = pd.merge(
                table.frame, right, on=key, how="left", validate="many_to_one"
            )
        else:
            produced = pd.merge_asof(
                table.frame.sort_values(key, kind="mergesort"),
                right.sort_values(key, kind="mergesort"),
                on=key,
                direction=direction,
            )
    except (ValueError, TypeError, KeyError) as exc:
        raise invalid(f"merge_aux could not join the tables on '{key}'", str(exc)) from exc

    produced = produced.sort_values(key, kind="mergesort").reset_index(drop=True)
    shift = _merge_int(params.get("shift", 0), "merge_aux.shift", minimum=0)
    if shift:
        for name in added:
            produced[name] = produced[name].shift(shift)
    meta = Meta()
    meta.notes.append(f"joined {len(added)} column(s) from the auxiliary table")
    return _copy(table, produced, kinds), meta


def finance_clean_prices(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Coerce OHLC to numbers, repair impossible ranges, and optionally drop bad rows.

    Missing or non-positive prices poison every later ratio.  Repairing
    ``high``/``low`` around the open/close body keeps otherwise usable rows;
    invalid rows are removed by default instead of silently becoming NaN
    features.
    """

    columns = {
        "open": _finance_column(params, "open", "open"),
        "high": _finance_column(params, "high", "high"),
        "low": _finance_column(params, "low", "low"),
        "close": _finance_column(params, "close", "close"),
    }
    for name in columns.values():
        _require(table, name)
    frame = table.frame.copy()
    values = {
        key: pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        for key, name in columns.items()
    }
    body_high = np.maximum(values["open"], values["close"])
    body_low = np.minimum(values["open"], values["close"])
    repair = bool(params.get("repair", True))
    high = values["high"]
    low = values["low"]
    if repair:
        high = np.fmax(high, body_high)
        low = np.fmin(low, body_low)
    repaired = int(
        np.sum(
            ~np.isfinite(values["high"])
            | ~np.isfinite(values["low"])
            | (values["high"] < body_high)
            | (values["low"] > body_low)
        )
    )
    valid = np.ones(len(frame), dtype=bool)
    for array in (values["open"], high, low, values["close"]):
        valid &= np.isfinite(array) & (array > 0)
    valid &= high >= body_high
    valid &= low <= body_low
    frame[columns["open"]] = values["open"]
    frame[columns["high"]] = high
    frame[columns["low"]] = low
    frame[columns["close"]] = values["close"]
    kinds = dict(table.kinds)
    for name in columns.values():
        kinds[name] = "numeric"
    meta = Meta()
    if repair and repaired:
        meta.notes.append(f"repaired high/low on {repaired} row(s)")
    dropped = 0
    if bool(params.get("drop_invalid", True)):
        dropped = int((~valid).sum())
        frame = frame.loc[valid].reset_index(drop=True)
        if frame.empty:
            raise preprocess_failed(
                "finance_clean_prices removed every row",
                "check the open/high/low/close columns for missing or non-positive values",
            )
        meta.notes.append(f"dropped {dropped} invalid price row(s)")
    elif not bool(valid.all()):
        meta.notes.append(f"kept {int((~valid).sum())} invalid price row(s)")
    return _copy(table, frame, kinds), meta


def finance_upper_shadow(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    high = _numeric_values(table, _finance_column(params, "high", "high"))
    opened = _numeric_values(table, _finance_column(params, "open", "open"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    body_high = pd.concat([opened, close], axis=1).max(axis=1)
    values = _safe_divide((high - body_high).to_numpy(dtype=float), close.to_numpy(dtype=float))
    return _finance_add(table, params, "upper_shadow", values, "added upper shadow")


def finance_lower_shadow(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    low = _numeric_values(table, _finance_column(params, "low", "low"))
    opened = _numeric_values(table, _finance_column(params, "open", "open"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    body_low = pd.concat([opened, close], axis=1).min(axis=1)
    values = _safe_divide((body_low - low).to_numpy(dtype=float), close.to_numpy(dtype=float))
    return _finance_add(table, params, "lower_shadow", values, "added lower shadow")


def finance_close_position(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    high = _numeric_values(table, _finance_column(params, "high", "high"))
    low = _numeric_values(table, _finance_column(params, "low", "low"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    values = _safe_divide(
        (close - low).to_numpy(dtype=float), (high - low).to_numpy(dtype=float)
    )
    return _finance_add(table, params, "close_pos", values, "added close position")


def finance_intraday_return(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    opened = _numeric_values(table, _finance_column(params, "open", "open"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    values = _safe_divide(close.to_numpy(dtype=float), opened.to_numpy(dtype=float)) - 1.0
    return _finance_add(table, params, "intraday", values, "added intraday return")


def finance_gap(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    opened = _numeric_values(table, _finance_column(params, "open", "open"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    previous = close.shift(1).to_numpy(dtype=float)
    values = _safe_divide(opened.to_numpy(dtype=float), previous) - 1.0
    return _finance_add(table, params, "gap", values, "added overnight gap")


def finance_range_pct(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    high = _numeric_values(table, _finance_column(params, "high", "high"))
    low = _numeric_values(table, _finance_column(params, "low", "low"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    values = _safe_divide(
        (high - low).to_numpy(dtype=float), close.to_numpy(dtype=float)
    )
    return _finance_add(table, params, "range_pct", values, "added range ratio")


def finance_body_ratio(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    opened = _numeric_values(table, _finance_column(params, "open", "open"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    values = _safe_divide(
        np.abs(close.to_numpy(dtype=float) - opened.to_numpy(dtype=float)),
        close.to_numpy(dtype=float),
    )
    return _finance_add(table, params, "body_ratio", values, "added body ratio")


def finance_return(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    column = _finance_column(params, "column", "close")
    series = _numeric_values(table, column)
    try:
        lag = int(params.get("lag", 1))
    except (TypeError, ValueError) as exc:
        raise invalid("finance_return.lag must be an integer") from exc
    if lag < 1:
        raise invalid("finance_return.lag must be at least 1")
    method = str(params.get("method") or "simple").strip().lower()
    previous = series.shift(lag).to_numpy(dtype=float)
    ratio = _safe_divide(series.to_numpy(dtype=float), previous)
    if method == "simple":
        values = ratio - 1.0
    elif method == "log":
        values = np.full(ratio.shape, np.nan)
        valid = np.isfinite(ratio) & (ratio > 0)
        values[valid] = np.log(ratio[valid])
    else:
        raise invalid("finance_return.method must be simple or log")
    return _finance_add(
        table, params, f"return_{lag}d", values, f"added {lag}-period return"
    )


def finance_multi_return(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    column = _finance_column(params, "column", "close")
    series = _numeric_values(table, column)
    lags = _finance_integers(params, "lags", [1, 5, 20])
    prefix = _finance_prefix(params, "return")
    method = str(params.get("method") or "simple").strip().lower()
    if method not in ("simple", "log"):
        raise invalid("finance_multi_return.method must be simple or log")
    values: dict[str, np.ndarray] = {}
    for lag in lags:
        ratio = _safe_divide(
            series.to_numpy(dtype=float), series.shift(lag).to_numpy(dtype=float)
        )
        if method == "simple":
            values[f"{prefix}_{lag}d"] = ratio - 1.0
        else:
            logs = np.full(ratio.shape, np.nan)
            valid = np.isfinite(ratio) & (ratio > 0)
            logs[valid] = np.log(ratio[valid])
            values[f"{prefix}_{lag}d"] = logs
    return _finance_add_many(
        table,
        values,
        f"added {len(values)} multi-horizon return(s)",
    )


def finance_ma_ratio(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    window = _finance_window(params)
    baseline = _finance_rolling(series, window).mean()
    values = _safe_divide(series.to_numpy(dtype=float), baseline.to_numpy(dtype=float)) - 1.0
    return _finance_add(table, params, "ma_ratio", values, "added moving-average ratio")


def finance_bollinger_position(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    window = _finance_window(params)
    rolling = _finance_rolling(series, window)
    values = _safe_divide(
        (series - rolling.mean()).to_numpy(dtype=float),
        rolling.std(ddof=0).to_numpy(dtype=float),
    )
    return _finance_add(table, params, "bb_position", values, "added Bollinger position")


def finance_atr(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    high = _numeric_values(table, _finance_column(params, "high", "high"))
    low = _numeric_values(table, _finance_column(params, "low", "low"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    window = _finance_window(params, default=14)
    previous = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - previous).abs(),
            (low - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    average = true_range.rolling(window, min_periods=min(5, window)).mean()
    values = _safe_divide(average.to_numpy(dtype=float), close.to_numpy(dtype=float))
    return _finance_add(table, params, "atr_pct", values, "added ATR ratio")


def finance_rsi(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    window = _finance_window(params, default=14)
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    gains = gain.to_numpy(dtype=float)
    losses = loss.to_numpy(dtype=float)
    values = np.full(gains.shape, np.nan)
    valid = np.isfinite(gains) & np.isfinite(losses)
    growing = valid & (losses == 0) & (gains > 0)
    flat = valid & (losses == 0) & (gains == 0)
    falling = valid & (losses > 0)
    values[growing] = 100.0
    values[flat] = 50.0
    values[falling] = 100.0 - 100.0 / (1.0 + gains[falling] / losses[falling])
    return _finance_add(table, params, "rsi", values, "added RSI")


def finance_macd(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    try:
        fast = int(params.get("fast", 12))
        slow = int(params.get("slow", 26))
        signal = int(params.get("signal", 9))
    except (TypeError, ValueError) as exc:
        raise invalid("finance_macd periods must be integers") from exc
    if min(fast, slow, signal) < 1 or fast >= slow:
        raise invalid("finance_macd needs 1 <= fast < slow and signal >= 1")
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    values = _safe_divide((macd - signal_line).to_numpy(dtype=float), series.to_numpy(dtype=float))
    return _finance_add(table, params, "macd_hist", values, "added normalized MACD histogram")


def finance_return_zscore(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    rolling = _finance_rolling(series, window)
    values = _safe_divide(
        (series - rolling.mean()).to_numpy(dtype=float),
        rolling.std(ddof=0).to_numpy(dtype=float),
    )
    return _finance_add(table, params, "return_zscore", values, "added return z-score")


def finance_volatility(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    values = _finance_rolling(series, window).std(ddof=0).to_numpy(dtype=float)
    return _finance_add(table, params, "volatility", values, "added rolling volatility")


def finance_ma_spread(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    fast = _numeric_values(table, _finance_column(params, "fast"))
    slow = _numeric_values(table, _finance_column(params, "slow"))
    values = (fast - slow).to_numpy(dtype=float)
    return _finance_add(table, params, "ma_spread", values, "added moving-average spread")


def finance_volume_ratio(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    baseline = _finance_rolling(series, window).mean()
    values = _safe_divide(series.to_numpy(dtype=float), baseline.to_numpy(dtype=float))
    return _finance_add(table, params, "volume_ratio", values, "added volume ratio")


def finance_turnover_ratio(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    baseline = _finance_rolling(series, window).mean()
    values = _safe_divide(series.to_numpy(dtype=float), baseline.to_numpy(dtype=float))
    return _finance_add(table, params, "turnover_ratio", values, "added turnover ratio")


def finance_avg_trade_size(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    turnover = _numeric_values(table, _finance_column(params, "turnover"))
    volume = _numeric_values(table, _finance_column(params, "volume"))
    values = _safe_divide(turnover.to_numpy(dtype=float), volume.to_numpy(dtype=float))
    return _finance_add(table, params, "avg_trade_size", values, "added average trade size")


def finance_news_score_zscore(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    rolling = _finance_rolling(series, window)
    values = _safe_divide(
        (series - rolling.mean()).to_numpy(dtype=float),
        rolling.std(ddof=0).to_numpy(dtype=float),
    )
    return _finance_add(table, params, "news_score_z", values, "added news score z-score")


def finance_news_count_log(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    values = np.log1p(np.maximum(series.to_numpy(dtype=float), 0.0))
    return _finance_add(table, params, "news_count_log", values, "added log news count")


def finance_vwap_ratio(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    turnover = _numeric_values(table, _finance_column(params, "turnover", "turnover"))
    volume = _numeric_values(table, _finance_column(params, "volume", "volume"))
    window = _finance_window(params)
    rolling_turnover = _finance_rolling(turnover, window).sum()
    rolling_volume = _finance_rolling(volume, window).sum()
    vwap = _safe_divide(
        rolling_turnover.to_numpy(dtype=float), rolling_volume.to_numpy(dtype=float)
    )
    values = _safe_divide(close.to_numpy(dtype=float), vwap) - 1.0
    return _finance_add(table, params, "vwap_ratio", values, "added VWAP deviation")


def finance_volume_zscore(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column"))
    window = _finance_window(params)
    rolling = _finance_rolling(series, window)
    values = _safe_divide(
        (series - rolling.mean()).to_numpy(dtype=float),
        rolling.std(ddof=0).to_numpy(dtype=float),
    )
    return _finance_add(table, params, "volume_z", values, "added volume z-score")


def finance_trade_size_zscore(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    """Z-score the log average trade size instead of its drifting raw level.

    ``turnover / volume`` tracks the price level, so its mean shifts with the
    index level. The log ratio divided by its own rolling distribution keeps the
    shape information while removing the level drift.
    """

    turnover = _numeric_values(table, _finance_column(params, "turnover"))
    volume = _numeric_values(table, _finance_column(params, "volume"))
    window = _finance_window(params, default=60)
    ratio = _safe_divide(turnover.to_numpy(dtype=float), volume.to_numpy(dtype=float))
    use_log = bool(params.get("log", True))
    if use_log:
        logged = np.full(ratio.shape, np.nan)
        valid = np.isfinite(ratio) & (ratio > 0)
        logged[valid] = np.log(ratio[valid])
        ratio = logged
    series = pd.Series(ratio, index=table.frame.index)
    rolling = _finance_rolling(series, window)
    values = _safe_divide(
        (series - rolling.mean()).to_numpy(dtype=float),
        rolling.std(ddof=0).to_numpy(dtype=float),
    )
    note = "added log trade-size z-score" if use_log else "added trade-size z-score"
    return _finance_add(table, params, "trade_size_z", values, note)


def finance_drawdown(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    window = _finance_window(params)
    peak = _finance_rolling(series, window).max()
    values = _safe_divide(series.to_numpy(dtype=float), peak.to_numpy(dtype=float)) - 1.0
    return _finance_add(table, params, "drawdown", values, "added rolling drawdown")


def finance_range_position(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    high = _numeric_values(table, _finance_column(params, "high", "high"))
    low = _numeric_values(table, _finance_column(params, "low", "low"))
    close = _numeric_values(table, _finance_column(params, "close", "close"))
    window = _finance_window(params)
    rolling_high = _finance_rolling(high, window).max()
    rolling_low = _finance_rolling(low, window).min()
    values = _safe_divide(
        (close - rolling_low).to_numpy(dtype=float),
        (rolling_high - rolling_low).to_numpy(dtype=float),
    )
    return _finance_add(
        table, params, "range_position", values, "added multi-day range position"
    )


def finance_streak(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    series = _numeric_values(table, _finance_column(params, "column", "close"))
    delta = series.diff().to_numpy(dtype=float)
    values = np.full(delta.shape, np.nan)
    previous = 0
    for index, change in enumerate(delta):
        if not np.isfinite(change):
            previous = 0
            continue
        if change > 0:
            previous = previous + 1 if previous > 0 else 1
        elif change < 0:
            previous = previous - 1 if previous < 0 else -1
        else:
            previous = 0
        values[index] = previous
    return _finance_add(
        table, params, "streak", values, "added consecutive up/down streak"
    )


def finance_amihud(table: Table, params: dict[str, Any]) -> tuple[Table, Meta]:
    returns = _numeric_values(table, _finance_column(params, "column", "return_1d"))
    turnover = _numeric_values(table, _finance_column(params, "turnover", "turnover"))
    try:
        scale = float(params.get("scale", 1e8))
    except (TypeError, ValueError) as exc:
        raise invalid("finance_amihud.scale must be a number") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise invalid("finance_amihud.scale must be positive")
    values = (
        _safe_divide(
            np.abs(returns.to_numpy(dtype=float)), turnover.to_numpy(dtype=float)
        )
        * scale
    )
    return _finance_add(table, params, "amihud", values, "added Amihud illiquidity")


TOKEN_PATTERN = re.compile(r"[0-9A-Za-z_]+")


def _tokens(value: Any, lowercase: bool) -> list[str]:
    text = _cell_text(value)
    return TOKEN_PATTERN.findall(text.lower() if lowercase else text)


def fit_text_encode(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    from collections import Counter

    columns = _require_list(params.get("columns"), "text_encode.columns")
    method = str(params.get("method") or "tfidf")
    if method not in ("count", "tfidf", "hash"):
        raise invalid(
            f"text_encode: unknown method '{method}'", "use count, tfidf or hash"
        )
    maximum = int(params.get("max_features", 64))
    n_features = int(params.get("n_features", 64))
    lowercase = params.get("lowercase") is not False
    state: dict[str, Any] = {"method": method, "columns": {}}
    for name in columns:
        _require(table, name)
        texts = [_tokens(value, lowercase) for value in table.frame[name]]
        if method == "hash":
            state["columns"][name] = {"method": "hash", "n_features": n_features}
            continue
        counts: Counter[str] = Counter(token for tokens in texts for token in tokens)
        vocabulary = sorted(counts, key=lambda token: (-counts[token], token))[:maximum]
        vocabulary = sorted(vocabulary)
        documents = [set(tokens) for tokens in texts]
        idf = [
            math.log((1.0 + len(texts)) / (1.0 + sum(token in doc for doc in documents))) + 1.0
            for token in vocabulary
        ]
        state["columns"][name] = {
            "method": method,
            "vocabulary": vocabulary,
            "idf": idf,
            "lowercase": lowercase,
        }
    return state


def apply_text_encode(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    from collections import Counter

    meta = Meta()
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name, entry in (state.get("columns") or {}).items():
        if name not in frame.columns:
            continue
        method = entry.get("method")
        lowercase = entry.get("lowercase", True)
        texts = [_tokens(value, lowercase) for value in frame[name]]
        if method == "hash":
            buckets = max(1, int(entry.get("n_features", 64)))
            codes = [
                [zlib.crc32(token.encode("utf-8")) % buckets for token in tokens]
                for tokens in texts
            ]
            for bucket in range(buckets):
                column = f"{name}_hash_{bucket}"
                values = [float(sum(1 for code in row if code == bucket)) for row in codes]
                frame = _add(frame, kinds, column, values, meta)
            frame = _drop(frame, kinds, name, meta)
            meta.notes.append(f"hashed text '{name}' into {buckets} column(s)")
            continue
        vocabulary = list(entry.get("vocabulary") or [])
        idf = list(entry.get("idf") or [])
        rows: list[list[float]] = []
        for tokens in texts:
            counts = Counter(tokens)
            row = [float(counts.get(token, 0)) * (idf[index] if method == "tfidf" else 1.0)
                   for index, token in enumerate(vocabulary)]
            if method == "tfidf":
                norm = math.sqrt(sum(value * value for value in row))
                row = [value / norm if norm else 0.0 for value in row]
            rows.append(row)
        for index, token in enumerate(vocabulary):
            column = f"{name}_{method}_{index}"
            if column in frame.columns:
                raise invalid(f"text column '{column}' already exists", "rename the source column")
            frame = _add(frame, kinds, column, [row[index] for row in rows], meta)
            meta.updates[column] = {
                "encoding": method,
                "params": {"source": name, "token": token},
            }
        frame = _drop(frame, kinds, name, meta)
        meta.notes.append(f"{method} encoded text '{name}' into {len(vocabulary)} column(s)")
    if len(frame.columns) == 0:
        raise invalid("text_encode dropped every column", "keep at least one other column")
    return _copy(table, frame, kinds), meta


# ---------------------------------------------------------------------------
# feature selection
# ---------------------------------------------------------------------------


def _selection_candidates(
    table: Table, params: dict[str, Any], call: StepCall
) -> list[str]:
    requested = params.get("columns")
    if requested:
        candidates = _require_list(requested, "selection.columns")
        for name in candidates:
            if not _is_numeric(table, name):
                raise invalid(
                    f"feature selection needs numeric columns, '{name}' is not numeric",
                    "choose numeric columns or encode the text/category column first",
                )
        return candidates
    return [
        name
        for name in table.names
        if not call.protected(name) and _is_numeric(table, name)
    ]


def fit_select_variance(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    call = call or StepCall(label=label)
    candidates = _selection_candidates(table, params, call)
    threshold = float(params.get("threshold", 0.0))
    kept: list[str] = []
    dropped: list[str] = []
    for name in candidates:
        values = _numeric_values(table, name).dropna().to_numpy(dtype=float)
        variance = float(values.var()) if values.size > 1 else 0.0
        (kept if variance > threshold else dropped).append(name)
    if candidates and not kept:
        raise invalid(
            "select_variance would drop every candidate",
            "lower the threshold or choose fewer columns",
        )
    return {"keep": kept, "dropped": dropped, "threshold": threshold}


def fit_select_correlation(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    call = call or StepCall(label=label)
    candidates = _selection_candidates(table, params, call)
    threshold = float(params.get("threshold", 0.95))
    if threshold <= 0:
        raise invalid("select_correlation.threshold must be positive")
    data = {
        name: pd.to_numeric(table.frame[name], errors="coerce") for name in candidates
    }
    kept: list[str] = []
    dropped: list[str] = []
    for name in candidates:
        redundant = False
        for other in kept:
            pair = pd.DataFrame({name: data[name], other: data[other]}).dropna()
            if len(pair) < 2:
                continue
            correlation = float(pair[name].corr(pair[other]))
            if math.isfinite(correlation) and abs(correlation) >= threshold:
                redundant = True
                break
        (dropped if redundant else kept).append(name)
    return {"keep": kept, "dropped": dropped, "threshold": threshold}


def fit_select_model(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    target_label = label or _guess_label(table)
    if not target_label or target_label not in table.names:
        raise invalid("select_model needs a label column", "pass label=<column>")
    call = call or StepCall(label=target_label)
    candidates = [
        name
        for name in _selection_candidates(table, params, call)
        if name != target_label
    ]
    if not candidates:
        raise invalid("select_model has no numeric candidate columns")
    values, _ = _target_values(table, target_label)
    rows = [index for index, value in enumerate(values) if value is not None]
    if len(rows) < 2 or len({values[index] for index in rows}) < 2:
        raise invalid("select_model needs at least two label classes")
    from sklearn.linear_model import LogisticRegression

    matrix = np.column_stack(
        [
            pd.to_numeric(table.frame[name], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)[rows]
            for name in candidates
        ]
    )
    answers = np.asarray([values[index] for index in rows], dtype=float)
    model = LogisticRegression(max_iter=200, random_state=int(params.get("seed", 0)))
    try:
        model.fit(matrix, answers)
    except ValueError as exc:
        raise invalid(f"select_model could not fit its estimator: {exc}") from exc
    scores = np.abs(np.asarray(model.coef_, dtype=float))
    importance = scores.sum(axis=0) if scores.ndim > 1 else scores
    top_k = min(int(params.get("top_k", 5)), len(candidates))
    order = sorted(range(len(candidates)), key=lambda index: (-importance[index], candidates[index]))
    kept = sorted(candidates[index] for index in order[:top_k])
    dropped = [name for name in candidates if name not in kept]
    return {"keep": kept, "dropped": dropped, "top_k": top_k}


def apply_select(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    meta = Meta()
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    for name in state.get("dropped") or []:
        if name in frame.columns:
            frame = _drop(frame, kinds, name, meta)
    meta.notes.append(
        f"feature selection kept {len(state.get('keep') or [])} column(s)"
    )
    return _copy(table, frame, kinds), meta


# ---------------------------------------------------------------------------
# sampling and sample weights
# ---------------------------------------------------------------------------


def balance_rows(table: Table, params: dict[str, Any], call: StepCall) -> tuple[Table, Meta]:
    method = str(params.get("method") or "over")
    if method not in ("over", "under", "smote"):
        raise invalid(f"balance: unknown method '{method}'", "use over, under or smote")
    if call.split != "train":
        return _copy(table), Meta(notes=[f"balance skipped on '{call.split or 'input'}'"])
    label = call.label or _guess_label(table)
    if not label or label not in table.names:
        raise invalid("balance needs a label column", "pass label=<column>")
    texts = [_cell_text(value) for value in table.frame[label]]
    groups: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        groups.setdefault(text, []).append(index)
    if len(groups) < 2:
        raise invalid("balance needs at least two label classes")
    counts = {text: len(indices) for text, indices in groups.items()}
    target = max(counts.values()) if method in ("over", "smote") else min(counts.values())
    rng = np.random.RandomState(call.seed)
    if method == "smote":
        return _smote_table(table, params, call, label, groups, counts, target, rng)
    chosen: list[int] = []
    for text, indices in groups.items():
        count = len(indices)
        if method == "under" and count > target:
            chosen.extend(int(index) for index in rng.choice(indices, target, replace=False))
        else:
            chosen.extend(indices)
            if method == "over" and count < target:
                chosen.extend(
                    int(index)
                    for index in rng.choice(indices, target - count, replace=True)
                )
    order = list(rng.permutation(len(chosen)))
    chosen = [chosen[index] for index in order]
    frame = table.frame.iloc[chosen].reset_index(drop=True)
    raw = [table.raw[index] for index in chosen]
    meta = Meta(notes=[f"{method}-sampled {len(chosen)} row(s) on train"])
    return Table(list(table.names), dict(table.kinds), frame, raw), meta


def _smote_table(
    table: Table,
    params: dict[str, Any],
    call: StepCall,
    label: str,
    groups: dict[str, list[int]],
    counts: dict[str, int],
    target: int,
    rng: np.random.RandomState,
) -> tuple[Table, Meta]:
    numeric = [
        name
        for name in table.names
        if name != label and not call.protected(name) and _is_numeric(table, name)
    ]
    if not numeric:
        raise invalid("smote needs at least one numeric feature")
    neighbors = max(1, int(params.get("k_neighbors", 5)))
    matrix = np.column_stack(
        [
            pd.to_numeric(table.frame[name], errors="coerce")
            .fillna(pd.to_numeric(table.frame[name], errors="coerce").mean())
            .to_numpy(dtype=float)
            for name in numeric
        ]
    )
    additions: list[dict[str, Any]] = []
    for text, indices in groups.items():
        need = target - counts[text]
        if need <= 0:
            continue
        if len(indices) < 2:
            for _ in range(need):
                position = int(rng.choice(indices))
                additions.append(
                    {name: table.frame[name].iloc[position] for name in table.names}
                )
            continue
        points = matrix[indices]
        for _ in range(need):
            base_position = int(rng.randint(len(indices)))
            distance = np.linalg.norm(points - points[base_position], axis=1)
            order = np.argsort(distance)
            candidates = [int(index) for index in order if index != base_position][:neighbors]
            neighbour_position = candidates[int(rng.randint(len(candidates)))] if candidates else base_position
            alpha = float(rng.random())
            base = indices[base_position]
            neighbour = indices[neighbour_position]
            row: dict[str, Any] = {}
            for name in table.names:
                if name in numeric:
                    start = float(matrix[base, numeric.index(name)])
                    end = float(matrix[neighbour, numeric.index(name)])
                    row[name] = start + alpha * (end - start)
                else:
                    row[name] = table.frame[name].iloc[base]
            row[label] = table.frame[label].iloc[base]
            additions.append(row)
    if additions:
        frame = pd.concat(
            [table.frame, pd.DataFrame(additions, columns=list(table.names))],
            ignore_index=True,
        )
    else:  # pragma: no cover - target equals every class count
        frame = table.frame.copy()
    meta = Meta(notes=[f"smote added {len(additions)} row(s) on train"])
    return fdtab.table_from_frame(frame, dict(table.kinds)), meta


def fit_sample_weight(
    table: Table, params: dict[str, Any], label: Optional[str], call: Optional[StepCall] = None
) -> dict[str, Any]:
    label = label or _guess_label(table)
    if not label or label not in table.names:
        raise invalid("sample_weight needs a label column", "pass label=<column>")
    method = str(params.get("method") or "balanced")
    if method not in ("balanced", "inverse"):
        raise invalid(
            f"sample_weight: unknown method '{method}'", "use balanced or inverse"
        )
    texts = [_cell_text(value) for value in table.frame[label]]
    counts: dict[str, int] = {}
    for text in texts:
        counts[text] = counts.get(text, 0) + 1
    if method == "balanced":
        weights = {
            text: len(texts) / (len(counts) * count) for text, count in counts.items()
        }
    else:
        weights = {text: 1.0 / count for text, count in counts.items()}
    return {
        "column": str(params.get("column") or "sample_weight"),
        "method": method,
        "weights": weights,
    }


def apply_sample_weight(
    table: Table, params: dict[str, Any], state: dict[str, Any], call: Optional[StepCall] = None
) -> tuple[Table, Meta]:
    label = call.label if call is not None else None
    label = label or _guess_label(table)
    if not label or label not in table.names:
        raise invalid("sample_weight needs a label column", "pass label=<column>")
    column = str(state.get("column") or "sample_weight")
    if column in table.names:
        raise invalid(f"sample weight column '{column}' already exists", "pick another name")
    weights = dict(state.get("weights") or {})
    frame = table.frame.copy()
    kinds = dict(table.kinds)
    meta = Meta()
    frame = _add(
        frame,
        kinds,
        column,
        [float(weights.get(_cell_text(value), 1.0)) for value in frame[label]],
        meta,
    )
    meta.updates[column] = {
        "role": "ignored",
        "encoding": "weight",
        "params": {"method": state.get("method"), "label": label},
    }
    meta.notes.append(f"added sample weights in '{column}'")
    return _copy(table, frame, kinds), meta


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

STRUCTURAL: dict[str, Callable[[Table, dict[str, Any]], tuple[Table, Meta]]] = {
    "select": select,
    "drop": drop,
    "rename": rename,
    "cast": cast,
    "sort": sort_rows,
    "split_random_holdout": split_random_holdout,
    "filter": filter_rows,
    "dedupe": dedupe,
    "dropna": dropna,
    "group": group,
    "missing_indicator": missing_indicator,
    "interaction": interaction_features,
    "date_calendar": date_calendar,
    "date_cyclic": date_cyclic,
    "date_fourier": date_fourier,
    "date_lag": date_lag,
    "date_rolling": date_rolling,
    "rolling_rank": rolling_rank,
    "date_diff": date_diff,
    "date_holiday": date_holiday,
    "finance_clean_prices": finance_clean_prices,
    "finance_upper_shadow": finance_upper_shadow,
    "finance_lower_shadow": finance_lower_shadow,
    "finance_close_position": finance_close_position,
    "finance_intraday_return": finance_intraday_return,
    "finance_gap": finance_gap,
    "finance_range_pct": finance_range_pct,
    "finance_body_ratio": finance_body_ratio,
    "finance_return": finance_return,
    "finance_multi_return": finance_multi_return,
    "finance_ma_ratio": finance_ma_ratio,
    "finance_bollinger_position": finance_bollinger_position,
    "finance_atr": finance_atr,
    "finance_rsi": finance_rsi,
    "finance_macd": finance_macd,
    "finance_return_zscore": finance_return_zscore,
    "finance_volatility": finance_volatility,
    "finance_ma_spread": finance_ma_spread,
    "finance_volume_ratio": finance_volume_ratio,
    "finance_turnover_ratio": finance_turnover_ratio,
    "finance_avg_trade_size": finance_avg_trade_size,
    "finance_news_score_zscore": finance_news_score_zscore,
    "finance_news_count_log": finance_news_count_log,
    "finance_vwap_ratio": finance_vwap_ratio,
    "finance_volume_zscore": finance_volume_zscore,
    "finance_trade_size_zscore": finance_trade_size_zscore,
    "finance_drawdown": finance_drawdown,
    "finance_range_position": finance_range_position,
    "finance_streak": finance_streak,
    "finance_amihud": finance_amihud,
}

STRUCTURAL_CONTEXT = {
    "balance": balance_rows,
    "window": window,
    "mark_ignored": mark_ignored,
}

FITTABLE = {
    "fill_missing": (fit_fill_missing, apply_fill_missing),
    "model_impute": (fit_model_impute, apply_model_impute),
    "clip_outliers": (fit_clip_outliers, apply_clip_outliers),
    "scale": (fit_scale, apply_scale),
    "bin_numeric": (fit_bin_numeric, apply_bin_numeric),
    "encode": (fit_encode, apply_encode),
    "text_encode": (fit_text_encode, apply_text_encode),
    "select_variance": (fit_select_variance, apply_select),
    "select_correlation": (fit_select_correlation, apply_select),
    "select_model": (fit_select_model, apply_select),
    "sample_weight": (fit_sample_weight, apply_sample_weight),
}

STEP_NAMES = tuple(
    sorted(set(STRUCTURAL) | set(STRUCTURAL_CONTEXT) | set(FITTABLE))
)


def is_fittable(name: str) -> bool:
    _require_step(name)
    return name in FITTABLE


def _require_step(name: str) -> None:
    if name not in STRUCTURAL and name not in STRUCTURAL_CONTEXT and name not in FITTABLE:
        raise invalid(f"unknown preprocessing step '{name}'", "run preprocess with action=catalog")


def _call(label: Optional[str], roles: Optional[dict[str, str]], split: str, seed: int) -> StepCall:
    return StepCall(split=split, label=label, roles=dict(roles or {}), seed=seed)


def fit_step(
    name: str,
    table: Table,
    params: dict[str, Any],
    *,
    label: Optional[str] = None,
    split: str = "train",
    roles: Optional[dict[str, str]] = None,
    seed: int = 0,
) -> dict[str, Any]:
    _require_step(name)
    if name not in FITTABLE:
        return {}
    fit, _ = FITTABLE[name]
    call = _call(label, roles, split, seed)
    try:
        return fit(table, dict(params or {}), label, call)
    except (ValueError, TypeError) as exc:
        raise invalid(f"step '{name}' could not learn from this table", str(exc)) from exc


def apply_step(
    name: str,
    table: Table,
    params: dict[str, Any],
    state: Optional[dict[str, Any]] = None,
    *,
    split: str = "",
    label: Optional[str] = None,
    roles: Optional[dict[str, str]] = None,
    seed: int = 0,
) -> tuple[Table, dict[str, Any]]:
    _require_step(name)
    values = dict(params or {})
    call = _call(label, roles, split, seed)
    if name in STRUCTURAL:
        produced, meta = STRUCTURAL[name](table, values)
        return produced, meta.to_json()
    if name in STRUCTURAL_CONTEXT:
        produced, meta = STRUCTURAL_CONTEXT[name](table, values, call)
        return produced, meta.to_json()
    fit, apply = FITTABLE[name]
    learned = state if state else fit(table, values, label, call)
    try:
        produced, meta = apply(table, values, dict(learned or {}), call)
    except (ValueError, TypeError) as exc:
        raise invalid(f"step '{name}' failed", str(exc)) from exc
    return produced, meta.to_json()
