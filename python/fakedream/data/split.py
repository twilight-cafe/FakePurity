"""The split flow: cut one dataset into train / verify (and optionally test).

A split flow always produces a training and a validation table; the test table is
optional.  The flow may be asked for names explicitly, or the split document
itself decides whether a test share/assignment exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ..errors import invalid, preprocess_failed
from ..spec import MAX_SEED
from .table import Table

SPLITS: tuple[str, ...] = ("train", "verify", "test")
REQUIRED_SPLITS: tuple[str, ...] = ("train", "verify")


@dataclass
class SplitResult:
    tables: dict[str, Table]
    criteria: dict[str, Any]
    counts: dict[str, int]
    dropped_column: Optional[str] = None
    notes: list[str] = field(default_factory=list)


def resolve_split_names(
    spec: Any, include_test: Optional[bool] = None
) -> tuple[str, ...]:
    """Choose the output names.

    ``include_test=True`` always asks for three tables, ``False`` for two.  When
    the caller says nothing, the split document decides: a ``test`` share above
    zero, or a ``test`` target in a column assignment, enables the test table.
    """

    if include_test is True:
        return SPLITS
    if include_test is False:
        return REQUIRED_SPLITS
    if not isinstance(spec, dict):
        return REQUIRED_SPLITS
    if spec.get("by") == "column":
        assign = spec.get("assign")
        if isinstance(assign, dict) and "test" in assign.values():
            return SPLITS
        return REQUIRED_SPLITS
    share = spec.get("test")
    if isinstance(share, bool) or not isinstance(share, (int, float)):
        return REQUIRED_SPLITS
    return SPLITS if share > 0 else REQUIRED_SPLITS


def resolve_split_step(params: dict[str, Any]) -> tuple[dict[str, Any], Optional[bool]]:
    """Read a split flow's parameters.

    The documented form is ``{"split": {...}, "test": true|false}``; a bare
    split document (``{"by": ..., "train": ..., "verify": ...}``) is accepted as
    shorthand so a client can hand the flow exactly what it would hand the host.
    """

    if not isinstance(params, dict):
        raise invalid("split flow params must be a JSON object")
    flag = params.get("include_test", params.get("test"))
    if params.get("include_test") is not None:
        flag = params.get("include_test")
    elif "test" in params and not isinstance(params["test"], bool):
        # ``test`` is a numeric share in a bare split document.
        flag = None
    if "split" in params:
        spec = params.get("split")
        if not isinstance(spec, dict):
            raise invalid("split flow parameter 'split' must be a JSON object")
        if not isinstance(flag, bool):
            flag = None
        return dict(spec), flag
    if "by" not in params:
        raise invalid(
            "the split flow needs a split document",
            'pass params={"split": {"by": "random", "train": 0.8, "verify": 0.2}}',
        )
    spec = {key: value for key, value in params.items() if key != "include_test"}
    if isinstance(params.get("test"), bool):
        spec.pop("test", None)
        return spec, params["test"]
    if isinstance(flag, bool):
        return spec, flag
    return spec, None


def split_table(
    table: Table,
    spec: Any,
    *,
    default_seed: int = 0,
    names: Optional[Sequence[str]] = None,
    include_test: Optional[bool] = None,
) -> SplitResult:
    """Split ``table`` according to ``spec``.

    ``{"by": "column", "column": "part", "assign": {"a": "train", ...}}`` or
    ``{"by": "random", "train": 0.7, "verify": 0.2, "test": 0.1, "seed": 3}``.
    """

    if not isinstance(spec, dict):
        raise invalid("split must be a JSON object", 'example: {"by":"random","train":0.8,"verify":0.2}')
    if names is None:
        names = resolve_split_names(spec, include_test)
    outputs = tuple(names)
    if len(outputs) < 2:
        raise invalid("a split needs at least train and verify")
    unknown = [name for name in outputs if name not in SPLITS]
    if unknown:
        raise invalid(
            "split output names must be train, verify or test",
            "unknown: " + ", ".join(unknown),
        )
    if len(set(outputs)) != len(outputs):
        raise invalid("split output names must be unique")
    if "train" not in outputs or "verify" not in outputs:
        raise invalid("a split must output train and verify")
    mode = spec.get("by")
    if mode == "column":
        return _split_by_column(table, spec, outputs)
    if mode == "random":
        return _split_by_random(table, spec, default_seed, outputs)
    if mode == "stratified":
        return _split_by_stratified(table, spec, default_seed, outputs)
    if mode == "time":
        return _split_by_time(table, spec, default_seed, outputs)
    if mode == "group":
        return _split_by_group(table, spec, default_seed, outputs)
    raise invalid(
        f"split.by='{mode}' is not supported",
        "use 'column', 'random', 'stratified', 'time' or 'group'",
    )


def _windowed_column(table: Table, column: Any) -> Any:
    """A window flow renames every non-tag column to ``<name>_<position>``.

    Letting a split document keep naming the original column is friendlier than
    making the user find the last window position by hand; the latest position is
    the row that is being split.
    """

    if not column or not isinstance(column, str) or column in table.names:
        return column
    matches: list[tuple[int, str]] = []
    for name in table.names:
        if not name.startswith(f"{column}_"):
            continue
        suffix = name[len(column) + 1 :]
        if suffix.isdigit():
            try:
                matches.append((int(suffix), name))
            except ValueError:
                # CPython refuses int(str) beyond 4300 digits; such a suffix is
                # a column name, not a window position.
                continue
    if not matches:
        return column
    return max(matches)[1]


def _split_by_column(table: Table, spec: dict, names: Sequence[str]) -> SplitResult:
    source_column = spec.get("column")
    column = _windowed_column(table, source_column)
    if not column or column not in table.names:
        raise invalid(
            f"split column '{source_column}' is not in the dataset",
            "available columns: " + ", ".join(table.names),
        )
    drop_columns = [column]
    if isinstance(source_column, str) and source_column != column:
        # A window flow leaves one copy per position; every copy carries the
        # split assignment, so none may leak into the model features.
        drop_columns = [
            name
            for name in table.names
            if name == column
            or (
                name.startswith(f"{source_column}_")
                and name[len(source_column) + 1 :].isdigit()
            )
        ]
    assign = spec.get("assign")
    if not isinstance(assign, dict) or not assign:
        raise invalid(
            "split.assign must map column values onto split names",
            'example: {"a":"train","b":"verify","c":"test"}',
        )
    for value, name in assign.items():
        if name not in SPLITS:
            raise invalid(
                f"split.assign['{value}']='{name}' is not a split name",
                "use train, verify or test",
            )
        if name not in names:
            raise invalid(
                f"split.assign['{value}']='{name}' targets a split that is not enabled",
                "drop that assignment or enable the test table",
            )
    drop_unknown = bool(spec.get("drop_unknown", False))
    buckets: dict[str, list[int]] = {name: [] for name in names}
    unknown: dict[str, int] = {}
    values = list(table.frame[column])
    for index, value in enumerate(values):
        key = _value_key(value)
        target = assign.get(key)
        if target is None:
            unknown[key] = unknown.get(key, 0) + 1
            continue
        buckets[target].append(index)
    if unknown and not drop_unknown:
        preview = ", ".join(
            f"'{key}' ({count} rows)" for key, count in list(sorted(unknown.items()))[:5]
        )
        raise preprocess_failed(
            f"split column '{column}' contains values that are not assigned",
            preview + (", ..." if len(unknown) > 5 else "")
            + "; add them to split.assign or set split.drop_unknown=true",
        )
    empty = [name for name in names if not buckets[name]]
    if empty:
        raise preprocess_failed(
            "split produced empty parts: " + ", ".join(empty),
            "check split.assign and the values in column '" + column + "'",
        )
    subsets: dict[str, Table] = {}
    for name in names:
        subsets[name] = _drop(table, buckets[name], drop_columns)
    counts = {name: len(buckets[name]) for name in names}
    criteria = {
        "by": "column",
        "column": column,
        "assign": dict(sorted(assign.items())),
        "dropped_column": column,
        "dropped_columns": list(drop_columns),
        "names": list(names),
        "counts": counts,
    }
    if unknown:
        criteria["dropped_values"] = dict(sorted(unknown.items()))
    notes = [f"split column '{column}' is not kept in the result"]
    return SplitResult(subsets, criteria, counts, dropped_column=column, notes=notes)


def _drop(table: Table, indices: list[int], columns: Sequence[str]) -> Table:
    dropped = set(columns)
    positions = {
        index for index, name in enumerate(table.names) if name in dropped
    }
    frame = (
        table.frame.iloc[indices]
        .reset_index(drop=True)
        .drop(columns=[name for name in table.names if name in dropped])
    )
    raw = [
        [cell for position, cell in enumerate(table.raw[index]) if position not in positions]
        for index in indices
    ]
    kinds = {name: kind for name, kind in table.kinds.items() if name not in dropped}
    return Table(list(frame.columns), kinds, frame, raw)


def _value_key(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, pd.Timestamp):
        if value == value.normalize():
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(value, float) and value != value:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _split_settings(
    table: Table, spec: dict, default_seed: int, label: str, names: Sequence[str]
) -> tuple[dict[str, float], dict[str, int], int]:
    """Parse the requested shares, the seed and the resulting row counts."""

    shares: dict[str, float] = {}
    for name in names:
        raw = spec.get(name)
        if raw is None:
            raise invalid(f"split.{name} is required for a {label} split")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise invalid(f"split.{name} must be a number", repr(raw))
        try:
            value = float(raw)
        except OverflowError as exc:
            # JSON integers are unbounded; a value too large for a float used
            # to escape as the worker's OverflowError and surface as a 500.
            raise invalid(f"split.{name} must be a finite number", repr(raw)) from exc
        if not math.isfinite(value):
            # JSON parsers accept NaN and Infinity; neither is a split share,
            # and ``int(nan)`` in the size arithmetic used to crash the worker.
            raise invalid(f"split.{name} must be a finite number", repr(raw))
        if value < 0:
            raise invalid(f"split.{name} must not be negative", str(raw))
        shares[name] = value
    total = sum(shares.values())
    if total <= 0:
        raise invalid("the split shares must add up to something positive")
    seed = spec.get("seed", default_seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise invalid("split.seed must be a non-negative integer")
    if seed > MAX_SEED:
        # ``numpy.random.RandomState`` rejects seeds outside 32 bits with a
        # ValueError that escaped the worker as an internal error.
        raise invalid(
            "split.seed must fit in 32 bits", f"numpy accepts 0 .. {MAX_SEED}"
        )
    row_count = table.row_count
    minimum = max(2, len(names))
    if row_count < minimum:
        raise preprocess_failed(
            f"a {label} split needs at least {minimum} rows", f"the dataset has {row_count}"
        )
    fractional = any(share <= 1 for share in shares.values()) and total <= 1.0000001
    if fractional:
        raw_sizes = {name: (shares[name] / total) * row_count for name in names}
    else:
        # Absolute sizes are row counts.  A decimal here would be truncated and
        # silently reinterpreted (0.5/0.5/0.5 once produced 18/1/1 on 20 rows),
        # so the two unit systems are never mixed.
        fractional_shares = [
            f"split.{name}={shares[name]}" for name in names if shares[name] != int(shares[name])
        ]
        if fractional_shares:
            raise invalid(
                "the split sizes mix ratios and row counts",
                ", ".join(fractional_shares)
                + "; use decimal shares that add up to 1, or whole row counts",
            )
        if abs(total - row_count) > 0.5 and total > row_count:
            raise invalid(
                "the split sizes add up to more rows than the dataset has",
                f"{int(total)} > {row_count}",
            )
        raw_sizes = {name: shares[name] for name in names}
    sizes = {name: int(raw_sizes[name]) for name in names}
    for name in names:
        if shares[name] > 0 and sizes[name] == 0:
            sizes[name] = 1
    assigned = sum(sizes.values())
    sizes["train"] += row_count - assigned
    return shares, sizes, seed


def _split_by_random(
    table: Table, spec: dict, default_seed: int, names: Sequence[str]
) -> SplitResult:
    shares, sizes, seed = _split_settings(table, spec, default_seed, "random", names)
    row_count = table.row_count
    rng = np.random.RandomState(seed)
    order = rng.permutation(row_count)
    buckets: dict[str, list[int]] = {}
    cursor = 0
    for name in names:
        buckets[name] = sorted(int(index) for index in order[cursor : cursor + sizes[name]])
        cursor += sizes[name]
    subsets = {name: _subset(table, buckets[name]) for name in names}
    empty = [name for name in names if not buckets[name]]
    if empty:
        raise preprocess_failed(
            "split produced empty parts: " + ", ".join(empty),
            "every split needs at least one row; raise its share",
        )
    counts = {name: len(buckets[name]) for name in names}
    criteria = {
        "by": "random",
        "names": list(names),
        "requested": {name: shares[name] for name in names},
        "seed": seed,
        "counts": counts,
        "ratios": {name: counts[name] / row_count for name in names},
    }
    return SplitResult(subsets, criteria, counts)


def _subset(table: Table, indices: list[int]) -> Table:
    frame = table.frame.iloc[indices].reset_index(drop=True)
    raw = [table.raw[index] for index in indices]
    return Table(list(table.names), dict(table.kinds), frame, raw)


def _require_split_column(table: Table, spec: dict, label: str) -> str:
    column = _windowed_column(table, spec.get("column"))
    if not column or column not in table.names:
        raise invalid(
            f"a {label} split needs a column that exists",
            "available columns: " + ", ".join(table.names),
        )
    return str(column)


def _empty_split_error(counts: dict[str, int], hint: str) -> None:
    empty = [name for name in counts if counts[name] == 0]
    if empty:
        raise preprocess_failed(
            "split produced empty parts: " + ", ".join(empty), hint
        )


def _allocate_group(
    group_size: int, sizes: dict[str, int], names: Sequence[str]
) -> dict[str, int]:
    """Split one stratum proportionally, keeping every requested split non-empty."""

    total = sum(sizes.values())
    if total <= 0:  # pragma: no cover - rejected while parsing the shares
        return {name: 0 for name in names}
    raw = {name: group_size * sizes[name] / total for name in names}
    counts = {name: int(raw[name]) for name in names}
    remaining = group_size - sum(counts.values())
    order = sorted(names, key=lambda name: (raw[name] - counts[name], sizes[name]), reverse=True)
    for name in order[:remaining]:
        counts[name] += 1
    for name in names:
        if sizes[name] > 0 and counts[name] == 0 and group_size >= sum(1 for size in sizes.values() if size > 0):
            donor = max(names, key=lambda candidate: counts[candidate])
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[name] = 1
    return counts


def _split_by_stratified(
    table: Table, spec: dict, default_seed: int, names: Sequence[str]
) -> SplitResult:
    column = _require_split_column(table, spec, "stratified")
    shares, sizes, seed = _split_settings(table, spec, default_seed, "stratified", names)
    rng = np.random.RandomState(seed)
    buckets: dict[str, list[int]] = {name: [] for name in names}
    strata: dict[str, dict[str, int]] = {}
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(table.frame[column]):
        groups.setdefault(_value_key(value), []).append(index)
    for key in sorted(groups):
        indices = np.asarray(groups[key])
        rng.shuffle(indices)
        allocated = _allocate_group(len(indices), sizes, names)
        cursor = 0
        strata[key] = {}
        for name in names:
            chosen = [int(position) for position in indices[cursor : cursor + allocated[name]]]
            buckets[name].extend(chosen)
            strata[key][name] = len(chosen)
            cursor += allocated[name]
    for name in names:
        buckets[name] = sorted(buckets[name])
    counts = {name: len(buckets[name]) for name in names}
    _empty_split_error(counts, "every split needs at least one row; raise its share")
    subsets = {name: _subset(table, buckets[name]) for name in names}
    criteria = {
        "by": "stratified",
        "column": column,
        "names": list(names),
        "requested": {name: shares[name] for name in names},
        "seed": seed,
        "counts": counts,
        "ratios": {name: counts[name] / table.row_count for name in names},
        "strata": strata,
    }
    return SplitResult(subsets, criteria, counts)


def _split_by_time(
    table: Table, spec: dict, default_seed: int, names: Sequence[str]
) -> SplitResult:
    column = _require_split_column(table, spec, "time")
    shares, sizes, seed = _split_settings(table, spec, default_seed, "time", names)
    timestamps = pd.to_datetime(table.frame[column], errors="coerce", format="mixed")
    if bool(timestamps.isna().any()):
        raise preprocess_failed(
            f"the time split column '{column}' has values that are not dates",
            "fix those rows or use a different split column",
        )
    order = sorted(range(table.row_count), key=lambda index: (timestamps.iloc[index], index))
    buckets: dict[str, list[int]] = {}
    cursor = 0
    for name in names:
        buckets[name] = sorted(order[cursor : cursor + sizes[name]])
        cursor += sizes[name]
    counts = {name: len(buckets[name]) for name in names}
    _empty_split_error(counts, "every split needs at least one row; raise its share")
    subsets = {name: _subset(table, buckets[name]) for name in names}
    criteria = {
        "by": "time",
        "column": column,
        "names": list(names),
        "requested": {name: shares[name] for name in names},
        "seed": seed,
        "counts": counts,
        "ratios": {name: counts[name] / table.row_count for name in names},
        "first": str(timestamps.iloc[order[0]]),
        "last": str(timestamps.iloc[order[-1]]),
    }
    return SplitResult(subsets, criteria, counts)


def _split_by_group(
    table: Table, spec: dict, default_seed: int, names: Sequence[str]
) -> SplitResult:
    column = _require_split_column(table, spec, "group")
    shares, sizes, seed = _split_settings(table, spec, default_seed, "group", names)
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(table.frame[column]):
        groups.setdefault(_value_key(value), []).append(index)
    keys = sorted(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    remaining = dict(sizes)
    buckets: dict[str, list[int]] = {name: [] for name in names}
    candidates = [name for name in names if sizes[name] > 0]
    ordered = sorted(keys, key=lambda item: -len(groups[item]))
    # Reserve one group per requested split first: a group is an indivisible row
    # batch, and the greedy pass alone can starve a split whose share is small.
    for name in candidates:
        if ordered:
            key = ordered.pop()
            buckets[name].extend(groups[key])
            remaining[name] -= len(groups[key])
    for key in ordered:
        target = max(candidates, key=lambda name: (remaining[name], name == "train"))
        buckets[target].extend(groups[key])
        remaining[target] -= len(groups[key])
    for name in names:
        buckets[name] = sorted(buckets[name])
    counts = {name: len(buckets[name]) for name in names}
    _empty_split_error(
        counts, "every split needs at least one whole group; raise its share"
    )
    subsets = {name: _subset(table, buckets[name]) for name in names}
    criteria = {
        "by": "group",
        "column": column,
        "names": list(names),
        "requested": {name: shares[name] for name in names},
        "seed": seed,
        "counts": counts,
        "ratios": {name: counts[name] / table.row_count for name in names},
        "groups": {name: len({_value_key(table.frame[column].iloc[i]) for i in buckets[name]}) for name in names},
    }
    return SplitResult(subsets, criteria, counts)
