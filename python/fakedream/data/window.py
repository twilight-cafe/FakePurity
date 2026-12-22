"""Sliding-window construction.

``window = N`` turns every feature column into N columns ``<name>_w0 .. _w{N-1}``:
the first ``N-1`` are history, the last one is the row being predicted.  When
``label_history`` is on (the default for windowed pipelines) the past labels are
added as ``<label>_w0 .. _w{N-2}`` - the model sees the previous outcomes, and
``teacher_forcing`` at inference decides whether those are real answers or its own
predictions.

Row counting follows from that definition:

* ``train``  -> ``m - N + 1`` rows (the first N-1 rows have no history);
* ``verify``/``test`` -> ``m`` rows when a warm-up prefix of N-1 rows is available
  (``bootstrap=train`` borrows the tail of the training split), otherwise ``m - N + 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import pandas as pd

from ..errors import preprocess_failed
from .table import Table, cell_text


@dataclass
class WindowedTable:
    table: Table
    features: list[str]
    row_offset: int
    prefix_rows: int


def window_feature_names(
    features: Sequence[str],
    window: int,
    *,
    label: Optional[str] = None,
    label_history: bool = False,
) -> list[str]:
    if window <= 1:
        return list(features)
    names: list[str] = []
    for feature in features:
        names.extend(f"{feature}_w{position}" for position in range(window))
    if label_history and label:
        names.extend(f"{label}_w{position}" for position in range(window - 1))
    return names


def apply_window(
    table: Table,
    *,
    features: Sequence[str],
    label: Optional[str],
    window: int,
    prefix: Optional[Table] = None,
    label_history: bool = False,
) -> WindowedTable:
    if window <= 1:
        return WindowedTable(table, list(features), 0, 0)

    frames = [table.frame]
    prefix_rows = 0
    if prefix is not None and len(prefix.frame):
        if len(prefix.frame) < window - 1:
            raise preprocess_failed(
                f"a window of {window} needs {window - 1} warm-up rows,"
                f" but only {len(prefix.frame)} are available",
                "give the split more rows, reduce the window, or use bootstrap=train",
            )
        frames = [prefix.frame, table.frame]
        prefix_rows = len(prefix.frame)

    combined = (
        pd.concat(frames, ignore_index=True)
        if len(frames) > 1
        else table.frame.reset_index(drop=True)
    )
    history_names: list[str] = []
    if label_history and label and label in table.names:
        history_names = [f"{label}_w{position}" for position in range(window - 1)]

    produced: dict[str, pd.Series] = {}
    for feature in features:
        for position in range(window):
            produced[f"{feature}_w{position}"] = combined[feature].shift(window - 1 - position)
    for position, name in enumerate(history_names):
        produced[name] = combined[label].shift(window - 1 - position)

    output = pd.DataFrame(produced)
    for name in table.names:
        if name in features:
            continue
        output[name] = combined[name]

    trimmed = output.iloc[window - 1 :].reset_index(drop=True)
    if prefix_rows:
        trimmed = trimmed.iloc[prefix_rows - (window - 1) :].reset_index(drop=True)
        row_offset = 0
    else:
        row_offset = window - 1

    ordered: list[str] = []
    for name in table.names:
        if name in features:
            ordered.extend(f"{name}_w{position}" for position in range(window))
        else:
            ordered.append(name)
    ordered = [
        column for column in ordered if column not in history_names
    ]
    first_label_position = (
        ordered.index(label) if label and label in ordered else len(ordered)
    )
    ordered = ordered[:first_label_position] + history_names + ordered[first_label_position:]
    trimmed = trimmed.reindex(columns=ordered)

    kinds: dict[str, str] = {}
    for name in table.names:
        if name in features:
            for position in range(window):
                kinds[f"{name}_w{position}"] = table.kinds.get(name, "text")
        else:
            kinds[name] = table.kinds.get(name, "text")
    for name in history_names:
        kinds[name] = table.kinds.get(label, "text")

    raw = [
        [cell_text(value) for value in row]
        for row in trimmed.itertuples(index=False, name=None)
    ]
    windowed = Table(ordered, kinds, trimmed, raw)
    return WindowedTable(
        windowed,
        window_feature_names(features, window, label=label, label_history=label_history),
        row_offset,
        prefix_rows,
    )


def warmup_from_tail(table: Table, rows: int) -> Optional[Table]:
    if rows <= 0 or table.row_count == 0:
        return None
    tail = table.frame.iloc[-rows:].reset_index(drop=True)
    raw = table.raw[-rows:]
    return Table(list(table.names), dict(table.kinds), tail, raw)


def relabel(table: Table, label: Optional[str], labels: Sequence[str]) -> Table:
    """Return a copy of ``table`` whose first rows carry borrowed labels."""

    if label is None:
        return table
    frame = table.frame.copy()
    for index, value in enumerate(labels):
        frame.at[index, label] = value
    raw = [list(row) for row in table.raw]
    position = table.names.index(label)
    for index, value in enumerate(labels):
        if index < len(raw):
            raw[index][position] = value
    return Table(list(table.names), dict(table.kinds), frame, raw)


def slice_prefix(table: Table, rows: int) -> Table:
    if rows <= 0:
        return Table(list(table.names), dict(table.kinds), table.frame.iloc[0:0], [])
    frame = table.frame.iloc[:rows].reset_index(drop=True)
    return Table(list(table.names), dict(table.kinds), frame, table.raw[:rows])
