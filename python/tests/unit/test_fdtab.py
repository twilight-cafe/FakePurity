"""Unit tests for the FD-Tab exchange (types, validation and round trips)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError, ErrorCode
from fakedream.preprocess import fdtab


def table(data: dict[str, list[object]], kinds: dict[str, str] | None = None) -> Table:
    frame = pd.DataFrame(data)
    return Table(
        list(frame.columns),
        kinds or {name: "text" for name in frame.columns},
        frame,
        [],
    )


class Scalar:
    def item(self) -> int:
        return 42


def test_cell_record_covers_numpy_scalars_timestamps_and_objects() -> None:
    array = np.array([1, 2])
    frame = pd.DataFrame(
        {
            "n": [np.int64(3)],
            "f": [np.float32(1.5)],
            "d": [pd.Timestamp("2024-01-02 09:30:00")],
            "o": [object()],
            "p": pd.Series([Scalar()], dtype=object),
            "b": [True],
            "a": pd.Series([array], dtype=object),
        }
    )
    record = fdtab.record_from_table(
        Table(
            list(frame.columns),
            {
                "n": "numeric",
                "f": "numeric",
                "d": "datetime",
                "o": "text",
                "p": "numeric",
                "b": "boolean",
                "a": "text",
            },
            frame,
            [],
        )
    )
    assert record["rows"][0][0] == 3
    assert record["rows"][0][1] == pytest.approx(1.5, rel=0, abs=1e-6)
    assert record["rows"][0][2] == "2024-01-02 09:30:00"
    assert record["rows"][0][3].startswith("<object")
    assert record["rows"][0][4] == 42
    assert record["rows"][0][5] is True
    # ``ndarray.item()`` refuses anything but a size-1 array; the cell must still
    # cross the wire as text instead of raising inside the worker.
    assert record["rows"][0][6] == str(array)


def test_numeric_coercion_accepts_bools_strings_and_nan() -> None:
    record = {
        "names": ["a", "b", "c", "d"],
        "kinds": {"a": "numeric", "b": "numeric", "c": "numeric", "d": "numeric"},
        "rows": [[True, "2.5", "nan", float("nan")]],
    }
    table_out = fdtab.table_from_record(record)
    assert table_out.frame["a"][0] == 1.0
    assert table_out.frame["b"][0] == 2.5
    assert pd.isna(table_out.frame["c"])[0]
    assert pd.isna(table_out.frame["d"])[0]
    with pytest.raises(CommandError):
        fdtab.table_from_record(
            {"names": ["a"], "kinds": {"a": "numeric"}, "rows": [["nope"]]}
        )


def test_boolean_coercion_and_rejection() -> None:
    parsed = fdtab.table_from_record(
        {
            "names": ["b", "c", "d"],
            "kinds": {"b": "boolean", "c": "boolean", "d": "boolean"},
            "rows": [[1, "true", "false"]],
        }
    )
    assert list(parsed.frame["b"]) == [True]
    assert list(parsed.frame["c"]) == [True]
    assert list(parsed.frame["d"]) == [False]
    with pytest.raises(CommandError) as caught:
        fdtab.table_from_record(
            {"names": ["b"], "kinds": {"b": "boolean"}, "rows": [["maybe"]]}
        )
    assert caught.value.code is ErrorCode.kPreprocessFailed


def test_datetime_and_text_coercion() -> None:
    parsed = fdtab.table_from_record(
        {
            "names": ["d", "t"],
            "kinds": {"d": "datetime", "t": "text"},
            "rows": [["2024-01-02 09:30:00", 5], ["not a date", 6]],
        }
    )
    assert parsed.frame["t"].tolist() == ["5", "6"]
    assert parsed.frame["d"][0] == pd.Timestamp("2024-01-02 09:30:00")
    assert pd.isna(parsed.frame["d"])[1]


def test_every_invalid_record_shape_is_rejected() -> None:
    cases = [
        [],
        {"names": [], "rows": []},
        {"names": [3], "rows": []},
        {"names": ["a"]},
        {"names": ["a"], "rows": [], "kinds": []},
        {"names": ["a"], "rows": [3]},
    ]
    for record in cases:
        with pytest.raises(CommandError):
            fdtab.table_from_record(record)


def test_empty_and_malformed_json_lines_are_reported(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(CommandError):
        fdtab.read_records(empty)
    header = tmp_path / "header.jsonl"
    header.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(CommandError):
        fdtab.read_records(header)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"names": ["a"], "kinds": {}}\n[1, 2]\n', encoding="utf-8")
    assert fdtab.read_records(bad)["rows"] == [[1, 2]]


def test_table_from_frame_keeps_raw_text_and_kinds() -> None:
    frame = pd.DataFrame({"a": [1.5], "b": ["x"]})
    built = fdtab.table_from_frame(frame, {"a": "numeric"})
    assert built.kinds == {"a": "numeric", "b": "text"}
    assert built.raw == [["1.5", "x"]]
    explicit = fdtab.table_from_frame(frame, {"a": "numeric"}, raw=[["1", "x"]])
    assert explicit.raw == [["1", "x"]]


def test_frame_and_record_comparisons_detect_every_difference() -> None:
    left = table({"a": [1.0], "b": ["x"]}, {"a": "numeric", "b": "text"})
    right = table({"a": [1.0], "b": ["x"]}, {"a": "numeric", "b": "text"})
    assert fdtab.frames_equal(left, right)
    assert fdtab.frames_equal(left, table({"a": [1.0]}, {"a": "numeric"})) is False
    assert fdtab.frames_equal(left, table({"a": [1.0], "b": ["x"]}, {"a": "text", "b": "text"})) is False
    assert fdtab.frames_equal(left, table({"a": [2.0], "b": ["x"]}, {"a": "numeric", "b": "text"})) is False
    assert fdtab.frames_equal(
        left, table({"a": [1.0], "b": ["y"]}, {"a": "numeric", "b": "text"})
    ) is False
    assert fdtab.frames_equal(
        left, table({"a": [1.0, 2.0], "b": ["x", "y"]}, {"a": "numeric", "b": "text"})
    ) is False
    first = {"names": ["a"], "kinds": {"a": "numeric"}, "rows": [[1.0]]}
    assert fdtab.records_equal(first, dict(first))
    assert fdtab.records_equal(first, {"names": ["b"], "kinds": {"a": "numeric"}, "rows": [[1.0]]}) is False
    assert fdtab.records_equal(first, {"names": ["a"], "kinds": {"a": "text"}, "rows": [[1.0]]}) is False
    assert fdtab.records_equal(first, {"names": ["a"], "kinds": {"a": "numeric"}, "rows": [[2.0]]}) is False


def test_write_table_and_read_table_round_trip(tmp_path: Path) -> None:
    source = table({"a": [1.0, None], "b": ["", "x"]}, {"a": "numeric", "b": "text"})
    path = tmp_path / "round.jsonl"
    fdtab.write_table(path, source)
    restored = fdtab.read_table(path)
    assert fdtab.frames_equal(source, restored)
