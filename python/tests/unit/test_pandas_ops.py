"""The declarative pandas catalogue: every operation, every guard."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.preprocess import pandas_ops as ops


def frame_of() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
                "2024-01-06",
            ],
            "symbol": ["A", "b", "A", "b", "C", "C"],
            "close": [10.0, 11.0, np.nan, 13.0, 14.0, 15.0],
            "volume": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "label": ["up", "down", "up", "down", "up", "down"],
        }
    )


def table_of(frame: pd.DataFrame | None = None) -> Table:
    resolved = frame_of() if frame is None else frame
    kinds = {
        "date": "text",
        "symbol": "category",
        "close": "numeric",
        "volume": "numeric",
        "label": "category",
    }
    return Table(list(resolved.columns), {name: kinds[name] for name in resolved.columns}, resolved, [])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def test_text_and_slug_helpers():
    assert ops.cell_text(None) == ""
    assert ops.cell_text(float("nan")) == ""
    assert ops.cell_text(2.0) == "2"
    assert ops.cell_text(" A ") == " A "
    assert ops.slug("a b/c") == "a_b_c"
    assert ops.slug("///") == "empty"


def test_expression_translation():
    assert ops.translate_expression("a && b || !c and nil != true") == "a  and  b  or   not c and None != True"
    assert ops.translate_expression("x != 1") == "x != 1"


def test_column_list_rejects_empty_and_deduplicates():
    with pytest.raises(CommandError):
        ops.select_columns(frame_of(), {"columns": []}, {})
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
    assert ops.select_columns(frame, {"columns": ["a", "a"]}, {}).frame.columns.tolist() == ["a"]


def test_require_columns_and_numeric():
    with pytest.raises(CommandError):
        ops.require_columns(frame_of(), ["missing"])
    with pytest.raises(CommandError):
        ops.numeric_series(frame_of(), "symbol")
    assert ops.numeric_series(frame_of(), "close").isna().sum() == 1


def test_cast_frame_every_kind():
    frame = pd.DataFrame(
        {
            "n": ["1", "2"],
            "d": ["2024-01-01", "2024-01-02"],
            "b": ["yes", "0"],
            "t": [1.0, 2.0],
            "c": [1, 2],
        }
    )
    kinds = {"n": "text", "d": "text", "b": "text", "t": "numeric", "c": "numeric"}
    produced, resolved = ops.cast_frame(
        frame,
        kinds,
        {"n": "numeric", "d": "datetime", "b": "boolean", "t": "text", "c": "category"},
    )
    assert resolved["n"] == "numeric"
    assert str(produced["d"].dtype).startswith("datetime64")
    assert produced["b"].tolist() == [True, False]
    assert produced["t"].tolist() == ["1", "2"]
    assert resolved["c"] == "category"
    with pytest.raises(CommandError):
        ops.cast_frame(frame, kinds, {"n": "nope"})
    with pytest.raises(CommandError):
        ops.cast_frame(frame, kinds, {"missing": "text"})


def test_kind_of_scalars_and_series():
    assert ops._kind_of(pd.Series([1.0])) == "numeric"
    assert ops._kind_of(pd.Series([True])) == "boolean"
    assert ops._kind_of(pd.Series(pd.to_datetime(["2024-01-01"]))) == "datetime"
    assert ops._kind_of(pd.Series(["a"])) == "text"
    assert ops._kind_of(1) == "numeric"
    assert ops._kind_of(True) == "boolean"
    assert ops._kind_of("a") == "text"


# ---------------------------------------------------------------------------
# columns
# ---------------------------------------------------------------------------


def test_select_and_drop_columns():
    selected = ops.select_columns(frame_of(), {"columns": ["symbol", "close"]}, {"symbol": "category", "close": "numeric"})
    assert selected.frame.columns.tolist() == ["symbol", "close"]
    assert selected.kinds == {"symbol": "category", "close": "numeric"}

    dropped = ops.drop_columns(frame_of(), {"columns": ["volume"]}, {"volume": "numeric"})
    assert "volume" not in dropped.frame.columns
    assert dropped.removed == ["volume"]
    assert dropped.notes == ["dropped 1 column(s)"]

    with pytest.raises(CommandError):
        ops.drop_columns(pd.DataFrame({"only": [1]}), {"columns": ["only"]}, {})


def test_rename_columns_and_guards():
    renamed = ops.rename_columns(
        frame_of(), {"mapping": {"close": "price"}}, {"close": "numeric", "volume": "numeric"}
    )
    assert "price" in renamed.frame.columns
    assert renamed.kinds["price"] == "numeric"
    assert renamed.notes == ["renamed 1 column(s)"]

    for mapping in ({}, {"missing": "x"}, {"close": ""}, {"close": "volume"}):
        with pytest.raises(CommandError):
            ops.rename_columns(frame_of(), {"mapping": mapping}, {})
    with pytest.raises(CommandError):
        ops.rename_columns(frame_of(), {"mapping": []}, {})
    with pytest.raises(CommandError):
        ops.rename_columns(frame_of(), {"mapping": {"close": 1}}, {})


def test_assign_scalars_and_series():
    assigned = ops.assign_column(frame_of(), {"column": "range", "expression": "close - volume"}, {})
    assert assigned.frame["range"].iloc[0] == 9.0
    assert assigned.kinds["range"] == "numeric"
    assert assigned.notes == ["assigned 'range'"]

    constant = ops.assign_column(frame_of(), {"column": "one", "expression": "1"}, {})
    assert constant.frame["one"].tolist() == [1] * 6
    assert constant.kinds["one"] == "numeric"

    flag = ops.assign_column(frame_of(), {"column": "flag", "expression": "True"}, {})
    assert flag.kinds["flag"] == "boolean"

    text = ops.assign_column(frame_of(), {"column": "tag", "expression": "'x'"}, {})
    assert text.kinds["tag"] == "text"

    with pytest.raises(CommandError):
        ops.assign_column(frame_of(), {"column": "", "expression": "close"}, {})
    with pytest.raises(CommandError):
        ops.assign_column(frame_of(), {"column": "x", "expression": ""}, {})
    with pytest.raises(CommandError):
        ops.assign_column(frame_of(), {"column": "x", "expression": "missing + 1"}, {})

    duplicated = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
    with pytest.raises(CommandError):
        ops.assign_column(duplicated, {"column": "x", "expression": "a"}, {})


def test_convert_kinds_and_guards():
    converted = ops.convert_kinds(frame_of(), {"mapping": {"close": "text"}}, {"close": "numeric"})
    assert converted.kinds["close"] == "text"
    assert converted.notes == ["cast 1 column(s)"]
    with pytest.raises(CommandError):
        ops.convert_kinds(frame_of(), {"mapping": {}}, {})
    with pytest.raises(CommandError):
        ops.convert_kinds(frame_of(), {"mapping": []}, {})


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------


def test_query_rows_and_guards():
    kept = ops.query_rows(frame_of(), {"expression": "close > 10 && volume < 5"}, {})
    assert kept.frame["close"].tolist() == [11.0, 13.0]
    assert kept.notes == ["query: kept 2 of 6 row(s)"]
    with pytest.raises(CommandError):
        ops.query_rows(frame_of(), {"expression": "  "}, {})
    with pytest.raises(CommandError):
        ops.query_rows(frame_of(), {"expression": "missing > 1"}, {})
    with pytest.raises(CommandError):
        ops.query_rows(frame_of(), {"expression": "close"}, {})


def test_sort_rows_head_tail_and_missing_order():
    ordered = ops.sort_rows(frame_of(), {"by": ["close"], "ascending": False}, {})
    assert ordered.frame["close"].iloc[0] == 15.0
    assert np.isnan(ordered.frame["close"].iloc[-1])
    assert ordered.notes == ["sorted by close"]
    first_gap = ops.sort_rows(frame_of(), {"by": ["close"], "na_position": "first"}, {})
    assert np.isnan(first_gap.frame["close"].iloc[0])

    ascending = ops.sort_rows(frame_of(), {"by": ["volume"]}, {})
    assert ascending.frame["volume"].iloc[0] == 1.0
    with pytest.raises(CommandError):
        ops.sort_rows(frame_of(), {"by": []}, {})
    with pytest.raises(CommandError):
        ops.sort_rows(frame_of(), {"by": ["missing"]}, {})


def test_slice_rows_modes():
    head = ops.slice_rows(frame_of(), {"n": 2, "mode": "head"}, {})
    assert head.frame["volume"].tolist() == [1.0, 2.0]
    tail = ops.slice_rows(frame_of(), {"n": 2, "mode": "tail"}, {})
    assert tail.frame["volume"].tolist() == [5.0, 6.0]
    sample = ops.slice_rows(frame_of(), {"n": 3, "mode": "sample", "seed": 7}, {})
    assert len(sample.frame) == 3
    assert sample.notes == ["sample 3 row(s)"]
    with pytest.raises(CommandError):
        ops.slice_rows(frame_of(), {"n": 0}, {})


def test_drop_duplicates_and_dropna():
    duplicated = pd.concat([frame_of(), frame_of().iloc[[0]]], ignore_index=True)
    deduped = ops.drop_duplicates(duplicated, {"subset": ["symbol"], "keep": "last"}, {})
    assert len(deduped.frame) == 3
    assert deduped.notes == ["drop_duplicates: kept 3 of 7 row(s)"]
    all_columns = ops.drop_duplicates(duplicated, {}, {})
    assert len(all_columns.frame) == 6

    dropped = ops.drop_missing_rows(frame_of(), {"subset": ["close"], "how": "any"}, {})
    assert len(dropped.frame) == 5
    assert dropped.notes == ["dropna: kept 5 of 6 row(s)"]
    all_rows = ops.drop_missing_rows(frame_of(), {"how": "all"}, {})
    assert len(all_rows.frame) == 6

    with pytest.raises(CommandError):
        ops.drop_duplicates(frame_of(), {"subset": ["missing"]}, {})
    with pytest.raises(CommandError):
        ops.drop_missing_rows(frame_of(), {"subset": ["missing"]}, {})


# ---------------------------------------------------------------------------
# missing values
# ---------------------------------------------------------------------------


def test_fill_missing_every_method():
    filled = ops.fill_missing(frame_of(), {"columns": ["close"], "method": "mean"}, {})
    assert filled.frame["close"].iloc[2] == pytest.approx(np.nanmean([10, 11, 13, 14, 15]))

    median = ops.fill_missing(frame_of(), {"columns": ["close"], "method": "median"}, {})
    assert median.frame["close"].iloc[2] == 13.0

    forward = ops.fill_missing(frame_of(), {"columns": ["close"], "method": "ffill"}, {})
    assert forward.frame["close"].iloc[2] == 11.0
    backward = ops.fill_missing(frame_of(), {"columns": ["close"], "method": "bfill"}, {})
    assert backward.frame["close"].iloc[2] == 13.0

    mode = ops.fill_missing(frame_of(), {"columns": ["symbol"], "method": "mode"}, {})
    assert mode.frame["symbol"].notna().all()

    constant = ops.fill_missing(frame_of(), {"columns": ["close"], "method": "value", "value": "0"}, {})
    assert constant.frame["close"].iloc[2] == 0.0
    text = ops.fill_missing(frame_of(), {"columns": ["symbol"], "method": "value", "value": "z"}, {})
    assert text.frame["symbol"].notna().all()


def test_fill_missing_guards_and_empty_mode():
    gaps = pd.DataFrame({"x": [np.nan, np.nan]})
    result = ops.fill_missing(gaps, {"columns": ["x"], "method": "mode"}, {"x": "numeric"})
    assert result.frame["x"].isna().all()

    with pytest.raises(CommandError):
        ops.fill_missing(frame_of(), {"columns": ["close"], "method": "value"}, {})
    with pytest.raises(CommandError):
        ops.fill_missing(frame_of(), {"columns": ["close"], "method": "value", "value": "abc"}, {})
    with pytest.raises(CommandError):
        ops.fill_missing(frame_of(), {"columns": ["symbol"], "method": "mean"}, {})
    with pytest.raises(CommandError):
        ops.fill_missing(frame_of(), {"columns": []}, {})


def test_interpolate_variants():
    linear = ops.interpolate_missing(frame_of(), {"columns": ["close"], "method": "linear"}, {})
    assert linear.frame["close"].iloc[2] == 12.0
    forward = ops.interpolate_missing(frame_of(), {"columns": ["close"], "method": "ffill", "limit": 1}, {})
    assert forward.frame["close"].iloc[2] == 11.0
    backward = ops.interpolate_missing(frame_of(), {"columns": ["close"], "method": "bfill"}, {})
    assert backward.frame["close"].iloc[2] == 13.0
    with pytest.raises(CommandError):
        ops.interpolate_missing(frame_of(), {"columns": ["symbol"]}, {})


def test_clip_values_variants():
    both = ops.clip_values(frame_of(), {"columns": ["close"], "lower": 11.0, "upper": 14.0}, {})
    np.testing.assert_allclose(both.frame["close"].to_numpy(), [11.0, 11.0, np.nan, 13.0, 14.0, 14.0], equal_nan=True)
    assert both.notes == ["clipped 2 value(s)"]
    lower = ops.clip_values(frame_of(), {"columns": ["close"], "lower": 12.0}, {})
    assert lower.frame["close"].iloc[0] == 12.0
    upper = ops.clip_values(frame_of(), {"columns": ["close"], "upper": 12.0}, {})
    assert upper.frame["close"].iloc[-1] == 12.0

    with pytest.raises(CommandError):
        ops.clip_values(frame_of(), {"columns": ["close"]}, {})
    with pytest.raises(CommandError):
        ops.clip_values(frame_of(), {"columns": ["close"], "lower": 2.0, "upper": 1.0}, {})
    with pytest.raises(CommandError):
        ops.clip_values(frame_of(), {"columns": ["symbol"], "lower": 1.0}, {})


# ---------------------------------------------------------------------------
# text and dates
# ---------------------------------------------------------------------------


def test_transform_text_every_method():
    for method in ("strip", "lower", "upper", "title"):
        result = ops.transform_text(frame_of(), {"columns": ["symbol"], "method": method}, {})
        assert result.kinds["symbol"] == "text"
    replaced = ops.transform_text(
        frame_of(),
        {"columns": ["symbol"], "method": "replace", "pattern": "A", "replacement": "a"},
        {},
    )
    assert replaced.frame["symbol"].tolist()[0] == "a"
    with pytest.raises(CommandError):
        ops.transform_text(frame_of(), {"columns": ["symbol"], "method": "replace"}, {})
    with pytest.raises(CommandError):
        ops.transform_text(frame_of(), {"columns": ["missing"]}, {})


def test_parse_dates_with_and_without_format():
    inferred = ops.parse_dates(frame_of(), {"columns": ["date"]}, {"date": "text"})
    assert inferred.kinds["date"] == "datetime"
    formatted = ops.parse_dates(frame_of(), {"columns": ["date"], "format": "%Y-%m-%d"}, {"date": "text"})
    assert formatted.frame["date"].dt.year.tolist() == [2024] * 6
    with pytest.raises(CommandError):
        ops.parse_dates(frame_of(), {"columns": ["symbol"]}, {})
    empty = pd.DataFrame({"date": []})
    assert len(ops.parse_dates(empty, {"columns": ["date"]}, {}).frame) == 0


def test_date_parts_and_delta():
    parts = ops.date_parts(frame_of(), {"columns": ["date"], "parts": ["year", "month"]}, {"date": "text"})
    assert {"date_year", "date_month"} <= set(parts.frame.columns)
    default = ops.date_parts(frame_of(), {"columns": ["date"]}, {"date": "text"})
    assert "date_dayofweek" in default.frame.columns
    with pytest.raises(CommandError):
        ops.date_parts(frame_of(), {"columns": ["date"], "parts": ["nope"]}, {})

    days = ops.date_delta(frame_of(), {"column": "date", "unit": "days"}, {})
    assert days.frame["date_delta_days"].iloc[1] == 1.0
    seconds = ops.date_delta(frame_of(), {"column": "date", "unit": "seconds"}, {})
    assert seconds.frame["date_delta_seconds"].iloc[1] == 86400.0
    with pytest.raises(CommandError):
        ops.date_delta(frame_of(), {"column": ""}, {})
    with pytest.raises(CommandError):
        ops.date_delta(frame_of(), {"column": "missing"}, {})


# ---------------------------------------------------------------------------
# windows and groups
# ---------------------------------------------------------------------------


def test_rolling_variants_and_guards():
    result = ops.rolling_features(
        frame_of(), {"columns": ["close"], "window": 2, "functions": ["mean", "std", "min", "max", "sum", "median"]}, {}
    )
    assert "close_roll2_mean" in result.frame.columns
    assert result.frame["close_roll2_mean"].iloc[1] == 10.0
    current = ops.rolling_features(
        frame_of(), {"columns": ["close"], "window": 2, "exclude_current": False}, {}
    )
    assert current.frame["close_roll2_mean"].iloc[1] == 10.5
    with pytest.raises(CommandError):
        ops.rolling_features(frame_of(), {"columns": ["close"], "window": 0}, {})
    with pytest.raises(CommandError):
        ops.rolling_features(frame_of(), {"columns": ["close"], "window": 2, "functions": ["nope"]}, {})
    with pytest.raises(CommandError):
        ops.rolling_features(frame_of(), {"columns": ["symbol"], "window": 2}, {})


def test_shift_variants_and_guards():
    shifted = ops.shift_features(frame_of(), {"columns": ["close"], "method": "shift", "periods": 1}, {})
    assert shifted.frame["close_shift1"].iloc[1] == 10.0
    differenced = ops.shift_features(frame_of(), {"columns": ["close"], "method": "diff"}, {})
    assert differenced.frame["close_diff1"].iloc[1] == 1.0
    changed = ops.shift_features(frame_of(), {"columns": ["close"], "method": "pct"}, {})
    assert changed.frame["close_pct1"].iloc[1] == pytest.approx(0.1)
    with pytest.raises(CommandError):
        ops.shift_features(frame_of(), {"columns": ["close"], "periods": 0}, {})
    with pytest.raises(CommandError):
        ops.shift_features(frame_of(), {"columns": ["symbol"]}, {})


def test_group_aggregate_single_and_multiple():
    single = ops.group_aggregate(
        frame_of(), {"by": ["symbol"], "aggregations": {"close": "mean"}}, {"symbol": "category"}
    )
    assert single.frame.columns.tolist() == ["symbol", "close"]
    assert single.kinds["symbol"] == "category"
    assert single.kinds["close"] == "numeric"
    assert single.notes == ["grouped by symbol into 3 row(s)"]

    multiple = ops.group_aggregate(
        frame_of(), {"by": ["symbol"], "aggregations": {"close": ["mean", "max"], "volume": "count"}}, {}
    )
    assert {"close_mean", "close_max", "volume_count"} <= set(multiple.frame.columns)

    with_missing = frame_of()
    with_missing.loc[0, "symbol"] = None
    kept = ops.group_aggregate(
        with_missing, {"by": ["symbol"], "aggregations": {"close": "mean"}, "dropna": False}, {}
    )
    assert len(kept.frame) == 4


def test_group_aggregate_guards():
    for params in (
        {"by": [], "aggregations": {"close": "mean"}},
        {"by": ["symbol"], "aggregations": {}},
        {"by": ["symbol"], "aggregations": []},
        {"by": ["symbol"], "aggregations": {"close": []}},
        {"by": ["symbol"], "aggregations": {"close": "nope"}},
        {"by": ["missing"], "aggregations": {"close": "mean"}},
        {"by": ["symbol"], "aggregations": {"missing": "mean"}},
    ):
        with pytest.raises(CommandError):
            ops.group_aggregate(frame_of(), params, {})


def test_flatten_columns_guards():
    flat = pd.Index(["a", "b"])
    assert ops._flatten_columns(flat) == ["a", "b"]
    multi = pd.MultiIndex.from_tuples([("a", "b"), ("a_b", "")])
    with pytest.raises(CommandError):
        ops._flatten_columns(multi)


def test_group_head_variants():
    head = ops.group_head(frame_of(), {"by": ["symbol"], "size": 1}, {})
    assert head.frame["symbol"].tolist() == ["A", "b", "C"]
    tail = ops.group_head(frame_of(), {"by": ["symbol"], "size": 1, "tail": True}, {})
    assert tail.frame["symbol"].tolist() == ["A", "b", "C"]
    kept = ops.group_head(frame_of(), {"by": ["symbol"], "size": 3, "drop_short": False}, {})
    assert len(kept.frame) == 6
    dropped = ops.group_head(frame_of(), {"by": ["symbol"], "size": 3}, {})
    assert len(dropped.frame) == 0
    with pytest.raises(CommandError):
        ops.group_head(frame_of(), {"by": ["symbol"], "size": 0}, {})
    with pytest.raises(CommandError):
        ops.group_head(frame_of(), {"by": [], "size": 1}, {})


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------


def test_encode_categories_ordinal_and_onehot():
    ordinal = ops.encode_categories(
        frame_of(), {"columns": ["symbol"], "method": "ordinal"}, {"symbol": "category"}
    )
    assert ordinal.kinds["symbol"] == "numeric"
    assert sorted(ordinal.frame["symbol"].unique()) == [0.0, 1.0, 2.0]
    assert ordinal.updates["symbol"]["encoding"] == "ordinal"

    onehot = ops.encode_categories(
        frame_of(), {"columns": ["symbol"], "method": "onehot"}, {"symbol": "category"}
    )
    assert {"symbol_A", "symbol_b", "symbol_C"} <= set(onehot.frame.columns)
    assert "symbol" not in onehot.frame.columns
    assert onehot.removed == ["symbol"]
    assert onehot.updates["symbol_A"]["encoding"] == "onehot"

    first = ops.encode_categories(
        frame_of(), {"columns": ["symbol"], "method": "onehot", "drop_first": True}, {}
    )
    assert "symbol_A" not in first.frame.columns

    limited = ops.encode_categories(
        frame_of(), {"columns": ["symbol"], "method": "ordinal", "max_categories": 1}, {}
    )
    assert sorted(limited.frame["symbol"].unique()) == [-1.0, 0.0]


def test_encode_categories_guards():
    with pytest.raises(CommandError):
        ops.encode_categories(frame_of(), {"columns": ["symbol"], "max_categories": 0}, {})
    with pytest.raises(CommandError):
        ops.encode_categories(frame_of(), {"columns": ["missing"]}, {})
    collision = frame_of()
    collision["symbol_A"] = 0.0
    with pytest.raises(CommandError):
        ops.encode_categories(collision, {"columns": ["symbol"], "method": "onehot"}, {})


# ---------------------------------------------------------------------------
# catalogue surface
# ---------------------------------------------------------------------------


def test_catalogue_lists_every_operation_and_category():
    catalog = ops.operation_catalog()
    assert ops.operation_names() == [operation.name for operation in ops._OPERATIONS]
    assert {entry["name"] for entry in catalog["operations"]} == set(ops.OPERATIONS)
    assert {"columns", "rows", "missing", "numeric", "text", "datetime", "window", "group", "encode"} <= {
        entry["key"] for entry in catalog["categories"]
    }
    assert catalog["contract"]["step"]["type"] == "pandas"
    assert all(entry["params"] is not None for entry in catalog["operations"])
    by_name = {entry["name"]: entry for entry in catalog["operations"]}
    assert by_name["select"]["builtin"] == "select"
    assert by_name["rolling"]["builtin"] == "date_rolling"
    assert by_name["query"]["builtin"] == ""


def test_get_operation_rejects_unknown_name():
    with pytest.raises(CommandError):
        ops.get_operation("nope")


def test_apply_op_adapts_to_fd_tab():
    table, meta = ops.apply_op("query", table_of(), {"expression": "close > 10"})
    assert table.row_count == 4
    assert meta["notes"] == ["query: kept 4 of 6 row(s)"]
    produced, meta = ops.apply_op("encode_categories", table_of(), {"columns": ["symbol"], "method": "onehot"})
    assert meta["updates"]["symbol_A"]["encoding"] == "onehot"
    assert meta["removed"] == ["symbol"]


def test_apply_op_keeps_command_errors_and_wraps_pandas_errors():
    with pytest.raises(CommandError):
        ops.apply_op("query", table_of(), {"expression": "missing > 1"})
    with pytest.raises(CommandError) as failure:
        ops.apply_op("to_datetime", table_of(), {"columns": ["date"], "format": "%Q"})
    assert "pandas operation 'to_datetime' failed" in failure.value.message


def test_apply_op_refuses_a_result_without_columns(monkeypatch: pytest.MonkeyPatch):
    empty = replace(
        ops.get_operation("select"),
        apply=lambda frame, params, kinds: ops.OpResult(pd.DataFrame(index=frame.index), {}),
    )
    monkeypatch.setitem(ops.OPERATIONS, "empty", empty)
    with pytest.raises(CommandError) as failure:
        ops.apply_op("empty", table_of(), {"columns": ["close"]})
    assert "produced no columns" in failure.value.message
