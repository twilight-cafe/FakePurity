"""Branch coverage for the Python step rules: the error paths and the edges."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.preprocess import steps as rules


def table_of(data: dict[str, list[object]], kinds: dict[str, str] | None = None) -> Table:
    frame = pd.DataFrame(data)
    resolved = kinds or {
        name: ("numeric" if pd.api.types.is_numeric_dtype(frame[name]) else "text")
        for name in frame.columns
    }
    return Table(list(frame.columns), resolved, frame, [])


def test_filter_expression_rejections() -> None:
    table = table_of({"x": [1.0, 2.0], "g": ["a", "b"]})
    for expression in ("x >", "x if x else g", "x is None", "x > 1 and nope > 0"):
        with pytest.raises(CommandError):
            rules.apply_step("filter", table, {"expression": expression})
    with pytest.raises(CommandError):
        rules.apply_step("filter", table, {"expression": "  "})
    with pytest.raises(CommandError):
        rules.apply_step("filter", table, {"expression": "x"})  # not a boolean mask


def test_filter_supports_arithmetic_and_boolean_operators() -> None:
    table = table_of({"x": [1.0, 2.0, 3.0], "g": ["a", "b", "a"]})
    cases = {
        "x + 1 > 2": 2,
        "x - 1 > 1": 1,
        "x * 2 >= 4": 2,
        "x / 2 >= 1": 2,
        "x % 2 == 1": 2,
        "x ** 2 >= 4": 2,
        "-x < -2": 1,
        "+x > 2": 1,
        "not x > 2": 2,
        "x > 1 and g == 'a'": 1,
        "x > 2 || g == 'b'": 2,
        "g != 'a'": 1,
        "g == 1": 0,
        "x > 'a'": 0,
    }
    for expression, expected in cases.items():
        produced, _ = rules.apply_step("filter", table, {"expression": expression})
        assert produced.row_count == expected, expression


def test_filter_compares_text_and_numbers_in_one_expression() -> None:
    table = table_of({"g": ["1", "b"], "x": [1.0, 2.0]})
    produced, _ = rules.apply_step("filter", table, {"expression": "g > 1 and x < 'z'"})
    assert produced.row_count == 1


def test_structural_parameter_guards() -> None:
    table = table_of({"x": [1.0, 2.0], "g": ["a", "a"]})
    with pytest.raises(CommandError):
        rules.apply_step("dedupe", table, {"keep": "middle"})
    with pytest.raises(CommandError):
        rules.apply_step("dropna", table, {"how": "some"})
    with pytest.raises(CommandError):
        rules.apply_step("group", table, {"by": ["g"], "size": 0})
    with pytest.raises(CommandError):
        rules.apply_step("select", table, {"columns": []})
    with pytest.raises(CommandError):
        rules.apply_step("rename", table, {"mapping": {"x": "y", "nope": "z"}})


def test_fill_missing_edges() -> None:
    empty_text = table_of({"note": [None, None]}, {"note": "text"})
    state = rules.fit_step("fill_missing", empty_text, {"columns": ["note"], "method": "mode"})
    assert state["columns"]["note"]["value"] == ""

    numeric = table_of({"x": [1.0, 1.0, 2.0, None]})
    state = rules.fit_step("fill_missing", numeric, {"columns": ["x"], "method": "mode"})
    assert state["columns"]["x"]["value"] == 1.0

    text = table_of({"note": ["a", None]}, {"note": "text"})
    state = rules.fit_step("fill_missing", text, {"columns": ["note"], "method": "zero"})
    assert state["columns"]["note"]["value"] == ""
    filled, _ = rules.apply_step("fill_missing", text, {"columns": ["note"], "method": "zero"}, state)
    assert filled.frame["note"].iloc[1] == ""

    numeric_zero = table_of({"x": [1.0, None]})
    state = rules.fit_step("fill_missing", numeric_zero, {"columns": ["x"], "method": "constant", "value": 3})
    filled, _ = rules.apply_step(
        "fill_missing", numeric_zero, {"columns": ["x"], "method": "constant", "value": 3}, state
    )
    assert filled.frame["x"].iloc[1] == 3.0


def test_clip_and_scale_edges() -> None:
    table = table_of({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(CommandError):
        rules.fit_step("clip_outliers", table, {"columns": ["x"], "method": "nope"})
    with pytest.raises(CommandError):
        rules.fit_step("scale", table, {"columns": ["x"], "method": "nope"})

    empty = table_of({"x": [None, None]}, {"x": "numeric"})
    bounds = rules.fit_step("clip_outliers", empty, {"columns": ["x"], "method": "iqr"})
    assert bounds["bounds"]["x"] == {"lower": 0.0, "upper": 0.0}
    scaled = rules.fit_step("scale", empty, {"columns": ["x"], "method": "robust"})
    assert scaled["columns"]["x"]["scale"] == 1.0
    standard = rules.fit_step("scale", empty, {"columns": ["x"], "method": "standard"})
    assert standard["columns"]["x"]["center"] == 0.0

    one_row = table_of({"x": [5.0]})
    zscore = rules.fit_step("clip_outliers", one_row, {"columns": ["x"], "method": "zscore"})
    assert zscore["bounds"]["x"]["lower"] == 5.0


def test_scale_apply_without_columns_is_a_noop() -> None:
    table = table_of({"x": [1.0]})
    produced, meta = rules.apply_step("scale", table, {"columns": ["x"]}, {"method": "standard", "columns": {}})
    assert produced.row_count == 1
    assert "scaled 0 column(s)" in meta["notes"][0]


def test_encode_edges() -> None:
    table = table_of({"g": ["a", "b", "a"], "label": ["up", "down", "up"]})
    with pytest.raises(CommandError):
        rules.fit_step("encode", table_of({"g": ["a"]}), {"columns": ["g"], "method": "target"})
    with pytest.raises(CommandError):
        rules.fit_step("encode", table, {"columns": ["g"], "method": "target"}, label="absent")
    with pytest.raises(CommandError):
        rules.fit_step("encode", table, {"columns": []})

    state = rules.fit_step("encode", table, {"columns": ["g"], "method": "target"}, label="label")
    produced, meta = rules.apply_step("encode", table, {"columns": ["g"], "method": "target"}, state)
    assert meta["updates"]["g"]["encoding"] == "target"
    # A category that only exists outside the training split falls back to the prior.
    unseen = table_of({"g": ["a", "zzz"], "label": ["up", "down"]})
    produced, _ = rules.apply_step("encode", unseen, {"columns": ["g"], "method": "target"}, state)
    assert produced.frame["g"].iloc[1] == state["columns"]["g"]["prior"]

    ordinal = rules.fit_step("encode", table, {"columns": ["g"], "method": "ordinal"})
    produced, _ = rules.apply_step("encode", table, {"columns": ["g"], "method": "ordinal"}, ordinal)
    assert produced.kinds["g"] == "numeric"


def test_date_parameter_guards() -> None:
    table = table_of({"date": ["2024-01-01", "2024-01-02"], "x": [1.0, 2.0]},
                     {"date": "datetime", "x": "numeric"})
    with pytest.raises(CommandError):
        rules.apply_step("date_cyclic", table, {"periods": ["nope"]})
    with pytest.raises(CommandError):
        rules.apply_step("date_cyclic", table, {"periods": [-1]})
    with pytest.raises(CommandError):
        rules.apply_step("date_cyclic", table, {"periods": []})
    with pytest.raises(CommandError):
        rules.apply_step("date_fourier", table, {"period": 0})
    with pytest.raises(CommandError):
        rules.apply_step("date_fourier", table, {"order": 0})
    with pytest.raises(CommandError):
        rules.apply_step("date_lag", table, {"columns": ["x"], "lags": [0]})
    with pytest.raises(CommandError):
        rules.apply_step("date_rolling", table, {"columns": ["x"], "windows": [0]})
    with pytest.raises(CommandError):
        rules.apply_step("date_rolling", table, {"columns": ["x"], "windows": [2], "functions": ["median"]})
    with pytest.raises(CommandError):
        rules.apply_step("date_calendar", table, {"columns": ["x"]})


def test_every_named_cyclic_period() -> None:
    table = table_of(
        {"date": ["2024-03-05 06:30:00", "2024-06-10 18:00:00"]},
        {"date": "datetime"},
    )
    produced, _ = rules.apply_step(
        "date_cyclic", table, {"periods": ["weekday", "day", "month", "year", "hour", "86400"]}
    )
    for label in ("weekday", "day", "month", "year", "hour", "p86400"):
        assert f"date_{label}_sin" in produced.names


def test_holiday_flags_from_an_explicit_calendar() -> None:
    table = table_of(
        {"date": ["2024-01-01", "2024-01-02", "2024-12-31"]},
        {"date": "datetime"},
    )
    produced, _ = rules.apply_step(
        "date_holiday", table, {"holidays": ["2024-01-01", "2024-01-03"]}
    )
    assert list(produced.frame["date_is_holiday"]) == [1.0, 0.0, 0.0]
    assert list(produced.frame["date_is_workday"]) == [0.0, 1.0, 1.0]
    # 2024-12-31 has no later holiday in the calendar, so the distance is unknown.
    assert pd.isna(produced.frame["date_days_to_holiday"].iloc[2])
    assert produced.frame["date_days_to_holiday"].iloc[1] == 1.0


def test_date_holiday_without_a_calendar_uses_the_holidays_package() -> None:
    table = table_of({"date": ["2024-01-01"]}, {"date": "datetime"})
    produced, _ = rules.apply_step("date_holiday", table, {"country": "CN"})
    assert produced.frame["date_is_holiday"].iloc[0] == 1.0


def test_dispatch_guards() -> None:
    table = table_of({"x": [1.0]})
    with pytest.raises(CommandError):
        rules.is_fittable("nope")
    with pytest.raises(CommandError):
        rules.fit_step("nope", table, {})
    with pytest.raises(CommandError):
        rules.apply_step("nope", table, {})
    assert rules.fit_step("select", table, {"columns": ["x"]}) == {}
    assert rules.is_fittable("scale") is True
    with pytest.raises(CommandError):
        rules.apply_step("scale", table, {"columns": ["x"]}, {"columns": {"x": {"center": "a", "scale": 1}}})


def test_fit_step_wraps_a_library_error(monkeypatch) -> None:
    """A fit that raises ValueError must become a command error, not a 500."""

    table = table_of({"x": [1.0, 2.0]})

    def broken(frame, params, label, call):
        raise ValueError("the library refused this frame")

    monkeypatch.setitem(rules.FITTABLE, "scale", (broken, broken))
    with pytest.raises(CommandError) as caught:
        rules.fit_step("scale", table, {"columns": ["x"]})
    assert "could not learn" in caught.value.message


def test_cell_helpers() -> None:
    assert rules._cell_text(None) == ""
    assert rules._cell_text(float("nan")) == ""
    assert rules._cell_text(2.0) == "2"
    assert rules._cell_text(2.5) == "2.5"
    assert rules._slug("") == "empty"
    assert rules._slug("a b/c") == "a_b_c"
    table = table_of({"x": ["a", None]}, {"x": "numeric"})
    with pytest.raises(CommandError):
        rules._numeric_values(table, "x")
    assert bool(rules._missing(table.frame["x"]).tolist()) is True
    with pytest.raises(CommandError):
        rules._require(table, "nope")
