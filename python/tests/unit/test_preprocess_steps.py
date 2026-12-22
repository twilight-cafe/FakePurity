"""Unit tests for preprocessing: steps, date features and pipeline glue."""

from __future__ import annotations

import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.config import load_config
from fakedream.core import WorkspaceService
from fakedream.data.columns import assign_columns
from fakedream.data.table import Table, read_table
from fakedream.errors import CommandError
from fakedream.events import EventHub
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging
from fakedream.preprocess.builtin import (
    BUILTIN_STEPS,
    StepContext,
    get_step,
    table_from_frame,
)
from fakedream.preprocess.catalog import step_catalog, step_names
from fakedream.preprocess.datefeatures import (
    CALENDAR_PARTS,
    calendar,
    cyclic,
    differences,
    fourier,
    holiday_flags,
    lag,
    require_datetime,
    rolling,
)
from fakedream.preprocess.pipeline import (
    Pipeline,
    parse_steps,
    read_script,
    replay_steps,
    resolve_script_source,
)
from fakedream.preprocess import steps as step_rules
from fakedream.spec import coerce_document


def make_table(rows: int = 12) -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=rows, freq="D"),
            "symbol": ["AAA" if index % 2 else "BBB" for index in range(rows)],
            "close": [100.0 + index for index in range(rows)],
            "volume": [1000.0 + index * 3 for index in range(rows)],
            "label": ["up" if index % 3 else "down" for index in range(rows)],
        }
    )
    if rows > 3:
        frame.loc[frame.index[3], "volume"] = np.nan
    kinds = {
        "date": "datetime",
        "symbol": "category",
        "close": "numeric",
        "volume": "numeric",
        "label": "category",
    }
    return table_from_frame(frame, kinds)


def apply_step(name: str, table: Table, params=None, label="label", state=None):
    step = get_step(name)
    values, _ = coerce_document(step.params, params or {}, context=name, strict=True)
    ctx = StepContext(job_id="test", params=values, seed=0, label=label, columns=[])
    learned = state if state is not None else (step.fit(ctx, table) if step.fittable else {})
    return step.transform(ctx, table, learned), learned


def test_step_catalog_and_lookup():
    assert set(step_names()) == set(BUILTIN_STEPS)
    catalog = step_catalog()
    assert catalog["version"] == 3
    assert len(catalog["steps"]) == len(BUILTIN_STEPS) + 1
    assert catalog["python"]["contract"]["language"] == "python"
    assert catalog["python"]["contract"]["entry"].startswith("run(")
    assert "steps" in catalog["python"]
    assert len(catalog["python"]["steps"]) == len(BUILTIN_STEPS)
    assert "date_holiday" in catalog["python"]["steps"]
    assert "lua" not in catalog
    assert {entry["name"] for entry in catalog["pandas"]["operations"]} >= {"query", "fillna", "rolling"}
    assert catalog["pandas"]["contract"]["step"]["type"] == "pandas"
    assert {"columns", "rows", "missing", "numeric", "datetime", "window", "group", "encode", "finance", "split"} <= {
        entry["key"] for entry in catalog["categories"]
    }
    assert {recipe["name"] for recipe in catalog["recipes"]} >= {
        "clean",
        "numeric",
        "category",
        "timeseries",
        "random_holdout",
    }
    assert all(
        step["title"] and step["category"] and step["pandas"]
        for step in catalog["steps"]
        if step["name"] != "split"
    )
    assert catalog["split"]["special"] is True
    assert all(
        sum(step["type"] == "split" for step in recipe["steps"]) == 1
        for recipe in catalog["recipes"]
    )
    assert "columns" not in catalog
    enriched = step_catalog(columns=[{"name": "close", "kind": "numeric", "role": "feature"}])
    assert enriched["columns"] == [{"name": "close", "kind": "numeric", "role": "feature"}]
    with pytest.raises(CommandError):
        get_step("nope")
    assert get_step("scale").describe()["fittable"] is True


def test_select_drop_rename_cast_sort():
    table = make_table()
    out, _ = apply_step("select", table, {"columns": ["close", "label"]})
    assert out.table.names == ["close", "label"]
    with pytest.raises(CommandError):
        apply_step("select", table, {"columns": ["absent"]})

    out, _ = apply_step("drop", table, {"columns": ["volume"]})
    assert "volume" not in out.table.names
    assert out.removed == ["volume"]
    with pytest.raises(CommandError):
        apply_step("drop", table, {"columns": ["absent"]})

    out, _ = apply_step(
        "drop", table, {"columns": ["volume", "absent"], "ignore_missing": True}
    )
    assert "volume" not in out.table.names
    assert out.removed == ["volume"]
    out, _ = apply_step("drop", table, {"columns": ["absent"], "ignore_missing": True})
    assert out.table.names == table.names
    assert out.removed == []
    assert "none of the requested columns were present" in out.notes

    out, _ = apply_step("rename", table, {"mapping": {"close": "price"}})
    assert "price" in out.table.names
    with pytest.raises(CommandError):
        apply_step("rename", table, {"mapping": {}})
    with pytest.raises(CommandError):
        apply_step("rename", table, {"mapping": {"absent": "x"}})

    out, _ = apply_step("cast", table, {"mapping": {"close": "category", "volume": "numeric"}})
    assert out.table.kinds["close"] == "category"
    out, _ = apply_step("cast", table, {"mapping": {"symbol": "text"}})
    assert out.table.kinds["symbol"] == "text"
    out, _ = apply_step("cast", table, {"mapping": {"date": "datetime"}})
    assert out.table.kinds["date"] == "datetime"
    with pytest.raises(CommandError):
        apply_step("cast", table, {"mapping": {"close": "nope"}})
    with pytest.raises(CommandError):
        apply_step("cast", table, {"mapping": {}})

    out, _ = apply_step("sort", table, {"by": ["close"], "descending": True})
    assert out.table.frame["close"].iloc[0] == table.frame["close"].max()
    with pytest.raises(CommandError):
        apply_step("sort", table, {"by": ["absent"]})


def _split_table(labels: list[str]) -> Table:
    frame = pd.DataFrame(
        {"split": labels, "value": [float(index) for index in range(len(labels))]}
    )
    return table_from_frame(frame, {"split": "category", "value": "numeric"})


def test_split_random_holdout_shuffles_only_train_and_verify():
    table = _split_table(
        ["train", "valid", "train", "valid", "test", "train", "valid", "test"]
    )
    params = {"column": "split", "seed": 20261031}
    out, _ = apply_step("split_random_holdout", table, params)
    again, _ = apply_step("split_random_holdout", table, params)
    labels = out.table.frame["split"].tolist()
    assert labels == again.table.frame["split"].tolist()
    assert out.table.names == table.names
    assert labels.count("train") == 3
    assert labels.count("valid") == 3
    assert labels.count("test") == 2
    assert labels[4] == "test" and labels[7] == "test"
    assert (
        "random holdout kept 2 test row(s); shuffled 6 row(s) into 3 train / 3 verify "
        "(seed=20261031)" in out.notes[0]
    )


def test_split_random_holdout_rejects_bad_parameters():
    table = _split_table(["train", "valid", "test", "other"])
    with pytest.raises(CommandError) as unknown:
        step_rules.apply_step("split_random_holdout", table, {})
    assert "unknown: other" in unknown.value.detail
    with pytest.raises(CommandError):
        step_rules.apply_step(
            "split_random_holdout", table, {"column": "absent"}
        )
    with pytest.raises(CommandError):
        step_rules.apply_step(
            "split_random_holdout",
            _split_table(["train", "valid", "test"]),
            {"train_value": "same", "verify_value": "same"},
        )
    with pytest.raises(CommandError):
        step_rules.apply_step(
            "split_random_holdout", _split_table(["train", "valid"]), {}
        )
    with pytest.raises(CommandError):
        step_rules.apply_step(
            "split_random_holdout", _split_table(["valid", "test"]), {}
        )
    with pytest.raises(CommandError):
        step_rules.apply_step(
            "split_random_holdout", _split_table(["train", "train", "test"]), {}
        )
    for seed in (-1, True, 1.5, "x", 2**70):
        with pytest.raises(CommandError):
            step_rules.apply_step(
                "split_random_holdout",
                _split_table(["train", "valid", "test"]),
                {"seed": seed},
            )


def test_random_holdout_recipe_uses_the_column_split():
    catalog = step_catalog()
    recipe = next(item for item in catalog["recipes"] if item["name"] == "random_holdout")
    assert len(recipe["steps"]) == 2
    assert recipe["steps"][0]["name"] == "split_random_holdout"
    assert recipe["steps"][1]["type"] == "split"
    split = next(step for step in recipe["steps"] if step["type"] == "split")
    assert split["params"]["split"]["by"] == "column"
    assert split["params"]["split"]["column"] == "split"


def test_mark_ignored_keeps_columns_but_protects_the_label():
    table = make_table()
    out, _ = apply_step("mark_ignored", table, {"columns": ["date", "symbol"]})
    assert out.table.names == table.names
    assert out.updates == {
        "date": {"role": "ignored"},
        "symbol": {"role": "ignored"},
    }
    assert "kept, never features" in out.notes[0]

    with pytest.raises(CommandError) as label:
        apply_step("mark_ignored", table, {"columns": ["label"]})
    assert "label column" in label.value.message
    with pytest.raises(CommandError):
        apply_step("mark_ignored", table, {"columns": ["absent"]})
    with pytest.raises(CommandError):
        apply_step("mark_ignored", table, {"columns": []})


def test_filter_dedupe_dropna_group():
    table = make_table()
    out, _ = apply_step("filter", table, {"expression": "close > 105"})
    assert out.table.row_count == 6
    with pytest.raises(CommandError):
        apply_step("filter", table, {"expression": "absent > 1"})
    with pytest.raises(CommandError):
        apply_step("filter", table, {"expression": "close"})

    duplicated = table_from_frame(
        pd.concat([table.frame, table.frame.iloc[[0]]], ignore_index=True), table.kinds
    )
    out, _ = apply_step("dedupe", duplicated, {"subset": ["symbol", "close"], "keep": "first"})
    assert out.table.row_count == table.row_count
    out, _ = apply_step("dedupe", duplicated, {})
    assert out.table.row_count == table.row_count
    with pytest.raises(CommandError):
        apply_step("dedupe", duplicated, {"subset": ["absent"]})

    out, _ = apply_step("dropna", table, {"subset": ["volume"]})
    assert out.table.row_count == table.row_count - 1
    out, _ = apply_step("dropna", table, {"how": "all"})
    assert out.table.row_count == table.row_count
    with pytest.raises(CommandError):
        apply_step("dropna", table, {"subset": ["absent"]})

    out, _ = apply_step("group", make_table(20), {"by": ["symbol"], "size": 3})
    assert out.table.row_count == 6
    out, _ = apply_step("group", make_table(20), {"by": ["symbol"], "size": 3, "tail": False})
    assert out.table.row_count == 6
    out, _ = apply_step("group", make_table(4), {"by": ["symbol"], "size": 50})
    assert out.table.row_count == 0
    with pytest.raises(CommandError):
        apply_step("group", make_table(), {"by": ["absent"], "size": 1})


def test_fill_missing_variants():
    table = make_table()
    for method in ("mean", "median", "zero", "ffill", "bfill", "mode"):
        out, state = apply_step("fill_missing", table, {"columns": ["volume"], "method": method})
        assert out.table.frame["volume"].isna().sum() == 0
        assert "columns" in state
    out, _ = apply_step(
        "fill_missing", table, {"columns": ["volume"], "method": "constant", "value": "5"}
    )
    assert out.table.frame["volume"].iloc[3] == 5.0
    with pytest.raises(CommandError):
        apply_step("fill_missing", table, {"columns": ["volume"], "method": "constant"})
    out, _ = apply_step("fill_missing", table, {"columns": ["symbol"], "method": "mode"})
    assert out.table.frame["symbol"].isna().sum() == 0
    out, _ = apply_step("fill_missing", make_table(), {})

    text_table = table_from_frame(
        pd.DataFrame({"a": ["x", None, ""], "b": [1.0, None, 3.0]}),
        {"a": "text", "b": "numeric"},
    )
    out, _ = apply_step("fill_missing", text_table, {"columns": ["a"], "method": "constant", "value": "z"})
    assert list(out.table.frame["a"])[:2] == ["x", "z"]
    out, _ = apply_step("fill_missing", text_table, {"columns": ["b"], "method": "ffill"})
    assert out.table.frame["b"].iloc[1] == 1.0


def test_clip_and_scale():
    table = make_table()
    out, state = apply_step("clip_outliers", table, {"columns": ["close"], "method": "iqr"})
    assert "bounds" in state
    out, _ = apply_step("clip_outliers", table, {"columns": ["close"], "method": "zscore"})
    out, _ = apply_step(
        "clip_outliers", table, {"columns": ["close"], "method": "quantile", "lower": 0.2, "upper": 0.8}
    )
    with pytest.raises(CommandError):
        apply_step("clip_outliers", table, {"columns": ["symbol"]})
    with pytest.raises(CommandError):
        apply_step("clip_outliers", table, {"columns": ["absent"]})

    for method in ("standard", "minmax", "robust"):
        out, state = apply_step("scale", table, {"columns": ["close"], "method": method})
        assert out.updates["close"]["encoding"] == method
    with pytest.raises(CommandError):
        apply_step("scale", table, {"columns": ["symbol"]})

    smaller = make_table(3)
    out, state = apply_step("scale", smaller, {"columns": ["close"], "method": "minmax"})
    assert state["columns"]["close"]["scale"] != 0


def test_encode_variants():
    table = make_table()
    out, state = apply_step("encode", table, {"columns": ["symbol"], "method": "onehot"})
    assert "symbol_AAA" in out.table.names and "symbol" not in out.table.names
    assert out.updates["symbol_AAA"]["encoding"] == "onehot"
    out, _ = apply_step(
        "encode", table, {"columns": ["symbol"], "method": "onehot", "drop_first": True}
    )
    assert "symbol_AAA" not in out.table.names
    out, state = apply_step("encode", table, {"columns": ["symbol"], "method": "ordinal"})
    assert out.table.kinds["symbol"] == "numeric"
    assert out.updates["symbol"]["encoding"] == "ordinal"
    out, state = apply_step("encode", table, {"columns": ["symbol"], "method": "target"})
    assert out.updates["symbol"]["encoding"] == "target"
    without_label = table_from_frame(
        pd.DataFrame({"symbol": ["a", "b"], "value": [1.0, 2.0]}),
        {"symbol": "category", "value": "numeric"},
    )
    with pytest.raises(CommandError):
        apply_step("encode", without_label, {"columns": ["symbol"], "method": "target"}, label=None)
    with pytest.raises(CommandError):
        apply_step("encode", table, {"columns": ["symbol"], "method": "target"}, label="absent")
    with pytest.raises(CommandError):
        apply_step("encode", table, {"columns": ["absent"]})
    out, _ = apply_step(
        "encode", table, {"columns": ["symbol"], "max_categories": 1, "method": "onehot"}
    )
    assert len([name for name in out.table.names if name.startswith("symbol")]) == 1


def test_rolling_rank_is_causal_and_respects_include_current():
    table = table_from_frame(
        pd.DataFrame({"v": [3.0, 1.0, 2.0, 5.0, 4.0]}), {"v": "numeric"}
    )
    out, _ = apply_step(
        "rolling_rank",
        table,
        {"columns": ["v"], "window": 3, "min_periods": 3, "suffix": "_r"},
    )
    ranks = list(out.table.frame["v_r"])
    assert np.isnan(ranks[0]) and np.isnan(ranks[1])
    assert ranks[2:] == pytest.approx([2.0 / 3.0, 1.0, 2.0 / 3.0])

    # Changing values after row 2 must not touch the ranks of rows 0..2.
    later = table_from_frame(
        pd.DataFrame({"v": [3.0, 1.0, 2.0, 100.0, 90.0]}), {"v": "numeric"}
    )
    changed, _ = apply_step(
        "rolling_rank",
        later,
        {"columns": ["v"], "window": 3, "min_periods": 3, "suffix": "_r"},
    )
    assert list(changed.table.frame["v_r"])[:3] == pytest.approx(ranks[:3], nan_ok=True)

    previous, _ = apply_step(
        "rolling_rank",
        table,
        {
            "columns": ["v"],
            "window": 3,
            "min_periods": 2,
            "include_current": False,
            "suffix": "_prev",
        },
    )
    assert list(previous.table.frame["v_prev"])[2:] == pytest.approx([0.5, 2.0 / 3.0, 1.0])


def test_rolling_rank_handles_ties_constant_windows_and_gaps():
    tied = table_from_frame(
        pd.DataFrame({"v": [1.0, 2.0, 2.0, 3.0]}), {"v": "numeric"}
    )
    out, _ = apply_step(
        "rolling_rank", tied, {"columns": ["v"], "window": 3, "min_periods": 3}
    )
    ranks = list(out.table.frame["v_rank3"])
    assert np.isnan(ranks[0]) and np.isnan(ranks[1])
    assert ranks[2] == pytest.approx(2.5 / 3.0)
    assert ranks[3] == pytest.approx(1.0)

    constant = table_from_frame(pd.DataFrame({"v": [5.0] * 4}), {"v": "numeric"})
    out, _ = apply_step(
        "rolling_rank", constant, {"columns": ["v"], "window": 3, "min_periods": 3}
    )
    assert list(out.table.frame["v_rank3"])[2:] == pytest.approx([2.0 / 3.0] * 2)

    gaps = table_from_frame(
        pd.DataFrame({"v": [1.0, np.nan, 3.0, 4.0]}), {"v": "numeric"}
    )
    out, _ = apply_step(
        "rolling_rank",
        gaps,
        {"columns": ["v"], "window": 2, "min_periods": 1, "suffix": "_g"},
    )
    assert list(out.table.frame["v_g"])[0] == pytest.approx(1.0)
    assert np.isnan(out.table.frame["v_g"].iloc[1])
    assert list(out.table.frame["v_g"])[2:] == pytest.approx([1.0, 1.0])

    strict, _ = apply_step(
        "rolling_rank",
        gaps,
        {"columns": ["v"], "window": 2, "min_periods": 2, "suffix": "_s"},
    )
    assert np.isnan(strict.table.frame["v_s"].iloc[2])
    assert strict.table.frame["v_s"].iloc[3] == pytest.approx(1.0)


def test_rolling_rank_rejects_bad_parameters_and_columns():
    table = table_from_frame(pd.DataFrame({"v": [1.0, 2.0], "t": ["a", "b"]}),
                             {"v": "numeric", "t": "text"})
    for params in (
        {"columns": ["absent"], "window": 2},
        {"columns": [], "window": 2},
        {"columns": ["v"], "window": 0},
        {"columns": ["v"], "window": -1},
        {"columns": ["v"], "window": 1.5},
        {"columns": ["v"], "window": True},
        {"columns": ["v"], "window": "two"},
        {"columns": ["v"], "window": 2**63},
        {"columns": ["v"], "window": 2, "min_periods": 0},
        {"columns": ["v"], "window": 2, "min_periods": 3},
        {"columns": ["v"], "window": 2, "min_periods": True},
        {"columns": ["v"], "window": 2, "include_current": "yes"},
        {"columns": ["v"], "window": 2, "suffix": ""},
        {"columns": ["t"], "window": 2},
        {"columns": ["v", "v"], "window": 2},
    ):
        with pytest.raises(CommandError):
            step_rules.apply_step("rolling_rank", table, params)
    with pytest.raises(CommandError) as missing:
        step_rules.apply_step("rolling_rank", table, {"columns": ["v"]})
    assert "window" in missing.value.message

    existing = table_from_frame(
        pd.DataFrame({"v": [1.0, 2.0], "v_rank2": [0.0, 0.0]}),
        {"v": "numeric", "v_rank2": "numeric"},
    )
    with pytest.raises(CommandError):
        step_rules.apply_step("rolling_rank", existing, {"columns": ["v"], "window": 2})


def test_date_steps_and_errors():



    table = make_table()
    out, _ = apply_step("date_calendar", table, {"parts": ["month", "is_weekend"]})
    assert {"date_month", "date_is_weekend"} <= set(out.table.names)
    assert out.table.kinds["date_month"] == "numeric"
    aliased, _ = apply_step("date_calendar", table, {"parts": ["weekday"]})
    assert "date_dayofweek" in aliased.table.names
    with pytest.raises(CommandError):
        apply_step("date_calendar", table, {"parts": ["nope"]})
    with pytest.raises(CommandError):
        apply_step("date_calendar", table, {"columns": ["close"]})
    with pytest.raises(CommandError):
        apply_step("date_calendar", table, {"columns": ["absent"]})

    out, _ = apply_step("date_cyclic", table, {"periods": ["weekday", "12"]})
    assert "date_weekday_sin" in out.table.names
    assert out.table.kinds["date_weekday_sin"] == "numeric"
    # ``periods`` is raw JSON: a string used to be rejected, but an unbounded
    # integer raised OverflowError and an infinite float turned into a cycle.
    for periods in (["nope"], [10**400], [float("inf")]):
        with pytest.raises(CommandError):
            apply_step("date_cyclic", table, {"periods": periods})

    out, _ = apply_step("date_fourier", table, {"period": 7, "order": 2})
    assert "date_fourier1_sin" in out.table.names
    assert out.table.kinds["date_fourier1_sin"] == "numeric"

    out, _ = apply_step("date_lag", table, {"columns": ["close"], "lags": [1, 2]})
    assert "close_lag2" in out.table.names
    assert out.table.kinds["close_lag2"] == "numeric"
    with pytest.raises(CommandError):
        apply_step("date_lag", table, {"columns": ["close"], "lags": []})
    with pytest.raises(CommandError):
        apply_step("date_lag", table, {"columns": ["symbol"], "lags": [1]})
    # ``lags`` is raw JSON: a string used to raise ValueError (a 500), and a
    # fractional or boolean offset used to be truncated silently.  A value above
    # int64 reached pandas' C shift as an OverflowError (also a 500).
    for lags in (["abc"], [1.5], [True], [0], [2**63], [10**308]):
        with pytest.raises(CommandError):
            apply_step("date_lag", table, {"columns": ["close"], "lags": lags})

    out, _ = apply_step("date_rolling", table, {"columns": ["close"], "windows": [2]})
    assert "close_roll2_mean" in out.table.names
    assert out.table.kinds["close_roll2_mean"] == "numeric"
    with pytest.raises(CommandError):
        apply_step("date_rolling", table, {"columns": ["close"], "windows": []})
    with pytest.raises(CommandError):
        apply_step("date_rolling", table, {"columns": ["symbol"], "windows": [2]})
    with pytest.raises(CommandError):
        apply_step("date_rolling", table, {"columns": ["close"], "windows": ["abc"]})
    with pytest.raises(CommandError):
        apply_step("date_rolling", table, {"columns": ["close"], "windows": [2**63]})

    out, _ = apply_step("date_diff", table, {})
    assert "date_ordinal" in out.table.names
    assert out.table.kinds["date_ordinal"] == "numeric"

    out, _ = apply_step("date_holiday", table, {"country": "CN"})
    assert "date_is_holiday" in out.table.names
    assert out.table.kinds["date_is_holiday"] == "numeric"
    with pytest.raises(CommandError):
        apply_step("date_holiday", table, {"country": "ZZ"})

    no_dates = table_from_frame(pd.DataFrame({"a": [1.0]}), {"a": "numeric"})
    with pytest.raises(CommandError):
        apply_step("date_calendar", no_dates, {})


def test_datefeatures_helpers():
    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "v": [1.0, 2.0, 3.0]}
    )
    with pytest.raises(CommandError):
        require_datetime(pd.Series(["nope", "still"]), "v")
    assert set(calendar(frame, "date", ["year", "quarter", "week", "day", "dayofyear"])) == {
        "date_year",
        "date_quarter",
        "date_week",
        "date_day",
        "date_dayofyear",
    }
    parts = calendar(
        frame,
        "date",
        ["is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end"],
    )
    assert "date_is_quarter_end" in parts
    assert cyclic(frame, "date", 7, label="weekday")
    with pytest.raises(CommandError):
        cyclic(frame, "date", 0, label="x")
    assert fourier(frame, "date", period=7 * 86400, order=1)
    with pytest.raises(CommandError):
        fourier(frame, "date", period=0, order=1)


def test_datefeatures_cover_every_part_and_error(monkeypatch: pytest.MonkeyPatch):
    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-12-31"]), "v": [1.0, 2.0]}
    )
    parts = calendar(frame, "date", list(CALENDAR_PARTS))
    assert "date_month" in parts and "date_dayofweek" in parts
    assert "date_is_weekend" in parts and "date_week" in parts
    with pytest.raises(CommandError):
        calendar(frame, "date", ["nope"])

    lagged = lag(frame, "date", [1])
    assert "date_lag1" in lagged
    with pytest.raises(CommandError):
        lag(frame, "date", [0])
    with pytest.raises(CommandError):
        rolling(frame, "date", [2], ["nope"])

    monkeypatch.setitem(sys.modules, "holidays", None)
    with pytest.raises(CommandError):
        holiday_flags(frame, "date", country="CN")
    monkeypatch.undo()
    with pytest.raises(CommandError):
        holiday_flags(frame, "date", country="ZZ")
    with pytest.raises(CommandError):
        fourier(frame, "date", period=7, order=0)
    with pytest.raises(CommandError):
        lag(frame, "v", [0])
    rolling_out = rolling(frame, "v", [2], ["mean", "std", "min", "max", "sum"])
    assert len(rolling_out) == 5
    with pytest.raises(CommandError):
        rolling(frame, "v", [0], ["mean"])
    with pytest.raises(CommandError):
        rolling(frame, "v", [2], ["nope"])
    assert "date_delta_days" in differences(frame, "date")

    bad = pd.DataFrame({"date": ["nope"], "v": [1.0]})
    with pytest.raises(CommandError):
        holiday_flags(pd.DataFrame({"date": [None]}), "date", country="CN")
    assert holiday_flags(frame, "date", country="CN")


def test_holiday_distance_is_independent_of_row_order():
    moments = ["2024-02-10", "2023-12-25", "2024-01-01"]
    frame = pd.DataFrame({"date": pd.to_datetime(moments)})
    flags = holiday_flags(frame, "date", country="CN")
    ordered = frame.sort_values("date").reset_index(drop=True)
    reference = holiday_flags(ordered, "date", country="CN")
    expected = dict(zip(ordered["date"], reference["date_days_to_holiday"]))
    # The forward-only cursor returned 48 for 2023-12-25 (after a row past the
    # holiday) and NaN for 2024-01-01 once it had run off the calendar.
    assert list(flags["date_days_to_holiday"]) == [
        expected[moment] for moment in frame["date"]
    ]


def test_pipeline_parse_errors():
    with pytest.raises(CommandError):
        parse_steps([])
    with pytest.raises(CommandError):
        parse_steps("nope")
    with pytest.raises(CommandError):
        parse_steps([1])
    with pytest.raises(CommandError):
        parse_steps([{"type": "builtin"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "nope"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "scale", "params": []}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "scale", "fit_on": "nope"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "python"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "python", "source": "x", "script": "y.py"}])
    # ``type`` and ``name`` are raw JSON: a list or object is unhashable, so the
    # registry lookup used to raise TypeError out of the command (a 500).
    for bad in (
        {"type": ["scale"]},
        {"type": {"name": "scale"}},
        {"type": "builtin", "name": ["close"]},
        {"type": "builtin", "name": {"column": "close"}},
        {"type": "pandas", "op": ["query"]},
    ):
        with pytest.raises(CommandError):
            parse_steps([bad])
    split = {"type": "split", "params": {"split": {"by": "random", "train": 0.8, "verify": 0.2}}}
    specs = parse_steps(
        [{"type": "scale", "params": {"columns": ["close"]}}, split]
    )
    assert specs[0].name == "scale" and specs[0].fit_on == "train"
    assert specs[1].type == "split"
    inline = parse_steps(
        [
            {"type": "python", "source": "def run(ctx, df):\n    return df\n"},
            split,
        ]
    )
    assert inline[0].type == "python" and inline[0].source_name.endswith(".py")
    named = parse_steps([{"type": "python", "name": "step.py"}, split])
    assert named[0].source_name == "step.py"
    pandas_step = parse_steps(
        [
            {"type": "pandas", "op": "query", "params": {"expression": "close > 0"}},
            split,
        ]
    )
    assert pandas_step[0].type == "pandas" and pandas_step[0].name == "query"
    window = parse_steps(
        [
            {"type": "window", "params": {"n": 2}},
            {"type": "split", "params": {"split": {"by": "random", "train": 0.8, "verify": 0.2}}},
        ]
    )
    assert window[0].name == "window" and window[0].params == {"n": 2}
    with pytest.raises(CommandError):
        parse_steps([split, {"type": "window", "params": {"n": 2}}])
    with pytest.raises(CommandError):
        parse_steps([split, split])
    with pytest.raises(CommandError):
        parse_steps([{"type": "window", "params": {"n": 2}}])
    with pytest.raises(CommandError):
        parse_steps(
            [
                {"type": "window", "params": {"n": 2, "tag": "label"}},
                split,
            ]
        )
    named_split = parse_steps([{"type": "builtin", "name": "split", "params": split["params"]}])
    assert named_split[0].type == "split"
    with pytest.raises(CommandError):
        parse_steps([{"type": "builtin", "name": "nope"}, split])
    with pytest.raises(CommandError):
        parse_steps([{"type": "pandas"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "pandas", "op": "nope"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "pandas", "op": "query", "params": {}}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "python", "source": "x", "script": "y.py"}])
    with pytest.raises(CommandError):
        parse_steps([{"type": "python"}])


def test_pipeline_run_and_replay(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    service = WorkspaceService(layout, config, EventHub())
    paths = service.create("demo", "d")
    client_source = """def run(ctx, df):
    produced = df.copy()
    produced["extra"] = pd.to_numeric(df.iloc[:, 0], errors="coerce") * 2
    ctx.log("hi")
    return produced
"""
    (paths.sub("meta/scripts") / "step.py").write_text(client_source, encoding="utf-8")

    table = make_table()
    base = assign_columns(table.names, table.kinds, label="label", ids=["symbol"])
    frames = {"input": table}
    messages: list[str] = []
    pipeline = Pipeline(
        job_id="job",
        seed=0,
        label="label",
        columns=base,
        workspace=paths,
        tmp_dir=tmp_path / "tmp",
        timeout_seconds=30,
        logger=messages.append,
    )
    specs = parse_steps(
        [
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "random",
                        "train": 0.34,
                        "verify": 0.33,
                        "test": 0.33,
                        "seed": 2,
                    }
                },
            },
            {"type": "scale", "params": {"columns": ["close"]}},
            {"type": "python", "name": "step.py"},
            {"type": "scale", "params": {"columns": ["volume"]}, "fit_on": "split"},
            {"type": "pandas", "op": "assign", "params": {"column": "pandas_col", "expression": "close + 1"}},
        ]
    )
    result = pipeline.run(frames, specs)
    assert "close" in result.frames["train"].names
    assert "extra" in result.frames["train"].names
    assert result.updates["close"]["encoding"] == "standard"
    assert "pandas_col" in result.frames["train"].names
    assert result.reports[-1]["type"] == "pandas"
    assert result.reports[0]["type"] == "split"
    assert messages
    assert result.reports[0]["rows_before"] == 12
    assert set(result.frames) == {"train", "verify", "test"}

    replayed = replay_steps(
        make_table(),
        [spec.to_meta() for spec in result.specs],
        workspace=paths,
        tmp_dir=tmp_path / "replay",
        timeout_seconds=30,
        seed=0,
        label="label",
        columns=base,
    )
    assert "extra" in replayed.names
    assert "pandas_col" in replayed.names

    with pytest.raises(CommandError):
        read_script(paths, "../x.py")
    with pytest.raises(CommandError):
        read_script(paths, "missing.py")


def test_window_flow_validates_parameters_and_names():
    from fakedream.preprocess import steps as rules

    table = make_table()
    with pytest.raises(CommandError):
        rules.window(table, {"n": "many"})
    with pytest.raises(CommandError):
        rules.window(table, {"n": 0})
    with pytest.raises(CommandError):
        rules.window(table, {"n": 2})

    no_label = Table(
        [name for name in table.names if name != "label"],
        dict(table.kinds),
        table.frame.drop(columns=["label"]),
        table.raw,
    )
    produced, _ = rules.apply_step(
        "window", no_label, {"n": 2}, label="label", split="infer"
    )
    assert "close_1" in produced.names
    assert "label" not in produced.names
    with pytest.raises(CommandError):
        rules.apply_step("window", no_label, {"n": 2}, label="label")


def test_pipeline_rejects_missing_or_extra_frames(tmp_path: Path, monkeypatch):
    import fakedream.preprocess.pipeline as pipeline_module
    from fakedream.preprocess.py_engine import JobResult

    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    service = WorkspaceService(layout, config, EventHub())
    paths = service.create("demo", "d")
    table = make_table()
    base = assign_columns(table.names, table.kinds, label="label")
    specs = parse_steps(
        [
            {
                "type": "split",
                "params": {"split": {"by": "random", "train": 0.6, "verify": 0.2, "test": 0.2}},
            }
        ]
    )
    pipeline = Pipeline(
        job_id="job",
        seed=0,
        label="label",
        columns=base,
        workspace=paths,
        tmp_dir=tmp_path / "tmp",
        timeout_seconds=30,
    )
    reports = [
        {"index": spec.index, "notes": [], "updates": {}, "removed": [], "per_split": {}}
        for spec in specs
    ]

    monkeypatch.setattr(
        pipeline_module.py_engine,
        "run_job",
        lambda *args, **kwargs: JobResult(frames={"verify": table}, steps=reports),
    )
    with pytest.raises(CommandError) as missing:
        pipeline.run({"input": table}, specs)
    assert "did not produce a 'train'" in missing.value.message

    monkeypatch.setattr(
        pipeline_module.py_engine,
        "run_job",
        lambda *args, **kwargs: JobResult(
            frames={"train": table, "verify": table, "other": table},
            steps=reports,
        ),
    )
    with pytest.raises(CommandError) as extra:
        pipeline.run({"input": table}, specs)
    assert "unknown tables" in extra.value.message
