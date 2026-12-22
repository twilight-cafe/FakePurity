"""Unit tests for the finance feature steps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.columns import assign_columns
from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.preprocess import steps as rules
from fakedream.preprocess.builtin import (
    BUILTIN_STEPS,
    FINANCE_SUBCATEGORIES,
    table_from_frame,
)
from fakedream.preprocess.catalog import (
    FINANCE_DAILY_AUX_COLUMNS,
    FINANCE_DAILY_FEATURES,
    FINANCE_DAILY_RAW_COLUMNS,
    FINANCE_DAILY_WITH_NEWS_FEATURES,
    FINANCE_SENTIMENT_FEATURES,
    step_catalog,
)
from fakedream.preprocess.pipeline import Pipeline, apply_columns, parse_steps


def _table(frame: pd.DataFrame) -> Table:
    return table_from_frame(frame, {name: "numeric" for name in frame.columns})


def _prices() -> Table:
    frame = pd.DataFrame(
        {
            "open": [100.0, 102.0, 101.0, 104.0, 103.0, 105.0, 106.0, 108.0],
            "high": [105.0, 106.0, 104.0, 107.0, 105.0, 108.0, 109.0, 110.0],
            "low": [98.0, 100.0, 99.0, 102.0, 101.0, 103.0, 104.0, 106.0],
            "close": [101.0, 105.0, 103.0, 106.0, 104.0, 107.0, 108.0, 109.0],
            "return_1d": [0.01, 0.039604, -0.019048, 0.029126, -0.018868, 0.028846, 0.009346, 0.009259],
            "volume": [1000.0, 1200.0, 900.0, 1500.0, 1100.0, 1700.0, 1300.0, 1800.0],
            "turnover": [1_000_000.0, 1_200_000.0, 900_000.0, 1_500_000.0, 1_100_000.0, 1_700_000.0, 1_300_000.0, 1_800_000.0],
            "news_count": [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0],
            "news_score_mean": [0.1, 0.2, 0.3, 0.2, 0.1, 0.0, -0.1, 0.0],
        }
    )
    return _table(frame)


def _price_only() -> Table:
    frame = pd.DataFrame(
        {
            "open": [100.0, 102.0, 101.0, 104.0],
            "high": [105.0, 106.0, 104.0, 107.0],
            "low": [98.0, 100.0, 99.0, 102.0],
            "close": [101.0, 105.0, 103.0, 106.0],
        }
    )
    return _table(frame)


def test_finance_price_action_features():
    table = _prices()

    out, meta = rules.apply_step("finance_upper_shadow", table, {})
    assert out.frame["upper_shadow"].iloc[0] == pytest.approx((105 - 101) / 101)
    assert out.kinds["upper_shadow"] == "numeric"
    assert "added upper shadow" in meta["notes"]

    out, _ = rules.apply_step("finance_lower_shadow", table, {})
    assert out.frame["lower_shadow"].iloc[0] == pytest.approx((100 - 98) / 101)

    out, _ = rules.apply_step("finance_close_position", table, {})
    assert out.frame["close_pos"].iloc[0] == pytest.approx((101 - 98) / (105 - 98))

    out, _ = rules.apply_step("finance_intraday_return", table, {})
    assert out.frame["intraday"].iloc[0] == pytest.approx(0.01)

    out, _ = rules.apply_step("finance_gap", table, {})
    assert np.isnan(out.frame["gap"].iloc[0])
    assert out.frame["gap"].iloc[1] == pytest.approx(102 / 101 - 1)

    out, _ = rules.apply_step("finance_range_pct", table, {})
    assert out.frame["range_pct"].iloc[0] == pytest.approx((105 - 98) / 101)

    out, _ = rules.apply_step("finance_body_ratio", table, {})
    assert out.frame["body_ratio"].iloc[0] == pytest.approx(1 / 101)
    assert out.frame["body_ratio"].iloc[1] == pytest.approx(3 / 105)
    with pytest.raises(CommandError):
        rules.apply_step("finance_body_ratio", table, {"open": "absent"})

    custom, _ = rules.apply_step(
        "finance_upper_shadow", table, {"high": "high", "open": "open", "close": "close", "output": "my_wick"}
    )
    assert "my_wick" in custom.names
    assert "upper_shadow" not in custom.names

    flat = _table(
        pd.DataFrame(
            {
                "open": [100.0],
                "high": [100.0],
                "low": [100.0],
                "close": [100.0],
            }
        )
    )
    out, _ = rules.apply_step("finance_close_position", flat, {})
    assert np.isnan(out.frame["close_pos"].iloc[0])


def test_finance_return_and_trend_features():
    table = _price_only()
    out, _ = rules.apply_step("finance_return", table, {"lag": 1})
    assert out.frame["return_1d"].iloc[1] == pytest.approx(105 / 101 - 1)

    out, _ = rules.apply_step("finance_return", table, {"method": "log", "output": "log_ret"})
    assert out.frame["log_ret"].iloc[1] == pytest.approx(np.log(105 / 101))

    out, _ = rules.apply_step("finance_ma_ratio", table, {"window": 3})
    assert out.frame["ma_ratio"].iloc[2] == pytest.approx(0.0)

    out, _ = rules.apply_step("finance_bollinger_position", table, {"window": 3})
    assert out.frame["bb_position"].iloc[2] == pytest.approx(0.0)

    out, _ = rules.apply_step("finance_macd", table, {"fast": 2, "slow": 4, "signal": 2})
    values = out.frame["macd_hist"].to_numpy()
    assert np.isfinite(values[-1])
    assert "macd_hist" in out.names

    out, _ = rules.apply_step("finance_ma_spread", _prices(), {"fast": "open", "slow": "close"})
    assert out.frame["ma_spread"].iloc[0] == pytest.approx(-1.0)

    for params in ({"lag": 0}, {"method": "nope"}, {"lag": "x"}):
        with pytest.raises(CommandError):
            rules.apply_step("finance_return", table, params)
    with pytest.raises(CommandError):
        rules.apply_step("finance_macd", table, {"fast": 5, "slow": 4})
    with pytest.raises(CommandError):
        rules.apply_step("finance_macd", table, {"fast": "x"})


def test_finance_volatility_atr_and_rsi():
    table = _prices()
    out, _ = rules.apply_step("finance_volatility", table, {"column": "return_1d", "window": 3})
    assert np.isfinite(out.frame["volatility"].iloc[-1])
    assert "volatility" in out.names

    out, _ = rules.apply_step("finance_return_zscore", table, {"column": "return_1d", "window": 3})
    assert np.isfinite(out.frame["return_zscore"].iloc[-1])

    out, _ = rules.apply_step("finance_atr", table, {"window": 3})
    assert np.isnan(out.frame["atr_pct"].iloc[0])
    assert np.isfinite(out.frame["atr_pct"].iloc[-1])

    rising = _table(pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]}))
    out, _ = rules.apply_step("finance_rsi", rising, {"window": 3})
    assert out.frame["rsi"].iloc[-1] == pytest.approx(100.0)

    falling = _table(pd.DataFrame({"close": [5.0, 4.0, 3.0, 2.0, 1.0]}))
    out, _ = rules.apply_step("finance_rsi", falling, {"window": 3})
    assert out.frame["rsi"].iloc[-1] == pytest.approx(0.0)

    flat = _table(pd.DataFrame({"close": [1.0, 1.0, 1.0, 1.0]}))
    out, _ = rules.apply_step("finance_rsi", flat, {"window": 3})
    assert out.frame["rsi"].iloc[-1] == pytest.approx(50.0)


def test_finance_volume_and_sentiment_features():
    table = _prices()

    out, _ = rules.apply_step("finance_volume_ratio", table, {"column": "volume", "window": 3})
    assert out.frame["volume_ratio"].iloc[2] == pytest.approx(900 / ((1000 + 1200 + 900) / 3))

    out, _ = rules.apply_step("finance_turnover_ratio", table, {"column": "turnover", "window": 3})
    assert out.frame["turnover_ratio"].iloc[2] == pytest.approx(0.9 / 1.0333333333333334)

    out, _ = rules.apply_step("finance_avg_trade_size", table, {"turnover": "turnover", "volume": "volume"})
    assert out.frame["avg_trade_size"].iloc[0] == pytest.approx(1000.0)

    out, _ = rules.apply_step(
        "finance_news_score_zscore", table, {"column": "news_score_mean", "window": 3}
    )
    assert out.frame["news_score_z"].iloc[2] == pytest.approx(1.224744871391589)

    out, _ = rules.apply_step("finance_news_count_log", table, {"column": "news_count"})
    assert out.frame["news_count_log"].iloc[2] == pytest.approx(np.log1p(2.0))


def test_finance_clean_prices_repairs_invalid_ranges_and_drops_bad_rows():
    frame = pd.DataFrame(
        {
            "open": [100.0, 0.0, 100.0, None, "bad"],
            "high": [99.0, 105.0, 95.0, 110.0, 105.0],
            "low": [101.0, 99.0, 90.0, 90.0, 98.0],
            "close": [102.0, 104.0, 100.0, 120.0, 100.0],
        }
    )
    out, meta = rules.apply_step("finance_clean_prices", _table(frame), {})
    assert out.frame[["open", "high", "low", "close"]].to_dict("list") == {
        "open": [100.0, 100.0],
        "high": [102.0, 100.0],
        "low": [100.0, 90.0],
        "close": [102.0, 100.0],
    }
    assert out.kinds["high"] == "numeric"
    assert "dropped 3 invalid price row(s)" in meta["notes"]

    kept, kept_meta = rules.apply_step(
        "finance_clean_prices", _table(frame), {"drop_invalid": False}
    )
    assert kept.row_count == 5
    assert "kept 3 invalid price row(s)" in kept_meta["notes"]

    valid = _table(
        pd.DataFrame(
            {
                "open": [100.0, 100.0],
                "high": [99.0, 105.0],
                "low": [101.0, 98.0],
                "close": [102.0, 102.0],
            }
        )
    )
    out, _ = rules.apply_step("finance_clean_prices", valid, {"repair": False})
    assert out.frame[["open", "high", "low", "close"]].to_dict("list") == {
        "open": [100.0],
        "high": [105.0],
        "low": [98.0],
        "close": [102.0],
    }

    with pytest.raises(CommandError) as caught:
        rules.apply_step(
            "finance_clean_prices",
            _table(
                pd.DataFrame(
                    {
                        "open": [0.0],
                        "high": [0.0],
                        "low": [0.0],
                        "close": [0.0],
                    }
                )
            ),
            {},
        )
    assert "removed every row" in caught.value.message
    with pytest.raises(CommandError):
        rules.apply_step("finance_clean_prices", valid, {"close": "absent"})


def test_finance_multi_day_returns_range_position_and_streak():
    table = _table(pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]}))
    out, meta = rules.apply_step(
        "finance_multi_return",
        table,
        {"lags": [1, 3], "prefix": "ret"},
    )
    assert out.frame["ret_1d"].iloc[1] == pytest.approx(11 / 10 - 1)
    assert out.frame["ret_3d"].iloc[3] == pytest.approx(13 / 10 - 1)
    assert "added 2 multi-horizon return(s)" in meta["notes"]

    out, _ = rules.apply_step(
        "finance_multi_return",
        table,
        {"lags": [1, 1, 2], "prefix": "log", "method": "log"},
    )
    assert out.frame["log_1d"].iloc[1] == pytest.approx(np.log(11 / 10))
    assert "log_2d" in out.names

    collided = _table(pd.DataFrame({"close": [10.0, 11.0], "ret_1d": [0.0, 0.0]}))
    with pytest.raises(CommandError):
        rules.apply_step(
            "finance_multi_return", collided, {"lags": [1], "prefix": "ret"}
        )
    for params in (
        {"lags": [], "prefix": "ret"},
        {"lags": [0], "prefix": "ret"},
        {"lags": [1.5], "prefix": "ret"},
        {"lags": [True], "prefix": "ret"},
        {"lags": ["x"], "prefix": "ret"},
        # pandas converts the shift offset to a C int64; a bigger Python integer
        # used to surface as an OverflowError out of the worker.
        {"lags": [2**63], "prefix": "ret"},
        {"lags": "nope", "prefix": "ret"},
        {"lags": [1], "prefix": " "},
        {"lags": [1], "prefix": "ret", "method": "nope"},
    ):
        with pytest.raises(CommandError):
            rules.apply_step("finance_multi_return", table, params)

    ranges = _table(
        pd.DataFrame(
            {
                "high": [10.0, 11.0, 12.0, 13.0],
                "low": [1.0, 2.0, 3.0, 4.0],
                "close": [9.0, 10.0, 11.0, 12.0],
            }
        )
    )
    out, _ = rules.apply_step("finance_range_position", ranges, {"window": 3})
    assert out.frame["range_position"].iloc[2] == pytest.approx(10 / 11)
    with pytest.raises(CommandError):
        rules.apply_step("finance_range_position", ranges, {"window": 0})
    with pytest.raises(CommandError):
        rules.apply_step("finance_range_position", ranges, {"high": "absent"})

    streaks = _table(pd.DataFrame({"close": [1.0, 2.0, 3.0, 2.0, 1.0, 1.0, 2.0]}))
    out, _ = rules.apply_step("finance_streak", streaks, {})
    assert out.frame["streak"].iloc[1:].tolist() == [1.0, 2.0, -1.0, -2.0, 0.0, 1.0]
    assert np.isnan(out.frame["streak"].iloc[0])
    with pytest.raises(CommandError):
        rules.apply_step("finance_streak", streaks, {"column": "absent"})


def test_finance_vwap_volume_zscore_drawdown_and_amihud():
    frame = pd.DataFrame(
        {
            "close": [10.0, 11.0, 12.0, 13.0],
            "volume": [100.0, 120.0, 130.0, 140.0],
            "turnover": [1000.0, 1200.0, 1300.0, 1400.0],
            "return_1d": [0.02, -0.01, 0.03, 0.01],
        }
    )
    table = _table(frame)
    out, _ = rules.apply_step(
        "finance_vwap_ratio",
        table,
        {"turnover": "turnover", "volume": "volume", "window": 3},
    )
    assert out.frame["vwap_ratio"].iloc[2] == pytest.approx(0.2)
    assert out.frame["vwap_ratio"].iloc[3] == pytest.approx(0.3)

    out, _ = rules.apply_step("finance_volume_zscore", table, {"column": "volume", "window": 3})
    assert np.isfinite(out.frame["volume_z"].iloc[-1])

    out, _ = rules.apply_step("finance_drawdown", table, {"window": 3})
    assert out.frame["drawdown"].iloc[3] == pytest.approx(13 / 13 - 1)

    dip = _table(pd.DataFrame({"close": [10.0, 12.0, 11.0, 9.0]}))
    out, _ = rules.apply_step("finance_drawdown", dip, {"window": 3})
    assert out.frame["drawdown"].iloc[3] == pytest.approx(9 / 12 - 1)

    out, _ = rules.apply_step(
        "finance_amihud",
        table,
        {"column": "return_1d", "turnover": "turnover"},
    )
    assert out.frame["amihud"].iloc[0] == pytest.approx(2000.0)

    levels = _table(
        pd.DataFrame(
            {
                "turnover": [10.0, 20.0, 40.0, 80.0, 160.0],
                "volume": [10.0, 10.0, 10.0, 10.0, 10.0],
            }
        )
    )
    out, meta = rules.apply_step(
        "finance_trade_size_zscore",
        levels,
        {"turnover": "turnover", "volume": "volume", "window": 3},
    )
    assert out.frame["trade_size_z"].iloc[4] == pytest.approx(1.224744871)
    assert "added log trade-size z-score" in meta["notes"]
    raw, raw_meta = rules.apply_step(
        "finance_trade_size_zscore",
        levels,
        {"turnover": "turnover", "volume": "volume", "window": 3, "log": False},
    )
    assert raw.frame["trade_size_z"].iloc[4] == pytest.approx(1.336306210)
    assert "added trade-size z-score" in raw_meta["notes"]
    negative = _table(
        pd.DataFrame(
            {
                "turnover": [10.0, 20.0, -30.0, 40.0],
                "volume": [10.0, 10.0, 10.0, 10.0],
            }
        )
    )
    out, _ = rules.apply_step(
        "finance_trade_size_zscore",
        negative,
        {"turnover": "turnover", "volume": "volume", "window": 2},
    )
    assert np.isfinite(out.frame["trade_size_z"].iloc[1])
    assert np.isnan(out.frame["trade_size_z"].iloc[2])

    for kwargs in (
        {"turnover": "turnover", "volume": "volume", "window": 0},
        {"turnover": "absent", "volume": "volume"},
        {"turnover": "turnover", "volume": "absent"},
    ):
        with pytest.raises(CommandError):
            rules.apply_step("finance_trade_size_zscore", levels, kwargs)
    with pytest.raises(CommandError):
        rules.apply_step(
            "finance_trade_size_zscore",
            levels,
            {"turnover": "turnover", "volume": "volume", "output": "turnover"},
        )

    for kwargs in (
        {"turnover": "turnover", "volume": "volume", "window": 0},
        {"turnover": "turnover", "volume": "absent"},
    ):
        with pytest.raises(CommandError):
            rules.apply_step("finance_vwap_ratio", table, kwargs)
    with pytest.raises(CommandError):
        rules.apply_step("finance_volume_zscore", table, {"column": "volume", "window": 0})
    with pytest.raises(CommandError):
        rules.apply_step("finance_drawdown", table, {"window": 0})
    for params in (
        {"turnover": "turnover", "scale": 0},
        {"turnover": "turnover", "scale": "x"},
        {"turnover": "turnover", "scale": -1},
    ):
        with pytest.raises(CommandError):
            rules.apply_step("finance_amihud", table, params)


def test_finance_feature_validation_and_catalog_metadata():
    with pytest.raises(CommandError):
        rules.apply_step("finance_upper_shadow", _prices(), {"close": "absent"})
    with pytest.raises(CommandError):
        rules.apply_step("finance_upper_shadow", _prices(), {"output": " "})
    with pytest.raises(CommandError):
        rules.apply_step("finance_upper_shadow", _prices(), {"output": "high"})
    with pytest.raises(CommandError):
        rules.apply_step("finance_volume_ratio", _prices(), {"column": "volume", "window": 0})
    with pytest.raises(CommandError):
        rules.apply_step("finance_volume_ratio", _prices(), {"column": "volume", "window": "x"})
    with pytest.raises(CommandError):
        rules.apply_step("finance_volume_ratio", _prices(), {"column": " "})

    catalog = step_catalog()
    finance = next(category for category in catalog["categories"] if category["key"] == "finance")
    assert finance["label"] == "金融特征"
    assert {item["key"] for item in finance["subcategories"]} == {
        item["key"] for item in FINANCE_SUBCATEGORIES
    }
    finance_steps = [
        step for step in catalog["steps"] if step.get("category") == "finance"
    ]
    assert len(finance_steps) == 30
    assert all(
        step.get("subcategory") in {item["key"] for item in FINANCE_SUBCATEGORIES}
        for step in finance_steps
    )
    recipe = next(item for item in catalog["recipes"] if item["name"] == "finance_daily")
    split_index = next(
        index for index, step in enumerate(recipe["steps"]) if step["type"] == "split"
    )
    assert [step.get("name") for step in recipe["steps"]][split_index + 1 :] == [
        "clip_outliers",
        "scale",
    ]
    assert all(step.get("fit_on") == "train" for step in recipe["steps"][split_index + 1 :])
    drop = next(step for step in recipe["steps"] if step.get("name") == "drop")
    assert set(FINANCE_DAILY_RAW_COLUMNS) | set(FINANCE_DAILY_AUX_COLUMNS) == set(
        drop["params"]["columns"]
    )
    assert drop["params"]["ignore_missing"] is True
    ignored = next(
        step for step in recipe["steps"] if step.get("name") == "mark_ignored"
    )
    assert ignored["params"]["columns"] == ["date"]
    assert split_index < len(recipe["steps"]) - 1
    builtin_names = {step["name"] for step in catalog["steps"]}
    assert all(
        step["type"] == "split" or step["name"] in builtin_names
        for step in recipe["steps"]
    )
    warmup = next(step for step in recipe["steps"] if step.get("name") == "dropna")
    assert set(FINANCE_DAILY_FEATURES) == set(warmup["params"]["subset"])
    scale = next(step for step in recipe["steps"] if step.get("name") == "scale")
    assert set(FINANCE_DAILY_FEATURES) == set(scale["params"]["columns"])
    assert scale["params"]["strategies"] == {"vwap_ratio": "rank_gauss"}

    news = next(item for item in catalog["recipes"] if item["name"] == "finance_daily_news")
    news_dropna = next(step for step in news["steps"] if step.get("name") == "dropna")
    news_scale = next(step for step in news["steps"] if step.get("name") == "scale")
    assert set(FINANCE_DAILY_WITH_NEWS_FEATURES) == set(news_dropna["params"]["subset"])
    assert set(FINANCE_DAILY_WITH_NEWS_FEATURES) == set(news_scale["params"]["columns"])
    assert all(
        step["type"] == "split" or step.get("name") in builtin_names
        for step in news["steps"]
    )


def _daily_frame(
    rows: int, *, news: bool, supplier_ma: bool = True
) -> tuple[pd.DataFrame, dict[str, str]]:
    index = np.arange(rows)
    close = 100.0 + index * 0.1 + np.sin(index / 3.0) * 5.0
    opened = close - 0.2
    high = np.maximum(opened, close) + 0.5
    low = np.minimum(opened, close) - 0.5
    volume = 1000.0 + index * 10.0
    values: dict[str, object] = {
        "date": pd.date_range("2024-01-01", periods=rows, freq="D"),
        "open": opened,
        "high": high,
        "low": low,
        "close": close,
        "volume_source_units": volume,
        "turnover_cny": volume * close,
        "avg_trade_size": volume * 100.0,
        "amplitude_pct": (high - low) / close,
        "return_1d": pd.Series(close).pct_change().fillna(0.0),
        "return_5d": pd.Series(close).pct_change(5).fillna(0.0),
        "next_day_up": [
            "up" if value >= 0 else "down" for value in np.cos(index / 4.0)
        ],
    }
    if supplier_ma:
        values.update(
            {
                "ma5_ratio": pd.Series(close).pct_change(5).fillna(0.0),
                "ma20_ratio": pd.Series(close).pct_change(20).fillna(0.0),
            }
        )
    if news:
        values.update(
            {
                "news_count": index % 4,
                "news_score_mean": np.sin(index / 5.0) * 0.2,
                "news_score_var": np.cos(index / 6.0) * 0.1,
            }
        )
    frame = pd.DataFrame(values)
    kinds = {name: "numeric" for name in frame.columns}
    kinds.update({"date": "datetime", "next_day_up": "category"})
    return frame, kinds


def _run_daily_recipe(tmp_path: Path, name: str, frame: pd.DataFrame, kinds: dict[str, str]):
    columns = assign_columns(list(frame.columns), kinds, label="next_day_up")
    table = Table(list(frame.columns), kinds, frame, [])
    recipe = next(item for item in step_catalog()["recipes"] if item["name"] == name)
    result = Pipeline(
        job_id=f"finance-recipe-{name}",
        seed=0,
        label="next_day_up",
        columns=columns,
        workspace=None,
        tmp_dir=tmp_path,
        timeout_seconds=60,
    ).run({"infer": table}, parse_steps(recipe["steps"]))
    assert set(result.frames) == {"train", "verify", "test"}
    assert all(table.row_count > 0 for table in result.frames.values())
    return result, apply_columns(columns, result.frames, result.updates, result.removed)


def test_finance_daily_recipe_runs_without_news_columns(tmp_path: Path):
    frame, kinds = _daily_frame(60, news=False)
    result, final = _run_daily_recipe(tmp_path, "finance_daily", frame, kinds)
    roles = {column.name: column.role for column in final}
    assert roles["date"] == "ignored"
    assert roles["upper_shadow"] == "feature"
    assert "split" not in roles
    assert "close" not in result.frames["train"].names
    # The source deliberately has no `split` column: drop must skip it.
    assert set(result.frames["train"].names) == set(FINANCE_DAILY_FEATURES) | {
        "date",
        "next_day_up",
    }
    assert not set(FINANCE_SENTIMENT_FEATURES) & set(result.frames["train"].names)


def test_finance_daily_recipe_runs_without_supplier_ma_columns(tmp_path: Path):
    frame, kinds = _daily_frame(60, news=False, supplier_ma=False)
    result, _ = _run_daily_recipe(tmp_path, "finance_daily", frame, kinds)
    names = set(result.frames["train"].names)
    assert names == set(FINANCE_DAILY_FEATURES) | {"date", "next_day_up"}
    assert "ma_spread" in names
    assert "ma5_ratio" not in names
    assert "ma20_ratio" not in names
    assert not set(FINANCE_DAILY_AUX_COLUMNS) & names


def test_finance_daily_news_recipe_adds_sentiment(tmp_path: Path):
    frame, kinds = _daily_frame(60, news=True)
    result, _ = _run_daily_recipe(tmp_path, "finance_daily_news", frame, kinds)
    assert set(result.frames["train"].names) == set(
        FINANCE_DAILY_WITH_NEWS_FEATURES
    ) | {"date", "next_day_up"}
    assert "news_score_z" in result.frames["train"].names
    assert "news_score_z_lag5" in result.frames["train"].names
