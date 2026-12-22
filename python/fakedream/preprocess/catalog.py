"""Step catalogue, pandas operations and the recipes the console offers."""

from __future__ import annotations

from typing import Any, Optional

from . import pandas_ops
from .builtin import BUILTIN_STEPS, FINANCE_SUBCATEGORIES
from ..spec import ParamSpec

STEP_LANGUAGE_STEPS: tuple[str, ...] = tuple(sorted(BUILTIN_STEPS))

DEFAULT_SPLIT: dict[str, Any] = {
    "type": "split",
    "params": {"split": {"by": "random", "train": 0.7, "verify": 0.15, "test": 0.15}},
}

SPLIT_FLOW: dict[str, Any] = {
    "type": "split",
    "name": "split",
    "category": "split",
    "title": "切分数据",
    "summary": (
        "把一份数据切成 train 与 verify，可选输出 test；"
        "必须放在滑动窗口流程之后"
    ),
    "special": True,
    "outputs": ["train", "verify", "test"],
    "params": [
        ParamSpec(
            "split",
            "json",
            required=True,
            default={"by": "random", "train": 0.7, "verify": 0.15, "test": 0.15},
            description=(
                "切分方式：by=column/random/stratified/time/group；"
                "只写 train/verify 时输出两份，带 test 时输出三份"
            ),
        ).to_json(),
        ParamSpec(
            "test",
            "boolean",
            default=True,
            description="是否输出测试集；关闭后只输出 train 与 verify",
        ).to_json(),
    ],
}

#: Feature columns produced by the finance daily recipe.  The recipe uses the
#: same list for the warm-up row filter and for the train-fitted clipping and
#: scaling steps after the split.
FINANCE_DAILY_FEATURES: tuple[str, ...] = (
    "upper_shadow",
    "lower_shadow",
    "close_pos",
    "intraday",
    "gap",
    "range_pct",
    "body_ratio",
    "close_return_1d",
    "close_return_5d",
    "close_return_20d",
    "ma_ratio",
    "bb_position",
    "macd_hist",
    "volatility_5d",
    "volatility_20d",
    "atr_pct",
    "rsi",
    "return_zscore",
    "ma_spread",
    "streak",
    "range_position_20d",
    "drawdown_20d",
    "volume_ratio_5d",
    "volume_ratio_20d",
    "turnover_ratio",
    "trade_size_z",
    "vwap_ratio",
    "volume_z",
    "amihud",
)

#: Sentiment columns only exist when the source has news columns.  They are a
#: separate recipe so the core daily scheme also runs on a plain OHLCV file.
FINANCE_SENTIMENT_FEATURES: tuple[str, ...] = (
    "news_score_z",
    "news_score_z_lag1",
    "news_score_z_lag5",
    "news_count_log",
)

FINANCE_DAILY_WITH_NEWS_FEATURES: tuple[str, ...] = (
    FINANCE_DAILY_FEATURES + FINANCE_SENTIMENT_FEATURES
)

#: Raw or bookkeeping columns dropped after the features are derived.  ``date``
#: is deliberately not here: it is kept but marked ignored so rolling
#: retraining can still find the timeline.
FINANCE_DAILY_RAW_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume_source_units",
    "turnover_cny",
    "amplitude_pct",
    "return_1d",
    "return_5d",
    "ma5_ratio",
    "ma20_ratio",
    "avg_trade_size",
    "news_count",
    "news_score_mean",
    "news_score_var",
    "split",
)

#: Intermediate moving-average ratios the daily recipe needs for `ma_spread`.
#: They are dropped after the spread is computed, so a plain OHLCV source does
#: not need the supplier's pre-computed ``ma5_ratio`` / ``ma20_ratio`` columns.
FINANCE_DAILY_AUX_COLUMNS: tuple[str, ...] = ("ma_ratio_5", "ma_ratio_20")


def _finance_daily_steps(
    features: tuple[str, ...], *, sentiment: bool
) -> list[dict[str, Any]]:
    """Build the shared daily chain; sentiment steps need extra source columns."""

    fill_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume_source_units",
        "turnover_cny",
    ]
    fill: dict[str, Any] = {"columns": fill_columns, "method": "ffill"}
    if sentiment:
        fill_columns.extend(["news_count", "news_score_mean"])
        fill["strategies"] = {"news_count": "zero", "news_score_mean": "zero"}
    steps: list[dict[str, Any]] = [
        {"type": "builtin", "name": "sort", "params": {"by": ["date"]}},
        {"type": "builtin", "name": "fill_missing", "params": fill},
        {"type": "builtin", "name": "finance_clean_prices", "params": {}},
        {"type": "builtin", "name": "finance_upper_shadow", "params": {}},
        {"type": "builtin", "name": "finance_lower_shadow", "params": {}},
        {"type": "builtin", "name": "finance_close_position", "params": {}},
        {"type": "builtin", "name": "finance_intraday_return", "params": {}},
        {"type": "builtin", "name": "finance_gap", "params": {}},
        {"type": "builtin", "name": "finance_range_pct", "params": {}},
        {"type": "builtin", "name": "finance_body_ratio", "params": {}},
        {
            "type": "builtin",
            "name": "finance_multi_return",
            "params": {"column": "close", "lags": [1, 5, 20], "prefix": "close_return"},
        },
        {"type": "builtin", "name": "finance_ma_ratio", "params": {}},
        {
            "type": "builtin",
            "name": "finance_ma_ratio",
            "params": {"column": "close", "window": 5, "output": "ma_ratio_5"},
        },
        {
            "type": "builtin",
            "name": "finance_ma_ratio",
            "params": {"column": "close", "window": 20, "output": "ma_ratio_20"},
        },
        {"type": "builtin", "name": "finance_bollinger_position", "params": {}},
        {"type": "builtin", "name": "finance_macd", "params": {}},
        {
            "type": "builtin",
            "name": "finance_volatility",
            "params": {
                "column": "close_return_1d",
                "window": 5,
                "output": "volatility_5d",
            },
        },
        {
            "type": "builtin",
            "name": "finance_volatility",
            "params": {
                "column": "close_return_1d",
                "window": 20,
                "output": "volatility_20d",
            },
        },
        {"type": "builtin", "name": "finance_atr", "params": {}},
        {"type": "builtin", "name": "finance_rsi", "params": {}},
        {
            "type": "builtin",
            "name": "finance_return_zscore",
            "params": {"column": "close_return_1d"},
        },
        {
            "type": "builtin",
            "name": "finance_ma_spread",
            "params": {"fast": "ma_ratio_5", "slow": "ma_ratio_20"},
        },
        {"type": "builtin", "name": "finance_streak", "params": {}},
        {
            "type": "builtin",
            "name": "finance_range_position",
            "params": {"window": 20, "output": "range_position_20d"},
        },
        {
            "type": "builtin",
            "name": "finance_volume_ratio",
            "params": {
                "column": "volume_source_units",
                "window": 5,
                "output": "volume_ratio_5d",
            },
        },
        {
            "type": "builtin",
            "name": "finance_volume_ratio",
            "params": {
                "column": "volume_source_units",
                "window": 20,
                "output": "volume_ratio_20d",
            },
        },
        {
            "type": "builtin",
            "name": "finance_turnover_ratio",
            "params": {"column": "turnover_cny"},
        },
        {
            "type": "builtin",
            "name": "finance_trade_size_zscore",
            "params": {
                "turnover": "turnover_cny",
                "volume": "volume_source_units",
                "window": 60,
            },
        },
        {
            "type": "builtin",
            "name": "finance_vwap_ratio",
            "params": {
                "turnover": "turnover_cny",
                "volume": "volume_source_units",
            },
        },
        {
            "type": "builtin",
            "name": "finance_volume_zscore",
            "params": {"column": "volume_source_units"},
        },
        {
            "type": "builtin",
            "name": "finance_drawdown",
            "params": {"output": "drawdown_20d"},
        },
        {
            "type": "builtin",
            "name": "finance_amihud",
            "params": {"column": "close_return_1d", "turnover": "turnover_cny"},
        },
    ]
    if sentiment:
        steps.extend(
            [
                {
                    "type": "builtin",
                    "name": "finance_news_score_zscore",
                    "params": {"column": "news_score_mean"},
                },
                {
                    "type": "builtin",
                    "name": "finance_news_count_log",
                    "params": {"column": "news_count"},
                },
                {
                    "type": "builtin",
                    "name": "date_lag",
                    "params": {"columns": ["news_score_z"], "lags": [1, 5]},
                },
            ]
        )
    steps.extend(
        [
            {
                "type": "builtin",
                "name": "dropna",
                "params": {"subset": list(features)},
            },
            {
                "type": "builtin",
                "name": "drop",
                "params": {
                    "columns": list(FINANCE_DAILY_RAW_COLUMNS)
                    + list(FINANCE_DAILY_AUX_COLUMNS),
                    "ignore_missing": True,
                },
            },
            {"type": "builtin", "name": "mark_ignored", "params": {"columns": ["date"]}},
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "time",
                        "column": "date",
                        "train": 0.7,
                        "verify": 0.15,
                        "test": 0.15,
                    }
                },
            },
            {
                "type": "builtin",
                "name": "clip_outliers",
                "fit_on": "train",
                "params": {
                    "columns": list(features),
                    "method": "winsorize",
                    "limits": 0.01,
                },
            },
            {
                "type": "builtin",
                "name": "scale",
                "fit_on": "train",
                "params": {
                    "columns": list(features),
                    "method": "robust",
                    "strategies": {"vwap_ratio": "rank_gauss"},
                },
            },
        ]
    )
    return steps


#: Ready-made chains.  A step may still need a column list; the console marks
#: those steps and opens the editor, rather than inventing column names.
RECIPES: tuple[dict[str, Any], ...] = (
    {
        "name": "clean",
        "title": "基础清洗",
        "summary": "去重、删除缺失行、填充缺失值，任何数据集都可以先跑一遍",
        "steps": [
            {"type": "builtin", "name": "dedupe", "params": {}},
            {"type": "builtin", "name": "dropna", "params": {}},
            {"type": "builtin", "name": "fill_missing", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "numeric",
        "title": "数值建模",
        "summary": "按训练集统计量截断异常值并标准化，需要选择数值列",
        "steps": [
            {"type": "builtin", "name": "clip_outliers", "params": {}},
            {"type": "builtin", "name": "scale", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "category",
        "title": "类别编码",
        "summary": "把类别列编码为模型可用的数值，需要选择类别列",
        "steps": [
            {"type": "builtin", "name": "encode", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "timeseries",
        "title": "时间序列特征",
        "summary": "日历部件、周期编码与滞后特征，适合按时间排序的数据",
        "steps": [
            {"type": "builtin", "name": "date_calendar", "params": {}},
            {"type": "builtin", "name": "date_cyclic", "params": {}},
            {"type": "builtin", "name": "date_lag", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "missing",
        "title": "缺失值处理",
        "summary": "先标记缺失位置，再按训练集统计量填充，全部有列的步骤会自动识别有缺口的列",
        "steps": [
            {"type": "builtin", "name": "missing_indicator", "params": {}},
            {"type": "builtin", "name": "fill_missing", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "selection",
        "title": "特征选择",
        "summary": "先按方差去掉常量列，再按相关性去掉冗余列",
        "steps": [
            {"type": "builtin", "name": "select_variance", "params": {}},
            {"type": "builtin", "name": "select_correlation", "params": {}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "balance",
        "title": "类别平衡",
        "summary": "只对训练集做 SMOTE，验证/测试保持原样",
        "steps": [
            {"type": "builtin", "name": "balance", "params": {"method": "smote"}},
            dict(DEFAULT_SPLIT),
        ],
    },
    {
        "name": "random_holdout",
        "title": "保留测试集的随机重排",
        "summary": "按固定种子重排 train/valid 两段，test 保持原样，再按 split 列切分",
        "steps": [
            {
                "type": "builtin",
                "name": "split_random_holdout",
                "params": {
                    "column": "split",
                    "train_value": "train",
                    "verify_value": "valid",
                    "test_value": "test",
                    "seed": 0,
                },
            },
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "column",
                        "column": "split",
                        "assign": {"train": "train", "valid": "verify", "test": "test"},
                    },
                    "test": True,
                },
            },
        ],
    },
    {
        "name": "finance_daily",
        "title": "金融日线特征",
        "summary": (
            "按日期排序、前向补齐并清洗量价后，生成价格行为（含实体比例）、1/5/20 日收益、"
            "5/20 日波动与量比、N 日区间位置、连续涨跌、回撤等跨天特征；用成交规模对数 Z 分数"
            "替代随指数水平漂移的原始均值，并对 VWAP 偏离做训练集分位映射；删除原始量价与 split 列，"
            "把 date 保留为 ignored，按时间切分，并在训练集上拟合缩尾与缩放"
        ),
        "steps": _finance_daily_steps(FINANCE_DAILY_FEATURES, sentiment=False),
    },
    {
        "name": "finance_daily_news",
        "title": "金融日线特征（含新闻）",
        "summary": (
            "在 finance_daily 基础上加入新闻情绪 Z 分数、新闻数量对数与 1/5 日滞后；"
            "需要源数据提供 news_count 与 news_score_mean 列"
        ),
        "steps": _finance_daily_steps(FINANCE_DAILY_WITH_NEWS_FEATURES, sentiment=True),
    },
)

PYTHON_CONTRACT = {
    "language": "python",
    "entry": "run(ctx, df) -> DataFrame",
    "frame": "pandas.DataFrame; the column mapping fixes each column's kind",
    "context": {
        "params": "the step's params table",
        "state": "a table persisted between fit and transform, and into the hand-off meta",
        "split": "train / verify / test",
        "label": "the label column, when the pipeline has one",
        "seed": "the pipeline seed",
        "columns": "the column mapping as plain tables",
        "log": "ctx.log(message) writes to the job log and the event stream",
        "param": "ctx.param(name, default) reads a parameter",
        "require": "ctx.require(name) fails when a parameter is missing",
        "random": "ctx.random() returns a deterministic float in [0, 1)",
        "hash": "ctx.hash(text) returns the FNV-1a 64 digest as hexadecimal",
    },
    "state": "ctx.state is a JSON document that travels into the hand-off mapping",
    "restrictions": [
        "no imports; pandas and numpy are injected as pd and np",
        "no network, subprocesses or dynamic libraries",
        "reads are limited to the job directory and the Python installation",
    ],
}


def step_catalog(
    columns: Optional[list[dict[str, Any]]] = None,
    pipeline: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    categories = [
        {"key": key, "label": label, "summary": summary}
        for key, label, summary in pandas_ops.CATEGORIES
    ]
    categories.append(
        {
            "key": "finance",
            "label": "金融特征",
            "summary": "K 线形态、收益趋势、波动反转、量能与新闻情绪的派生特征",
            "subcategories": [dict(item) for item in FINANCE_SUBCATEGORIES],
        }
    )
    categories.append(
        {"key": "split", "label": "切分", "summary": "把一份数据输出为训练/验证（可选测试）文件"}
    )
    document: dict[str, Any] = {
        "version": 3,
        "categories": categories,
        "steps": [step.describe() for step in BUILTIN_STEPS.values()] + [dict(SPLIT_FLOW)],
        "pandas": pandas_ops.operation_catalog(),
        "recipes": [dict(recipe) for recipe in RECIPES],
        "python": {
            "contract": PYTHON_CONTRACT,
            "steps": list(STEP_LANGUAGE_STEPS),
            "runtime": "fakedream/preprocess/pyscript.py",
            "builtin": "fakedream/preprocess/steps.py",
        },
        "window": {
            "summary": (
                "the built-in window flow takes n and uses the pipeline label, turns every "
                "n consecutive rows into one row of <column>_i features and keeps the label "
                "column plain; it must run before the split flow"
            ),
            "flow": {"name": "window", "params": {"n": "integer"}},
        },
        "split": dict(SPLIT_FLOW),
    }
    if columns:
        document["columns"] = columns
    if pipeline:
        document["pipeline"] = pipeline
    return document


def step_names() -> list[str]:
    return sorted(BUILTIN_STEPS)

