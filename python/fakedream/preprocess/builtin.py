"""Built-in preprocessing steps: metadata plus the Python dispatch.

Every step is described by a :class:`~fakedream.spec.ParamSpec` list so the
catalogue endpoint, request validation and the training pipeline read one
description.  The semantics live in :mod:`fakedream.preprocess.steps`; this
module adds the catalogue entry and the small context object the pipeline fills
in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from ..data.table import Table
from ..data.columns import ColumnSpec
from ..errors import invalid
from ..spec import ParamSpec
from . import datefeatures
from . import fdtab
from . import steps as step_rules

MAX_ENCODED_CATEGORIES = 200


@dataclass
class StepContext:
    job_id: str
    params: dict[str, Any]
    seed: int
    label: Optional[str]
    columns: list[ColumnSpec]
    workspace: Any = None
    tmp_dir: Optional[Path] = None
    timeout_seconds: int = 60
    logger: Optional[Callable[[str], None]] = None
    script_dir: Optional[Path] = None
    split: str = ""

    def log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)


@dataclass
class StepOutcome:
    table: Table
    notes: list[str] = field(default_factory=list)
    updates: dict[str, dict[str, Any]] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)


def table_from_frame(
    frame: pd.DataFrame,
    kinds: dict[str, str],
    *,
    raw: Optional[list[list[Optional[str]]]] = None,
) -> Table:
    return fdtab.table_from_frame(frame, kinds, raw=raw)


def _guess_label(table: Table) -> Optional[str]:
    for name in table.names:
        if name.lower() in ("label", "target", "y", "class"):
            return name
    return None


class Step:
    """Metadata for one built-in step."""

    name: str = ""
    category: str = "columns"
    subcategory: str = ""
    title: str = ""
    summary: str = ""
    pandas: str = ""
    example: str = ""
    params: tuple[ParamSpec, ...] = ()
    fittable: bool = False

    def fit(self, ctx: StepContext, table: Table) -> dict[str, Any]:
        return {}

    def transform(self, ctx: StepContext, table: Table, state: dict[str, Any]) -> StepOutcome:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        document = {
            "type": "builtin",
            "name": self.name,
            "category": self.category,
            "title": self.title or self.name,
            "summary": self.summary,
            "pandas": self.pandas,
            "example": self.example,
            "fittable": self.fittable,
            "params": [spec.to_json() for spec in self.params],
        }
        if self.subcategory:
            document["subcategory"] = self.subcategory
        return document


class BuiltinStep(Step):
    """A step whose algorithm is the shared Python rule set."""

    def __init__(
        self,
        name: str,
        summary: str,
        params: tuple[ParamSpec, ...],
        fittable: bool,
        *,
        category: str = "columns",
        subcategory: str = "",
        title: str = "",
        pandas: str = "",
        example: str = "",
    ) -> None:
        self.name = name
        self.summary = summary
        self.params = params
        self.fittable = fittable
        self.category = category
        self.subcategory = subcategory
        self.title = title or name
        self.pandas = pandas
        self.example = example

    def fit(self, ctx: StepContext, table: Table) -> dict[str, Any]:
        roles = {column.name: column.role for column in ctx.columns}
        return step_rules.fit_step(
            self.name,
            table,
            dict(ctx.params),
            label=ctx.label,
            split=ctx.split or "train",
            roles=roles,
            seed=ctx.seed,
        )

    def transform(self, ctx: StepContext, table: Table, state: dict[str, Any]) -> StepOutcome:
        roles = {column.name: column.role for column in ctx.columns}
        produced, meta = step_rules.apply_step(
            self.name,
            table,
            dict(ctx.params),
            state,
            split=ctx.split,
            label=ctx.label,
            roles=roles,
            seed=ctx.seed,
        )
        return StepOutcome(
            produced,
            notes=list(meta.get("notes") or []),
            updates=dict(meta.get("updates") or {}),
            removed=list(meta.get("removed") or []),
            state=state,
        )


_SPECS: tuple[tuple[str, str, bool, tuple[ParamSpec, ...]], ...] = (
    (
        "select",
        "keep only the listed columns, in the given order",
        False,
        (ParamSpec("columns", "string-list", required=True, description="columns to keep"),),
    ),
    (
        "drop",
        "remove columns from the table",
        False,
        (
            ParamSpec("columns", "string-list", required=True, description="columns to drop"),
            ParamSpec(
                "ignore_missing",
                "boolean",
                default=False,
                description="skip requested columns that are not present",
            ),
        ),
    ),
    (
        "mark_ignored",
        "keep columns in the table but exclude them from model features",
        False,
        (
            ParamSpec(
                "columns",
                "string-list",
                required=True,
                description="columns kept for display or retraining, never features",
            ),
        ),
    ),
    (
        "rename",
        "rename columns with a {old: new} mapping",
        False,
        (ParamSpec("mapping", "json", required=True, description="object of old name to new name"),),
    ),
    (
        "cast",
        "force the kind of one or more columns",
        False,
        (ParamSpec("mapping", "json", required=True, description="object of column to kind"),),
    ),
    (
        "sort",
        "order rows by one or more columns",
        False,
        (
            ParamSpec("by", "string-list", required=True, description="sort keys"),
            ParamSpec("descending", "boolean", default=False, description="reverse the order"),
        ),
    ),
    (
        "split_random_holdout",
        "reshuffle the train and verify rows with a seed while keeping the test rows untouched",
        False,
        (
            ParamSpec("column", "string", default="split", description="split assignment column"),
            ParamSpec("train_value", "string", default="train", description="value marking training rows"),
            ParamSpec("verify_value", "string", default="valid", description="value marking validation rows"),
            ParamSpec("test_value", "string", default="test", description="value marking test rows"),
            ParamSpec("seed", "integer", default=0, minimum=0, description="shuffle seed"),
        ),
    ),
    (
        "filter",
        "keep rows matching an expression, e.g. close > 0 and volume > 100",
        False,
        (
            ParamSpec(
                "expression",
                "string",
                required=True,
                description="expression evaluated against the table",
            ),
        ),
    ),
    (
        "dedupe",
        "drop duplicate rows, keeping the first or the last occurrence",
        False,
        (
            ParamSpec("subset", "string-list", description="columns that identify a duplicate"),
            ParamSpec(
                "keep",
                "string",
                default="first",
                choices=("first", "last"),
                description="which occurrence to keep",
            ),
        ),
    ),
    (
        "dropna",
        "drop rows that contain missing values",
        False,
        (
            ParamSpec("subset", "string-list", description="only look at these columns"),
            ParamSpec(
                "how",
                "string",
                default="any",
                choices=("any", "all"),
                description="drop when any or all of the values are missing",
            ),
        ),
    ),
    (
        "group",
        "keep the first or last N rows of every group, dropping groups that are shorter",
        False,
        (
            ParamSpec("by", "string-list", required=True, description="grouping keys"),
            ParamSpec("size", "integer", required=True, minimum=1, description="rows per group"),
            ParamSpec("tail", "boolean", default=True, description="keep the tail instead of the head"),
        ),
    ),
    (
        "window",
        "combine every n consecutive rows into one row of <column>_i features",
        False,
        (
            ParamSpec("n", "integer", required=True, minimum=1, description="window size"),
        ),
    ),
    (
        "fill_missing",
        "fill missing values with a statistic learned on the training split",
        True,
        (
            ParamSpec("columns", "string-list", description="columns to fill; default: every column with gaps"),
            ParamSpec(
                "method",
                "string",
                default="mean",
                choices=("mean", "median", "mode", "constant", "ffill", "bfill", "zero"),
                description="how to fill",
            ),
            ParamSpec("value", "string", description="the constant used by method=constant"),
            ParamSpec(
                "strategies",
                "json",
                description="per-column method override, e.g. {'close': 'median'}",
            ),
            ParamSpec(
                "constants",
                "json",
                description="per-column constant used by method=constant",
            ),
        ),
    ),
    (
        "clip_outliers",
        "clip numeric columns to bounds learned on the training split",
        True,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec(
                "method",
                "string",
                default="iqr",
                choices=("iqr", "zscore", "quantile", "winsorize"),
                description="how the bounds are derived",
            ),
            ParamSpec("factor", "number", default=1.5, minimum=0.0, description="IQR factor or z limit"),
            ParamSpec("lower", "number", default=0.01, minimum=0.0, maximum=1.0, description="quantile lower bound"),
            ParamSpec("upper", "number", default=0.99, minimum=0.0, maximum=1.0, description="quantile upper bound"),
            ParamSpec("limits", "number", default=0.05, minimum=0.0, maximum=0.49, description="winsorize tail fraction"),
        ),
    ),
    (
        "scale",
        "standardise or rescale numeric columns with statistics learned on the training split",
        True,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec(
                "method",
                "string",
                default="standard",
                choices=("standard", "minmax", "robust", "log", "power", "rank_gauss"),
                description="scaling rule; rank_gauss maps training ranks to a normal distribution",
            ),
            ParamSpec(
                "power",
                "string",
                default="yeo-johnson",
                choices=("yeo-johnson", "box-cox"),
                description="power transform used by method=power",
            ),
            ParamSpec(
                "strategies",
                "json",
                description="per-column method override, e.g. {'close': 'robust'}",
            ),
        ),
    ),
    (
        "encode",
        "encode categorical columns (one-hot, ordinal or target mean)",
        True,
        (
            ParamSpec("columns", "string-list", required=True, description="categorical columns"),
            ParamSpec(
                "method",
                "string",
                default="ordinal",
                choices=("onehot", "ordinal", "target", "frequency", "hash"),
                description="encoding scheme",
            ),
            ParamSpec(
                "strategies",
                "json",
                description="per-column method override, e.g. {'symbol': 'onehot'}",
            ),
            ParamSpec(
                "max_categories",
                "integer",
                default=50,
                minimum=1,
                maximum=MAX_ENCODED_CATEGORIES,
                description="cap on distinct values per column",
            ),
            ParamSpec(
                "min_frequency",
                "integer",
                default=1,
                minimum=1,
                description="rare categories below this count fold into __other__ when handle_unknown=other",
            ),
            ParamSpec("smoothing", "number", default=10.0, minimum=0.0, description="target encoding smoothing"),
            ParamSpec(
                "cv_folds",
                "integer",
                default=5,
                minimum=0,
                maximum=20,
                description="out-of-fold target encoding on train; 0 disables it",
            ),
            ParamSpec(
                "handle_unknown",
                "string",
                default="unknown",
                choices=("error", "unknown", "ignore", "other"),
                description="what an unseen category does",
            ),
            ParamSpec("unknown_value", "number", default=-1.0, description="code used by handle_unknown=unknown"),
            ParamSpec(
                "hash_buckets",
                "integer",
                default=64,
                minimum=1,
                maximum=256,
                description="hash buckets used by method=hash",
            ),
            ParamSpec("drop_first", "boolean", default=False, description="drop the first one-hot column"),
        ),
    ),
    (
        "date_calendar",
        "expand datetime columns into calendar parts (year, month, dayofweek, ...)",
        False,
        (
            ParamSpec("columns", "string-list", description="datetime columns; default: all of them"),
            ParamSpec(
                "parts",
                "string-list",
                default=list(datefeatures.CALENDAR_PARTS),
                choices=datefeatures.CALENDAR_PARTS,
                aliases={"weekday": "dayofweek"},
                description="calendar parts to add",
            ),
        ),
    ),
    (
        "date_cyclic",
        "add sin/cos encodings so calendar boundaries wrap around",
        False,
        (
            ParamSpec("columns", "string-list", description="datetime columns; default: all of them"),
            ParamSpec(
                "periods",
                "string-list",
                default=["weekday", "month", "year"],
                description="named periods (weekday/day/month/year/hour) or numeric periods",
            ),
        ),
    ),
    (
        "date_fourier",
        "add Fourier harmonics for a seasonal period",
        False,
        (
            ParamSpec("columns", "string-list", description="datetime columns; default: all of them"),
            ParamSpec("period", "number", default=365.25, minimum=0.0, description="period in days"),
            ParamSpec("order", "integer", default=3, minimum=1, maximum=20, description="number of harmonics"),
        ),
    ),
    (
        "date_lag",
        "add lagged copies of numeric columns (rows are assumed equally spaced)",
        False,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("lags", "json", default=[1], description="list of positive row offsets"),
        ),
    ),
    (
        "date_rolling",
        "add rolling statistics over past rows only (no leakage)",
        False,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("windows", "json", default=[3], description="list of window sizes"),
            ParamSpec(
                "functions",
                "string-list",
                default=["mean"],
                choices=step_rules.ROLLING_FUNCTIONS,
                description="any of mean, std, min, max, sum",
            ),
        ),
    ),
    (
        "rolling_rank",
        "add a causal rolling percentile rank of numeric columns",
        False,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("window", "integer", required=True, minimum=1, description="trailing window size"),
            ParamSpec(
                "min_periods",
                "integer",
                default=1,
                minimum=1,
                description="non-missing observations a window needs; never larger than window",
            ),
            ParamSpec(
                "include_current",
                "boolean",
                default=True,
                description="rank the current value with its window; false ranks the previous value",
            ),
            ParamSpec(
                "suffix",
                "string",
                description="suffix appended to each column; default: _rank<window>",
            ),
        ),
    ),
    (
        "date_diff",
        "add day ordinals, spacing between rows and distance to month boundaries",
        False,
        (ParamSpec("columns", "string-list", description="datetime columns; default: all of them"),),
    ),
    (
        "date_holiday",
        "add public-holiday and working-day flags",
        False,
        (
            ParamSpec("columns", "string-list", description="datetime columns; default: all of them"),
            ParamSpec("country", "string", default="CN", description="ISO country code for the holiday calendar"),
        ),
    ),
    (
        "missing_indicator",
        "add a 0/1 column that marks where a value was missing",
        False,
        (
            ParamSpec(
                "columns",
                "string-list",
                description="columns to flag; default: every column with gaps",
            ),
        ),
    ),
    (
        "model_impute",
        "fill numeric gaps from a linear model learned on the training split",
        True,
        (
            ParamSpec(
                "columns",
                "string-list",
                description="numeric columns to fill; default: every numeric column with gaps",
            ),
        ),
    ),
    (
        "bin_numeric",
        "discretise numeric columns into quantile or uniform bins",
        True,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec(
                "method",
                "string",
                default="quantile",
                choices=("quantile", "uniform"),
                description="how the bin edges are chosen",
            ),
            ParamSpec("bins", "integer", default=5, minimum=1, maximum=100, description="number of bins"),
        ),
    ),
    (
        "interaction",
        "add pairwise or three-way products of numeric columns",
        False,
        (
            ParamSpec("columns", "string-list", required=True, description="numeric columns"),
            ParamSpec("degree", "integer", default=2, minimum=2, maximum=3, description="product degree"),
            ParamSpec(
                "include_squares",
                "boolean",
                default=True,
                description="also add a column squared (or cubed)",
            ),
        ),
    ),
    (
        "text_encode",
        "turn a text column into count, TF-IDF or hashed numeric features",
        True,
        (
            ParamSpec("columns", "string-list", required=True, description="text columns"),
            ParamSpec(
                "method",
                "string",
                default="tfidf",
                choices=("count", "tfidf", "hash"),
                description="bag-of-words scheme",
            ),
            ParamSpec("max_features", "integer", default=64, minimum=1, maximum=256, description="vocabulary cap"),
            ParamSpec(
                "n_features",
                "integer",
                default=64,
                minimum=1,
                maximum=256,
                description="hash buckets used by method=hash",
            ),
            ParamSpec("lowercase", "boolean", default=True, description="lowercase before tokenising"),
        ),
    ),
    (
        "select_variance",
        "drop numeric columns whose variance is at or below a threshold",
        True,
        (
            ParamSpec("columns", "string-list", description="candidates; default: numeric features"),
            ParamSpec("threshold", "number", default=0.0, minimum=0.0, description="minimum variance"),
        ),
    ),
    (
        "select_correlation",
        "drop columns that are too correlated with an earlier kept column",
        True,
        (
            ParamSpec("columns", "string-list", description="candidates; default: numeric features"),
            ParamSpec(
                "threshold",
                "number",
                default=0.95,
                minimum=0.0,
                maximum=1.0,
                description="absolute correlation that makes a column redundant",
            ),
        ),
    ),
    (
        "select_model",
        "keep the strongest numeric columns according to a linear model",
        True,
        (
            ParamSpec("columns", "string-list", description="candidates; default: numeric features"),
            ParamSpec("top_k", "integer", default=5, minimum=1, description="how many columns to keep"),
        ),
    ),
    (
        "balance",
        "over-sample, under-sample or SMOTE the training split only",
        False,
        (
            ParamSpec(
                "method",
                "string",
                default="over",
                choices=("over", "under", "smote"),
                description="sampling scheme",
            ),
            ParamSpec(
                "k_neighbors",
                "integer",
                default=5,
                minimum=1,
                description="neighbours used by method=smote",
            ),
        ),
    ),
    (
        "sample_weight",
        "add a numeric weight column for the training loss",
        True,
        (
            ParamSpec("column", "string", default="sample_weight", description="name of the weight column"),
            ParamSpec(
                "method",
                "string",
                default="balanced",
                choices=("balanced", "inverse"),
                description="how the class weights are derived",
            ),
        ),
    ),
    (
        "finance_clean_prices",
        "coerce OHLC to numbers, repair impossible high/low values, and drop invalid rows",
        False,
        (
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec(
                "repair",
                "boolean",
                default=True,
                description="expand high/low so they cover the open-close body",
            ),
            ParamSpec(
                "drop_invalid",
                "boolean",
                default=True,
                description="drop rows whose OHLC values are missing or non-positive",
            ),
        ),
    ),
    (
        "finance_upper_shadow",
        "add the upper-wick ratio (high - max(open, close)) / close",
        False,
        (
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: upper_shadow"),
        ),
    ),
    (
        "finance_lower_shadow",
        "add the lower-wick ratio (min(open, close) - low) / close",
        False,
        (
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: lower_shadow"),
        ),
    ),
    (
        "finance_close_position",
        "add the close position inside the daily high-low range",
        False,
        (
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: close_pos"),
        ),
    ),
    (
        "finance_intraday_return",
        "add the open-to-close return",
        False,
        (
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: intraday"),
        ),
    ),
    (
        "finance_gap",
        "add the overnight gap open/previous_close - 1",
        False,
        (
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: gap"),
        ),
    ),
    (
        "finance_range_pct",
        "add the daily range (high - low) / close",
        False,
        (
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: range_pct"),
        ),
    ),
    (
        "finance_body_ratio",
        "add the candle body ratio |close - open| / close",
        False,
        (
            ParamSpec("open", "string", default="open", description="open price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("output", "string", description="new column name; default: body_ratio"),
        ),
    ),
    (
        "finance_return",
        "add a simple or log return over the requested lag",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("lag", "integer", default=1, minimum=1, description="row offset"),
            ParamSpec(
                "method",
                "string",
                default="simple",
                choices=("simple", "log"),
                description="return formula",
            ),
            ParamSpec("output", "string", description="new column name; default: return_<lag>d"),
        ),
    ),
    (
        "finance_multi_return",
        "add returns over several row lags at once, e.g. 1, 5 and 20 days",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec(
                "lags",
                "json",
                default=[1, 5, 20],
                description="row offsets; one column is written per lag",
            ),
            ParamSpec(
                "method",
                "string",
                default="simple",
                choices=("simple", "log"),
                description="return formula",
            ),
            ParamSpec(
                "prefix",
                "string",
                default="return",
                description="output prefix; columns are <prefix>_<lag>d",
            ),
        ),
    ),
    (
        "finance_ma_ratio",
        "add the relative distance from the rolling moving average",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: ma_ratio"),
        ),
    ),
    (
        "finance_bollinger_position",
        "add the price position in rolling standard deviations",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: bb_position"),
        ),
    ),
    (
        "finance_atr",
        "add average true range divided by close (ATR percentage)",
        False,
        (
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("window", "integer", default=14, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: atr_pct"),
        ),
    ),
    (
        "finance_rsi",
        "add the relative strength index from close-to-close changes",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("window", "integer", default=14, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: rsi"),
        ),
    ),
    (
        "finance_macd",
        "add the MACD histogram divided by close",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("fast", "integer", default=12, minimum=1, description="fast EMA span"),
            ParamSpec("slow", "integer", default=26, minimum=1, description="slow EMA span"),
            ParamSpec("signal", "integer", default=9, minimum=1, description="signal EMA span"),
            ParamSpec("output", "string", description="new column name; default: macd_hist"),
        ),
    ),
    (
        "finance_return_zscore",
        "add a rolling z-score of a return column",
        False,
        (
            ParamSpec("column", "string", required=True, description="return column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: return_zscore"),
        ),
    ),
    (
        "finance_volatility",
        "add rolling volatility (standard deviation) of a return column",
        False,
        (
            ParamSpec("column", "string", required=True, description="return column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: volatility"),
        ),
    ),
    (
        "finance_ma_spread",
        "add the spread between a fast and a slow moving-average column",
        False,
        (
            ParamSpec("fast", "string", required=True, description="fast moving-average column"),
            ParamSpec("slow", "string", required=True, description="slow moving-average column"),
            ParamSpec("output", "string", description="new column name; default: ma_spread"),
        ),
    ),
    (
        "finance_volume_ratio",
        "add the current volume divided by its rolling mean",
        False,
        (
            ParamSpec("column", "string", required=True, description="volume column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: volume_ratio"),
        ),
    ),
    (
        "finance_turnover_ratio",
        "add the current turnover divided by its rolling mean",
        False,
        (
            ParamSpec("column", "string", required=True, description="turnover column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: turnover_ratio"),
        ),
    ),
    (
        "finance_avg_trade_size",
        "add turnover divided by volume",
        False,
        (
            ParamSpec("turnover", "string", required=True, description="turnover column"),
            ParamSpec("volume", "string", required=True, description="volume column"),
            ParamSpec("output", "string", description="new column name; default: avg_trade_size"),
        ),
    ),
    (
        "finance_news_score_zscore",
        "add a rolling z-score of a news-sentiment column",
        False,
        (
            ParamSpec("column", "string", required=True, description="news sentiment column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: news_score_z"),
        ),
    ),
    (
        "finance_news_count_log",
        "add log1p of a news-count column",
        False,
        (
            ParamSpec("column", "string", required=True, description="news count column"),
            ParamSpec("output", "string", description="new column name; default: news_count_log"),
        ),
    ),
    (
        "finance_vwap_ratio",
        "add close divided by the rolling VWAP (turnover / volume) minus one",
        False,
        (
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("turnover", "string", required=True, description="turnover column"),
            ParamSpec("volume", "string", required=True, description="volume column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: vwap_ratio"),
        ),
    ),
    (
        "finance_volume_zscore",
        "add a rolling z-score of a volume column",
        False,
        (
            ParamSpec("column", "string", required=True, description="volume column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: volume_z"),
        ),
    ),
    (
        "finance_trade_size_zscore",
        "add a rolling z-score of log(turnover / volume), removing the drifting price level",
        False,
        (
            ParamSpec("turnover", "string", required=True, description="turnover column"),
            ParamSpec("volume", "string", required=True, description="volume column"),
            ParamSpec("window", "integer", default=60, minimum=1, description="rolling window"),
            ParamSpec(
                "log",
                "boolean",
                default=True,
                description="z-score log(turnover / volume) instead of the raw ratio",
            ),
            ParamSpec("output", "string", description="new column name; default: trade_size_z"),
        ),
    ),
    (
        "finance_drawdown",
        "add the drawdown from the rolling maximum of a price column",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec("output", "string", description="new column name; default: drawdown"),
        ),
    ),
    (
        "finance_range_position",
        "add where close sits inside the rolling high-low range",
        False,
        (
            ParamSpec("high", "string", default="high", description="high price column"),
            ParamSpec("low", "string", default="low", description="low price column"),
            ParamSpec("close", "string", default="close", description="close price column"),
            ParamSpec("window", "integer", default=20, minimum=1, description="rolling window"),
            ParamSpec(
                "output", "string", description="new column name; default: range_position"
            ),
        ),
    ),
    (
        "finance_streak",
        "add the signed number of consecutive up or down days",
        False,
        (
            ParamSpec("column", "string", default="close", description="price column"),
            ParamSpec("output", "string", description="new column name; default: streak"),
        ),
    ),
    (
        "finance_amihud",
        "add the Amihud illiquidity ratio |return| / turnover",
        False,
        (
            ParamSpec("column", "string", default="return_1d", description="return column"),
            ParamSpec("turnover", "string", required=True, description="turnover column"),
            ParamSpec(
                "scale",
                "number",
                default=1e8,
                minimum=0.0,
                description="multiplier that keeps the ratio in a human range",
            ),
            ParamSpec("output", "string", description="new column name; default: amihud"),
        ),
    ),
    (
        "merge_aux",
        "join an auxiliary CSV from data/ and derive its features before the join",
        False,
        (
            ParamSpec(
                "source",
                "string",
                required=True,
                description="auxiliary dataset in data/ (for example news.csv or macro.csv)",
            ),
            ParamSpec("on", "string", default="date", description="join key present in both tables"),
            ParamSpec(
                "how",
                "string",
                default="left",
                choices=("left", "asof"),
                description="exact left join or time-ordered as-of join",
            ),
            ParamSpec(
                "direction",
                "string",
                default="backward",
                choices=("backward", "forward", "nearest"),
                description="as-of direction; backward keeps only information already known",
            ),
            ParamSpec(
                "columns",
                "string-list",
                description="auxiliary columns to attach; default: every column except the key",
            ),
            ParamSpec(
                "drop",
                "string-list",
                description="auxiliary columns to remove before the join",
            ),
            ParamSpec(
                "fill",
                "string",
                default="none",
                choices=("none", "ffill"),
                description="forward-fill sparse auxiliary values before the join",
            ),
            ParamSpec(
                "shift",
                "integer",
                default=0,
                minimum=0,
                description="shift the attached columns by this many rows after the join",
            ),
            ParamSpec(
                "features",
                "json",
                description=(
                    "features derived on the auxiliary table at its native frequency: "
                    "rolling_z, moving_mean, change or combine"
                ),
            ),
        ),
    ),
)

_PRESENTATION: dict[str, tuple[str, str, str, str]] = {
    "merge_aux": ("rows", "合并外部数据", "df.merge(aux, on=on)", "source='news.csv', how='left'"),
    "select": ("columns", "选择列", "df[columns]", "df[['date', 'close']]"),
    "drop": ("columns", "删除列", "df.drop(columns=columns)", "df.drop(columns=['raw_text'])"),
    "mark_ignored": ("columns", "标记为忽略", "role='ignored'", "columns=['date', 'symbol']"),
    "rename": ("columns", "重命名列", "df.rename(columns=mapping)", "{'close': 'price'}"),
    "cast": ("columns", "转换列类型", "df.astype(mapping)", "{'close': 'numeric'}"),
    "sort": ("rows", "排序", "df.sort_values(by=by)", "by=['date', 'symbol']"),
    "split_random_holdout": (
        "rows",
        "随机重排训练/验证",
        "df.loc[pool].sample(frac=1, random_state=seed)",
        "column='split', seed=20261031",
    ),
    "filter": ("rows", "条件筛选", "df[mask(expression)]", "close > 0 and volume > 100"),
    "dedupe": ("rows", "去除重复行", "df.drop_duplicates(subset=subset)", "subset=['date', 'symbol']"),
    "dropna": ("rows", "删除缺失行", "df.dropna(subset=subset)", "subset=['close']"),
    "group": ("rows", "每组取样", "df.groupby(by).head(size)", "by=['symbol'], size=3"),
    "window": ("window", "滑动窗口", "pd.concat([df[c].shift(i) ...])", "n=3, tag='next_day_up'"),
    "fill_missing": ("missing", "填充缺失值", "df[columns].fillna(statistic)", "columns=['volume'], method='median'"),
    "missing_indicator": ("missing", "缺失指示列", "df[column].isna().astype(float)", "columns=['volume']"),
    "model_impute": ("missing", "模型填充", "LinearRegression -> df[column].fillna(prediction)", "columns=['volume']"),
    "clip_outliers": ("numeric", "截断异常值", "df[columns].clip(lower, upper)", "columns=['close'], method='iqr'"),
    "scale": ("numeric", "数值变换", "(df[columns] - center) / scale", "columns=['close'], method='standard'"),
    "bin_numeric": ("numeric", "分箱", "pd.cut(df[column], bins=edges, labels=False)", "columns=['close'], bins=5"),
    "interaction": ("numeric", "交互特征", "df['a_x_b'] = df['a'] * df['b']", "columns=['close', 'volume'], degree=2"),
    "encode": ("encode", "类别编码", "pd.get_dummies(df, columns=columns)", "columns=['symbol'], method='onehot'"),
    "text_encode": ("text", "文本特征", "TfidfVectorizer / HashingVectorizer", "columns=['title'], method='tfidf', max_features=32"),
    "select_variance": ("select", "方差过滤", "df[columns].var() > threshold", "columns=['close', 'volume'], threshold=0.1"),
    "select_correlation": ("select", "相关性过滤", "df[columns].corr().abs() < threshold", "threshold=0.95"),
    "select_model": ("select", "模型选择", "LogisticRegression coefficients -> top_k", "top_k=5"),
    "balance": ("sample", "重采样", "resample only the train split", "method='smote'"),
    "sample_weight": ("sample", "样本权重", "df['sample_weight'] = class weight", "method='balanced'"),
    "date_calendar": ("datetime", "日历部件", "df[column].dt.year", "parts=['year', 'month', 'dayofweek']"),
    "date_cyclic": ("datetime", "周期编码", "np.sin(2*pi*t / period)", "periods=['month', 'weekday']"),
    "date_fourier": ("datetime", "傅里叶项", "np.sin(2*pi*k*t / period)", "period=365.25, order=3"),
    "date_lag": ("window", "滞后特征", "df[column].shift(lag)", "columns=['close'], lags=[1, 5]"),
    "date_rolling": ("window", "滚动特征", "df[column].shift(1).rolling(window)", "columns=['close'], windows=[5]"),
    "rolling_rank": (
        "window",
        "滚动排名",
        "df[c].shift(0).rolling(window, min_periods=mp).rank(pct=True)",
        "columns=['ret1'], window=250, min_periods=62, suffix='_rank250'",
    ),
    "date_diff": ("datetime", "日期差分", "df[column].diff().dt.days", "columns=['date']"),
    "date_holiday": ("datetime", "节假日标记", "df[column].dt.date in holidays", "country='CN'"),
    "finance_clean_prices": (
        "finance",
        "清洗量价",
        "coerce OHLC; high=max(high, open, close); low=min(low, open, close)",
        "repair=true, drop_invalid=true",
    ),
    "finance_upper_shadow": (
        "finance",
        "上影线比例",
        "(df['high'] - df[['open', 'close']].max(axis=1)) / df['close']",
        "high='high', open='open', close='close'",
    ),
    "finance_lower_shadow": (
        "finance",
        "下影线比例",
        "(df[['open', 'close']].min(axis=1) - df['low']) / df['close']",
        "low='low', open='open', close='close'",
    ),
    "finance_close_position": (
        "finance",
        "收盘区间位置",
        "(df['close'] - df['low']) / (df['high'] - df['low'])",
        "high='high', low='low', close='close'",
    ),
    "finance_intraday_return": (
        "finance",
        "日内收益",
        "df['close'] / df['open'] - 1",
        "open='open', close='close'",
    ),
    "finance_gap": (
        "finance",
        "隔夜跳空",
        "df['open'] / df['close'].shift(1) - 1",
        "open='open', close='close'",
    ),
    "finance_range_pct": (
        "finance",
        "振幅比例",
        "(df['high'] - df['low']) / df['close']",
        "high='high', low='low', close='close'",
    ),
    "finance_body_ratio": (
        "finance",
        "实体比例",
        "abs(df['close'] - df['open']) / df['close']",
        "open='open', close='close'",
    ),
    "finance_return": (
        "finance",
        "收益率",
        "df[column] / df[column].shift(lag) - 1",
        "column='close', lag=1, method='simple'",
    ),
    "finance_multi_return": (
        "finance",
        "多周期收益",
        "for lag in lags: df[column] / df[column].shift(lag) - 1",
        "column='close', lags=[1,5,20], prefix='close_return'",
    ),
    "finance_ma_ratio": (
        "finance",
        "均线偏离",
        "df[column] / df[column].rolling(window).mean() - 1",
        "column='close', window=20",
    ),
    "finance_bollinger_position": (
        "finance",
        "布林带位置",
        "(df[column] - rolling_mean) / rolling_std",
        "column='close', window=20",
    ),
    "finance_atr": (
        "finance",
        "ATR 百分比",
        "rolling_mean(true_range) / df['close']",
        "high='high', low='low', close='close', window=14",
    ),
    "finance_rsi": (
        "finance",
        "RSI",
        "100 - 100 / (1 + avg_gain / avg_loss)",
        "column='close', window=14",
    ),
    "finance_macd": (
        "finance",
        "MACD 柱",
        "(ema_fast - ema_slow - signal) / df[column]",
        "column='close', fast=12, slow=26, signal=9",
    ),
    "finance_return_zscore": (
        "finance",
        "收益 Z 分数",
        "(return - rolling_mean) / rolling_std",
        "column='return_1d', window=20",
    ),
    "finance_volatility": (
        "finance",
        "滚动波动率",
        "return.rolling(window).std()",
        "column='return_1d', window=20",
    ),
    "finance_ma_spread": (
        "finance",
        "均线价差",
        "df['ma5_ratio'] - df['ma20_ratio']",
        "fast='ma5_ratio', slow='ma20_ratio'",
    ),
    "finance_volume_ratio": (
        "finance",
        "量比",
        "df['volume'] / volume.rolling(window).mean()",
        "column='volume_source_units', window=20",
    ),
    "finance_turnover_ratio": (
        "finance",
        "成交额比",
        "df['turnover'] / turnover.rolling(window).mean()",
        "column='turnover_cny', window=20",
    ),
    "finance_avg_trade_size": (
        "finance",
        "平均成交规模",
        "df['turnover'] / df['volume']",
        "turnover='turnover_cny', volume='volume_source_units'",
    ),
    "finance_news_score_zscore": (
        "finance",
        "新闻情绪 Z 分数",
        "(news_score - rolling_mean) / rolling_std",
        "column='news_score_mean', window=20",
    ),
    "finance_news_count_log": (
        "finance",
        "新闻数量对数",
        "np.log1p(df['news_count'])",
        "column='news_count'",
    ),
    "finance_vwap_ratio": (
        "finance",
        "VWAP 偏离",
        "df['close'] / rolling(sum(turnover)/sum(volume)) - 1",
        "turnover='turnover', volume='volume', window=20",
    ),
    "finance_volume_zscore": (
        "finance",
        "成交量 Z 分数",
        "(volume - rolling_mean) / rolling_std",
        "column='volume', window=20",
    ),
    "finance_trade_size_zscore": (
        "finance",
        "成交规模 Z 分数",
        "(log(turnover / volume) - rolling_mean) / rolling_std",
        "turnover='turnover_cny', volume='volume_source_units', window=60",
    ),
    "finance_drawdown": (
        "finance",
        "滚动回撤",
        "df['close'] / rolling_max(close) - 1",
        "column='close', window=20",
    ),
    "finance_range_position": (
        "finance",
        "N 日区间位置",
        "(close - rolling_min(low)) / (rolling_max(high) - rolling_min(low))",
        "high='high', low='low', close='close', window=20",
    ),
    "finance_streak": (
        "finance",
        "连续涨跌天数",
        "signed run length of daily close changes",
        "column='close'",
    ),
    "finance_amihud": (
        "finance",
        "Amihud 非流动性",
        "abs(return) / turnover * scale",
        "column='return_1d', turnover='turnover', scale=1e8",
    ),
}


FINANCE_SUBCATEGORIES: tuple[dict[str, str], ...] = (
    {"key": "price_action", "label": "价格行为", "summary": "量价清洗、K 线形态、影线、日内位置与跳空"},
    {"key": "trend", "label": "收益与趋势", "summary": "收益率、均线偏离、布林带、MACD 与滚动回撤"},
    {"key": "volatility", "label": "波动与反转", "summary": "波动率、ATR、RSI 与收益 Z 分数"},
    {"key": "volume", "label": "量能", "summary": "量比、成交额比、VWAP 偏离、量能 Z 分数与 Amihud 非流动性"},
    {"key": "sentiment", "label": "情绪", "summary": "新闻数量与情绪强度的归一化特征"},
)

_FINANCE_SUBCATEGORY: dict[str, str] = {
    "finance_clean_prices": "price_action",
    "finance_upper_shadow": "price_action",
    "finance_lower_shadow": "price_action",
    "finance_close_position": "price_action",
    "finance_intraday_return": "price_action",
    "finance_gap": "price_action",
    "finance_range_pct": "price_action",
    "finance_body_ratio": "price_action",
    "finance_return": "trend",
    "finance_multi_return": "trend",
    "finance_ma_ratio": "trend",
    "finance_bollinger_position": "trend",
    "finance_macd": "trend",
    "finance_volatility": "volatility",
    "finance_atr": "volatility",
    "finance_rsi": "volatility",
    "finance_return_zscore": "volatility",
    "finance_ma_spread": "trend",
    "finance_volume_ratio": "volume",
    "finance_turnover_ratio": "volume",
    "finance_avg_trade_size": "volume",
    "finance_news_score_zscore": "sentiment",
    "finance_news_count_log": "sentiment",
    "finance_vwap_ratio": "volume",
    "finance_volume_zscore": "volume",
    "finance_trade_size_zscore": "volume",
    "finance_drawdown": "trend",
    "finance_range_position": "trend",
    "finance_streak": "trend",
    "finance_amihud": "volume",
}


BUILTIN_STEPS: dict[str, Step] = {
    name: BuiltinStep(
        name,
        summary,
        params,
        fittable,
        category=_PRESENTATION[name][0],
        subcategory=_FINANCE_SUBCATEGORY.get(name, ""),
        title=_PRESENTATION[name][1],
        pandas=_PRESENTATION[name][2],
        example=_PRESENTATION[name][3],
    )
    for name, summary, fittable, params in _SPECS
}


def get_step(name: str) -> Step:
    step = BUILTIN_STEPS.get(name)
    if step is None:
        raise invalid(
            f"unknown preprocessing step '{name}'",
            "run preprocess with action=catalog for the list",
        )
    return step


def apply_step(name: str, table: Table, params: Optional[dict[str, Any]] = None) -> Table:
    produced, _ = step_rules.apply_step(name, table, params or {}, None)
    return produced
