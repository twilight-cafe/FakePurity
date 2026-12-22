"""Helpers for user-written preprocessing steps.

Import it inside a script as ``import fd_utils``::

    import fd_utils

    def run(ctx, df):
        df = fd_utils.calendar(df, "date")
        df = fd_utils.cyclic(df, "date", periods=["weekday", "month"])
        df["close_z"] = fd_utils.zscore(df["close"])
        ctx.state["mean_close"] = float(df["close"].mean())
        return df

Every helper returns a new DataFrame (or a new column) and never mutates its input.
The functions here are thin wrappers around the same code the built-in steps use, so
a script and a built-in step produce identical numbers.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from fakedream.preprocess import datefeatures

__all__ = [
    "to_datetime",
    "calendar",
    "cyclic",
    "fourier",
    "lag",
    "rolling",
    "holiday",
    "fill_missing",
    "scale",
    "one_hot",
    "ordinal_encode",
    "zscore",
    "minmax",
    "require_columns",
    "numeric",
    "summary",
]


def to_datetime(df: pd.DataFrame, column: str) -> pd.DataFrame:
    frame = df.copy()
    frame[column] = datefeatures.require_datetime(frame[column], column)
    return frame


def calendar(
    df: pd.DataFrame,
    column: str,
    parts: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    features = datefeatures.calendar(
        df, column, parts or datefeatures.CALENDAR_PARTS
    )
    return _attach(df, features)


def cyclic(
    df: pd.DataFrame,
    column: str,
    periods: Sequence[object] = ("weekday", "month", "year"),
) -> pd.DataFrame:
    features: dict[str, pd.Series] = {}
    for period in periods:
        if isinstance(period, str) and period in datefeatures.CYCLIC_PERIODS:
            features.update(
                datefeatures.cyclic(
                    df, column, datefeatures.CYCLIC_PERIODS[period], label=period
                )
            )
        else:
            features.update(
                datefeatures.cyclic(df, column, float(period), label=f"p{period}")
            )
    return _attach(df, features)


def fourier(
    df: pd.DataFrame,
    column: str,
    period: float = 365.25,
    order: int = 3,
) -> pd.DataFrame:
    return _attach(
        df, datefeatures.fourier(df, column, period=period * 86400.0, order=order)
    )


def lag(
    df: pd.DataFrame,
    columns: Sequence[str],
    lags: Sequence[int] = (1,),
) -> pd.DataFrame:
    features: dict[str, pd.Series] = {}
    for column in columns:
        features.update(datefeatures.lag(df, column, list(lags)))
    return _attach(df, features)


def rolling(
    df: pd.DataFrame,
    columns: Sequence[str],
    windows: Sequence[int] = (3,),
    functions: Sequence[str] = ("mean",),
) -> pd.DataFrame:
    features: dict[str, pd.Series] = {}
    for column in columns:
        features.update(
            datefeatures.rolling(df, column, list(windows), list(functions))
        )
    return _attach(df, features)


def holiday(df: pd.DataFrame, column: str, country: str = "CN") -> pd.DataFrame:
    return _attach(df, datefeatures.holiday_flags(df, column, country=country))


def fill_missing(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    method: str = "mean",
    value: object = None,
) -> pd.DataFrame:
    frame = df.copy()
    targets = list(columns) if columns else [
        name for name in frame.columns if frame[name].isna().any()
    ]
    for column in targets:
        series = frame[column]
        if method == "mean" and pd.api.types.is_numeric_dtype(series):
            frame[column] = series.fillna(series.mean())
        elif method == "median" and pd.api.types.is_numeric_dtype(series):
            frame[column] = series.fillna(series.median())
        elif method == "mode":
            modes = series.dropna().mode()
            frame[column] = series.fillna(modes.iloc[0] if len(modes) else value)
        elif method == "constant":
            frame[column] = series.fillna(value)
        elif method == "ffill":
            frame[column] = series.ffill()
        elif method == "bfill":
            frame[column] = series.bfill()
        elif method == "zero":
            frame[column] = series.fillna(0)
        else:
            raise ValueError(f"unknown fill method '{method}'")
    return frame


def scale(
    df: pd.DataFrame,
    columns: Sequence[str],
    method: str = "standard",
) -> pd.DataFrame:
    frame = df.copy()
    for column in columns:
        series = frame[column].astype("float64")
        if method == "standard":
            center, spread = series.mean(), series.std(ddof=0) or 1.0
        elif method == "minmax":
            center, spread = series.min(), (series.max() - series.min()) or 1.0
        elif method == "robust":
            center = series.median()
            spread = (series.quantile(0.75) - series.quantile(0.25)) or 1.0
        else:
            raise ValueError(f"unknown scale method '{method}'")
        frame[column] = (series - center) / spread
    return frame


def one_hot(
    df: pd.DataFrame,
    columns: Sequence[str],
    drop_first: bool = False,
) -> pd.DataFrame:
    frame = df.copy()
    for column in columns:
        values = frame[column].map(lambda value: "" if value is None else str(value))
        categories = sorted(values.unique())
        if drop_first:
            categories = categories[1:]
        for category in categories:
            frame[f"{column}_{category}"] = (values == category).astype("float64")
        frame = frame.drop(columns=[column])
    return frame


def ordinal_encode(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    frame = df.copy()
    for column in columns:
        values = frame[column].map(lambda value: "" if value is None else str(value))
        categories = sorted(values.unique())
        mapping = {category: index for index, category in enumerate(categories)}
        frame[column] = values.map(mapping).astype("float64")
    return frame


def zscore(series: pd.Series) -> pd.Series:
    spread = series.std(ddof=0) or 1.0
    return (series - series.mean()) / spread


def minmax(series: pd.Series) -> pd.Series:
    spread = (series.max() - series.min()) or 1.0
    return (series - series.min()) / spread


def require_columns(df: pd.DataFrame, names: Iterable[str]) -> None:
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(
            "missing columns: " + ", ".join(missing) + "; available: " + ", ".join(df.columns)
        )


def numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce").astype("float64")


def summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {name: str(dtype) for name, dtype in df.dtypes.items()},
        "missing": {name: int(df[name].isna().sum()) for name in df.columns},
    }


def _attach(df: pd.DataFrame, features: dict[str, pd.Series]) -> pd.DataFrame:
    frame = df.copy()
    for name, series in features.items():
        frame[name] = np.asarray(series)
    return frame
