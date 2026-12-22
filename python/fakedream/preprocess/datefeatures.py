"""Date feature engineering.

The built-ins follow what currently works best on tabular time series:

* **calendar decomposition** - year, quarter, month, week, weekday, day of year and
  month/quarter boundaries; cheap, interpretable and tree-friendly;
* **cyclical encoding** - ``sin``/``cos`` pairs so 31 December and 1 January sit next
  to each other instead of at opposite ends of a ramp;
* **Fourier terms** - several harmonics per period, which is the standard way to let a
  linear or neural model represent a smooth seasonal shape;
* **calendar-aligned differences and lags** - trend, spacing, distance to boundaries;
* **holidays** - public holidays and working-day flags, including Chinese holidays
  with their make-up working days.

All helpers return new columns and never mutate their input.
"""

from __future__ import annotations

import datetime as _dt
import math
from bisect import bisect_right
from typing import Sequence

import numpy as np
import pandas as pd

from ..errors import invalid, preprocess_failed

CALENDAR_PARTS: tuple[str, ...] = (
    "year",
    "quarter",
    "month",
    "week",
    "day",
    "dayofweek",
    "dayofyear",
    "hour",
    "minute",
    "second",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_quarter_start",
    "is_quarter_end",
)

#: Older docs and the cyclic-period vocabulary use "weekday" for the
#: pandas ``dayofweek`` component.  Accept it as an input alias.
CALENDAR_PART_ALIASES = {"weekday": "dayofweek"}

CYCLIC_PERIODS: dict[str, float] = {
    "weekday": 7.0,
    "day": 31.0,
    "month": 12.0,
    "year": 365.25,
    "hour": 24.0,
}


def require_datetime(series: pd.Series, column: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if parsed.isna().all():
        raise preprocess_failed(
            f"column '{column}' cannot be parsed as dates",
            "dates must look like 2024-01-31 or 2024-01-31 09:30:00",
        )
    return parsed


def calendar(df: pd.DataFrame, column: str, parts: Sequence[str]) -> dict[str, pd.Series]:
    series = require_datetime(df[column], column)
    canonical: list[str] = []
    for part in parts:
        value = CALENDAR_PART_ALIASES.get(part, part)
        if value not in canonical:
            canonical.append(value)
    parts = canonical
    unknown = [part for part in parts if part not in CALENDAR_PARTS]
    if unknown:
        raise invalid(
            "unknown calendar parts: " + ", ".join(unknown),
            "use: " + ", ".join(CALENDAR_PARTS),
        )
    out: dict[str, pd.Series] = {}
    for part in parts:
        name = f"{column}_{part}"
        if part == "year":
            out[name] = series.dt.year.astype("float64")
        elif part == "quarter":
            out[name] = series.dt.quarter.astype("float64")
        elif part == "month":
            out[name] = series.dt.month.astype("float64")
        elif part == "week":
            out[name] = series.dt.isocalendar().week.astype("float64")
        elif part == "day":
            out[name] = series.dt.day.astype("float64")
        elif part == "dayofweek":
            out[name] = series.dt.dayofweek.astype("float64")
        elif part == "dayofyear":
            out[name] = series.dt.dayofyear.astype("float64")
        elif part == "hour":
            out[name] = series.dt.hour.astype("float64")
        elif part == "minute":
            out[name] = series.dt.minute.astype("float64")
        elif part == "second":
            out[name] = series.dt.second.astype("float64")
        elif part == "is_weekend":
            out[name] = (series.dt.dayofweek >= 5).astype("float64")
        elif part == "is_month_start":
            out[name] = series.dt.is_month_start.astype("float64")
        elif part == "is_month_end":
            out[name] = series.dt.is_month_end.astype("float64")
        elif part == "is_quarter_start":
            out[name] = series.dt.is_quarter_start.astype("float64")
        else:
            out[name] = series.dt.is_quarter_end.astype("float64")
    return out


def cyclic(
    df: pd.DataFrame,
    column: str,
    period: float,
    *,
    label: str,
    offset: float = 0.0,
) -> dict[str, pd.Series]:
    series = require_datetime(df[column], column)
    if period <= 0:
        raise invalid("the period of a cyclic feature must be positive", str(period))
    ordinal = series.map(_ordinal_seconds).astype("float64")
    phase = 2.0 * math.pi * (ordinal / period + offset)
    return {
        f"{column}_{label}_sin": pd.Series(np.sin(phase), index=df.index),
        f"{column}_{label}_cos": pd.Series(np.cos(phase), index=df.index),
    }


def fourier(
    df: pd.DataFrame,
    column: str,
    *,
    period: float,
    order: int,
) -> dict[str, pd.Series]:
    series = require_datetime(df[column], column)
    if period <= 0:
        raise invalid("the period of a Fourier term must be positive", str(period))
    if order < 1:
        raise invalid("the Fourier order must be at least 1", str(order))
    ordinal = series.map(_ordinal_seconds).astype("float64")
    base = 2.0 * math.pi * ordinal / period
    out: dict[str, pd.Series] = {}
    for harmonic in range(1, order + 1):
        out[f"{column}_fourier{harmonic}_sin"] = pd.Series(
            np.sin(base * harmonic), index=df.index
        )
        out[f"{column}_fourier{harmonic}_cos"] = pd.Series(
            np.cos(base * harmonic), index=df.index
        )
    return out


def _ordinal_seconds(value: object) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    if isinstance(value, pd.Timestamp):
        moment = value.to_pydatetime()
    elif isinstance(value, _dt.datetime):
        moment = value
    elif isinstance(value, _dt.date):
        moment = _dt.datetime(value.year, value.month, value.day)
    else:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return float("nan")
        moment = parsed.to_pydatetime()
    # A date without a zone is interpreted as UTC.  Using the machine's local
    # zone here would make the same script produce different numbers on two
    # hosts, which is exactly what the script contract forbids.
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=_dt.timezone.utc)
    return moment.timestamp()


def lag(df: pd.DataFrame, column: str, lags: Sequence[int]) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for step in lags:
        if step < 1:
            raise invalid(f"lag {step} must be at least 1")
        out[f"{column}_lag{step}"] = df[column].shift(step)
    return out


def rolling(
    df: pd.DataFrame,
    column: str,
    windows: Sequence[int],
    functions: Sequence[str],
) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    shifted = df[column].shift(1)
    for window in windows:
        if window < 1:
            raise invalid(f"rolling window {window} must be at least 1")
        windowed = shifted.rolling(window, min_periods=1)
        for function in functions:
            if function == "mean":
                out[f"{column}_roll{window}_mean"] = windowed.mean()
            elif function == "std":
                out[f"{column}_roll{window}_std"] = windowed.std(ddof=0)
            elif function == "min":
                out[f"{column}_roll{window}_min"] = windowed.min()
            elif function == "max":
                out[f"{column}_roll{window}_max"] = windowed.max()
            elif function == "sum":
                out[f"{column}_roll{window}_sum"] = windowed.sum()
            else:
                raise invalid(
                    f"unknown rolling function '{function}'",
                    "use mean, std, min, max or sum",
                )
    return out


def differences(df: pd.DataFrame, column: str) -> dict[str, pd.Series]:
    series = require_datetime(df[column], column)
    ordinal = series.map(_ordinal_seconds) / 86400.0
    deltas = ordinal.diff()
    month_end = series.dt.days_in_month
    return {
        f"{column}_ordinal": ordinal,
        f"{column}_delta_days": deltas,
        f"{column}_days_to_month_end": (month_end - series.dt.day).astype("float64"),
        f"{column}_week_of_month": (((series.dt.day - 1) // 7) + 1).astype("float64"),
    }


def holiday_flags(
    df: pd.DataFrame,
    column: str,
    *,
    country: str,
) -> dict[str, pd.Series]:
    series = require_datetime(df[column], column)
    if series.isna().any():
        raise preprocess_failed(
            f"column '{column}' has dates that could not be parsed",
            "holiday flags need a complete date column",
        )
    calendar_years = sorted({int(year) for year in series.dt.year.unique()})
    try:
        import holidays as holidays_lib
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise preprocess_failed("the holidays package is not installed") from exc
    try:
        table = holidays_lib.country_holidays(country, years=calendar_years)
    except NotImplementedError as exc:
        raise invalid(f"'{country}' is not a country the holidays package knows") from exc
    dates = [value.date() for value in series]
    is_holiday = pd.Series([1.0 if day in table else 0.0 for day in dates], index=df.index)
    weekday = series.dt.dayofweek
    is_workday = pd.Series(
        [
            1.0 if (day not in table and position < 5) else 0.0
            for day, position in zip(dates, weekday)
        ],
        index=df.index,
    )
    sorted_holidays = sorted(table.keys())
    distance: list[float] = []
    # One binary search per row: a cursor that only moves forward is wrong as
    # soon as the date column is not sorted, which the contract never requires.
    for day in dates:
        position = bisect_right(sorted_holidays, day)
        distance.append(
            float((sorted_holidays[position] - day).days)
            if position < len(sorted_holidays)
            else float("nan")
        )
    return {
        f"{column}_is_holiday": is_holiday,
        f"{column}_is_workday": is_workday,
        f"{column}_days_to_holiday": pd.Series(distance, index=df.index),
    }
