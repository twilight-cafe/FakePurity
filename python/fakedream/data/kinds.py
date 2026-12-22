"""Column kinds and value coercion.

Kinds are the vocabulary shared by the dataset probe, the preprocessing catalogue,
the column mapping and the trainers: ``numeric``, ``category``, ``boolean``,
``datetime`` and ``text``.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Iterable, Optional, Sequence

from ..errors import invalid

KINDS: tuple[str, ...] = ("numeric", "category", "boolean", "datetime", "text")
ROLES: tuple[str, ...] = ("feature", "label", "id", "ignored")

_BOOL_TRUE = {"true", "yes", "y", "t"}
_BOOL_FALSE = {"false", "no", "n", "f"}
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y%m%d",
    "%Y-%m",
)
_INT_PATTERN_CHARS = set("0123456789+-")


def parse_number(text: object) -> Optional[float]:
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        if isinstance(text, float) and (math.isnan(text) or math.isinf(text)):
            return None
        return float(text)
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if cleaned.lower() in ("nan", "inf", "-inf", "+inf"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_datetime(text: object) -> Optional[_dt.datetime]:
    if isinstance(text, _dt.datetime):
        return text
    if isinstance(text, _dt.date):
        return _dt.datetime(text.year, text.month, text.day)
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    for pattern in _DATE_FORMATS:
        try:
            return _dt.datetime.strptime(cleaned, pattern)
        except ValueError:
            continue
    return None


def is_boolean_word(text: object) -> Optional[bool]:
    if isinstance(text, bool):
        return text
    if not isinstance(text, str):
        return None
    lowered = text.strip().lower()
    if lowered in _BOOL_TRUE:
        return True
    if lowered in _BOOL_FALSE:
        return False
    return None


def _has_value(value: object) -> bool:
    """True for a cell that is neither missing nor the empty string."""

    if value is None:
        return False
    try:
        return bool(value != "")
    except (TypeError, ValueError):
        # Comparing an array (or a list handed back by a user script) against
        # "" is ambiguous; it is a value, not a missing cell.
        return True


def infer_kind(values: Sequence[object], explicit: Optional[str] = None) -> str:
    """Infer the kind of a column from a sample of its values."""

    if explicit is not None:
        if explicit not in KINDS:
            raise invalid(
                f"unknown column kind '{explicit}'", "use one of: " + ", ".join(KINDS)
            )
        return explicit
    present = [value for value in values if _has_value(value)]
    if not present:
        return "text"
    sample = present[:200]
    if all(is_boolean_word(value) is not None for value in sample):
        distinct = {str(value).strip().lower() for value in sample}
        if len(distinct) <= 2:
            return "boolean"
    if all(parse_datetime(value) is not None for value in sample):
        return "datetime"
    if all(parse_number(value) is not None for value in sample):
        return "numeric"
    distinct = {str(value) for value in present}
    if len(distinct) <= 50 and len(distinct) * 2 <= max(1, len(present)):
        return "category"
    return "text"


def label_text(value: object) -> str:
    """Canonical text for a class label (``1.0`` and ``1`` are the same class)."""

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def coerce_value(value: object, kind: str) -> object:
    """Convert a raw value into the python type implied by ``kind``."""

    if value is None or value == "":
        return None
    if kind == "numeric":
        number = parse_number(value)
        if number is None:
            raise ValueError(f"'{value}' is not a number")
        return number
    if kind == "boolean":
        flag = is_boolean_word(value)
        if flag is None:
            number = parse_number(value)
            if number is not None:
                return number != 0
            raise ValueError(f"'{value}' is not a boolean")
        return flag
    if kind == "datetime":
        moment = parse_datetime(value)
        if moment is None:
            raise ValueError(f"'{value}' is not a date")
        return moment
    return str(value)


def is_numeric_kind(kind: str) -> bool:
    return kind == "numeric"


def describe_kinds(kinds: Iterable[str]) -> str:
    return ", ".join(sorted(set(kinds)))
