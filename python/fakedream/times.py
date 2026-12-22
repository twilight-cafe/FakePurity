"""Timestamps and job identifiers.

Every timestamp handed to a client is ISO-8601 with a UTC offset; every job id is
``YYYYmmddTHHMMSS-<operation>[-<suffix>]`` and sorts lexicographically by start
time.
"""

from __future__ import annotations

import datetime as _dt
import secrets
from typing import Optional

_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S"


def now() -> _dt.datetime:
    return _dt.datetime.now().astimezone()


def now_iso() -> str:
    return format_iso(now())


def format_iso(moment: _dt.datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.astimezone()
    text = moment.strftime(_ISO_FORMAT)
    offset = moment.utcoffset() or _dt.timedelta(0)
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{text}{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def parse_iso(text: str) -> _dt.datetime:
    """Parse an ISO-8601 timestamp; naive input is interpreted as local time."""

    cleaned = text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    moment = _dt.datetime.fromisoformat(cleaned)
    return moment.astimezone()


def new_job_id(operation: str, *, suffix: Optional[str] = None) -> str:
    stamp = now().strftime("%Y%m%dT%H%M%S")
    tail = suffix if suffix is not None else secrets.token_hex(2)
    return f"{stamp}-{operation}-{tail}"


def duration_ms(started: _dt.datetime, finished: Optional[_dt.datetime] = None) -> int:
    end = finished or now()
    return int((end - started).total_seconds() * 1000)
