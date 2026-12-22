"""Content hashing helpers.

Hash-addressed artefacts (models, inference inputs and results, the hand-off
database) are all keyed by the SHA-256 of their bytes, so a re-run with identical
inputs is a no-op.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any

HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_HEX = set("0123456789abcdef")
_READ_CHUNK = 1 << 20


def is_hash(text: str) -> bool:
    return bool(HASH_PATTERN.match(text))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json(document: Any) -> str:
    """Deterministic JSON text: sorted keys, no insignificant whitespace."""

    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_default,
    )


def _default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def digest_json(document: Any) -> str:
    return sha256_text(stable_json(document))


def short_hex(count: int = 4) -> str:
    import secrets

    return secrets.token_hex(count)


def verify_hex(value: str) -> str:
    """Return ``value`` when it is lowercase hex, otherwise raise ``ValueError``."""

    if not value or any(char not in _HEX for char in value.lower()):
        raise ValueError("not a hexadecimal digest")
    return value


def equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)
