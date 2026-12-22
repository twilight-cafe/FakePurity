"""Compatibility import for :mod:`fakedream.model_envelope`.

The envelope moved to the package root in v2 because both the training and the
inference sides need it, and neither should import the other.  This module
re-exports the names that used to live here so existing imports keep working.
"""

from __future__ import annotations

from ..model_envelope import (
    ENCODING_BY_KIND,
    ENCODINGS,
    ENGINE_NAME,
    ENGINE_VERSION,
    FORMAT,
    HOST,
    PAYLOAD_KINDS,
    ModelEnvelope,
    decode_payload,
    encode_payload,
    read_envelope,
    write_model,
)

__all__ = [
    "ENCODINGS",
    "ENCODING_BY_KIND",
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FORMAT",
    "HOST",
    "PAYLOAD_KINDS",
    "ModelEnvelope",
    "decode_payload",
    "encode_payload",
    "read_envelope",
    "write_model",
]
