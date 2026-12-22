"""The ``fakedream-model/2`` envelope: one outer document, one typed payload.

The v1 envelope mixed metadata and bytes into a single base64 blob and treated
every payload as readable by every host.  v2 separates the two: ``payload`` is a
descriptor (kind, encoding, digest, length) and ``payload_bytes`` carries the
data.  Portability is decided by ``payload.kind`` through :data:`READERS`, never
by the host name alone.

The envelope also records the writer (``host``) and the producing engine
(``engine``), so a reader can explain why a file was rejected instead of failing
somewhere inside a deserializer.

The envelope itself contains no implicit wall-clock time, job ids or absolute
paths, so an envelope built from the same document always hashes the same.
Callers decide whether two runs share an identity: the trainer deliberately
records a microsecond ``trained_at`` and a unique ``training_id`` in ``meta``
before hashing, so training twice never overwrites an earlier model.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .errors import model_load_failed
from .hashing import sha256_bytes
from .layout import replace_with_retry, temporary_path

FORMAT: Final = "fakedream-model/2"
ENGINE_NAME: Final = "fakedream"
ENGINE_VERSION: Final = "2.1.0"

HOST: Final = "python"

#: Canonical transport encoding per payload kind.
ENCODING_BY_KIND: Final = {
    "torch": "base64",
    "sklearn": "base64",
    "lgbm_text": "text",
    "xgb_json": "json",
}

PAYLOAD_KINDS: Final = tuple(ENCODING_BY_KIND)

ENCODINGS: Final = ("base64", "text", "json")

_METADATA_KEYS: Final = (
    "format",
    "host",
    "library",
    "algorithm",
    "params",
    "columns",
    "labels",
    "features",
    "window",
    "engine",
    "payload",
    "payload_bytes",
)


def encode_payload(kind: str, payload: bytes) -> tuple[str, str]:
    """Return ``(encoding, payload_bytes)`` for ``kind``.

    Raises ``ValueError`` for an unknown kind so the caller can map it onto the
    right ``CommandError``; the envelope itself never guesses.
    """

    encoding = ENCODING_BY_KIND.get(kind)
    if encoding is None:
        raise ValueError(f"unknown payload kind '{kind}'")
    if encoding == "base64":
        return encoding, base64.b64encode(payload).decode("ascii")
    try:
        return encoding, payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"a {kind} payload must be utf-8 text") from exc


def decode_payload(kind: str, encoding: str, text: str) -> bytes:
    """Inverse of :func:`encode_payload`, validating the declared encoding."""

    expected = ENCODING_BY_KIND.get(kind)
    if expected is None:
        raise ValueError(f"unknown payload kind '{kind}'")
    if encoding != expected:
        raise ValueError(
            f"a {kind} payload must be encoded as {expected}, got '{encoding}'"
        )
    if encoding == "base64":
        try:
            return base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("payload_bytes is not valid base64") from exc
    return text.encode("utf-8")


@dataclass
class ModelEnvelope:
    """The decoded envelope.  ``payload`` stays as bytes; the descriptor is derived."""

    library: str
    algorithm: str
    params: dict[str, Any]
    columns: list[dict[str, Any]]
    labels: list[str]
    feature_names: list[str]
    payload_kind: str
    payload: bytes
    window: int = 1
    host: str = "python"
    runtime: str = "python"
    engine_version: str = ENGINE_VERSION
    extra: dict[str, Any] | None = field(default=None)

    def __post_init__(self) -> None:
        if self.payload_kind not in ENCODING_BY_KIND:
            raise ValueError(f"unknown payload kind '{self.payload_kind}'")
        if self.host != HOST:
            raise ValueError(f"unknown host '{self.host}'")

    @property
    def payload_digest(self) -> str:
        """Model identity: the digest of the payload alone, not of the envelope."""

        return sha256_bytes(self.payload)

    def to_document(self) -> dict[str, Any]:
        encoding, text = encode_payload(self.payload_kind, self.payload)
        document: dict[str, Any] = {
            "format": FORMAT,
            "host": self.host,
            "library": self.library,
            "algorithm": self.algorithm,
            "params": self.params,
            "columns": self.columns,
            "labels": list(self.labels),
            "features": list(self.feature_names),
            "window": int(self.window),
            "engine": {
                "name": ENGINE_NAME,
                "version": self.engine_version,
                "runtime": self.runtime,
            },
            "payload": {
                "kind": self.payload_kind,
                "encoding": encoding,
                "sha256": self.payload_digest,
                "bytes": len(self.payload),
            },
            "payload_bytes": text,
        }
        if self.extra:
            document["meta"] = self.extra
        return document

    def to_bytes(self) -> bytes:
        return json.dumps(
            self.to_document(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

    @property
    def digest(self) -> str:
        return sha256_bytes(self.to_bytes())


def write_model(path: Path, envelope: ModelEnvelope) -> tuple[str, int]:
    payload = envelope.to_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    temporary.write_bytes(payload)
    replace_with_retry(temporary, path)
    return sha256_bytes(payload), len(payload)


def _require_mapping(document: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise model_load_failed(
            f"model file '{path.name}' is incomplete", f"'{key}' must be an object"
        )
    return value


def _require_list(document: dict[str, Any], key: str, path: Path) -> list[Any]:
    value = document.get(key)
    if not isinstance(value, list):
        raise model_load_failed(
            f"model file '{path.name}' is incomplete", f"'{key}' must be an array"
        )
    return value


def read_envelope(path: Path) -> ModelEnvelope:
    """Read and fully validate a model file."""

    if not path.is_file():
        raise model_load_failed(
            f"model file '{path.name}' does not exist",
            "the model row is still here; retrain if the file was deleted",
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise model_load_failed(
            f"model file '{path.name}' is not readable", str(exc)
        ) from exc
    if not isinstance(document, dict):
        raise model_load_failed(
            f"model file '{path.name}' is not a model", "the document is not an object"
        )
    format_name = document.get("format")
    if format_name != FORMAT:
        detail = f"expected {FORMAT}, got {format_name!r}"
        if format_name == "fakedream-model/1":
            detail = "v1 models are not migrated; retrain to get a v2 file"
        raise model_load_failed(
            f"model file '{path.name}' has an unknown format", detail
        )
    missing = [key for key in _METADATA_KEYS if key not in document]
    if missing:
        raise model_load_failed(
            f"model file '{path.name}' is incomplete", f"missing '{missing[0]}'"
        )

    writer = document["host"]
    if writer != HOST:
        raise model_load_failed(
            f"model file '{path.name}' was written by the {writer} host",
            "only python envelopes are readable",
        )
    engine = _require_mapping(document, "engine", path)
    if engine.get("name") != ENGINE_NAME:
        raise model_load_failed(
            f"model file '{path.name}' was written by another engine",
            repr(engine.get("name")),
        )
    for key in ("version", "runtime"):
        if not isinstance(engine.get(key), str) or not engine.get(key):
            raise model_load_failed(
                f"model file '{path.name}' is incomplete", f"engine.{key} is missing"
            )

    descriptor = _require_mapping(document, "payload", path)
    kind = descriptor.get("kind")
    if kind not in ENCODING_BY_KIND:
        raise model_load_failed(
            f"model file '{path.name}' declares an unknown payload kind", repr(kind)
        )
    encoding = descriptor.get("encoding")
    text = document["payload_bytes"]
    if not isinstance(text, str):
        raise model_load_failed(
            f"model file '{path.name}' is truncated", "payload_bytes must be a string"
        )
    try:
        payload = decode_payload(str(kind), str(encoding), text)
    except ValueError as exc:
        raise model_load_failed(
            f"model file '{path.name}' has an unusable payload", str(exc)
        ) from exc
    declared = descriptor.get("sha256")
    actual = sha256_bytes(payload)
    if declared != actual:
        raise model_load_failed(
            f"model file '{path.name}' failed its digest check",
            f"declared {declared!r}, computed {actual}",
        )
    declared_bytes = descriptor.get("bytes")
    if declared_bytes is not None and declared_bytes != len(payload):
        raise model_load_failed(
            f"model file '{path.name}' is truncated",
            f"declared {declared_bytes} bytes, decoded {len(payload)}",
        )

    labels = _require_list(document, "labels", path)
    features = _require_list(document, "features", path)
    columns = _require_list(document, "columns", path)
    window = document["window"]
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise model_load_failed(
            f"model file '{path.name}' has an invalid window", repr(window)
        )
    return ModelEnvelope(
        library=str(document["library"]),
        algorithm=str(document["algorithm"]),
        params=document["params"] if isinstance(document["params"], dict) else {},
        columns=[item for item in columns if isinstance(item, dict)],
        labels=[str(item) for item in labels],
        feature_names=[str(item) for item in features],
        payload_kind=str(kind),
        payload=payload,
        window=window,
        host=str(writer),
        runtime=engine["runtime"],
        engine_version=engine["version"],
        extra=document.get("meta"),
    )
