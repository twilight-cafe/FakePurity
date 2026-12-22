"""Focused tests for the ``fakedream-model/2`` envelope.

Every rejection path is exercised here rather than through the training stack,
so a regression names the exact rule that broke.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from fakedream import model_envelope as envelope_module
from fakedream.errors import CommandError, ErrorCode
from fakedream.model_envelope import (
    ENCODING_BY_KIND,
    FORMAT,
    HOST,
    PAYLOAD_KINDS,
    ModelEnvelope,
    decode_payload,
    encode_payload,
    read_envelope,
    write_model,
)


def sample(kind: str = "sklearn", payload: bytes = b"payload", **overrides) -> ModelEnvelope:
    fields = {
        "library": "sklearn",
        "algorithm": "knn",
        "params": {"n_neighbors": 3},
        "columns": [{"name": "x", "role": "feature", "kind": "number"}],
        "labels": ["a", "b"],
        "feature_names": ["x"],
        "payload_kind": kind,
        "payload": payload,
        "window": 1,
        "extra": {"seed": 1},
    }
    fields.update(overrides)
    return ModelEnvelope(**fields)


def write(tmp_path: Path, envelope: ModelEnvelope) -> Path:
    path = tmp_path / "model.fd"
    write_model(path, envelope)
    return path


def rewrite(path: Path, mutate) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def error_of(call) -> CommandError:
    with pytest.raises(CommandError) as caught:
        call()
    return caught.value


# --------------------------------------------------------------------------
# descriptor tables
# --------------------------------------------------------------------------


def test_kind_tables_agree_with_each_other() -> None:
    assert FORMAT == "fakedream-model/2"
    assert HOST == "python"
    assert PAYLOAD_KINDS == tuple(ENCODING_BY_KIND)
    assert set(PAYLOAD_KINDS) == {"torch", "sklearn", "lgbm_text", "xgb_json"}
    assert ENCODING_BY_KIND["lgbm_text"] == "text"
    assert ENCODING_BY_KIND["xgb_json"] == "json"
    assert ENCODING_BY_KIND["torch"] == "base64"


# --------------------------------------------------------------------------
# codec
# --------------------------------------------------------------------------


def test_encode_base64_kind_round_trips_binary() -> None:
    encoding, text = encode_payload("sklearn", b"\x00\xff")
    assert encoding == "base64"
    assert text == base64.b64encode(b"\x00\xff").decode("ascii")
    assert decode_payload("sklearn", encoding, text) == b"\x00\xff"


def test_encode_text_kind_keeps_bytes_readable() -> None:
    encoding, text = encode_payload("lgbm_text", b"tree=0\n")
    assert (encoding, text) == ("text", "tree=0\n")
    assert decode_payload("lgbm_text", encoding, text) == b"tree=0\n"


def test_encode_json_kind_keeps_the_document_verbatim() -> None:
    body = b'{"learner":{}}'
    encoding, text = encode_payload("xgb_json", body)
    assert (encoding, text) == ("json", '{"learner":{}}')
    assert decode_payload("xgb_json", encoding, text) == body


def test_encode_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError) as caught:
        encode_payload("mystery", b"x")
    assert "unknown payload kind" in str(caught.value)


def test_encode_rejects_non_utf8_text_payload() -> None:
    with pytest.raises(ValueError) as caught:
        encode_payload("lgbm_text", b"\xff\xfe")
    assert "utf-8" in str(caught.value)


def test_decode_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError) as caught:
        decode_payload("mystery", "base64", "")
    assert "unknown payload kind" in str(caught.value)


def test_decode_rejects_a_mismatched_encoding() -> None:
    with pytest.raises(ValueError) as caught:
        decode_payload("sklearn", "text", "payload")
    assert "must be encoded as base64" in str(caught.value)


def test_decode_rejects_invalid_base64() -> None:
    with pytest.raises(ValueError) as caught:
        decode_payload("sklearn", "base64", "!!!!")
    assert "not valid base64" in str(caught.value)


# --------------------------------------------------------------------------
# dataclass
# --------------------------------------------------------------------------


def test_unknown_kind_and_host_are_rejected_at_construction() -> None:
    with pytest.raises(ValueError):
        sample(kind="mystery")
    with pytest.raises(ValueError):
        sample(host="plan9")


def test_digest_covers_the_payload_only() -> None:
    first = sample(kind="sklearn", payload=b"abc")
    same = sample(kind="sklearn", payload=b"abc", algorithm="other")
    different = sample(kind="sklearn", payload=b"abd")
    assert first.payload_digest == hashlib.sha256(b"abc").hexdigest()
    assert first.payload_digest == same.payload_digest
    assert first.payload_digest != different.payload_digest


def test_document_shape_is_the_contract_shape() -> None:
    document = sample().to_document()
    assert document["format"] == FORMAT
    assert document["host"] == "python"
    assert document["engine"] == {
        "name": "fakedream",
        "version": "2.1.0",
        "runtime": "python",
    }
    assert document["payload"]["encoding"] == "base64"
    assert document["payload"]["bytes"] == len(b"payload")
    assert document["payload_bytes"] == base64.b64encode(b"payload").decode("ascii")
    assert document["meta"] == {"seed": 1}


def test_document_omits_meta_when_there_is_none() -> None:
    assert "meta" not in sample(extra=None).to_document()
    assert "meta" not in sample(extra={}).to_document()


def test_envelope_digest_is_stable_across_instances() -> None:
    assert sample().digest == sample().digest
    assert sample().digest != sample(payload=b"other").digest


# --------------------------------------------------------------------------
# read path
# --------------------------------------------------------------------------


def test_round_trip_preserves_every_field(tmp_path: Path) -> None:
    original = sample()
    path = write(tmp_path, original)
    loaded = read_envelope(path)
    assert loaded.payload == b"payload"
    assert loaded.labels == ["a", "b"]
    assert loaded.feature_names == ["x"]
    assert loaded.params == {"n_neighbors": 3}
    assert loaded.window == 1
    assert loaded.host == "python"
    assert loaded.runtime == "python"
    assert loaded.engine_version == "2.1.0"
    assert loaded.extra == {"seed": 1}
    assert loaded.digest == original.digest


def test_missing_file_is_reported(tmp_path: Path) -> None:
    error = error_of(lambda: read_envelope(tmp_path / "absent.fd"))
    assert error.code is ErrorCode.kModelLoadFailed
    assert "does not exist" in error.message


def test_unreadable_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.fd"
    path.write_text("{", encoding="utf-8")
    error = error_of(lambda: read_envelope(path))
    assert "not readable" in error.message


def test_non_object_document_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "array.fd"
    path.write_text("[]", encoding="utf-8")
    error = error_of(lambda: read_envelope(path))
    assert "not a model" in error.message


def test_v1_file_names_the_migration(tmp_path: Path) -> None:
    path = tmp_path / "old.fd"
    path.write_text(json.dumps({"format": "fakedream-model/1"}), encoding="utf-8")
    error = error_of(lambda: read_envelope(path))
    assert "v1 models are not migrated" in (error.detail or "")


def test_unknown_format_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "odd.fd"
    path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    error = error_of(lambda: read_envelope(path))
    assert "unknown format" in error.message


@pytest.mark.parametrize(
    "key", sorted(key for key in envelope_module._METADATA_KEYS if key != "format")
)
def test_each_required_key_is_enforced(tmp_path: Path, key: str) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.pop(key))
    error = error_of(lambda: read_envelope(path))
    assert error.message.endswith("is incomplete")
    assert key in (error.detail or "")


def test_only_python_envelopes_are_readable(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.update(host="browser"))
    error = error_of(lambda: read_envelope(path))
    assert "written by the browser host" in error.message
    assert "only python envelopes are readable" in (error.detail or "")


def test_foreign_engine_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["engine"].update(name="other"))
    assert "written by another engine" in error_of(lambda: read_envelope(path)).message


def test_non_mapping_engine_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.update(engine="python"))
    assert "must be an object" in (error_of(lambda: read_envelope(path)).detail or "")


@pytest.mark.parametrize("key", ["version", "runtime"])
def test_engine_fields_are_required(tmp_path: Path, key: str) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["engine"].pop(key))
    error = error_of(lambda: read_envelope(path))
    assert f"engine.{key}" in (error.detail or "")


def test_blank_engine_field_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["engine"].update(runtime=""))
    assert "engine.runtime" in (error_of(lambda: read_envelope(path)).detail or "")


def test_non_mapping_payload_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.update(payload="sklearn"))
    assert "must be an object" in (error_of(lambda: read_envelope(path)).detail or "")


def test_unknown_payload_kind_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].update(kind="mystery"))
    assert "unknown payload kind" in error_of(lambda: read_envelope(path)).message


def test_non_string_payload_bytes_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.update(payload_bytes=["a"]))
    assert "truncated" in error_of(lambda: read_envelope(path)).message


def test_payload_encoding_must_match_the_kind(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].update(encoding="text"))
    assert "unusable payload" in error_of(lambda: read_envelope(path)).message


def test_digest_mismatch_is_reported(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].update(sha256="0" * 64))
    error = error_of(lambda: read_envelope(path))
    assert "digest check" in error.message


def test_declared_byte_count_must_match(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].update(bytes=999))
    error = error_of(lambda: read_envelope(path))
    assert error.message.endswith("is truncated")


def test_byte_count_is_optional(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].pop("bytes"))
    assert read_envelope(path).payload == b"payload"


def test_a_payload_kind_from_another_host_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document["payload"].update(kind="fdw"))
    error = error_of(lambda: read_envelope(path))
    assert "unknown payload kind" in error.message


def test_labels_features_and_columns_must_be_arrays(tmp_path: Path) -> None:
    for key in ("labels", "features", "columns"):
        path = write(tmp_path / key, sample())
        rewrite(path, lambda document, key=key: document.update({key: "x"}))
        error = error_of(lambda path=path: read_envelope(path))
        assert f"'{key}' must be an array" in (error.detail or "")


@pytest.mark.parametrize("window", [0, -3, "three", True])
def test_window_must_be_a_positive_integer(tmp_path: Path, window) -> None:
    path = write(tmp_path, sample())
    rewrite(path, lambda document: document.update(window=window))
    assert "invalid window" in error_of(lambda: read_envelope(path)).message


def test_non_mapping_params_and_non_dict_columns_are_tolerated(tmp_path: Path) -> None:
    path = write(tmp_path, sample())
    rewrite(
        path,
        lambda document: document.update(params=[1, 2], columns=["x", {"name": "y"}]),
    )
    loaded = read_envelope(path)
    assert loaded.params == {}
    assert loaded.columns == [{"name": "y"}]
