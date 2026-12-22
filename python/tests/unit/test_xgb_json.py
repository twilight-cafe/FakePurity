"""Fixed-model parity for ``xgb_json`` (REFACTOR P3-T3).

The browser engine and the Python host exchange XGBoost models as the library's
own JSON.  This test loads the checked-in fixture, records the host's answers
and confirms the payload is treated as a portable kind by the envelope.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "contract" / "fixtures" / "models"


def fixture_meta() -> dict:
    return json.loads((MODELS / "xgb_small.expected.json").read_text(encoding="utf-8"))


def model_bytes(meta: dict) -> bytes:
    return (MODELS / meta["payload_file"]).read_bytes()


def matrix() -> np.ndarray:
    document = json.loads((MODELS / "features.json").read_text(encoding="utf-8"))
    rows = document["rows"]
    assert all(len(row) == len(document["names"]) for row in rows)
    return np.asarray(rows, dtype=float)


def make_envelope(meta: dict) -> "ModelEnvelope":
    from fakedream.model_envelope import ModelEnvelope

    return ModelEnvelope(
        library=meta["library"],
        algorithm=meta["algorithm"],
        params=meta["params"],
        columns=meta["columns"],
        labels=meta["labels"],
        feature_names=meta["features"],
        payload_kind=meta["payload_kind"],
        payload=model_bytes(meta),
        window=meta["window"],
        host=meta["host"],
        runtime=meta["runtime"],
    )


def test_the_payload_is_a_json_document_with_the_declared_encoding() -> None:
    meta = fixture_meta()
    document = json.loads(model_bytes(meta).decode("utf-8"))
    assert isinstance(document, dict)
    assert meta["payload_kind"] == "xgb_json"

    from fakedream.model_envelope import ENCODING_BY_KIND

    assert ENCODING_BY_KIND["xgb_json"] == "json"


def test_the_fixed_model_survives_write_and_read(tmp_path: Path) -> None:
    from fakedream.model_envelope import read_envelope, write_model

    meta = fixture_meta()
    original = make_envelope(meta)
    path = tmp_path / "xgb.model"
    write_model(path, original)
    loaded = read_envelope(path)
    assert loaded.payload == original.payload
    assert loaded.payload_digest == original.payload_digest
    assert loaded.feature_names == meta["features"]


def test_the_fixed_model_reproduces_the_recorded_probabilities() -> None:
    import xgboost as xgb

    meta = fixture_meta()
    booster = xgb.Booster()
    booster.load_model(bytearray(model_bytes(meta)))
    probabilities = np.asarray(booster.predict(xgb.DMatrix(matrix())), dtype=float)
    expected = np.asarray(meta["expected_probabilities"], dtype=float)

    assert probabilities.shape == expected.shape
    assert np.allclose(probabilities, expected, atol=1e-6, rtol=0.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    labels = [meta["labels"][int(index)] for index in probabilities.argmax(axis=1)]
    assert labels == meta["expected_predictions"]


def test_a_truncated_json_payload_is_rejected() -> None:
    import xgboost as xgb

    broken = model_bytes(fixture_meta())[:200]
    booster = xgb.Booster()
    with pytest.raises((ValueError, xgb.core.XGBoostError)):
        booster.load_model(bytearray(broken))


def test_a_matrix_with_the_wrong_width_is_rejected() -> None:
    import xgboost as xgb

    meta = fixture_meta()
    booster = xgb.Booster()
    booster.load_model(bytearray(model_bytes(meta)))
    with pytest.raises(xgb.core.XGBoostError):
        booster.predict(xgb.DMatrix(np.zeros((2, 4), dtype=float)))
