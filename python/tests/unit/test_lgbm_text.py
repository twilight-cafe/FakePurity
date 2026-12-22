"""Fixed-model parity for ``lgbm_text`` (REFACTOR P3-T2).

The fixture is a small LightGBM model checked into ``contract/fixtures/models``
together with its input matrix and the probabilities the host recorded.  The
test pins the payload format and the numbers it produces.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "contract" / "fixtures" / "models"


def metadata() -> dict:
    return json.loads((FIXTURES / "lgbm_small.expected.json").read_text(encoding="utf-8"))


def payload_text(meta: dict) -> bytes:
    return (FIXTURES / meta["payload_file"]).read_bytes()


def features() -> np.ndarray:
    document = json.loads((FIXTURES / "features.json").read_text(encoding="utf-8"))
    assert document["names"] == ["f1", "f2", "f3"]
    return np.asarray(document["rows"], dtype=float)


def envelope(meta: dict) -> "ModelEnvelope":
    from fakedream.model_envelope import ModelEnvelope

    return ModelEnvelope(
        library=meta["library"],
        algorithm=meta["algorithm"],
        params=meta["params"],
        columns=meta["columns"],
        labels=meta["labels"],
        feature_names=meta["features"],
        payload_kind=meta["payload_kind"],
        payload=payload_text(meta),
        window=meta["window"],
        host=meta["host"],
        runtime=meta["runtime"],
    )


def test_the_fixed_model_round_trips(tmp_path: Path) -> None:
    from fakedream.model_envelope import read_envelope, write_model

    meta = metadata()
    original = envelope(meta)
    path = tmp_path / "lgbm.model"
    write_model(path, original)
    loaded = read_envelope(path)
    assert loaded.payload == original.payload
    assert loaded.payload_kind == "lgbm_text"
    assert loaded.payload_digest == original.payload_digest
    assert read_envelope(path).digest == original.digest


def test_the_fixed_model_reproduces_the_recorded_probabilities() -> None:
    import lightgbm as lgb

    meta = metadata()
    booster = lgb.Booster(model_str=payload_text(meta).decode("utf-8"))
    probabilities = np.asarray(booster.predict(features()), dtype=float)
    expected = np.asarray(meta["expected_probabilities"], dtype=float)

    assert probabilities.shape == expected.shape
    assert np.allclose(probabilities, expected, atol=1e-6, rtol=0.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    predicted = [meta["labels"][int(index)] for index in probabilities.argmax(axis=1)]
    assert predicted == meta["expected_predictions"]


def test_a_payload_that_is_not_a_lightgbm_model_is_rejected() -> None:
    import lightgbm as lgb

    with pytest.raises(lgb.basic.LightGBMError):
        lgb.Booster(model_str="tree=0 not a model")


def test_a_matrix_with_the_wrong_width_is_rejected() -> None:
    import lightgbm as lgb

    booster = lgb.Booster(model_str=payload_text(metadata()).decode("utf-8"))
    with pytest.raises((ValueError, lgb.basic.LightGBMError)):
        booster.predict(np.zeros((3, 2), dtype=float))
