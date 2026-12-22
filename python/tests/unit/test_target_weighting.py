"""Unit tests for the target-weighted verification weights."""

from __future__ import annotations

import numpy as np
import pytest

from fakedream.errors import CommandError
from fakedream.search import target_weighting as tw


class StubClassifier:
    """A domain classifier with a known posterior, so weights are hand-checkable."""

    classes_ = [0, 1]

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = probabilities

    def fit(self, features: np.ndarray, domain: np.ndarray) -> "StubClassifier":
        return self

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(self.probabilities, dtype=float)
        return np.column_stack([1.0 - values, values])


def stub_fit(monkeypatch: pytest.MonkeyPatch, probabilities: list[float]) -> None:
    monkeypatch.setattr(
        tw, "LogisticRegression", lambda **kwargs: StubClassifier(probabilities)
    )


def test_weights_follow_alpha_ratio_clipping_and_mean_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_fit(monkeypatch, [0.5, 0.8, 1.0, 0.0])
    weights = tw.estimate_verify_weights(
        np.zeros((2, 1)), np.zeros((4, 1)), alpha=0.5, max_weight=10.0
    )
    # r = [1, 4, 10 (inf clipped), 0]; w = 0.5*r + 0.5 = [1, 2.5, 5.5, 0.5];
    # the mean of 2.375 rescales to exactly the values below.
    assert weights.shape == (4,)
    assert weights.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(
        weights, [0.42105263, 1.05263158, 2.31578947, 0.21052632], rtol=1e-6
    )
    assert np.isfinite(weights).all()


def test_default_alpha_is_the_empirical_pooled_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_fit(monkeypatch, [0.5, 0.9])
    # alpha = 6 / (6 + 2) = 0.75; r = [1, 9]; w = [1, 7]; mean 4.
    weights = tw.estimate_verify_weights(
        np.zeros((6, 1)), np.zeros((2, 1)), max_weight=10.0
    )
    assert weights.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(weights, [0.25, 1.75], rtol=1e-6)
    assert weights[1] > weights[0]


def test_alpha_extremes_and_saturated_posteriors_are_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_fit(monkeypatch, [0.1, 0.9])
    flat = tw.estimate_verify_weights(
        np.zeros((2, 1)), np.zeros((2, 1)), alpha=0.0
    )
    assert np.array_equal(flat, np.ones(2))

    stub_fit(monkeypatch, [0.0, 0.0])
    # alpha=1 and g=0 gives a zero ratio; a zero mean would not be normalisable.
    fallback = tw.estimate_verify_weights(
        np.zeros((2, 1)), np.zeros((2, 1)), alpha=1.0
    )
    assert np.array_equal(fallback, np.ones(2))
    assert np.isfinite(fallback).all()

    stub_fit(monkeypatch, [1.0, 1.0])
    capped = tw.estimate_verify_weights(
        np.zeros((2, 1)), np.zeros((2, 1)), alpha=1.0, max_weight=4.0
    )
    # Both rows clip to max_weight=4, so the normalised weights are 1 each.
    np.testing.assert_allclose(capped, [1.0, 1.0])


def test_non_finite_posteriors_use_the_neutral_midpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_fit(monkeypatch, [float("nan")])
    weights = tw.estimate_verify_weights(
        np.zeros((2, 1)), np.zeros((1, 1)), alpha=0.5
    )
    # NaN -> g=0.5 -> r=1 -> w=1, so the single row normalises to 1.
    assert weights.shape == (1,)
    np.testing.assert_allclose(weights, [1.0])


def test_an_empty_split_falls_back_to_uniform_weights() -> None:
    no_train = tw.estimate_verify_weights(
        np.empty((0, 2)), np.ones((3, 2), dtype=float)
    )
    assert np.array_equal(no_train, np.ones(3))
    no_verify = tw.estimate_verify_weights(
        np.ones((3, 2), dtype=float), np.empty((0, 2))
    )
    assert no_verify.shape == (0,)


def test_real_fit_handles_non_finite_features_and_normalises() -> None:
    train = np.asarray([[0.0], [1.0], [0.0], [1.0], [0.5], [0.2]])
    verify = np.asarray([[0.0], [1.0], [np.nan], [np.inf]])
    weights = tw.estimate_verify_weights(train, verify, max_weight=10.0)
    assert weights.shape == (4,)
    assert np.isfinite(weights).all()
    assert (weights >= 0.0).all()
    assert weights.mean() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"alpha": -0.1}, "alpha"),
        ({"alpha": 1.1}, "alpha"),
        ({"alpha": float("nan")}, "finite"),
        ({"alpha": 10**400}, "finite"),
        ({"max_weight": 0.5}, "max_weight"),
        ({"max_weight": float("inf")}, "finite"),
        ({"max_weight": True}, "number"),
        ({"C": 0}, "C"),
        ({"C": -1}, "C"),
        ({"C": float("nan")}, "finite"),
        ({"max_iter": 0}, "max_iter"),
        ({"max_iter": True}, "integer"),
        ({"max_iter": 1.5}, "integer"),
        ({"classifier": "decision_tree"}, "classifier"),
    ],
)
def test_estimate_rejects_invalid_parameters(
    kwargs: dict[str, object], fragment: str
) -> None:
    with pytest.raises(CommandError) as caught:
        tw.estimate_verify_weights(np.zeros((2, 1)), np.zeros((2, 1)), **kwargs)
    assert caught.value.code.name == "kInvalidArgument"
    assert fragment in caught.value.message


@pytest.mark.parametrize(
    ("train", "verify", "fragment"),
    [
        (np.zeros(3), np.zeros((2, 1)), "two-dimensional"),
        (np.zeros((2, 1)), np.zeros((2, 2)), "feature columns"),
    ],
)
def test_estimate_rejects_mismatched_matrices(
    train: np.ndarray, verify: np.ndarray, fragment: str
) -> None:
    with pytest.raises(CommandError) as caught:
        tw.estimate_verify_weights(train, verify)
    assert caught.value.code.name == "kInvalidArgument"
    assert fragment in caught.value.message


def test_parse_target_weighting_accepts_every_option() -> None:
    assert tw.parse_target_weighting(None) == {}
    cleaned = tw.parse_target_weighting(
        {
            "alpha": 0.4,
            "max_weight": 3,
            "classifier": "logistic_regression",
            "C": 0.5,
            "max_iter": 50,
        }
    )
    assert cleaned == {
        "alpha": 0.4,
        "max_weight": 3.0,
        "classifier": "logistic_regression",
        "C": 0.5,
        "max_iter": 50,
    }
    assert cleaned["alpha"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        (["alpha"], "JSON object"),
        ({"nope": 1}, "unknown"),
        ({"classifier": "tree"}, "classifier"),
        ({"C": 0}, "positive"),
        ({"max_iter": 0}, "max_iter"),
    ],
)
def test_parse_target_weighting_rejects_bad_options(
    raw: object, fragment: str
) -> None:
    with pytest.raises(CommandError) as caught:
        tw.parse_target_weighting(raw)
    assert caught.value.code.name == "kInvalidArgument"
    assert fragment in caught.value.message


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("target_weighted_accuracy", 0.5),
        ("target_weighted_balanced_accuracy", 0.45238095),
        ("target_weighted_precision_macro", 0.45833333),
        ("target_weighted_recall_macro", 0.45238095),
        ("target_weighted_f1_macro", 0.45054945),
        ("target_weighted_f1_weighted", 0.51648352),
    ],
)
def test_weighted_metrics_match_a_hand_computed_example(
    name: str, expected: float
) -> None:
    truth = [0, 0, 1, 1]
    predicted = [0, 1, 0, 1]
    weights = [1, 2, 3, 4]
    value = tw.weighted_metric(name, truth, predicted, weights)
    assert value == pytest.approx(expected, rel=1e-6)
    assert 0.0 <= value <= 1.0


def test_weighted_verify_score_reads_only_the_verify_rows() -> None:
    evaluations = [
        {"split": "train", "row": 0, "label_index": 1, "predicted_index": 0},
        {"split": "verify", "row": 0, "label_index": 0, "predicted_index": 0},
        {"split": "verify", "row": 1, "label_index": 0, "predicted_index": 1},
        {"split": "verify", "row": 2, "label_index": 1, "predicted_index": 0},
        {"split": "verify", "row": 3, "label_index": 1, "predicted_index": 1},
        {"split": "test", "row": 0, "label_index": 0, "predicted_index": 1},
    ]
    weights = [1.0, 2.0, 3.0, 4.0]
    assert tw.weighted_verify_score(
        "target_weighted_accuracy", evaluations, weights
    ) == pytest.approx(0.5)
    assert tw.weighted_verify_score(
        "target_weighted_balanced_accuracy", evaluations, weights
    ) == pytest.approx(0.45238095, rel=1e-6)
