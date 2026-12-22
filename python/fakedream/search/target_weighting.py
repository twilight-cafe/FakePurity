"""Target-weighted verification weights (TWCV).

The target distribution is the **pooled train+verify** distribution:

    p_target(x) = alpha * p_train(x) + (1 - alpha) * p_verify(x)

with ``alpha = n_train / (n_train + n_verify)`` unless the caller supplies one.
A domain classifier is fitted on the feature matrices only (train rows are class
1, verify rows are class 0) with balanced class priors, so its posterior is
``g(x) = P(train | x)`` under equal priors and the density ratio is
``r(x) = p_train(x) / p_verify(x) = g(x) / (1 - g(x))``.  The weight of a verify
row is then ``w(x) = alpha * r(x) + (1 - alpha)``.

Clipping choice: ``r`` is clipped to ``[0, max_weight]`` and ``w`` is clipped to
``[0, max_weight]`` *before* the final mean-1 rescaling.  The rescaling itself
can lift a weight above ``max_weight`` when the mean is below one; the cap is a
pre-normalisation guard against a single saturated row, not a post-condition.

Test is never read: the function only receives the train and verify matrices.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from sklearn import metrics as skmetrics
from sklearn.linear_model import LogisticRegression

from ..errors import invalid
from ..train.metrics import TARGET_WEIGHTED_METRIC_NAMES

DEFAULT_MAX_WEIGHT = 10.0
DEFAULT_C = 1.0
DEFAULT_MAX_ITER = 1000
CLASSIFIER = "logistic_regression"

_OPTION_KEYS = ("alpha", "max_weight", "classifier", "C", "max_iter")


def _finite(raw: Any, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise invalid(f"target_weighting '{name}' must be a number", repr(raw))
    try:
        value = float(raw)
    except OverflowError as exc:
        raise invalid(
            f"target_weighting '{name}' must be a finite number", repr(raw)
        ) from exc
    if not math.isfinite(value):
        raise invalid(
            f"target_weighting '{name}' must be a finite number", repr(raw)
        )
    return value


def _alpha(raw: Any) -> float:
    value = _finite(raw, "alpha")
    if not 0.0 <= value <= 1.0:
        raise invalid("target_weighting 'alpha' must be in [0, 1]", str(value))
    return value


def _max_weight(raw: Any) -> float:
    value = _finite(raw, "max_weight")
    if value < 1.0:
        raise invalid("target_weighting 'max_weight' must be at least 1", str(value))
    return value


def _positive(raw: Any, name: str) -> float:
    value = _finite(raw, name)
    if value <= 0.0:
        raise invalid(f"target_weighting '{name}' must be positive", str(value))
    return value


def _max_iter(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise invalid("target_weighting 'max_iter' must be an integer", repr(raw))
    if raw < 1:
        raise invalid("target_weighting 'max_iter' must be at least 1", str(raw))
    return raw


def parse_target_weighting(raw: Any) -> dict[str, Any]:
    """Validate the ``target_weighting`` option; ``None`` means "not supplied"."""

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise invalid("target_weighting must be a JSON object", repr(raw))
    unknown = [key for key in raw if key not in _OPTION_KEYS]
    if unknown:
        raise invalid(
            "unknown target_weighting key(s): " + ", ".join(unknown),
            "accepted: " + ", ".join(_OPTION_KEYS),
        )
    cleaned: dict[str, Any] = {}
    if "alpha" in raw:
        cleaned["alpha"] = _alpha(raw["alpha"])
    if "max_weight" in raw:
        cleaned["max_weight"] = _max_weight(raw["max_weight"])
    if "classifier" in raw:
        if raw["classifier"] != CLASSIFIER:
            raise invalid(
                "target_weighting 'classifier' must be 'logistic_regression'",
                repr(raw["classifier"]),
            )
        cleaned["classifier"] = CLASSIFIER
    if "C" in raw:
        cleaned["C"] = _positive(raw["C"], "C")
    if "max_iter" in raw:
        cleaned["max_iter"] = _max_iter(raw["max_iter"])
    return cleaned


def estimate_verify_weights(
    train_X: Any,
    verify_X: Any,
    alpha: Optional[float] = None,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    classifier: str = CLASSIFIER,
    C: float = DEFAULT_C,
    max_iter: int = DEFAULT_MAX_ITER,
) -> np.ndarray:
    """Return the target-probability weight of every verify row, mean 1.

    ``alpha=None`` uses the empirical pooled distribution
    ``n_train / (n_train + n_verify)``.  A class that is absent (an empty split)
    cannot be separated by the domain classifier, so the weights fall back to
    ``1`` -- the unweighted verify distribution.
    """

    checked_alpha = None if alpha is None else _alpha(alpha)
    checked_max = _max_weight(max_weight)
    if classifier != CLASSIFIER:
        raise invalid(
            "target_weighting 'classifier' must be 'logistic_regression'",
            repr(classifier),
        )
    checked_c = _positive(C, "C")
    checked_iter = _max_iter(max_iter)

    train = np.asarray(train_X, dtype=float)
    verify = np.asarray(verify_X, dtype=float)
    if train.ndim != 2 or verify.ndim != 2:
        raise invalid(
            "target weighting needs two-dimensional feature matrices",
            f"train {train.shape}, verify {verify.shape}",
        )
    if train.shape[1] != verify.shape[1]:
        raise invalid(
            "target weighting needs the same feature columns in train and verify",
            f"{train.shape[1]} against {verify.shape[1]}",
        )
    n_train = train.shape[0]
    n_verify = verify.shape[0]
    if n_train == 0 or n_verify == 0:
        return np.ones(n_verify, dtype=float)
    if checked_alpha is None:
        checked_alpha = n_train / float(n_train + n_verify)

    # A missing or infinite feature would make the fit fail; the platform fills
    # numerical columns, so zero is the same neutral stand-in it uses elsewhere.
    train = np.nan_to_num(train, nan=0.0, posinf=0.0, neginf=0.0)
    verify = np.nan_to_num(verify, nan=0.0, posinf=0.0, neginf=0.0)
    features = np.vstack([train, verify])
    domain = np.concatenate(
        [np.ones(n_train, dtype=int), np.zeros(n_verify, dtype=int)]
    )
    estimator = LogisticRegression(
        class_weight="balanced",
        C=checked_c,
        max_iter=checked_iter,
        solver="lbfgs",
    )
    estimator.fit(features, domain)
    positive = list(estimator.classes_).index(1)
    probabilities = np.asarray(estimator.predict_proba(verify), dtype=float)[
        :, positive
    ]
    # A non-finite posterior is a broken fit, not evidence: treat it as the
    # balanced-prior midpoint, which leaves that row's weight at alpha * 1 +
    # (1 - alpha) before clipping.
    probabilities = np.where(np.isfinite(probabilities), probabilities, 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = probabilities / (1.0 - probabilities)
    # Saturation gives ratio 0 (g == 0) or infinity (g == 1); the infinity is
    # capped and a zero ratio is left alone so alpha == 1 can still mean
    # "ignore this row" instead of silently becoming a constant.
    ratio = np.where(np.isfinite(ratio), ratio, checked_max)
    ratio = np.clip(ratio, 0.0, checked_max)
    weights = checked_alpha * ratio + (1.0 - checked_alpha)
    weights = np.clip(weights, 0.0, checked_max)
    mean = float(weights.mean())
    if not math.isfinite(mean) or mean <= 0.0:
        return np.ones(n_verify, dtype=float)
    return weights / mean


def target_weighted_accuracy(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.accuracy_score(y_true, y_pred, sample_weight=sample_weight)
    )


def target_weighted_balanced_accuracy(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.balanced_accuracy_score(
            y_true, y_pred, sample_weight=sample_weight
        )
    )


def target_weighted_precision_macro(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.precision_score(
            y_true,
            y_pred,
            average="macro",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


def target_weighted_recall_macro(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.recall_score(
            y_true,
            y_pred,
            average="macro",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


def target_weighted_f1_macro(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.f1_score(
            y_true,
            y_pred,
            average="macro",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


def target_weighted_f1_weighted(
    y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    return float(
        skmetrics.f1_score(
            y_true,
            y_pred,
            average="weighted",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


WEIGHTED_METRIC_FUNCTIONS = {
    "target_weighted_accuracy": target_weighted_accuracy,
    "target_weighted_balanced_accuracy": target_weighted_balanced_accuracy,
    "target_weighted_precision_macro": target_weighted_precision_macro,
    "target_weighted_recall_macro": target_weighted_recall_macro,
    "target_weighted_f1_macro": target_weighted_f1_macro,
    "target_weighted_f1_weighted": target_weighted_f1_weighted,
}


def weighted_metric(
    name: str, y_true: Any, y_pred: Any, sample_weight: Any
) -> float:
    """Score one target-weighted metric; ``name`` must be a declared metric."""

    return WEIGHTED_METRIC_FUNCTIONS[name](y_true, y_pred, sample_weight)


def weighted_verify_score(
    name: str, evaluations: Any, weights: Any
) -> float:
    """Score the verify rows of a training outcome with precomputed weights."""

    rows = [entry for entry in evaluations if entry["split"] == "verify"]
    truth = [entry["label_index"] for entry in rows]
    predicted = [entry["predicted_index"] for entry in rows]
    index = np.asarray([entry["row"] for entry in rows], dtype=int)
    return weighted_metric(
        name, truth, predicted, np.asarray(weights, dtype=float)[index]
    )


__all__ = [
    "CLASSIFIER",
    "DEFAULT_C",
    "DEFAULT_MAX_ITER",
    "DEFAULT_MAX_WEIGHT",
    "TARGET_WEIGHTED_METRIC_NAMES",
    "WEIGHTED_METRIC_FUNCTIONS",
    "estimate_verify_weights",
    "parse_target_weighting",
    "weighted_metric",
    "weighted_verify_score",
]
