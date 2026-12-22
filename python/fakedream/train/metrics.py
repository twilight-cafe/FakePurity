"""Classification metrics, computed by FakeDream rather than copied from a library.

The confusion matrix is always *rows = truth, columns = prediction* and the class
order is the label vocabulary stored in the model envelope, so every number in the
API can be traced back to the same matrix.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from sklearn import metrics as skmetrics

METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "log_loss",
    "roc_auc_ovr",
    "mcc",
    "kappa",
)

#: Metrics the search can score with target weights.  They are not part of the
#: model's stored metric block: ``train`` always reports the unweighted numbers.
TARGET_WEIGHTED_METRIC_NAMES = (
    "target_weighted_accuracy",
    "target_weighted_balanced_accuracy",
    "target_weighted_precision_macro",
    "target_weighted_recall_macro",
    "target_weighted_f1_macro",
    "target_weighted_f1_weighted",
)


def _safe(value: float) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 6)


def compute(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[str],
    proba: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    classes = list(range(len(labels)))
    truth = np.asarray(list(y_true), dtype=int)
    predicted = np.asarray(list(y_pred), dtype=int)
    if truth.size == 0:
        return {
            "rows": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "f1_weighted": None,
            "mcc": None,
            "kappa": None,
            "log_loss": None,
            "roc_auc_ovr": None,
            "confusion_matrix": [[0] * len(classes) for _ in classes],
            "labels": list(labels),
        }
    matrix = skmetrics.confusion_matrix(truth, predicted, labels=classes)
    payload: dict[str, Any] = {
        "rows": int(truth.size),
        "accuracy": _safe(skmetrics.accuracy_score(truth, predicted)),
        "balanced_accuracy": _safe(
            skmetrics.balanced_accuracy_score(truth, predicted)
        ),
        "precision_macro": _safe(
            skmetrics.precision_score(
                truth, predicted, labels=classes, average="macro", zero_division=0
            )
        ),
        "recall_macro": _safe(
            skmetrics.recall_score(
                truth, predicted, labels=classes, average="macro", zero_division=0
            )
        ),
        "f1_macro": _safe(
            skmetrics.f1_score(
                truth, predicted, labels=classes, average="macro", zero_division=0
            )
        ),
        "f1_weighted": _safe(
            skmetrics.f1_score(
                truth, predicted, labels=classes, average="weighted", zero_division=0
            )
        ),
        "mcc": _safe(skmetrics.matthews_corrcoef(truth, predicted)),
        "kappa": _safe(skmetrics.cohen_kappa_score(truth, predicted)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "labels": list(labels),
    }
    payload["log_loss"] = _log_loss(truth, proba, classes)
    payload["roc_auc_ovr"] = _roc_auc(truth, proba, classes)
    return payload


def _log_loss(truth: np.ndarray, proba: Optional[np.ndarray], classes: list[int]) -> Optional[float]:
    if (
        proba is None
        or proba.size == 0
        or proba.ndim != 2
        or proba.shape[1] != len(classes)
    ):
        return None
    totals = proba.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    normalised = proba / totals
    try:
        return _safe(skmetrics.log_loss(truth, normalised, labels=classes))
    except ValueError:
        return None


def _roc_auc(truth: np.ndarray, proba: Optional[np.ndarray], classes: list[int]) -> Optional[float]:
    if (
        proba is None
        or proba.size == 0
        or len(classes) < 2
        or proba.ndim != 2
        or proba.shape[1] != len(classes)
    ):
        return None
    try:
        if len(classes) == 2:
            return _safe(skmetrics.roc_auc_score(truth, proba[:, 1]))
        return _safe(
            skmetrics.roc_auc_score(
                truth, proba, multi_class="ovr", labels=classes, average="macro"
            )
        )
    except ValueError:
        return None
