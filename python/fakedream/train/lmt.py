"""Logistic model trees.

Two variants share one CART partition and differ in where the logistic
parameters live:

``path``
    The partition supplies leaf ``one-hot`` indicators.  A single logistic
    regression sees the original features *and* the path indicators, so the
    tree path is an extra feature block rather than a separate model.

``leaf``
    The partition only routes.  Every leaf is trained as its own logistic
    regression, and inference uses the parameters of the leaf the row reaches.

Leaves that contain a single class cannot fit a classifier; they keep a
smoothed class prior instead.  The object follows the small scikit-learn
protocol the trainer needs (``fit``, ``predict``, ``predict_proba``,
``classes_`` and ``n_features_in_``), so the existing pickle envelope and the
inference replay work unchanged.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

VARIANTS = ("path", "leaf")


def _logistic_kwargs(params: dict[str, Any], *, random_state: int) -> dict[str, Any]:
    penalty = params.get("penalty", "l2")
    penalty = None if penalty == "none" else penalty
    solver = params.get("solver", "lbfgs")
    if solver == "liblinear":
        penalty = "l2" if penalty in (None, "elasticnet") else penalty
    kwargs: dict[str, Any] = {
        "C": float(params.get("C", 0.1)),
        "solver": solver,
        "max_iter": int(params.get("max_iter", 200)),
        "tol": float(params.get("tol", 0.0001)),
        "random_state": random_state,
        "penalty": penalty,
    }
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = 0.5
    weight = str(params.get("class_weight", "none"))
    if weight != "none":
        kwargs["class_weight"] = weight
    return kwargs


def _tree_kwargs(params: dict[str, Any], *, random_state: int) -> dict[str, Any]:
    depth = int(params.get("max_depth", 4)) or None
    weight = str(params.get("class_weight", "none"))
    return {
        "max_depth": depth,
        "min_samples_split": int(params.get("min_samples_split", 40)),
        "min_samples_leaf": int(params.get("min_samples_leaf", 20)),
        "criterion": str(params.get("criterion", "log_loss")),
        "class_weight": None if weight == "none" else weight,
        "random_state": random_state,
    }


def _prior(counts: np.ndarray, smoothing: float) -> np.ndarray:
    total = float(counts.sum())
    if total <= 0:
        return np.full(len(counts), 1.0 / max(1, len(counts)))
    return (counts + float(smoothing)) / (total + float(smoothing) * len(counts))


class LogisticModelTree:
    def __init__(
        self,
        *,
        variant: str = "path",
        max_depth: int = 4,
        min_samples_split: int = 40,
        min_samples_leaf: int = 20,
        criterion: str = "log_loss",
        C: float = 0.1,
        penalty: str = "l2",
        solver: str = "lbfgs",
        max_iter: int = 200,
        tol: float = 0.0001,
        class_weight: str = "none",
        leaf_smoothing: float = 0.0,
        random_state: int = 0,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown LMT variant '{variant}'")
        self.variant = variant
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.leaf_smoothing = leaf_smoothing
        self.random_state = random_state

    # -- internal -------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "criterion": self.criterion,
            "C": self.C,
            "penalty": self.penalty,
            "solver": self.solver,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "class_weight": self.class_weight,
        }

    def _onehot(self, leaves: np.ndarray) -> np.ndarray:
        matrix = np.zeros((len(leaves), len(self.leaf_index_)), dtype=float)
        for row, leaf in enumerate(leaves):
            position = self.leaf_index_.get(int(leaf))
            if position is not None:
                matrix[row, position] = 1.0
        return matrix

    # -- scikit-learn protocol -----------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "LogisticModelTree":
        features = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int)
        if features.ndim != 2:
            raise ValueError("LMT expects a two-dimensional feature matrix")
        if len(features) != len(labels):
            raise ValueError("LMT features and labels have different row counts")
        if len(features) == 0:
            raise ValueError("LMT needs at least one training row")
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights is not None and len(weights) != len(labels):
            raise ValueError("LMT sample_weight has the wrong length")

        self.classes_ = np.unique(labels)
        self.n_features_in_ = int(features.shape[1])
        self._single_prior = None
        if len(self.classes_) <= 1:
            counts = np.array([1.0])
            self._single_prior = _prior(counts, self.leaf_smoothing)
            return self

        tree = DecisionTreeClassifier(**_tree_kwargs(self._params(), random_state=self.random_state))
        tree.fit(features, labels, sample_weight=weights)
        self.tree_ = tree
        leaves = np.asarray(tree.apply(features), dtype=int)
        self.leaf_ids_ = np.unique(leaves)

        if self.variant == "path":
            self.leaf_index_ = {int(leaf): position for position, leaf in enumerate(self.leaf_ids_)}
            design = np.hstack([features, self._onehot(leaves)])
            model = LogisticRegression(**_logistic_kwargs(self._params(), random_state=self.random_state))
            model.fit(design, labels, sample_weight=weights)
            self.global_model_ = model
            self.coef_ = model.coef_
            self.intercept_ = model.intercept_
            return self

        self.leaf_models_ = {}
        self.leaf_priors_ = {}
        positions = {int(label): index for index, label in enumerate(self.classes_)}
        for leaf in self.leaf_ids_:
            mask = leaves == leaf
            subset_labels = labels[mask]
            subset_weights = None if weights is None else weights[mask]
            counts = np.bincount(
                np.searchsorted(self.classes_, subset_labels),
                weights=subset_weights,
                minlength=len(self.classes_),
            ).astype(float)
            if len(np.unique(subset_labels)) >= 2 and int(mask.sum()) >= 2:
                model = LogisticRegression(
                    **_logistic_kwargs(self._params(), random_state=self.random_state)
                )
                model.fit(features[mask], subset_labels, sample_weight=subset_weights)
                self.leaf_models_[int(leaf)] = (
                    model,
                    np.asarray([positions[int(label)] for label in model.classes_], dtype=int),
                )
            else:
                self.leaf_priors_[int(leaf)] = _prior(counts, self.leaf_smoothing)

        coefficients = [model.coef_ for model, _positions in self.leaf_models_.values()]
        intercepts = [model.intercept_ for model, _positions in self.leaf_models_.values()]
        self.coef_ = np.vstack(coefficients) if coefficients else None
        self.intercept_ = np.concatenate(intercepts) if intercepts else None
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        features = np.asarray(X, dtype=float)
        if features.ndim != 2:
            raise ValueError("LMT expects a two-dimensional feature matrix")
        if self._single_prior is not None:
            return np.tile(self._single_prior, (len(features), 1))
        leaves = np.asarray(self.tree_.apply(features), dtype=int)
        if self.variant == "path":
            design = np.hstack([features, self._onehot(leaves)])
            return np.asarray(self.global_model_.predict_proba(design), dtype=float)
        probabilities = np.zeros((len(features), len(self.classes_)), dtype=float)
        for leaf in np.unique(leaves):
            rows = np.flatnonzero(leaves == leaf)
            entry = self.leaf_models_.get(int(leaf))
            if entry is not None:
                model, positions = entry
                probabilities[rows[:, None], positions[None, :]] = model.predict_proba(
                    features[rows]
                )
            else:
                probabilities[rows] = self.leaf_priors_[int(leaf)]
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
