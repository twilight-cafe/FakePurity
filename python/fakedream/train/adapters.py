"""Estimator adapters for scikit-learn, LightGBM and XGBoost.

Each adapter exposes the same four methods - ``fit``, ``predict``, ``predict_proba``
and ``export`` - plus a module level ``restore``.  The trainer only ever talks to this
interface, which is what lets one training loop cover every library.
"""

from __future__ import annotations

import pickle
from typing import Any, Optional, Sequence

import numpy as np

from ..errors import algorithm_unavailable, training_failed

PICKLE_PROTOCOL = 4


def _parse_floats(text: str, field: str) -> Optional[list[float]]:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    try:
        return [float(part) for part in cleaned.split(",") if part.strip()]
    except ValueError as exc:
        raise training_failed(f"{field} must be a comma separated list of numbers", text) from exc


def _parse_ints(text: str, field: str) -> list[int]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    try:
        return [int(part) for part in cleaned.split(",") if part.strip()]
    except ValueError as exc:
        raise training_failed(f"{field} must be a comma separated list of integers", text) from exc


class SklearnEstimator:
    library = "sklearn"

    def __init__(self, algorithm: str, params: dict[str, Any], *, seed: int, threads: int) -> None:
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self._model: Any = None
        self._n_classes = 0
    # -- construction ---------------------------------------------------
    def _build(self, n_classes: int) -> Any:
        from sklearn import ensemble, linear_model, naive_bayes, neighbors, neural_network, svm, tree

        params = self.params
        class_weight = None if params.get("class_weight", "none") == "none" else "balanced"
        tolerance = params.get("tol", 0.0001)
        if self.algorithm == "logistic_regression":
            penalty = params.get("penalty", "l2")
            penalty = None if penalty == "none" else penalty
            solver = params.get("solver", "lbfgs")
            kwargs: dict[str, Any] = {
                "C": params.get("C", 1.0),
                "solver": solver,
                "max_iter": params.get("max_iter", 200),
                "tol": tolerance,
                "random_state": self.seed,
                "n_jobs": self.threads,
            }
            if solver == "liblinear":
                penalty = "l2" if penalty in (None, "elasticnet") else penalty
            # ``penalty=None`` really disables the penalty.  Omitting the key
            # would silently fall back to scikit-learn's default L2.
            kwargs["penalty"] = penalty
            if penalty == "elasticnet":
                kwargs["l1_ratio"] = 0.5
            if class_weight is not None:
                kwargs["class_weight"] = class_weight
            return linear_model.LogisticRegression(**kwargs)
        if self.algorithm in ("lmt", "lmt_leaf"):
            from .lmt import LogisticModelTree

            return LogisticModelTree(
                variant="path" if self.algorithm == "lmt" else "leaf",
                max_depth=params.get("max_depth", 4),
                min_samples_split=params.get("min_samples_split", 40),
                min_samples_leaf=params.get("min_samples_leaf", 20),
                criterion=params.get("criterion", "log_loss"),
                C=params.get("C", 0.1),
                penalty=params.get("penalty", "l2"),
                solver=params.get("solver", "lbfgs"),
                max_iter=params.get("max_iter", 200),
                tol=params.get("tol", 0.0001),
                class_weight=params.get("class_weight", "none"),
                leaf_smoothing=params.get("leaf_smoothing", 0.0),
                random_state=self.seed,
            )
        if self.algorithm == "knn":
            metric = params.get("metric", "minkowski")
            return neighbors.KNeighborsClassifier(
                n_neighbors=params.get("n_neighbors", 5),
                weights=params.get("weights", "uniform"),
                metric=metric,
                p=params.get("p", 2.0),
                n_jobs=self.threads,
            )
        if self.algorithm == "decision_tree":
            depth = params.get("max_depth", 0) or None
            return tree.DecisionTreeClassifier(
                max_depth=depth,
                min_samples_split=params.get("min_samples_split", 2),
                min_samples_leaf=params.get("min_samples_leaf", 1),
                criterion=params.get("criterion", "gini"),
                class_weight=class_weight,
                random_state=self.seed,
            )
        if self.algorithm in ("random_forest", "extra_trees"):
            depth = params.get("max_depth", 0) or None
            features = params.get("max_features", "sqrt")
            features = None if features == "all" else features
            factory = (
                ensemble.RandomForestClassifier
                if self.algorithm == "random_forest"
                else ensemble.ExtraTreesClassifier
            )
            kwargs = {
                "n_estimators": params.get("n_estimators", 200),
                "max_depth": depth,
                "min_samples_split": params.get("min_samples_split", 2),
                "min_samples_leaf": params.get("min_samples_leaf", 1),
                "max_features": features,
                "class_weight": class_weight,
                "random_state": self.seed,
                "n_jobs": self.threads,
            }
            if self.algorithm == "random_forest":
                kwargs["bootstrap"] = params.get("bootstrap", True)
            return factory(**kwargs)
        if self.algorithm == "gradient_boosting":
            return ensemble.GradientBoostingClassifier(
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 3),
                subsample=params.get("subsample", 1.0),
                random_state=self.seed,
            )
        if self.algorithm == "naive_bayes":
            prior = _parse_floats(params.get("class_prior", ""), "class_prior")
            return naive_bayes.GaussianNB(
                var_smoothing=params.get("var_smoothing", 1e-9), priors=prior
            )
        if self.algorithm == "mlp":
            hidden = _parse_ints(params.get("hidden_sizes", "64,32"), "hidden_sizes") or [64, 32]
            return neural_network.MLPClassifier(
                hidden_layer_sizes=tuple(hidden),
                activation=params.get("activation", "relu"),
                alpha=params.get("alpha", 0.0001),
                learning_rate_init=params.get("learning_rate_init", 0.001),
                max_iter=params.get("max_iter", 400),
                batch_size=params.get("batch_size", 32),
                early_stopping=params.get("early_stopping", False),
                random_state=self.seed,
            )
        if self.algorithm == "svm":
            gamma = params.get("gamma", "scale")
            try:
                gamma_value: Any = float(gamma)
            except (TypeError, ValueError):
                gamma_value = gamma
            return svm.SVC(
                C=params.get("C", 1.0),
                kernel=params.get("kernel", "rbf"),
                gamma=gamma_value,
                degree=params.get("degree", 3),
                class_weight=class_weight,
                probability=True,
                random_state=self.seed,
            )
        raise algorithm_unavailable(f"sklearn/{self.algorithm} is not implemented")

    # -- protocol -------------------------------------------------------
    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        self._n_classes = int(len(np.unique(y)))
        model = self._build(self._n_classes)
        try:
            if sample_weight is None:
                model.fit(X, y)
            else:
                model.fit(X, y, sample_weight=sample_weight)
        except Exception as exc:  # noqa: BLE001 - surfaced with context
            raise training_failed(f"sklearn/{self.algorithm} failed to fit", str(exc)) from exc
        self._model = model
        self._assert_finite_parameters()

    def _assert_finite_parameters(self) -> None:
        """A diverged optimiser can return NaN coefficients while fit succeeds."""

        model = self._model
        arrays = []
        for name in ("coef_", "intercept_"):
            value = getattr(model, name, None)
            if value is not None:
                arrays.append(np.asarray(value, dtype=float))
        coefficients = getattr(model, "coefs_", None)
        if isinstance(coefficients, (list, tuple)):
            arrays.extend(np.asarray(item, dtype=float) for item in coefficients)
        for array in arrays:
            if not np.isfinite(array).all():
                raise training_failed(
                    f"sklearn/{self.algorithm} produced non-finite coefficients",
                    "the optimiser diverged; add the built-in scale step "
                    "(method=standard) after the split, raise max_iter or lower tol",
                )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X), dtype=int)

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        if not hasattr(self._model, "predict_proba"):
            return None
        proba = self._model.predict_proba(X)
        classes = list(getattr(self._model, "classes_", []))
        return np.asarray(proba), classes

    def export(self) -> tuple[str, bytes]:
        return "sklearn", pickle.dumps(self._model, protocol=PICKLE_PROTOCOL)


class LightGBMEstimator:
    library = "lightgbm"

    def __init__(self, algorithm: str, params: dict[str, Any], *, seed: int, threads: int) -> None:
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self._booster: Any = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise algorithm_unavailable("lightgbm is not installed") from exc
        params = self.params
        kwargs: dict[str, Any] = {
            "verbosity": -1,
            "seed": self.seed,
            "num_threads": self.threads,
            "deterministic": True,
            "force_col_wise": True,
            "n_estimators": params.get("n_estimators", 200),
            "learning_rate": params.get("learning_rate", 0.1),
            "min_child_samples": params.get("min_child_samples", 5),
            # ``dart`` declares num_leaves too; setting it only in the gbdt branch
            # left the dart model at the library default of 31.
            "num_leaves": params.get("num_leaves", 31),
        }
        if self.algorithm == "dart":
            kwargs["boosting_type"] = "dart"
            kwargs["drop_rate"] = params.get("drop_rate", 0.1)
        else:
            kwargs["max_depth"] = params.get("max_depth", 0)
            kwargs["subsample"] = params.get("subsample", 1.0)
            kwargs["subsample_freq"] = 1 if params.get("subsample", 1.0) < 1.0 else 0
            kwargs["colsample_bytree"] = params.get("colsample_bytree", 1.0)
            kwargs["reg_alpha"] = params.get("reg_alpha", 0.0)
            kwargs["reg_lambda"] = params.get("reg_lambda", 0.0)
        if params.get("class_weight", "none") == "balanced":
            kwargs["class_weight"] = "balanced"
        try:
            model = lgb.LGBMClassifier(**kwargs)
            model.fit(X, y, sample_weight=sample_weight)
        except Exception as exc:  # noqa: BLE001
            raise training_failed(f"lightgbm/{self.algorithm} failed to fit", str(exc)) from exc
        self._booster = model.booster_

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.asarray(np.argmax(proba[0], axis=1), dtype=int)

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        raw = self._booster.predict(X)
        array = np.asarray(raw)
        if array.ndim == 1:
            array = np.column_stack([1.0 - array, array])
        return array, list(range(array.shape[1]))

    def export(self) -> tuple[str, bytes]:
        return "lgbm_text", self._booster.model_to_string().encode("utf-8")


class XGBoostEstimator:
    library = "xgboost"

    def __init__(self, algorithm: str, params: dict[str, Any], *, seed: int, threads: int) -> None:
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self._booster: Any = None
        self._n_classes = 0

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        try:
            import xgboost as xgb
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise algorithm_unavailable("xgboost is not installed") from exc
        self._n_classes = int(len(np.unique(y)))
        params = self.params
        model = xgb.XGBClassifier(
            n_estimators=params.get("n_estimators", 200),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 6),
            min_child_weight=params.get("min_child_weight", 1.0),
            subsample=params.get("subsample", 1.0),
            colsample_bytree=params.get("colsample_bytree", 1.0),
            reg_alpha=params.get("reg_alpha", 0.0),
            reg_lambda=params.get("reg_lambda", 1.0),
            gamma=params.get("gamma", 0.0),
            objective="multi:softprob" if self._n_classes > 2 else "binary:logistic",
            eval_metric="mlogloss" if self._n_classes > 2 else "logloss",
            tree_method="hist",
            n_jobs=self.threads,
            random_state=self.seed,
            verbosity=0,
        )
        try:
            model.fit(X, y, sample_weight=sample_weight)
        except Exception as exc:  # noqa: BLE001
            raise training_failed(f"xgboost/{self.algorithm} failed to fit", str(exc)) from exc
        self._booster = model.get_booster()

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba, _ = self.predict_proba(X)
        return np.asarray(np.argmax(proba, axis=1), dtype=int)

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        import xgboost as xgb

        matrix = xgb.DMatrix(X)
        raw = self._booster.predict(matrix)
        array = np.asarray(raw)
        if array.ndim == 1:
            array = np.column_stack([1.0 - array, array])
        return array, list(range(array.shape[1]))

    def export(self) -> tuple[str, bytes]:
        return "xgb_json", bytes(self._booster.save_raw(raw_format="json"))


class ConstantEstimator:
    """Always answers with one label: the floor every real model has to beat.

    The value is a label name, so the model is readable in the catalogue; an
    empty value means "the most frequent label in the training split".
    """

    library = "sklearn"

    def __init__(
        self,
        algorithm: str,
        params: dict[str, Any],
        *,
        seed: int,
        threads: int,
        labels: Sequence[str],
    ) -> None:
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self.labels = list(labels)
        self._index = 0

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        requested = str(self.params.get("value") or "").strip()
        if requested:
            if requested not in self.labels:
                raise training_failed(
                    f"'{requested}' is not a label of this hand-off",
                    "value must be one of: " + ", ".join(self.labels),
                )
            self._index = self.labels.index(requested)
            return
        counts = np.bincount(np.asarray(y, dtype=int), minlength=len(self.labels))
        self._index = int(np.argmax(counts))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._index, dtype=int)

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        matrix = np.zeros((len(X), len(self.labels)), dtype=float)
        matrix[:, self._index] = 1.0
        return matrix, list(range(len(self.labels)))

    def export(self) -> tuple[str, bytes]:
        return "sklearn", pickle.dumps(self, protocol=PICKLE_PROTOCOL)


class PreviousEstimator:
    """Copies the label of the row before: the naive persistence forecast.

    The previous label arrives as the last label-history feature of the window,
    so the model only needs that column's position; it learns nothing else.  A
    window without label history cannot express this model, and the trainer
    refuses to build it.
    """

    library = "sklearn"

    def __init__(
        self,
        algorithm: str,
        params: dict[str, Any],
        *,
        seed: int,
        threads: int,
        labels: Sequence[str],
        column: int,
    ) -> None:
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self.labels = list(labels)
        self.column = int(column)
        self._fallback = 0

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        counts = np.bincount(np.asarray(y, dtype=int), minlength=len(self.labels))
        self._fallback = int(np.argmax(counts))
        requested = str(self.params.get("fallback") or "").strip()
        if requested:
            if requested not in self.labels:
                raise training_failed(
                    f"'{requested}' is not a label of this hand-off",
                    "fallback must be one of: " + ", ".join(self.labels),
                )
            self._fallback = self.labels.index(requested)

    def predict(self, X: np.ndarray) -> np.ndarray:
        history = np.asarray(X[:, self.column], dtype=float)
        answer = np.full(len(X), self._fallback, dtype=int)
        known = np.isfinite(history)
        answer[known] = history[known].astype(int)
        return answer

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        predicted = self.predict(X)
        matrix = np.zeros((len(predicted), len(self.labels)), dtype=float)
        matrix[np.arange(len(predicted)), predicted] = 1.0
        return matrix, list(range(len(self.labels)))

    def export(self) -> tuple[str, bytes]:
        return "sklearn", pickle.dumps(self, protocol=PICKLE_PROTOCOL)
