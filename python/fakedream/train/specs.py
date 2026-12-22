"""Algorithm catalogue: libraries, algorithms and their open parameter tables.

Four mature libraries back the trainers:

* ``sklearn`` - logistic regression, k-NN, trees, forests, boosting, naive Bayes,
  MLP and SVM;
* ``lightgbm`` - gradient boosting (``gbdt``) and ``dart``;
* ``xgboost`` - gradient boosting;
* ``torch`` - sequence models over the window: LSTM, GRU, Transformer, Mamba and xLSTM.

Every parameter is declared once here; the catalogue endpoint, request validation and
the hyper-parameter search space all derive from these declarations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..errors import invalid
from ..spec import ParamSpec, coerce_document
from .metrics import TARGET_WEIGHTED_METRIC_NAMES

LIBRARIES: tuple[str, ...] = ("sklearn", "lightgbm", "xgboost", "torch")

_COMMON_CLASSIFICATION = (
    ParamSpec("class_weight", "string", default="none", choices=("none", "balanced"), description="reweight classes"),
)

_LMT_TREE = (
    ParamSpec("max_depth", "integer", default=4, minimum=0, maximum=200, description="tree depth; 0 = unlimited"),
    ParamSpec("min_samples_split", "integer", default=40, minimum=2, description="minimum rows to split"),
    ParamSpec("min_samples_leaf", "integer", default=20, minimum=1, description="minimum rows per leaf"),
    ParamSpec(
        "criterion",
        "string",
        default="log_loss",
        choices=("gini", "entropy", "log_loss"),
        description="split criterion used to grow the partition",
    ),
)

_LMT_LOGISTIC = (
    ParamSpec("C", "number", default=0.1, minimum=0.0, description="inverse regularisation strength"),
    ParamSpec("penalty", "string", default="l2", choices=("l2", "l1", "elasticnet", "none"), description="regularisation"),
    ParamSpec("solver", "string", default="lbfgs", choices=("lbfgs", "liblinear", "saga", "newton-cg"), description="optimiser"),
    ParamSpec("max_iter", "integer", default=200, minimum=1, maximum=100000, description="solver iterations"),
    ParamSpec("tol", "number", default=0.0001, minimum=0.0, description="convergence tolerance"),
    *_COMMON_CLASSIFICATION,
)


@dataclass
class AlgorithmSpec:
    library: str
    name: str
    summary: str
    params: tuple[ParamSpec, ...] = ()
    device_aware: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "library": self.library,
            "algorithm": self.name,
            "summary": self.summary,
            "params": [spec.to_json() for spec in self.params],
            "device_aware": self.device_aware,
        }

    def defaults(self) -> dict[str, Any]:
        return {
            spec.name: spec.default
            for spec in self.params
            if spec.default is not None
        }

    def validate(self, raw: dict[str, Any]) -> dict[str, Any]:
        values, _ = coerce_document(
            self.params,
            raw,
            context=f"{self.library}/{self.name}",
            strict=True,
        )
        return values


TORCH_COMMON = (
    ParamSpec("hidden_size", "integer", default=32, minimum=1, maximum=4096, description="width of the recurrent/attention layers"),
    ParamSpec("num_layers", "integer", default=1, minimum=1, maximum=12, description="stacked layers"),
    ParamSpec("dropout", "number", default=0.0, minimum=0.0, maximum=0.95, description="dropout probability"),
    ParamSpec("learning_rate", "number", default=0.01, minimum=0.0, description="initial learning rate"),
    ParamSpec("epochs", "integer", default=60, minimum=1, maximum=5000, description="passes over the training rows"),
    ParamSpec("batch_size", "integer", default=32, minimum=1, maximum=100000, description="rows per gradient step"),
    ParamSpec("weight_decay", "number", default=0.0, minimum=0.0, description="L2 regularisation"),
    ParamSpec("optimizer", "string", default="adam", choices=("adam", "adamw", "sgd"), description="optimiser"),
    ParamSpec("patience", "integer", default=8, minimum=0, maximum=1000, description="early-stopping patience on a training hold-out"),
    ParamSpec("grad_clip", "number", default=1.0, minimum=0.0, description="gradient norm clip"),
    ParamSpec("device", "string", default="auto", choices=("auto", "cpu", "cuda"), description="torch device"),
)


def _spec(library: str, name: str, summary: str, params: Iterable[ParamSpec], device_aware: bool = False) -> AlgorithmSpec:
    return AlgorithmSpec(library, name, summary, tuple(params), device_aware)


ALGORITHMS: list[AlgorithmSpec] = [
    _spec(
        "sklearn",
        "logistic_regression",
        "linear baseline with L1/L2/elastic-net penalties",
        (
            ParamSpec("C", "number", default=1.0, minimum=0.0, description="inverse regularisation strength"),
            ParamSpec("penalty", "string", default="l2", choices=("l2", "l1", "elasticnet", "none"), description="regularisation"),
            ParamSpec("solver", "string", default="lbfgs", choices=("lbfgs", "liblinear", "saga", "newton-cg"), description="optimiser"),
            ParamSpec("max_iter", "integer", default=200, minimum=1, maximum=100000, description="solver iterations"),
            ParamSpec("tol", "number", default=0.0001, minimum=0.0, description="convergence tolerance"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "sklearn",
        "lmt",
        "logistic model tree: tree path indicators join one global logistic regression",
        _LMT_TREE + _LMT_LOGISTIC,
    ),
    _spec(
        "sklearn",
        "lmt_leaf",
        "leaf-wise logistic model tree: every leaf keeps its own logistic regression",
        _LMT_TREE + _LMT_LOGISTIC + (
            ParamSpec(
                "leaf_smoothing",
                "number",
                default=0.0,
                minimum=0.0,
                maximum=100.0,
                description="Laplace smoothing for single-class leaf priors",
            ),
        ),
    ),
    _spec(
        "sklearn",
        "knn",
        "k nearest neighbours on the scaled feature space",
        (
            ParamSpec("n_neighbors", "integer", default=5, minimum=1, maximum=1000, description="neighbours"),
            ParamSpec("weights", "string", default="uniform", choices=("uniform", "distance"), description="vote weighting"),
            ParamSpec("metric", "string", default="minkowski", choices=("euclidean", "manhattan", "chebyshev", "minkowski"), description="distance"),
            ParamSpec("p", "number", default=2.0, minimum=1.0, description="Minkowski power"),
            # KNeighborsClassifier has neither class_weight nor sample_weight in
            # fit; advertising class_weight made "balanced" train exactly like
            # "none".
        ),
    ),
    _spec(
        "sklearn",
        "decision_tree",
        "single CART tree, the interpretable baseline",
        (
            ParamSpec("max_depth", "integer", default=0, minimum=0, maximum=200, description="0 = unlimited"),
            ParamSpec("min_samples_split", "integer", default=2, minimum=2, description="minimum rows to split"),
            ParamSpec("min_samples_leaf", "integer", default=1, minimum=1, description="minimum rows per leaf"),
            ParamSpec("criterion", "string", default="gini", choices=("gini", "entropy", "log_loss"), description="split criterion"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "sklearn",
        "random_forest",
        "bagged trees with feature subsampling",
        (
            ParamSpec("n_estimators", "integer", default=200, minimum=1, maximum=5000, description="trees"),
            ParamSpec("max_depth", "integer", default=0, minimum=0, maximum=200, description="0 = unlimited"),
            ParamSpec("min_samples_split", "integer", default=2, minimum=2, description="minimum rows to split"),
            ParamSpec("min_samples_leaf", "integer", default=1, minimum=1, description="minimum rows per leaf"),
            ParamSpec("max_features", "string", default="sqrt", choices=("sqrt", "log2", "all"), description="features tried per split"),
            ParamSpec("bootstrap", "boolean", default=True, description="bootstrap sampling"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "sklearn",
        "extra_trees",
        "extremely randomised trees, faster and more decorrelated than a forest",
        (
            ParamSpec("n_estimators", "integer", default=200, minimum=1, maximum=5000, description="trees"),
            ParamSpec("max_depth", "integer", default=0, minimum=0, maximum=200, description="0 = unlimited"),
            ParamSpec("min_samples_leaf", "integer", default=1, minimum=1, description="minimum rows per leaf"),
            ParamSpec("max_features", "string", default="sqrt", choices=("sqrt", "log2", "all"), description="features tried per split"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "sklearn",
        "gradient_boosting",
        "classic gradient boosted trees from scikit-learn",
        (
            ParamSpec("n_estimators", "integer", default=100, minimum=1, maximum=5000, description="rounds"),
            ParamSpec("learning_rate", "number", default=0.1, minimum=0.0, maximum=10.0, description="shrinkage"),
            ParamSpec("max_depth", "integer", default=3, minimum=1, maximum=100, description="tree depth"),
            ParamSpec("subsample", "number", default=1.0, minimum=0.0, maximum=1.0, description="row subsampling"),
        ),
    ),
    _spec(
        "sklearn",
        "naive_bayes",
        "Gaussian naive Bayes, a very fast baseline",
        (
            ParamSpec("var_smoothing", "number", default=1e-9, minimum=0.0, description="variance floor"),
            ParamSpec("class_prior", "string", default="", description="comma separated priors, empty = learned"),
        ),
    ),
    _spec(
        "sklearn",
        "mlp",
        "feed-forward neural network (ANN)",
        (
            ParamSpec("hidden_sizes", "string", default="64,32", description="comma separated layer widths"),
            ParamSpec("activation", "string", default="relu", choices=("relu", "tanh", "logistic"), description="activation"),
            ParamSpec("alpha", "number", default=0.0001, minimum=0.0, description="L2 penalty"),
            ParamSpec("learning_rate_init", "number", default=0.001, minimum=0.0, description="initial learning rate"),
            ParamSpec("max_iter", "integer", default=400, minimum=1, maximum=100000, description="epochs"),
            ParamSpec("batch_size", "integer", default=32, minimum=1, description="rows per step"),
            ParamSpec("early_stopping", "boolean", default=False, description="hold out 10% for early stopping"),
        ),
    ),
    _spec(
        "sklearn",
        "svm",
        "support vector machine with an RBF kernel by default",
        (
            ParamSpec("C", "number", default=1.0, minimum=0.0, description="regularisation"),
            ParamSpec("kernel", "string", default="rbf", choices=("rbf", "linear", "poly", "sigmoid"), description="kernel"),
            ParamSpec("gamma", "string", default="scale", description="kernel width or 'scale'/'auto'"),
            ParamSpec("degree", "integer", default=3, minimum=1, description="polynomial degree"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "sklearn",
        "constant",
        "always answers one label; the floor every real model has to beat",
        (
            ParamSpec(
                "value",
                "string",
                default="",
                description="label to answer, empty = the most frequent training label",
            ),
        ),
    ),
    _spec(
        "sklearn",
        "previous",
        "repeats the label of the previous row (naive persistence forecast)",
        (
            ParamSpec(
                "fallback",
                "string",
                default="",
                description="label for the first row of a split, empty = the most frequent training label",
            ),
        ),
    ),
    _spec(
        "lightgbm",
        "gbdt",
        "LightGBM gradient boosted decision trees",
        (
            ParamSpec("n_estimators", "integer", default=200, minimum=1, maximum=20000, description="boosting rounds"),
            ParamSpec("learning_rate", "number", default=0.1, minimum=0.0, maximum=10.0, description="shrinkage"),
            ParamSpec("num_leaves", "integer", default=31, minimum=2, maximum=100000, description="leaves per tree"),
            ParamSpec("max_depth", "integer", default=0, minimum=0, maximum=200, description="0 = unlimited"),
            ParamSpec("min_child_samples", "integer", default=5, minimum=1, description="minimum rows per leaf"),
            ParamSpec("subsample", "number", default=1.0, minimum=0.0, maximum=1.0, description="row subsampling"),
            ParamSpec("colsample_bytree", "number", default=1.0, minimum=0.0, maximum=1.0, description="feature subsampling"),
            ParamSpec("reg_alpha", "number", default=0.0, minimum=0.0, description="L1 penalty"),
            ParamSpec("reg_lambda", "number", default=0.0, minimum=0.0, description="L2 penalty"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "lightgbm",
        "dart",
        "LightGBM with dropout (DART boosting)",
        (
            ParamSpec("n_estimators", "integer", default=200, minimum=1, maximum=20000, description="boosting rounds"),
            ParamSpec("learning_rate", "number", default=0.1, minimum=0.0, maximum=10.0, description="shrinkage"),
            ParamSpec("num_leaves", "integer", default=31, minimum=2, maximum=100000, description="leaves per tree"),
            ParamSpec("drop_rate", "number", default=0.1, minimum=0.0, maximum=1.0, description="dropout rate"),
            ParamSpec("min_child_samples", "integer", default=5, minimum=1, description="minimum rows per leaf"),
            *_COMMON_CLASSIFICATION,
        ),
    ),
    _spec(
        "xgboost",
        "gbdt",
        "XGBoost gradient boosted trees",
        (
            ParamSpec("n_estimators", "integer", default=200, minimum=1, maximum=20000, description="boosting rounds"),
            ParamSpec("learning_rate", "number", default=0.1, minimum=0.0, maximum=10.0, description="shrinkage"),
            ParamSpec("max_depth", "integer", default=6, minimum=1, maximum=100, description="tree depth"),
            ParamSpec("min_child_weight", "number", default=1.0, minimum=0.0, description="minimum hessian in a leaf"),
            ParamSpec("subsample", "number", default=1.0, minimum=0.0, maximum=1.0, description="row subsampling"),
            ParamSpec("colsample_bytree", "number", default=1.0, minimum=0.0, maximum=1.0, description="feature subsampling"),
            ParamSpec("reg_alpha", "number", default=0.0, minimum=0.0, description="L1 penalty"),
            ParamSpec("reg_lambda", "number", default=1.0, minimum=0.0, description="L2 penalty"),
            ParamSpec("gamma", "number", default=0.0, minimum=0.0, description="minimum loss reduction"),
        ),
    ),
    _spec("torch", "lstm", "LSTM over the window sequence", TORCH_COMMON + (
        ParamSpec("bidirectional", "boolean", default=False, description="run the sequence both ways"),
    ), device_aware=True),
    _spec("torch", "gru", "GRU over the window sequence", TORCH_COMMON + (
        ParamSpec("bidirectional", "boolean", default=False, description="run the sequence both ways"),
    ), device_aware=True),
    _spec("torch", "transformer", "Transformer encoder with positional encoding", TORCH_COMMON + (
        ParamSpec("nhead", "integer", default=4, minimum=1, maximum=32, description="attention heads"),
        ParamSpec("ff_multiplier", "integer", default=4, minimum=1, maximum=16, description="feed-forward width multiplier"),
    ), device_aware=True),
    _spec("torch", "mamba", "selective state-space model (Mamba block)", TORCH_COMMON + (
        ParamSpec("state_size", "integer", default=16, minimum=1, maximum=256, description="SSM state width"),
        ParamSpec("conv_width", "integer", default=4, minimum=1, maximum=16, description="depthwise convolution width"),
        ParamSpec("expand", "integer", default=2, minimum=1, maximum=8, description="inner expansion factor"),
    ), device_aware=True),
    _spec("torch", "xlstm", "extended LSTM with exponential gating and a matrix memory", TORCH_COMMON + (
        ParamSpec("heads", "integer", default=2, minimum=1, maximum=16, description="memory heads"),
        ParamSpec("ff_multiplier", "integer", default=2, minimum=1, maximum=16, description="feed-forward width multiplier"),
    ), device_aware=True),
]

INDEX: dict[tuple[str, str], AlgorithmSpec] = {
    (spec.library, spec.name): spec for spec in ALGORITHMS
}


def get_algorithm(library: str, algorithm: str) -> AlgorithmSpec:
    spec = INDEX.get((library, algorithm))
    if spec is None:
        available = ", ".join(f"{library}/{name}" for library, name in sorted(INDEX))
        raise invalid(
            f"algorithm '{library}/{algorithm}' is not known",
            "available: " + available,
        )
    return spec


def catalog() -> dict[str, Any]:
    combinations = [spec.describe() for spec in ALGORITHMS]
    return {
        "task": "classification",
        "libraries": [
            {
                "name": library,
                "algorithms": [spec.name for spec in ALGORITHMS if spec.library == library],
            }
            for library in LIBRARIES
        ],
        "algorithms": [
            {"name": spec.name, "library": spec.library, "summary": spec.summary}
            for spec in ALGORITHMS
        ],
        "combinations": combinations,
        "reserved_params": ["seed", "threads", "device"],
        "metrics": [
            "accuracy",
            "balanced_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "log_loss",
            "roc_auc_ovr",
            "mcc",
            "kappa",
            *TARGET_WEIGHTED_METRIC_NAMES,
        ],
    }
