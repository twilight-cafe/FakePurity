---
title: Training backends
description: The 21 algorithms of the Python workbench, their parameters, strict validation, the metric set, the model envelope and device handling.
---

`train` fits one or more classifiers on the hand-off database. The Python
implementation covers four libraries; every algorithm is described by a
`AlgorithmSpec` that drives validation, the catalogue endpoint and the search
space.

## Libraries and algorithms

| Library | Algorithms |
|---|---|
| `sklearn` | `logistic_regression`, `lmt`, `lmt_leaf`, `knn`, `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `naive_bayes`, `mlp`, `svm` |
| `lightgbm` | `gbdt`, `dart` |
| `xgboost` | `gbdt` |
| `torch` | `lstm`, `gru`, `transformer`, `mamba`, `xlstm` |

`train action=catalog` returns every combination with its parameter table
(`name`, `type`, `default`, `minimum`, `maximum`, `choices`, `description`) and a
`device_aware` flag.

## Parameter validation is strict

```json
{"command":"train","args":{"workspace":"demo","library":"sklearn",
                           "algorithm":"logistic_regression",
                           "params":{"C":0.5,"penalty":"l1"}}}
```

- A key that the algorithm does not declare is rejected (`kInvalidArgument`),
  naming the algorithm and the offending key.
- A value outside `minimum`/`maximum` or outside `choices` is rejected with the
  same code.
- Types are coerced: `"200"` becomes `200` for an integer parameter, `"true"`
  becomes `true` for a boolean.
- `seed`, `threads` and `device` are reserved and are **not** passed through
  `params`.

## scikit-learn

| Algorithm | Key parameters (defaults) |
|---|---|
| `logistic_regression` | `C` 1.0, `penalty` l2 (l2/l1/elasticnet/none), `solver` lbfgs (lbfgs/liblinear/saga/newton-cg), `max_iter` 200, `tol` 1e-4, `class_weight` none |
| `lmt` | tree `max_depth` 4 (0 = unlimited), `min_samples_split` 40, `min_samples_leaf` 20, `criterion` log_loss; logistic `C` 0.1, `penalty` l2, `solver` lbfgs, `max_iter` 200, `tol` 1e-4, `class_weight` |
| `lmt_leaf` | same tree/logistic parameters plus `leaf_smoothing` 0.0 for single-class leaf priors |
| `knn` | `n_neighbors` 5, `weights` uniform (uniform/distance), `metric` minkowski (euclidean/manhattan/chebyshev/minkowski), `p` 2.0 |
| `decision_tree` | `max_depth` 0 (unlimited), `min_samples_split` 2, `min_samples_leaf` 1, `criterion` gini (gini/entropy/log_loss), `class_weight` |
| `random_forest` | `n_estimators` 200, `max_depth` 0, `min_samples_split` 2, `min_samples_leaf` 1, `max_features` sqrt (sqrt/log2/all), `bootstrap` true, `class_weight` |
| `extra_trees` | `n_estimators` 200, `max_depth` 0, `min_samples_leaf` 1, `max_features` sqrt, `class_weight` |
| `gradient_boosting` | `n_estimators` 100, `learning_rate` 0.1, `max_depth` 3, `subsample` 1.0 |
| `naive_bayes` | `var_smoothing` 1e-9, `class_prior` empty = learned |
| `mlp` | `hidden_sizes` "64,32" (comma separated), `activation` relu (relu/tanh/logistic), `alpha` 1e-4, `learning_rate_init` 1e-3, `max_iter` 400, `batch_size` 32, `early_stopping` false |
| `svm` | `C` 1.0, `kernel` rbf (rbf/linear/poly/sigmoid), `gamma` "scale", `degree` 3, `class_weight` |

`lmt` and `lmt_leaf` share one CART partition but keep the logistic parameters
in different places. `lmt` appends one-hot leaf indicators to the original
features and fits a single global logistic regression, so the tree path is an
extra feature block. `lmt_leaf` lets the tree only route and fits one logistic
regression per leaf; inference uses the parameters of the leaf each row reaches.
A leaf that contains a single class cannot fit a classifier and keeps a Laplace
smoothed class prior instead (`leaf_smoothing`, default 0.0).

`logistic_regression`, `knn`, `mlp` and `svm` do **not** scale their input
internally. Financial columns such as turnover and returns can differ in
magnitude by many orders, so scale-sensitive experiments should add the built-in
`scale` step with `method=standard` after the split. It learns the mean and
spread on the training split, applies them to verify/test, and records the state
in the hand-off and the model's preprocessing plan; inference replays exactly
the same transformation.

## LightGBM and XGBoost

`lightgbm/gbdt`: `n_estimators` 200, `learning_rate` 0.1, `num_leaves` 31,
`max_depth` 0, `min_child_samples` 5, `subsample` 1.0, `colsample_bytree` 1.0,
`reg_alpha` 0.0, `reg_lambda` 0.0, `class_weight`.

`lightgbm/dart`: `n_estimators`, `learning_rate`, `num_leaves`, `drop_rate` 0.1,
`min_child_samples`, `class_weight`.

`xgboost/gbdt`: `n_estimators` 200, `learning_rate` 0.1, `max_depth` 6,
`min_child_weight` 1.0, `subsample` 1.0, `colsample_bytree` 1.0,
`reg_alpha` 0.0, `reg_lambda` 1.0, `gamma` 0.0.

## PyTorch sequence models

Common to all five:

| Parameter | Default | Range |
|---|---|---|
| `hidden_size` | 32 | 1…4096 |
| `num_layers` | 1 | 1…12 |
| `dropout` | 0.0 | 0…0.95 |
| `learning_rate` | 0.01 | ≥ 0 |
| `epochs` | 60 | 1…5000 |
| `batch_size` | 32 | 1…100000 |
| `weight_decay` | 0.0 | ≥ 0 |
| `optimizer` | `adam` | adam/adamw/sgd |
| `patience` | 8 | 0…1000 |
| `grad_clip` | 1.0 | ≥ 0 |
| `device` | `auto` | auto/cpu/cuda |

Per algorithm:

| Algorithm | Extra parameters |
|---|---|
| `lstm`, `gru` | `bidirectional` (false) |
| `transformer` | `nhead` (4, 1…32), `ff_multiplier` (4, 1…16) |
| `mamba` | `state_size` (16), `conv_width` (4), `expand` (2) |
| `xlstm` | `heads` (2), `ff_multiplier` (2) |

The sequence is the sliding window: `(rows, window, channels)`. A `window=1`
dataset degenerates to a sequence of length one, which is legitimate but rarely
useful; a windowed dataset is the point of these models.

### Why two are implemented here

The official `mamba-ssm` and xLSTM packages depend on CUDA toolchains and
triton, which makes them unavailable on CPU-only or version-mismatched machines.
`fakedream/train/torch_models.py` implements the same equations in plain
PyTorch, so `cpu` and `cuda` both work.

### Device handling

| `device` | Behaviour |
|---|---|
| `auto` | CUDA when `torch.cuda.is_available()`, otherwise CPU |
| `cpu` | always CPU |
| `cuda` | requires a usable device; otherwise `kAlgorithmUnavailable` |

The default comes from `train.device`, which is `auto` out of the box. A silent
fallback on an explicit `cuda` would make a benchmark lie, so it is an error.

## Metrics

For each of `train`, `verify`, `test`:

`rows`, `accuracy`, `balanced_accuracy`, `precision_macro`, `recall_macro`,
`f1_macro`, `f1_weighted`, `log_loss`, `roc_auc_ovr`, `mcc`, `kappa`,
`confusion_matrix` (rows = truth, columns = prediction, order = `labels`).

The label vocabulary is the union of the three splits. A class missing from a
training split is a `kTrainingFailed` — the model cannot learn a class it never
saw. An evaluation token outside the vocabulary is also an error, not a silent
`0`. A row with an empty label is rejected with the row count, so it surfaces as
a data problem rather than as a class named `nan`.

Per-row predictions are written to `evaluations/<hash>.jsonl` (one record per row
per split) and are what `GET /v1/workspaces/:name/models/:hash/evaluation`
serves.

## Model file

```json
{
  "format": "fakedream-model/1",
  "library": "sklearn",
  "algorithm": "logistic_regression",
  "params": { "C": 1.0, "…": "…" },
  "columns": [ { "name": "close", "kind": "numeric", "encoding": "ordinal",
                 "params": {}, "base_name": "close", "window_position": 2 } ],
  "labels": ["down", "up"],
  "features": 3,
  "window": 3,
  "payload_kind": "pickle" | "text" | "bytes" | "tensors",
  "payload": "<base64>"
}
```

- `pickle` for scikit-learn estimators,
- `text` for a LightGBM model string,
- `bytes` for XGBoost,
- `tensors` for PyTorch: every tensor is serialised with dtype, shape and raw
  bytes, avoiding the zip timestamps that would break reproducibility.

The envelope `meta` records a microsecond-resolution `trained_at` and a unique
`training_id`. Both are part of the SHA-256 used as the file name and the model
row key, so the same data + parameters + seed now produce a new model instead
of overwriting the first one.

## Reproducibility notes

- All estimators receive the `seed`; the PyTorch models also seed weight
  initialisation and batch order from it.
- `threads` is passed to LightGBM/XGBoost and to `torch.set_num_threads`.
- Bit-for-bit reproducibility across machines is not promised for every
  estimator (BLAS reductions and LightGBM's histogram building can reorder).
  The model hash now includes the training stamp, so two runs intentionally
  produce different identities even when their weights match.
- `window` and the column mapping are part of the model file, so an inference
  run cannot silently use a different layout.

## Adding an algorithm

1. Add an `AlgorithmSpec` in `fakedream/train/specs.py` with its parameters.
2. Add an adapter in `fakedream/train/adapters.py` (or a model in
   `torch_models.py`) and register it.
3. Add unit tests for parameter validation and an end-to-end train that reaches
   the adapter; the coverage gate is 100%.
4. Nothing else changes: the catalogue endpoint, the search space and the SDK
   types derive from the spec.
