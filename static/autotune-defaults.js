/* Generated from autotune-robust-results.json. Fixed seed 0, parameters from 4-seed mean winner. */
window.FD_AUTOTUNE_DEFAULTS = {
  "workspace": "autotune-r01-s0",
  "split": {
    "by": "column",
    "column": "split",
    "train": 0.7,
    "verify": 0.15,
    "test": 0.15
  },
  "seed": 0,
  "algorithms": {
    "sklearn/logistic_regression": {
      "params": {
        "C": 0.3,
        "penalty": "l1",
        "solver": "liblinear",
        "max_iter": 300,
        "class_weight": "balanced",
        "tol": 0.0001
      },
      "verify_balanced_accuracy": 0.567786,
      "test_accuracy": 0.52
    },
    "sklearn/random_forest": {
      "params": {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "bootstrap": true
      },
      "verify_balanced_accuracy": 0.498284,
      "test_accuracy": 0.489412
    },
    "sklearn/gradient_boosting": {
      "params": {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 1.0
      },
      "verify_balanced_accuracy": 0.526847,
      "test_accuracy": 0.494118
    },
    "lightgbm/gbdt": {
      "params": {
        "n_estimators": 250,
        "learning_rate": 0.08,
        "num_leaves": 63,
        "max_depth": 0,
        "min_child_samples": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "none",
        "reg_alpha": 0.0,
        "reg_lambda": 0.0
      },
      "verify_balanced_accuracy": 0.519149,
      "test_accuracy": 0.48
    },
    "xgboost/gbdt": {
      "params": {
        "n_estimators": 250,
        "learning_rate": 0.1,
        "max_depth": 8,
        "min_child_weight": 3.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 0.5,
        "reg_alpha": 0.0,
        "gamma": 0.0
      },
      "verify_balanced_accuracy": 0.509614,
      "test_accuracy": 0.510588
    },
    "torch/lstm": {
      "params": {
        "hidden_size": 48,
        "num_layers": 2,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "epochs": 24,
        "batch_size": 64,
        "weight_decay": 0.0001,
        "optimizer": "adamw",
        "patience": 6,
        "device": "cpu",
        "bidirectional": false,
        "grad_clip": 1.0
      },
      "verify_balanced_accuracy": 0.5,
      "test_accuracy": 0.470588
    }
  },
  "source_trial": 2,
  "mean_verify_balanced_accuracy": 0.56815925,
  "mean_test_accuracy": 0.517647,
  "seed_scores": [
    {
      "seed": 0,
      "verify_balanced_accuracy": 0.567786,
      "test_accuracy": 0.52
    },
    {
      "seed": 42,
      "verify_balanced_accuracy": 0.567073,
      "test_accuracy": 0.524706
    },
    {
      "seed": 7,
      "verify_balanced_accuracy": 0.568889,
      "test_accuracy": 0.510588
    },
    {
      "seed": 2026,
      "verify_balanced_accuracy": 0.568889,
      "test_accuracy": 0.515294
    }
  ]
};

/* Stock defaults before automatic tuning. */
window.FD_DEFAULT_PRESET = {
  split: { by: 'column', column: 'split', train: 0.7, verify: 0.15, test: 0.15 },
  seed: 42,
  algorithms: {}
};
