"""Logistic model tree: path-augmented and leaf-wise variants."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from fakedream.train.adapters import SklearnEstimator
from fakedream.train.lmt import LogisticModelTree, _logistic_kwargs, _prior


def _toy(rows: int = 300, classes: int = 2):
    rng = np.random.default_rng(3)
    features = rng.normal(size=(rows, 3))
    scores = features[:, 0] + 0.4 * features[:, 1]
    if classes == 2:
        labels = (scores > 0).astype(int)
    else:
        labels = np.digitize(scores, np.quantile(scores, [0.33, 0.66]))
    return features, labels


def test_path_variant_uses_one_global_logistic_regression():
    features, labels = _toy()
    model = LogisticModelTree(
        variant="path", max_depth=3, min_samples_leaf=10, C=1.0, random_state=1
    )
    model.fit(features, labels)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (len(labels), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.global_model_.coef_.shape[1] == features.shape[1] + len(model.leaf_ids_)
    assert float((model.predict(features) == labels).mean()) > 0.8
    restored = pickle.loads(pickle.dumps(model))
    assert np.allclose(restored.predict_proba(features[:10]), probabilities[:10])


def test_leaf_variant_keeps_one_model_per_leaf():
    features, labels = _toy()
    model = LogisticModelTree(
        variant="leaf", max_depth=3, min_samples_leaf=10, C=1.0, random_state=1
    )
    model.fit(features, labels)
    assert model.leaf_models_
    leaves = np.asarray(model.tree_.apply(features))
    probabilities = model.predict_proba(features)
    leaf = int(next(iter(model.leaf_models_)))
    rows = leaves == leaf
    leaf_model, positions = model.leaf_models_[leaf]
    expected = leaf_model.predict_proba(features[rows])
    assert np.allclose(probabilities[np.ix_(np.flatnonzero(rows), positions)], expected)
    assert model.coef_.shape[0] >= 1
    restored = pickle.loads(pickle.dumps(model))
    assert np.allclose(restored.predict_proba(features[:10]), probabilities[:10])


def test_single_class_leaf_keeps_a_smoothed_prior():
    rng = np.random.default_rng(4)
    pure = np.full((40, 2), 10.0)
    mixed = rng.normal(size=(120, 2))
    features = np.vstack([pure, mixed])
    labels = np.concatenate([np.ones(40, dtype=int), (mixed[:, 0] > 0).astype(int)])
    model = LogisticModelTree(
        variant="leaf",
        max_depth=2,
        min_samples_leaf=5,
        leaf_smoothing=1.0,
        random_state=1,
    )
    model.fit(features, labels)
    assert model.leaf_priors_
    leaf = int(next(iter(model.leaf_priors_)))
    assert np.isclose(model.leaf_priors_[leaf].sum(), 1.0)
    assert model.predict(pure)[0] == 1


def test_multi_class_both_variants():
    features, labels = _toy(classes=3)
    for variant in ("path", "leaf"):
        model = LogisticModelTree(variant=variant, max_depth=3, min_samples_leaf=10)
        model.fit(features, labels)
        probabilities = model.predict_proba(features)
        assert probabilities.shape == (len(labels), 3)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
        assert set(np.unique(model.predict(features))) <= {0, 1, 2}


def test_sample_weight_and_balanced_class_weight():
    features, labels = _toy()
    weights = np.where(labels == 1, 2.0, 1.0)
    for variant in ("path", "leaf"):
        model = LogisticModelTree(
            variant=variant,
            max_depth=2,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=0,
        )
        model.fit(features, labels, sample_weight=weights)
        assert model.predict_proba(features).shape == (len(labels), 2)
        assert model.tree_.class_weight == "balanced"
        if variant == "path":
            assert model.global_model_.class_weight == "balanced"
        else:
            assert all(
                leaf_model.class_weight == "balanced"
                for leaf_model, _ in model.leaf_models_.values()
            )


def test_multi_class_leaf_inference_uses_each_reached_leaf():
    """The leaf variant routes rows and applies the reached leaf's parameters.

    One pure region produces a single-class leaf prior while the mixed leaf
    models only cover the classes present in their own subset.
    """

    rng = np.random.default_rng(3)
    mixed = rng.normal(size=(300, 3))
    scores = mixed[:, 0] + 0.4 * mixed[:, 1]
    mixed_labels = np.digitize(scores, np.quantile(scores, [0.33, 0.66]))
    pure = np.full((20, 3), 30.0)
    features = np.vstack([mixed, pure])
    labels = np.concatenate([mixed_labels, np.full(20, 2, dtype=int)])
    model = LogisticModelTree(
        variant="leaf",
        max_depth=3,
        min_samples_leaf=10,
        leaf_smoothing=1.0,
        C=1.0,
        random_state=9,
    )
    model.fit(features, labels)
    assert model.leaf_models_ and model.leaf_priors_
    # Leaf parameters are fitted on the original features, not on path indicators.
    assert model.coef_.shape[1] == features.shape[1]
    leaves = np.asarray(model.tree_.apply(features))
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (len(labels), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    for leaf in np.unique(leaves):
        rows = np.flatnonzero(leaves == leaf)
        entry = model.leaf_models_.get(int(leaf))
        if entry is None:
            assert np.allclose(probabilities[rows], model.leaf_priors_[int(leaf)])
            continue
        leaf_model, positions = entry
        expected = leaf_model.predict_proba(features[rows])
        assert np.allclose(probabilities[np.ix_(rows, positions)], expected)
        absent = sorted(set(range(len(model.classes_))) - set(positions.tolist()))
        assert np.count_nonzero(probabilities[np.ix_(rows, absent)]) == 0
    pure_leaf = int(model.tree_.apply(pure[:1])[0])
    assert pure_leaf in model.leaf_priors_
    # 64 rows of class 2 and one Laplace count per class:
    # (64 + 1) / (64 + 3) for class 2, 1 / (64 + 3) for the other two.
    assert np.allclose(model.leaf_priors_[pure_leaf], [1 / 67, 1 / 67, 65 / 67])
    assert model.predict(pure)[0] == 2


def test_single_class_training_answers_the_only_label():
    features, _ = _toy(rows=20)
    labels = np.ones(20, dtype=int)
    model = LogisticModelTree(variant="leaf")
    model.fit(features, labels)
    assert list(model.classes_) == [1]
    assert model.predict_proba(features).shape == (20, 1)
    assert set(model.predict(features)) == {1}
    assert getattr(model, "coef_", None) is None


def test_penalty_and_solver_mapping():
    assert _logistic_kwargs({"penalty": "none", "solver": "liblinear"}, random_state=0)["penalty"] == "l2"
    assert _logistic_kwargs({"penalty": "l1", "solver": "liblinear"}, random_state=0)["penalty"] == "l1"
    elastic = _logistic_kwargs(
        {"penalty": "elasticnet", "solver": "saga", "class_weight": "balanced"},
        random_state=0,
    )
    assert elastic["l1_ratio"] == 0.5
    assert elastic["class_weight"] == "balanced"
    features, labels = _toy(rows=80)
    for params in ({"penalty": "none", "solver": "liblinear"}, {"penalty": "elasticnet", "solver": "saga"}):
        model = LogisticModelTree(variant="path", C=0.5, **params)
        model.fit(features, labels)
        assert model.predict_proba(features).shape == (80, 2)


def test_unlimited_depth_and_unknown_leaf_indicator():
    features, labels = _toy(rows=60)
    model = LogisticModelTree(variant="path", max_depth=0, min_samples_leaf=2)
    model.fit(features, labels)
    assert model.tree_.max_depth is None
    assert model.tree_.get_depth() > 0
    assert model._onehot(np.array([9999]))[0].sum() == 0.0


def test_zero_weight_prior_is_uniform():
    assert _prior(np.zeros(2), 0.0).tolist() == [0.5, 0.5]
    features = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    weights = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    model = LogisticModelTree(variant="leaf", max_depth=1, min_samples_leaf=2, leaf_smoothing=0.0)
    model.fit(features, labels, sample_weight=weights)
    assert model.predict_proba(features).shape == (6, 2)


@pytest.mark.parametrize(
    "features, labels, weights, message",
    [
        (np.zeros(4), np.array([0, 1]), None, "two-dimensional"),
        (np.zeros((2, 1)), np.array([0]), None, "different row counts"),
        (np.zeros((0, 1)), np.array([], dtype=int), None, "at least one"),
        (np.zeros((2, 1)), np.array([0, 1]), np.ones(3), "wrong length"),
    ],
)
def test_invalid_fit_inputs(features, labels, weights, message):
    with pytest.raises(ValueError, match=message):
        LogisticModelTree().fit(features, labels, sample_weight=weights)


def test_invalid_variant_and_predict_shape():
    with pytest.raises(ValueError, match="variant"):
        LogisticModelTree(variant="bogus")
    model = LogisticModelTree()
    model.fit(*_toy(rows=40))
    with pytest.raises(ValueError, match="two-dimensional"):
        model.predict_proba(np.zeros(4))


def test_adapter_builds_both_variants_and_pickles():
    features, labels = _toy(rows=120)
    for algorithm in ("lmt", "lmt_leaf"):
        estimator = SklearnEstimator(
            algorithm,
            {"max_depth": 3, "min_samples_leaf": 5, "C": 0.5},
            seed=0,
            threads=1,
        )
        estimator.fit(features, labels)
        predicted = estimator.predict(features)
        assert len(predicted) == len(labels)
        proba, classes = estimator.predict_proba(features)
        assert proba.shape == (len(labels), 2)
        assert classes == [0, 1]
        kind, payload = estimator.export()
        assert kind == "sklearn" and payload
        restored = pickle.loads(payload)
        assert restored.variant == ("path" if algorithm == "lmt" else "leaf")
