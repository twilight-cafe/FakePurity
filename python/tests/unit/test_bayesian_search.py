"""Bayesian (TPE) search strategy."""

from __future__ import annotations

import numpy as np

from fakedream.search.space import Dimension, Space
from fakedream.search.strategies import (
    SearchRun,
    _tpe_log_density,
    tpe_candidate,
)


def _space() -> Space:
    return Space([Dimension("x", "float", low=0.0, high=1.0)])


def test_tpe_density_handles_an_empty_observation_set():
    candidates = np.asarray([[0.1], [0.9]])
    assert np.array_equal(_tpe_log_density(np.zeros((0, 1)), candidates), np.zeros(2))


def test_tpe_candidate_is_bounded_and_deterministic():
    space = _space()
    vectors = np.asarray([[0.1], [0.3], [0.5], [0.7], [0.9]])
    utilities = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    first = tpe_candidate(space, vectors, utilities, np.random.RandomState(4))
    again = tpe_candidate(space, vectors, utilities, np.random.RandomState(4))
    assert first.shape == (1,)
    assert 0.0 <= float(first[0]) <= 1.0
    assert np.array_equal(first, again)


def test_tpe_candidate_with_no_bad_trials():
    result = tpe_candidate(
        _space(),
        np.asarray([[0.4]]),
        np.asarray([1.0]),
        np.random.RandomState(0),
    )
    assert 0.0 <= float(result[0]) <= 1.0


def test_bayesian_search_improves_and_is_reproducible():
    def evaluate(params):
        return -(float(params["x"]) - 0.8) ** 2, "", ""

    first = SearchRun(
        space=_space(), strategy="bayesian", budget=10, seed=3, evaluate=evaluate
    ).run()
    again = SearchRun(
        space=_space(), strategy="bayesian", budget=10, seed=3, evaluate=evaluate
    ).run()
    assert len(first) == 10
    assert [trial.params for trial in first] == [trial.params for trial in again]
    assert first[-1].score is not None
    assert max(trial.score for trial in first if trial.score is not None) > first[0].score


def test_bayesian_search_supports_minimization():
    def evaluate(params):
        return abs(float(params["x"]) - 0.2), "", ""

    run = SearchRun(
        space=_space(),
        strategy="bayesian",
        budget=10,
        seed=5,
        evaluate=evaluate,
        maximize=False,
    )
    trials = run.run()
    assert len(trials) == 10
    assert run.best is not None
    assert run.best.score == min(trial.score for trial in trials if trial.score is not None)


def test_bayesian_search_deduplicates_a_small_categorical_grid():
    space = Space(
        [
            Dimension("x", "choice", choices=[0, 1, 2]),
            Dimension("y", "choice", choices=[0, 1]),
        ]
    )

    def evaluate(params):
        # the best combination is deliberately in a corner TPE tends to miss
        return float(params["x"] == 2 and params["y"] == 1), "", ""

    run = SearchRun(
        space=space,
        strategy="bayesian",
        budget=6,
        seed=11,
        evaluate=evaluate,
    )
    trials = run.run()
    assert len(trials) == 6
    assert len({tuple(sorted(trial.params.items())) for trial in trials}) == 6
    assert run.best is not None
    assert run.best.score == 1.0


def test_bayesian_search_budget_above_the_grid_still_finishes():
    space = Space([Dimension("x", "choice", choices=[0, 1])])

    def evaluate(params):
        return float(params["x"] == 1), "", ""

    run = SearchRun(
        space=space,
        strategy="bayesian",
        budget=4,
        seed=7,
        evaluate=evaluate,
    )
    trials = run.run()
    assert len(trials) == 4
    assert run.best is not None
    assert run.best.score == 1.0


def test_bayesian_search_skips_the_grid_for_a_large_categorical_space():
    space = Space([Dimension(f"b{index}", "bool") for index in range(13)])

    def evaluate(params):
        return float(sum(bool(value) for value in params.values())), "", ""

    run = SearchRun(
        space=space,
        strategy="bayesian",
        budget=4,
        seed=9,
        evaluate=evaluate,
    )
    trials = run.run()
    assert len(trials) == 4
    assert run.best is not None
