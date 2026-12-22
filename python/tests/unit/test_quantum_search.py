"""Unit tests for the quantum-inspired annealing strategy.

The strategy is a classical annealer whose proposal kernel mixes a thermal
Gaussian step with a mirror jump about the best point seen so far; the mixing
weight is the ground-state population of a two-level system in a transverse
field.  These tests pin the formula, the schedule, the random-number contract
and every failure path.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakedream.errors import CommandError
from fakedream.search import runner as search_runner
from fakedream.search.space import Dimension, Space
from fakedream.search.strategies import (
    STRATEGIES,
    SearchRun,
    _quantum_candidate,
    tunneling_probability,
)


class ScriptedRandom:
    """A ``RandomState`` stand-in with fixed draws and call counters."""

    def __init__(self, normals, uniforms=None):
        self._normals = np.asarray(normals, dtype=float)
        self._uniforms = np.asarray([] if uniforms is None else uniforms, dtype=float)
        self.normal_calls = 0
        self.uniform_calls = 0

    def normal(self, loc, scale, size):
        self.normal_calls += 1
        assert self._normals.size == size
        return loc + self._normals.copy() * scale

    def random_sample(self, size):
        self.uniform_calls += 1
        assert self._uniforms.size == size
        return self._uniforms.copy()


def _two_dimensional_space() -> Space:
    return Space(
        [
            Dimension("x", "float", low=0.0, high=1.0),
            Dimension("y", "float", low=0.0, high=1.0),
        ]
    )


def _quadratic(params):
    return (params["x"] - 0.5) ** 2 + (params["y"] - 0.5) ** 2, "", "hash"


def _walk(strategy, *, seed=11, budget=8, options=None, evaluate=_quadratic,
          maximize=True, time_limit=0):
    run = SearchRun(
        space=_two_dimensional_space(),
        strategy=strategy,
        budget=budget,
        seed=seed,
        evaluate=evaluate,
        options=options,
        maximize=maximize,
        time_limit_seconds=time_limit,
    )
    return run, run.run()


# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("temperature", "gamma", "expected"),
    [
        (0.3, 0.6, 0.27639320225002106),
        (0.5, 0.5, 0.14644660940672627),
        (1e-4, 1e-6, 2.499812515621702e-05),
        (2.0, 0.5, 0.014928749927334062),
    ],
)
def test_tunneling_probability_reference_values(temperature, gamma, expected):
    assert tunneling_probability(temperature, gamma) == pytest.approx(expected, rel=1e-15)


def test_tunneling_probability_limits():
    assert tunneling_probability(1.0, 0.0) == 0.0
    assert tunneling_probability(1.0, -0.5) == 0.0
    assert tunneling_probability(0.0, 1.0) == 0.5
    assert tunneling_probability(-1.0, 1.0) == 0.5
    assert tunneling_probability(0.0, 0.0) == 0.0


def test_tunneling_probability_is_monotone():
    for temperature in (1e-3, 1e-2, 0.1, 1.0):
        values = [tunneling_probability(temperature, g) for g in (1e-4, 1e-2, 0.1, 1.0, 10.0)]
        assert values == sorted(values)
        assert len(set(values)) == len(values)
    for gamma in (1e-3, 1e-2, 0.1, 1.0):
        values = [tunneling_probability(t, gamma) for t in (1e-4, 1e-2, 0.1, 1.0, 10.0)]
        assert values == sorted(values, reverse=True)
        assert len(set(values)) == len(values)


# ---------------------------------------------------------------------------
# The proposal kernel
# ---------------------------------------------------------------------------


def test_quantum_candidate_without_an_attractor_is_purely_thermal():
    rng = ScriptedRandom([0.1, -0.2])
    candidate = _quantum_candidate(
        np.array([0.2, 0.8]), None, 0.25, 0.3, 0.6, rng
    )
    assert candidate == pytest.approx([0.225, 0.75])
    assert rng.normal_calls == 1
    assert rng.uniform_calls == 0


def test_quantum_candidate_with_a_zero_field_ignores_the_attractor():
    rng = ScriptedRandom([0.1, -0.2])
    candidate = _quantum_candidate(
        np.array([0.2, 0.8]), np.array([0.9, 0.1]), 0.25, 0.3, 0.0, rng
    )
    assert candidate == pytest.approx([0.225, 0.75])
    assert rng.uniform_calls == 0


def test_quantum_candidate_mirrors_only_the_excited_dimensions():
    rng = ScriptedRandom([0.0, 0.0], [0.0, 0.9])
    candidate = _quantum_candidate(
        np.array([0.2, 0.7]), np.array([0.5, 0.4]), 0.0, 0.3, 0.6, rng
    )
    # p(0.3, 0.6) = 0.2764: the first collapse is excited, the second is not.
    assert candidate == pytest.approx([0.8, 0.7])
    assert rng.uniform_calls == 1


def test_quantum_candidate_clips_a_mirror_that_leaves_the_cube():
    high = _quantum_candidate(
        np.array([0.05]), np.array([0.95]), 0.0, 0.0, 1.0, ScriptedRandom([0.0], [0.0])
    )
    low = _quantum_candidate(
        np.array([0.95]), np.array([0.05]), 0.0, 0.0, 1.0, ScriptedRandom([0.0], [0.0])
    )
    assert high[0] == 1.0
    assert low[0] == 0.0


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------


def test_the_strategy_is_registered_last():
    assert STRATEGIES[-1] == "quantum-annealing"
    assert "bayesian" in STRATEGIES
    assert len(STRATEGIES) == 7


def test_a_zero_field_is_bit_for_bit_the_classical_annealer():
    classical, classical_trials = _walk("annealing")
    quantum, quantum_trials = _walk("quantum-annealing", options={"gamma": 0.0})
    assert len(quantum_trials) == len(classical_trials) == 8
    assert [trial.params for trial in quantum_trials] == [
        trial.params for trial in classical_trials
    ]
    assert [trial.score for trial in quantum_trials] == [
        trial.score for trial in classical_trials
    ]


def test_a_live_field_changes_the_trajectory():
    _, classical = _walk("annealing")
    _, quantum = _walk("quantum-annealing", options={"gamma": 0.6})
    assert len(quantum) == len(classical)
    assert [trial.params for trial in quantum] != [trial.params for trial in classical]


def test_the_walk_is_reproducible_and_seed_dependent():
    _, first = _walk("quantum-annealing", seed=4, options={"gamma": 0.6})
    _, again = _walk("quantum-annealing", seed=4, options={"gamma": 0.6})
    _, other = _walk("quantum-annealing", seed=5, options={"gamma": 0.6})
    assert [trial.params for trial in first] == [trial.params for trial in again]
    assert [trial.params for trial in first] != [trial.params for trial in other]


@pytest.mark.parametrize("budget", [1, 7])
def test_the_walk_spends_exactly_its_budget(budget):
    seen: list[dict] = []

    def evaluate(params):
        seen.append(params)
        return _quadratic(params)

    _, trials = _walk("quantum-annealing", budget=budget, evaluate=evaluate)
    assert len(trials) == budget
    assert len(seen) == budget
    assert [trial.index for trial in trials] == list(range(budget))


def test_the_walk_stops_when_the_clock_runs_out(monkeypatch):
    clock = {"now": 0.0}

    def fake_clock():
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr("fakedream.search.strategies.time.perf_counter", fake_clock)
    _, trials = _walk("quantum-annealing", budget=20, time_limit=1)
    assert len(trials) == 1
    assert trials[0].duration_ms == 1000


def test_failed_trials_do_not_advance_the_attractor():
    calls = {"count": 0}

    def evaluate(params):
        calls["count"] += 1
        if calls["count"] % 2 == 0:
            return None, "boom", ""
        return _quadratic(params)

    run, trials = _walk("quantum-annealing", budget=6, options={"gamma": 0.6},
                        evaluate=evaluate)
    assert len(trials) == 6
    assert any(trial.score is None for trial in trials)
    assert run.best is not None
    assert run.best.score == max(trial.score for trial in trials if trial.score is not None)


def test_a_walk_where_every_trial_fails_has_no_winner():
    run, trials = _walk(
        "quantum-annealing",
        budget=4,
        options={"gamma": 0.6},
        evaluate=lambda params: (None, "boom", ""),
    )
    assert len(trials) == 4
    assert run.best is None
    assert all(trial.score is None for trial in trials)


def test_a_failed_first_trial_leaves_the_walk_without_an_attractor():
    calls = {"count": 0}

    def evaluate(params):
        calls["count"] += 1
        if calls["count"] == 1:
            return None, "boom", ""
        return 0.0, "", "hash"

    run, trials = _walk(
        "quantum-annealing", budget=3, options={"gamma": 0.6}, evaluate=evaluate
    )
    assert trials[0].score is None
    assert run.best is not None
    assert run.best.index == 1


def test_a_zero_temperature_walk_only_accepts_non_worse_steps():
    run, trials = _walk(
        "quantum-annealing",
        budget=10,
        seed=2,
        options={"t0": 0.0, "tmin": 0.0, "gamma": 0.6},
    )
    assert len(trials) == 10
    assert run.best is not None
    assert run.best.score == max(trial.score for trial in trials)


def test_a_minimised_metric_tracks_the_lowest_score():
    run, trials = _walk(
        "quantum-annealing",
        budget=6,
        options={"gamma": 0.4},
        evaluate=lambda params: (abs(params["x"] - 0.5), "", "hash"),
        maximize=False,
    )
    assert len(trials) == 6
    assert run.best.score == min(trial.score for trial in trials)


def test_a_zero_field_also_zeroes_the_field_floor():
    zero, _ = _walk("quantum-annealing", budget=1, options={"gamma": 0.0})
    live, _ = _walk("quantum-annealing", budget=1, options={"gamma": 0.6})
    assert zero.options["gamma_min"] == 0.0
    assert live.options["gamma_min"] == pytest.approx(1e-6)


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_quantum_options_are_accepted_at_their_limits():
    assert search_runner.parse_options({"gamma": 0}) == {"gamma": 0.0}
    assert search_runner.parse_options({"gamma_min": 0, "gamma": 0}) == {
        "gamma_min": 0.0,
        "gamma": 0.0,
    }
    assert search_runner.parse_options({"tunneling": 1}) == {"tunneling": 1.0}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gamma": -1}, "option 'gamma' must not be negative"),
        ({"gamma_min": -0.1}, "option 'gamma_min' must not be negative"),
        ({"gamma": 0, "gamma_min": 1}, "option 'gamma_min' must be <= 'gamma'"),
        ({"gamma_min": 0.7}, "option 'gamma_min' must be <= 'gamma'"),
        ({"radius_max": 0.01}, "option 'radius_max' must be >= 'radius_min'"),
        ({"radius_min": 5}, "option 'radius_max' must be >= 'radius_min'"),
        ({"tunneling": 0}, "option 'tunneling' must be in (0, 1]"),
        ({"tunneling": 1.5}, "option 'tunneling' must be in (0, 1]"),
        ({"tunneling": True}, "option 'tunneling' must be a number"),
        ({"tunneling": "0.5"}, "option 'tunneling' must be a number"),
    ],
)
def test_bad_quantum_options_are_rejected(options, message):
    with pytest.raises(CommandError) as failure:
        search_runner.parse_options(options)
    assert failure.value.message == message


def test_the_option_whitelist_names_every_quantum_key():
    with pytest.raises(CommandError) as failure:
        search_runner.parse_options({"magic": 1})
    detail = failure.value.detail or ""
    for key in ("gamma", "gamma_min", "tunneling"):
        assert key in detail
