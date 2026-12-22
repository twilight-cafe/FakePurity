"""The search strategies.

* ``random`` - independent uniform samples, the honest baseline;
* ``grid`` - Cartesian product of discretised ranges, ordered by the seed;
* ``bayesian`` - Bayesian optimisation with a Tree-structured Parzen Estimator
  (TPE): the best quarter of completed trials models one density, the rest
  models another, and the next point maximises their likelihood ratio;
* ``annealing`` - single-chain simulated annealing in the unit cube;
* ``annealing-multi`` - **coupled** simulated annealing: R chains share one acceptance
  temperature derived from the spread of the population's energies, so a chain that is
  stuck can still be pulled out by the others (this is what "multi-chain annealing"
  means here: CSA, not R independent chains);
* ``perpetual-csa`` - coupled simulated annealing where the generation temperature is
  replaced by a *perpetual orbit*: each chain carries its own proposal radius, the
  radius expands while a chain stagnates and collapses when it improves, and the
  acceptance temperature comes from the spread of the population's energies.  That is
  the Perpetual Coupled Simulated Annealing of Gonçalves-e-Silva & Xavier-de-Souza
  (arXiv:1803.01059); no schedule has to be tuned by hand.
* ``quantum-annealing`` - simulated annealing whose proposal kernel is a *superposition*
  of a thermal Gaussian step and a mirror jump about the best point seen so far.  The
  mixing weight is the ground-state population of a two-level system in a transverse
  field, ``p = 1/2 * (1 - T / sqrt(T*T + gamma*gamma))``, so a strong field delocalises
  the walk and a weak field leaves plain Metropolis.  The field has its own schedule and
  is switched off faster than the temperature.  This is a classical algorithm: the
  "quantum" is the shape of the proposal, not a simulation of a quantum system.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..errors import invalid
from .space import Space

STRATEGIES = (
    "random",
    "grid",
    "bayesian",
    "annealing",
    "annealing-multi",
    "perpetual-csa",
    "quantum-annealing",
)

Evaluate = Callable[[dict[str, Any]], tuple[Optional[float], str, str]]


@dataclass
class Trial:
    index: int
    params: dict[str, Any]
    score: Optional[float] = None
    error: str = ""
    model_hash: str = ""
    duration_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def _clamp(vector: np.ndarray) -> np.ndarray:
    return np.clip(vector, 0.0, 1.0)


def tunneling_probability(temperature: float, gamma: float) -> float:
    """Population of the excited state of a two-level system in a transverse field.

    The Hamiltonian is ``H = -T*s_z - gamma*s_x``.  Its ground state is
    ``cos(theta/2)|0> + sin(theta/2)|1>`` with ``tan(theta) = gamma / T``, so the
    probability of the delocalised branch is ``sin^2(theta/2)``:

        ``p = 0.5 * (1 - T / sqrt(T*T + gamma*gamma))``

    ``p`` is bounded by ``0.5``, grows with the field and shrinks with the
    temperature.  A zero field returns exactly ``0.0``: that is the classical
    limit in which the caller must not consume any extra random number.
    """

    if gamma <= 0.0:
        return 0.0
    if temperature <= 0.0:
        return 0.5
    return 0.5 * (1.0 - temperature / math.hypot(temperature, gamma))


def _options(options: Optional[dict[str, Any]]) -> dict[str, Any]:
    merged = {
        "t0": 0.3,
        "tmin": 1e-4,
        "cooling": 0.97,
        "chains": 4,
        "reheat": 5,
        "coupling": 0.5,
        "radius_min": 0.05,
        "radius_max": 1.0,
        "gamma": 0.6,
        "gamma_min": 1e-6,
        "tunneling": 0.85,
    }
    if options:
        merged.update(options)
    if float(merged["gamma"]) <= 0.0:
        # A zero field is the classical limit.  Leaving gamma_min at its default
        # would lift the field off zero on the second sweep and quietly break the
        # "identical to annealing" guarantee.
        merged["gamma_min"] = 0.0
    return merged


def _quantum_candidate(
    current: np.ndarray,
    attractor: Optional[np.ndarray],
    sigma: float,
    temperature: float,
    gamma: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """One proposal from the transverse-field kernel.

    The Gaussian jitter is drawn first and unconditionally, so ``gamma == 0``
    consumes exactly the random numbers ``annealing`` does.  Only a live field
    spends the per-dimension collapse draws.
    """

    jitter = rng.normal(0.0, sigma, current.size)
    probability = tunneling_probability(temperature, gamma)
    if attractor is None or probability <= 0.0:
        return _clamp(current + jitter)
    excited = rng.random_sample(current.size) < probability
    return _clamp(np.where(excited, 2.0 * attractor - current + jitter, current + jitter))


def _tpe_log_density(observations: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Log KDE density of every candidate under one set of observations."""

    if observations.shape[0] == 0:
        return np.zeros(candidates.shape[0])
    count, dimensions = observations.shape
    # Scott's rule per dimension, with a floor so a dimension that never moved
    # still has a usable kernel.
    bandwidth = np.maximum(
        0.05,
        1.06 * np.std(observations, axis=0) * count ** (-1.0 / (dimensions + 4.0)),
    )
    differences = (
        candidates[:, None, :] - observations[None, :, :]
    ) / bandwidth
    terms = -0.5 * differences**2 - np.log(bandwidth)
    return np.logaddexp.reduce(terms, axis=1).sum(axis=1)


def tpe_candidate(
    space: Space,
    vectors: np.ndarray,
    utilities: np.ndarray,
    rng: np.random.RandomState,
    *,
    pool_size: int = 96,
) -> np.ndarray:
    """Draw a candidate maximising ``l(x) / g(x)`` (TPE acquisition).

    ``utilities`` are always "larger is better", even when the search metric is
    minimized; the caller negates those scores before calling this helper.
    """

    order = np.argsort(-utilities, kind="stable")
    good_count = max(1, int(math.ceil(len(order) * 0.25)))
    good = vectors[order[:good_count]]
    bad = vectors[order[good_count:]]
    count = max(8, int(pool_size))
    candidates = rng.random_sample((count, space.size))
    local_count = max(1, count // 4)
    anchors = good[rng.randint(0, len(good), size=local_count)]
    local = anchors + rng.normal(0.0, 0.15, size=(local_count, space.size))
    candidates = np.vstack([candidates, _clamp(local)])
    acquisition = _tpe_log_density(good, candidates) - _tpe_log_density(bad, candidates)
    return candidates[int(np.argmax(acquisition))]


class SearchRun:
    def __init__(
        self,
        *,
        space: Space,
        strategy: str,
        budget: int,
        seed: int,
        evaluate: Evaluate,
        options: Optional[dict[str, Any]] = None,
        time_limit_seconds: int = 0,
        maximize: bool = True,
        observer: Optional[Callable[["Trial", int], None]] = None,
        should_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise invalid(
                f"unknown search strategy '{strategy}'",
                "use " + ", ".join(STRATEGIES),
            )
        if budget < 1:
            raise invalid("trials must be at least 1")
        self.space = space
        self.strategy = strategy
        self.budget = budget
        self.seed = seed
        self.evaluate = evaluate
        self.options = _options(options)
        self.time_limit = time_limit_seconds
        # ``log_loss`` is the one metric where smaller is better
        self.maximize = maximize
        self.rng = np.random.RandomState(seed)
        self.trials: list[Trial] = []
        self.observer = observer
        self.should_cancel = should_cancel
        self._started = time.perf_counter()

    # -- bookkeeping -----------------------------------------------------
    def _expired(self) -> bool:
        return bool(self.time_limit) and (time.perf_counter() - self._started) > self.time_limit

    def _checkpoint(self) -> None:
        """Stop between trials; the evaluation has its own checkpoints."""

        if self.should_cancel is not None:
            self.should_cancel()

    def _record(self, params: dict[str, Any], meta: Optional[dict[str, Any]] = None) -> Trial:
        self._checkpoint()
        started = time.perf_counter()
        score, error, model_hash = self.evaluate(params)
        self._checkpoint()
        trial = Trial(
            index=len(self.trials),
            params=params,
            score=score,
            error=error,
            model_hash=model_hash,
            duration_ms=int((time.perf_counter() - started) * 1000),
            meta=meta or {},
        )
        self.trials.append(trial)
        if self.observer is not None:
            self.observer(trial, self.budget)
        return trial

    @property
    def best(self) -> Optional[Trial]:
        candidates = [trial for trial in self.trials if trial.score is not None]
        if not candidates:
            return None
        if self.maximize:
            return max(candidates, key=lambda trial: (trial.score, -trial.index))
        return min(candidates, key=lambda trial: (trial.score, trial.index))

    # -- driver ----------------------------------------------------------
    def run(self) -> list[Trial]:
        if self.strategy == "random":
            self._random()
        elif self.strategy == "grid":
            self._grid()
        elif self.strategy == "bayesian":
            self._bayesian()
        elif self.strategy == "annealing":
            self._anneal_single()
        elif self.strategy == "annealing-multi":
            self._coupled_annealing()
        elif self.strategy == "quantum-annealing":
            self._quantum_annealing()
        else:
            self._perpetual_csa()
        return self.trials

    # -- strategies ------------------------------------------------------
    def _random(self) -> None:
        while len(self.trials) < self.budget and not self._expired():
            self._record(self.space.sample(self.rng))

    def _grid(self) -> None:
        points = self.space.grid_points()
        order = self.rng.permutation(len(points))
        for position in order:
            if len(self.trials) >= self.budget or self._expired():
                break
            self._record(points[int(position)])

    def _bayesian(self) -> None:
        """TPE: model good and bad trials, then sample the best ratio.

        TPE maximises a density ratio and can therefore keep proposing the
        same categorical combination.  A repeated point costs a whole trial
        and, on a small grid, can hide a better combination indefinitely.  We
        therefore suppress duplicates: an already-seen proposal is replaced by
        an unseen grid point when the space is finite, or by a fresh random
        sample otherwise.
        """

        startup = min(self.budget, max(2, min(8, self.budget // 4)))
        seen: set[tuple[float, ...]] = set()
        grid: Optional[list[dict[str, Any]]] = None
        categorical = all(
            dimension.kind in ("choice", "bool") for dimension in self.space.dimensions
        )

        def key(params: dict[str, Any]) -> tuple[float, ...]:
            return tuple(round(float(value), 12) for value in self.space.encode(params))

        def unseen() -> dict[str, Any]:
            nonlocal grid
            if grid is None:
                if categorical:
                    points = self.space.grid_points()
                    grid = points if len(points) <= 4096 else []
                else:
                    grid = []
            for _ in range(64):
                if grid:
                    candidates = [point for point in grid if key(point) not in seen]
                    if candidates:
                        return candidates[int(self.rng.randint(len(candidates)))]
                params = self.space.sample(self.rng)
                if key(params) not in seen:
                    return params
            return self.space.sample(self.rng)

        while len(self.trials) < startup and not self._expired():
            params = unseen()
            seen.add(key(params))
            self._record(params)
        while len(self.trials) < self.budget and not self._expired():
            scored = [trial for trial in self.trials if trial.score is not None]
            if len(scored) < 4:
                params = unseen()
            else:
                vectors = np.vstack([self.space.encode(trial.params) for trial in scored])
                utilities = np.asarray(
                    [
                        float(trial.score)
                        if self.maximize
                        else -float(trial.score)
                        for trial in scored
                    ],
                    dtype=float,
                )
                params = self.space.decode(
                    tpe_candidate(self.space, vectors, utilities, self.rng)
                )
                if key(params) in seen:
                    params = unseen()
            seen.add(key(params))
            self._record(params)

    def _anneal_single(self) -> None:
        t_min = float(self.options["tmin"])
        cooling = float(self.options["cooling"])
        temperature = float(self.options["t0"])
        sigma = 0.25
        if len(self.trials) >= self.budget or self._expired():
            return
        params = self.space.sample(self.rng)
        trial = self._record(params)
        current = self.space.encode(params)
        score = trial.score
        while len(self.trials) < self.budget and not self._expired():
            candidate = _clamp(current + self.rng.normal(0.0, sigma, self.space.size))
            params = self.space.decode(candidate)
            trial = self._record(params)
            if self._accept(score, trial.score, temperature):
                current = candidate
                score = trial.score
            temperature = max(t_min, temperature * cooling)

    def _coupled_annealing(self) -> None:
        """Coupled simulated annealing: one shared temperature for every chain.

        The acceptance temperature is rebuilt from the spread of the population's
        energies at every sweep, which is the coupling: a cold, converged chain is
        warmed by a hot neighbour and vice versa, so no per-chain schedule has to be
        tuned.  When the whole population stalls for ``reheat`` sweeps the generation
        temperature is reset, the classic CSA restart.
        """

        chains = max(1, int(self.options["chains"]))
        cooling = float(self.options["cooling"])
        t_min = float(self.options["tmin"])
        coupling = float(self.options["coupling"])
        members: list[dict[str, Any]] = []
        while len(members) < chains and len(self.trials) < self.budget and not self._expired():
            params = self.space.sample(self.rng)
            trial = self._record(params)
            members.append(
                {"vector": self.space.encode(params), "score": trial.score}
            )
        if not members:
            return
        generation = float(self.options["t0"])
        stalled = 0
        best = None
        for member in members:
            score = member["score"]
            if score is not None and (best is None or self._improves(score, best)):
                best = score
        while len(self.trials) < self.budget and not self._expired():
            energies = [member["score"] for member in members if member["score"] is not None]
            spread = float(np.std(energies)) if len(energies) > 1 else 0.0
            acceptance = max(t_min, spread * coupling)
            improved = False
            for member in members:
                if len(self.trials) >= self.budget or self._expired():
                    return
                candidate = _clamp(
                    member["vector"] + self.rng.normal(0.0, max(generation, t_min), self.space.size)
                )
                params = self.space.decode(candidate)
                trial = self._record(params)
                if self._accept(member["score"], trial.score, acceptance):
                    member["vector"] = candidate
                    member["score"] = trial.score
                    if self._improves(trial.score, best):
                        best = trial.score
                        improved = True
            stalled = 0 if improved else stalled + 1
            generation = max(t_min, generation * cooling)
            if stalled >= int(self.options["reheat"]):
                generation = float(self.options["t0"])
                stalled = 0

    def _improves(self, candidate: float, incumbent: Optional[float]) -> bool:
        # The caller only reaches this after ``_accept`` returned True, which
        # guarantees a scored candidate.
        if incumbent is None:
            return True
        return candidate > incumbent if self.maximize else candidate < incumbent

    def _accept(self, incumbent: Optional[float], candidate: Optional[float], temperature: float) -> bool:
        if candidate is None:
            return False
        if incumbent is None:
            return True
        delta = candidate - incumbent if self.maximize else incumbent - candidate
        if delta >= 0:
            return True
        if temperature <= 0:
            return False
        return bool(self.rng.random_sample() < math.exp(delta / temperature))

    def _quantum_annealing(self) -> None:
        """Transverse-field annealing around a single chain.

        The attractor is the best **accepted** point of this run.  A trial that
        improves on it is necessarily an improving move, so it is accepted and the
        attractor advances in the same branch.
        """

        t_min = float(self.options["tmin"])
        cooling = float(self.options["cooling"])
        decay = float(self.options["tunneling"])
        gamma_min = float(self.options["gamma_min"])
        temperature = float(self.options["t0"])
        gamma = float(self.options["gamma"])

        params = self.space.sample(self.rng)
        trial = self._record(params)
        current = self.space.encode(params)
        score = trial.score
        attractor: Optional[np.ndarray] = current if trial.score is not None else None
        best = trial.score
        sigma = 0.25
        while len(self.trials) < self.budget and not self._expired():
            candidate = _quantum_candidate(
                current, attractor, sigma, temperature, gamma, self.rng
            )
            trial = self._record(self.space.decode(candidate))
            if self._accept(score, trial.score, temperature):
                current = candidate
                score = trial.score
                if self._improves(score, best):
                    attractor = candidate
                    best = score
            temperature = max(t_min, temperature * cooling)
            gamma = max(gamma_min, gamma * decay)

    def _perpetual_csa(self) -> None:
        chains = max(1, int(self.options["chains"]))
        radius_min = float(self.options["radius_min"])
        radius_max = float(self.options["radius_max"])
        coupling = float(self.options["coupling"])
        t_min = float(self.options["tmin"])
        members: list[dict[str, Any]] = []
        while len(members) < chains and len(self.trials) < self.budget and not self._expired():
            params = self.space.sample(self.rng)
            trial = self._record(params)
            members.append(
                {
                    "vector": self.space.encode(params),
                    "score": trial.score,
                    "radius": (radius_min + radius_max) / 2.0,
                }
            )
        if not members:
            return
        while len(self.trials) < self.budget and not self._expired():
            energies = [member["score"] for member in members if member["score"] is not None]
            spread = float(np.std(energies)) if len(energies) > 1 else 0.0
            temperature = max(t_min, spread * coupling)
            index = len(self.trials) % len(members)
            member = members[index]
            jitter = self.rng.normal(0.0, member["radius"], self.space.size)
            candidate = _clamp(member["vector"] + jitter)
            params = self.space.decode(candidate)
            trial = self._record(params)
            if self._accept(member["score"], trial.score, temperature):
                improved = self._improves(trial.score, member["score"])
                member["vector"] = candidate
                member["score"] = trial.score
                member["radius"] = (
                    max(radius_min, member["radius"] * 0.6)
                    if improved
                    else min(radius_max, member["radius"] * 1.4)
                )
            else:
                member["radius"] = min(radius_max, member["radius"] * 1.15)
            if member["radius"] >= radius_max - 1e-12:
                member["radius"] = radius_min


def random_search(space: Space, budget: int, seed: int, evaluate: Evaluate) -> list[Trial]:
    return SearchRun(space=space, strategy="random", budget=budget, seed=seed, evaluate=evaluate).run()


def grid_search(space: Space, budget: int, seed: int, evaluate: Evaluate) -> list[Trial]:
    return SearchRun(space=space, strategy="grid", budget=budget, seed=seed, evaluate=evaluate).run()
