"""Driving a hyper-parameter search: evaluate, record, keep the winner."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..db import Database
from ..errors import CommandError, ErrorCode, invalid, training_failed
from ..layout import WorkspacePaths
from ..train import trainer
from ..train.metrics import METRIC_NAMES, TARGET_WEIGHTED_METRIC_NAMES
from ..train.specs import get_algorithm
from . import target_weighting as target_weights
from .space import build_space
from .strategies import SearchRun, Trial

SUPPORTED_METRICS = METRIC_NAMES + TARGET_WEIGHTED_METRIC_NAMES


@dataclass
class SearchOutcome:
    trials: list[Trial]
    best: Optional[Trial]
    metric: str
    strategy: str
    space: dict[str, Any]
    outcome: Optional[trainer.TrainingOutcome]


ALLOWED_OPTIONS = (
    "t0",
    "tmin",
    "cooling",
    "chains",
    "reheat",
    "coupling",
    "radius_min",
    "radius_max",
    "gamma",
    "gamma_min",
    "tunneling",
)


def parse_options(raw: Any) -> dict[str, Any]:
    """Validate the strategy options once, so a typo is a 400 and not a 500."""

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise invalid("options must be a JSON object")
    unknown = [key for key in raw if key not in ALLOWED_OPTIONS]
    if unknown:
        raise invalid(
            "unknown search option(s): " + ", ".join(unknown),
            "accepted: " + ", ".join(sorted(ALLOWED_OPTIONS)),
        )
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if key in ("chains", "reheat"):
            if isinstance(value, bool) or not isinstance(value, int):
                raise invalid(f"option '{key}' must be an integer", repr(value))
            if value < 1:
                raise invalid(f"option '{key}' must be at least 1", str(value))
            cleaned[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise invalid(f"option '{key}' must be a number", repr(value))
        try:
            number = float(value)
        except OverflowError as exc:
            # JSON has no integer bound, so 10**400 arrives as a Python int that
            # cannot become a float; letting it through crashed the sampler.
            raise invalid(
                f"option '{key}' must be a finite number", repr(value)
            ) from exc
        if not math.isfinite(number):
            # NaN slips past every ``< 0`` / ``<=`` comparison below, and an
            # infinite temperature never converges; both are bad input, not a
            # working strategy.
            raise invalid(f"option '{key}' must be a finite number", repr(value))
        if key == "cooling":
            if not 0.0 < number <= 1.0:
                raise invalid(
                    "option 'cooling' must be in (0, 1]",
                    f"got {number}; a cooling factor above 1 reheats instead of cooling",
                )
        elif key == "tunneling":
            if not 0.0 < number <= 1.0:
                raise invalid(
                    "option 'tunneling' must be in (0, 1]",
                    f"got {number}; a decay factor above 1 grows the field instead of shrinking it",
                )
        elif key == "radius_max":
            if number <= 0:
                raise invalid("option 'radius_max' must be positive", str(number))
        elif number < 0:
            raise invalid(f"option '{key}' must not be negative", str(number))
        cleaned[key] = number
    # Compare against the merged defaults too: supplying only one half of a pair
    # must not slip an impossible combination past the entry point.
    radius_min = cleaned.get("radius_min", 0.05)
    radius_max = cleaned.get("radius_max", 1.0)
    if radius_max < radius_min:
        raise invalid("option 'radius_max' must be >= 'radius_min'")
    if cleaned.get("gamma", 0.6) <= 0 and "gamma_min" not in cleaned:
        # A zero field forces the floor to zero, so the default floor is harmless.
        pass
    else:
        gamma = cleaned.get("gamma", 0.6)
        gamma_min = cleaned.get("gamma_min", 1e-06)
        if gamma_min > gamma:
            raise invalid("option 'gamma_min' must be <= 'gamma'")
    return cleaned


def execute(
    *,
    paths: WorkspacePaths,
    database: Database,
    job_id: str,
    applied_job: str,
    library: str,
    algorithm: str,
    space_overrides: Optional[dict[str, Any]],
    strategy: str,
    trials: int,
    metric: str,
    seed: int,
    threads: int,
    device: str,
    options: Optional[dict[str, Any]] = None,
    target_weighting: Optional[dict[str, Any]] = None,
    time_limit_seconds: int = 0,
    on_trial: Optional[Any] = None,
    should_cancel: Optional[Callable[[], None]] = None,
) -> SearchOutcome:
    def checkpoint() -> None:
        if should_cancel is not None:
            should_cancel()

    checkpoint()
    search_metric = metric or "balanced_accuracy"
    if search_metric not in SUPPORTED_METRICS:
        raise invalid(
            f"metric '{search_metric}' is not supported for scoring",
            "use " + ", ".join(SUPPORTED_METRICS),
        )
    weighting = target_weights.parse_target_weighting(target_weighting)
    if target_weighting is not None and search_metric not in TARGET_WEIGHTED_METRIC_NAMES:
        raise invalid(
            "target_weighting requires a target_weighted_* metric",
            f"metric '{search_metric}' does not use weights; use "
            + ", ".join(TARGET_WEIGHTED_METRIC_NAMES),
        )
    spec = get_algorithm(library, algorithm)
    space = build_space(spec, space_overrides or {})
    dataset = trainer.load_dataset(paths)
    # Encoding the hand-off is the expensive part that does not depend on the
    # parameters, so it happens once per search and every trial reuses it.
    checkpoint()
    prepared = trainer.prepare(dataset)
    checkpoint()
    # The weights depend only on the train and verify feature matrices, so they
    # are estimated once; every trial scores the same verify rows with them.
    verify_weights: Optional[Any] = None
    if search_metric in TARGET_WEIGHTED_METRIC_NAMES:
        verify_weights = target_weights.estimate_verify_weights(
            prepared.matrices["train"],
            prepared.matrices["verify"],
            **weighting,
        )
    outcomes: dict[str, trainer.TrainingOutcome] = {}

    def evaluate(params: dict[str, Any]) -> tuple[Optional[float], str, str]:
        try:
            outcome = trainer.train_one(
                dataset,
                library=library,
                algorithm=algorithm,
                params=params,
                seed=seed,
                threads=threads,
                device=device,
                paths=paths,
                prepared=prepared,
                should_cancel=should_cancel,
            )
        except CommandError as exc:
            if exc.code is ErrorCode.kCancelled:
                # A stop request must end the whole search, not become a failed
                # trial that the strategy keeps working around.
                raise
            return None, f"{exc.code.code}: {exc.message}", ""
        except Exception as exc:  # noqa: BLE001 - one bad point must not end the search
            return None, f"{type(exc).__name__}: {exc}", ""
        if verify_weights is None:
            verify = outcome.metrics.get("verify") or {}
            score = verify.get(search_metric)
        else:
            # Weighted metrics are not stored in the unweighted metric block:
            # score the same verify rows the trainer evaluated, with the
            # weights estimated once before the trial loop.
            score = target_weights.weighted_verify_score(
                search_metric, outcome.evaluations, verify_weights
            )
        numeric = float(score) if isinstance(score, (int, float)) else None
        outcomes[outcome.digest] = outcome
        return numeric, "", outcome.digest

    run = SearchRun(
        space=space,
        strategy=strategy,
        budget=trials,
        seed=seed,
        evaluate=evaluate,
        options=options,
        time_limit_seconds=time_limit_seconds,
        maximize=search_metric != "log_loss",
        observer=on_trial,
        should_cancel=should_cancel,
    )
    run.run()
    checkpoint()
    best = run.best
    if best is None:
        raise training_failed(
            "no hyper-parameter trial succeeded",
            "; ".join(trial.error for trial in run.trials[:3]) or "every trial failed",
        )
    for trial in run.trials:
        checkpoint()
        database.insert_trial(
            job_id,
            {
                "trial": trial.index,
                "strategy": strategy,
                "score": trial.score,
                "params": trial.params,
                "status": "ok" if not trial.error else "failed",
                "error": trial.error,
                "model_hash": trial.model_hash,
                "duration_ms": trial.duration_ms,
            },
        )
    outcome = outcomes[best.model_hash]
    checkpoint()
    trainer.persist(
        database,
        paths,
        outcome,
        job_id=job_id,
        applied_job=applied_job,
        is_best=True,
        search_job=job_id,
    )
    return SearchOutcome(
        trials=run.trials,
        best=best,
        metric=search_metric,
        strategy=strategy,
        space={"strategy": strategy, "dimensions": space.to_json()},
        outcome=outcome,
    )


def summarize(result: SearchOutcome) -> str:
    lines = [
        f"{result.strategy} search over {len(result.trials)} trial(s), "
        f"scored on the validation split by {result.metric}"
    ]
    if result.best is not None:
        lines.append(f"best trial {result.best.index}: {result.best.score}")
        lines.append("best parameters: " + json.dumps(result.best.params, sort_keys=True))
    if result.outcome is not None:
        lines.append(
            "model " + result.outcome.digest[:12] + " (" + result.outcome.algorithm + ")"
        )
    return "\n".join(lines)
