"""Hyper-parameter search spaces.

A space is a list of :class:`Dimension` objects derived from the algorithm's declared
parameters.  Anything that can be typed can be searched; a parameter without a range
(``hidden_sizes``, free-form strings) is skipped unless the caller supplies
``{"choices": [...]}`` or ``{"min":..,"max":..}``.

Every strategy works in the unit cube: a vector of numbers in ``[0, 1]`` is decoded
into a parameter dictionary, which is what lets simulated annealing, coupled annealing
and random search share one representation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..errors import CommandError, invalid
from ..spec import ParamSpec
from ..train.specs import AlgorithmSpec

MAX_GRID_POINTS = 200000
INT_DEFAULT = (1, 128)
FLOAT_DEFAULT = (1e-4, 1.0)


@dataclass
class Dimension:
    name: str
    kind: str  # int | float | choice | bool
    low: float = 0.0
    high: float = 1.0
    step: Optional[float] = None
    log: bool = False
    choices: list[Any] = field(default_factory=list)
    default: Any = None

    def to_json(self) -> dict[str, Any]:
        document: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.kind in ("int", "float"):
            document["min"] = self.low
            document["max"] = self.high
            if self.step is not None:
                document["step"] = self.step
            document["log"] = self.log
        else:
            document["choices"] = list(self.choices)
        if self.default is not None:
            document["default"] = self.default
        return document

    # -- unit cube -------------------------------------------------------
    def encode(self, value: Any) -> float:
        if self.kind == "bool":
            return 1.0 if bool(value) else 0.0
        if self.kind == "choice":
            try:
                return self.choices.index(value) / max(1, len(self.choices) - 1)
            except ValueError:
                return 0.0
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        if self.log:
            low = math.log(max(self.low, 1e-12))
            high = math.log(max(self.high, 1e-11))
            return (math.log(max(number, 1e-12)) - low) / (high - low or 1.0)
        return (number - self.low) / ((self.high - self.low) or 1.0)

    def decode(self, position: float) -> Any:
        position = min(1.0, max(0.0, float(position)))
        if self.kind == "bool":
            return position >= 0.5
        if self.kind == "choice":
            index = int(round(position * (len(self.choices) - 1)))
            return self.choices[max(0, min(len(self.choices) - 1, index))]
        if self.log:
            low = math.log(max(self.low, 1e-12))
            high = math.log(max(self.high, 1e-11))
            value = math.exp(low + position * (high - low))
        else:
            value = self.low + position * (self.high - self.low)
        if self.step and self.step > 0:
            ratio = (value - self.low) / self.step
            if not math.isfinite(ratio):
                # A step far below the range makes the position-to-grid ratio
                # overflow; ``round(inf)`` raised OverflowError out of the search.
                raise invalid(
                    f"'{self.name}' cannot be sampled at this step",
                    "the step is too small for the range",
                )
            steps = round(ratio)
            value = self.low + steps * self.step
            if value > self.high:
                # Rounding to the nearest grid point can overshoot the declared
                # maximum; the last grid point at or below it is the real one.
                # The old behaviour sampled past `max` and the parameter layer
                # rejected the trial (or accepted a value outside the space).
                value = self.low + (steps - 1) * self.step
        if self.kind == "int":
            return int(round(value))
        return float(round(value, 10))

    # -- helpers ---------------------------------------------------------
    def grid(self) -> list[Any]:
        if self.kind in ("bool", "choice"):
            return list(self.choices)
        values: list[float] = []
        if self.step and self.step > 0:
            cursor = self.low
            while cursor <= self.high + 1e-12:
                values.append(cursor)
                if len(values) > MAX_GRID_POINTS:
                    # Check before materialising: a millisecond-sized step over a
                    # unit interval would otherwise build a billion floats (or
                    # loop forever when the step no longer changes the cursor)
                    # before the caller ever compares the total with the cap.
                    raise invalid(
                        "the grid is too large",
                        f"'{self.name}' alone needs more than {MAX_GRID_POINTS} "
                        "points; raise the step size or use strategy=random",
                    )
                cursor += self.step
        elif self.log:
            values = [
                math.exp(math.log(max(self.low, 1e-12)) + fraction * (math.log(max(self.high, 1e-11)) - math.log(max(self.low, 1e-12))))
                for fraction in (0.0, 0.5, 1.0)
            ]
        else:
            values = [self.low, (self.low + self.high) / 2.0, self.high]
        if self.kind == "int":
            return sorted({int(round(value)) for value in values})
        return sorted({round(float(value), 10) for value in values})


@dataclass
class Space:
    dimensions: list[Dimension]

    @property
    def size(self) -> int:
        return len(self.dimensions)

    def to_json(self) -> list[dict[str, Any]]:
        return [dimension.to_json() for dimension in self.dimensions]

    def decode(self, vector: Sequence[float]) -> dict[str, Any]:
        return {
            dimension.name: dimension.decode(position)
            for dimension, position in zip(self.dimensions, vector)
        }

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        vector = []
        for dimension in self.dimensions:
            value = params.get(dimension.name, dimension.default)
            vector.append(dimension.encode(value if value is not None else dimension.low))
        return np.asarray(vector, dtype=float)

    def sample(self, rng: np.random.RandomState) -> dict[str, Any]:
        return self.decode(rng.random_sample(self.size))

    def grid_points(self) -> list[dict[str, Any]]:
        axes = [dimension.grid() for dimension in self.dimensions]
        total = 1
        for axis in axes:
            total *= max(1, len(axis))
        if total > MAX_GRID_POINTS:
            raise invalid(
                "the grid is too large",
                f"{total} combinations; raise the step size or use strategy=random",
            )
        points = []
        for combination in itertools.product(*axes):
            points.append(
                {
                    dimension.name: value
                    for dimension, value in zip(self.dimensions, combination)
                }
            )
        return points


def _default_range(spec: ParamSpec) -> Optional[tuple[float, float]]:
    """A search range centred on the declared default, inside the declared bounds.

    Declared bounds are often *safety* limits rather than sensible search ranges
    (``n_neighbors`` goes up to 1000, ``epochs`` up to 5000).  Sampling that whole
    interval either fails to fit (more neighbours than rows) or takes hours, so the
    default is used as the centre and the range is narrowed to roughly one order of
    magnitude around it; the declared bounds still clamp the result.
    """

    if spec.type == "integer":
        low = float(spec.minimum) if spec.minimum is not None else INT_DEFAULT[0]
        high = float(spec.maximum) if spec.maximum is not None else INT_DEFAULT[1]
        if spec.default not in (None, 0):
            center = float(spec.default)
            low = max(low, math.floor(center / 4.0) or 1.0)
            high = min(high, max(center * 4.0, low + 1.0))
        return low, high
    if spec.type == "number":
        low = float(spec.minimum) if spec.minimum is not None else FLOAT_DEFAULT[0]
        high = float(spec.maximum) if spec.maximum is not None else FLOAT_DEFAULT[1]
        if spec.default not in (None, 0):
            center = float(spec.default)
            low = max(low, center / 10.0)
            high = min(high, max(center * 10.0, low * 2.0))
        return low, high
    return None


def build_space(spec: AlgorithmSpec, overrides: Optional[dict[str, Any]] = None) -> Space:
    overrides = overrides or {}
    if not isinstance(overrides, dict):
        # ``space`` is raw JSON at the command layer; a string or a list iterated
        # here and then raised AttributeError on ``.get`` (a 500).
        raise invalid(
            "space overrides must be a JSON object",
            f"got {type(overrides).__name__}",
        )
    declared = {param.name: param for param in spec.params}
    for name in overrides:
        if name not in declared:
            raise invalid(
                f"'{name}' is not a parameter of {spec.library}/{spec.name}",
                "searchable parameters: " + ", ".join(sorted(declared)),
            )
    dimensions: list[Dimension] = []
    for param in spec.params:
        override = overrides.get(param.name)
        if override is not None:
            dimensions.append(_dimension_from_override(param, override))
            continue
        if param.type == "boolean":
            dimensions.append(
                Dimension(
                    name=param.name,
                    kind="bool",
                    choices=[False, True],
                    default=bool(param.default) if param.default is not None else False,
                )
            )
            continue
        if param.choices:
            dimensions.append(
                Dimension(
                    name=param.name,
                    kind="choice",
                    choices=list(param.choices),
                    default=param.default,
                )
            )
            continue
        bounds = _default_range(param)
        if bounds is None:
            continue
        dimensions.append(
            Dimension(
                name=param.name,
                kind="int" if param.type == "integer" else "float",
                low=bounds[0],
                high=bounds[1],
                log=bool(override and override.get("log")),
                default=param.default,
            )
        )
    if not dimensions:
        raise invalid(
            f"{spec.library}/{spec.name} has no searchable parameters",
            "pass a 'space' object with explicit ranges or choices",
        )
    return Space(dimensions)


#: Keys an override may carry; anything else is a typo that would be silently
#: ignored and leave the dimension at its default range.
OVERRIDE_KEYS = frozenset({"choices", "min", "max", "low", "high", "step", "log", "type"})


def _number(value: Any, label: str) -> float:
    # ``bool`` is an ``int`` in Python, but ``true`` is not a range endpoint.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid(f"'{label}' must be a number", repr(value))
    try:
        number = float(value)
    except OverflowError as exc:
        # An unbounded JSON integer no longer fits a float.
        raise invalid(f"'{label}' must be a finite number", repr(value)) from exc
    if not math.isfinite(number):
        # NaN passes the min/max comparison below, and neither endpoint can be
        # sampled; a range must be finite on both ends.
        raise invalid(f"'{label}' must be a finite number", repr(value))
    return number


def _dimension_from_override(param: ParamSpec, override: Any) -> Dimension:
    if not isinstance(override, dict):
        raise invalid(f"the override for '{param.name}' must be a JSON object")
    unknown = sorted(set(override) - OVERRIDE_KEYS)
    if unknown:
        raise invalid(
            f"unknown key(s) in the override for '{param.name}': {', '.join(unknown)}",
            "allowed: " + ", ".join(sorted(OVERRIDE_KEYS)),
        )
    if "choices" in override:
        choices = override["choices"]
        if not isinstance(choices, list) or not choices:
            raise invalid(f"'{param.name}.choices' must be a non-empty list")
        for choice in choices:
            try:
                param.coerce(choice)
            except CommandError as error:
                raise invalid(
                    f"'{param.name}' has an unusable choice {choice!r}",
                    error.message,
                ) from error
        return Dimension(
            name=param.name,
            kind="choice",
            choices=list(choices),
            default=param.default,
        )
    low = override.get("min", override.get("low"))
    high = override.get("max", override.get("high"))
    if low is None or high is None:
        raise invalid(
            f"the override for '{param.name}' needs min and max, or choices"
        )
    low_value = _number(low, f"{param.name}.min")
    high_value = _number(high, f"{param.name}.max")
    if high_value < low_value:
        raise invalid(f"'{param.name}' has max < min")
    if not math.isfinite(high_value - low_value):
        # Both endpoints fit a float, but their span does not: decoding a
        # position then produced inf or NaN, and an integer dimension raised
        # ``int(nan)``/``int(inf)`` straight out of the search loop.
        raise invalid(
            f"'{param.name}' has a range too wide to sample",
            f"{low_value:g}..{high_value:g} spans more than a float",
        )
    log = override.get("log", False)
    if not isinstance(log, bool):
        raise invalid(f"'{param.name}.log' must be a boolean", repr(log))
    if log and low_value <= 0:
        raise invalid(
            f"'{param.name}' cannot search on a log scale from {low_value:g}",
            "log sampling needs min > 0",
        )
    step = override.get("step")
    if step is not None:
        if isinstance(step, bool) or not isinstance(step, (int, float)) or step <= 0:
            raise invalid(f"'{param.name}.step' must be a positive number", repr(step))
        step = _number(step, f"{param.name}.step")
        if not math.isfinite((high_value - low_value) / step):
            # Snapping a sampled position to this grid divides the span by the
            # step; when that ratio overflows a float the search loop crashed
            # with ``round(inf)`` instead of reporting a bad space.
            raise invalid(
                f"'{param.name}' has a step too small for its range",
                f"{low_value:g}..{high_value:g} with step {step:g}",
            )
    kind = "int" if param.type == "integer" or override.get("type") == "integer" else "float"
    return Dimension(
        name=param.name,
        kind=kind,
        low=low_value,
        high=high_value,
        step=step,
        log=log,
        default=param.default,
    )
