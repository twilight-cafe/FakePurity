"""Parameter specifications shared by the command layer and the step catalogue.

One description drives three things: argument coercion, ``GET /v1/commands``
introspection and the hyper-parameter search space.  Keeping it in one place is what
makes "what you can type" and "what you can search" the same question.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from .errors import invalid

TYPES: tuple[str, ...] = (
    "string",
    "integer",
    "number",
    "boolean",
    "string-list",
    "json",
)

#: The largest seed ``numpy.random.RandomState`` accepts.  pandas ``sample`` and
#: scikit-learn's ``random_state`` both go through it, so a larger seed fails
#: deep inside a fit (or the worker) instead of as an invalid argument.
MAX_SEED = 0xFFFFFFFF

#: JSON integers are unbounded in Python, but every consumer here (row counts,
#: feature codes, seeds) works inside a machine integer; a larger value used to
#: escape as an ``OverflowError`` while being converted to a float.
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


@dataclass
class ParamSpec:
    name: str
    type: str = "string"
    required: bool = False
    default: Any = None
    choices: Optional[tuple[str, ...]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    description: str = ""
    #: Accepted input spellings mapped to the canonical choice.  Not exported in
    #: ``to_json``: the console and prompts only offer the canonical values.
    aliases: Optional[dict[str, str]] = None

    def to_json(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "description": self.description,
        }
        if self.default is not None:
            document["default"] = self.default
        if self.choices is not None:
            document["choices"] = list(self.choices)
        if self.aliases is not None:
            document["aliases"] = dict(self.aliases)
        if self.minimum is not None:
            document["minimum"] = self.minimum
        if self.maximum is not None:
            document["maximum"] = self.maximum
        return document

    def coerce(self, raw: Any) -> Any:
        if self.type == "integer":
            return self._integer(raw)
        if self.type == "number":
            return self._number(raw)
        if self.type == "boolean":
            return self._boolean(raw)
        if self.type == "string-list":
            return self._string_list(raw)
        if self.type == "json":
            return raw
        return self._string(raw)

    # -- individual coercions ------------------------------------------
    def _integer(self, raw: Any) -> int:
        if isinstance(raw, bool):
            raise invalid(f"parameter '{self.name}' expects an integer", repr(raw))
        if isinstance(raw, int):
            value = raw
        elif isinstance(raw, float) and raw.is_integer():
            value = int(raw)
        elif isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
            try:
                value = int(raw.strip())
            except ValueError as exc:
                raise invalid(
                    f"parameter '{self.name}' expects an integer", repr(raw)
                ) from exc
        else:
            raise invalid(f"parameter '{self.name}' expects an integer", repr(raw))
        if not INT64_MIN <= value <= INT64_MAX:
            # A JSON integer is unbounded in Python; downstream consumers (row
            # counts, feature codes converted to float) only work in 64 bits.
            raise invalid(
                f"parameter '{self.name}' must fit in a signed 64-bit integer",
                repr(raw),
            )
        self._check_range(value)
        return value

    def _number(self, raw: Any) -> float:
        if isinstance(raw, bool):
            raise invalid(f"parameter '{self.name}' expects a number", repr(raw))
        if isinstance(raw, (int, float)):
            try:
                value = float(raw)
            except OverflowError as exc:
                # An unbounded JSON integer no longer fits a float.
                raise invalid(
                    f"parameter '{self.name}' must be a finite number", repr(raw)
                ) from exc
        elif isinstance(raw, str):
            try:
                value = float(raw)
            except ValueError as exc:
                raise invalid(
                    f"parameter '{self.name}' expects a number", repr(raw)
                ) from exc
        else:
            raise invalid(f"parameter '{self.name}' expects a number", repr(raw))
        if not math.isfinite(value):
            # JSON parsers accept NaN and Infinity, and NaN also slips through
            # every minimum/maximum comparison below.
            raise invalid(
                f"parameter '{self.name}' must be a finite number", repr(raw)
            )
        self._check_range(value)
        return value

    def _boolean(self, raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int) and raw in (0, 1):
            return bool(raw)
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                return True
            if lowered in ("false", "0", "no", "off"):
                return False
        raise invalid(f"parameter '{self.name}' expects a boolean", repr(raw))

    def _string_list(self, raw: Any) -> list[str]:
        if isinstance(raw, str):
            values = [raw]
        elif isinstance(raw, (list, tuple)):
            values = []
            for item in raw:
                if isinstance(item, (dict, list)):
                    raise invalid(
                        f"parameter '{self.name}' expects a list of strings", repr(item)
                    )
                values.append(str(item))
        else:
            raise invalid(
                f"parameter '{self.name}' expects a list of strings", repr(raw)
            )
        if self.aliases:
            values = [self.aliases.get(value, value) for value in values]
        if self.choices is not None:
            unknown = [value for value in values if value not in self.choices]
            if unknown:
                raise invalid(
                    f"parameter '{self.name}' must use: {', '.join(self.choices)}",
                    "unknown: " + ", ".join(unknown),
                )
        return values

    def _string(self, raw: Any) -> str:
        if isinstance(raw, (dict, list)):
            raise invalid(f"parameter '{self.name}' expects a string", repr(raw))
        value = str(raw)
        if self.choices is not None and value not in self.choices:
            raise invalid(
                f"parameter '{self.name}' must be one of {', '.join(self.choices)}",
                value,
            )
        return value

    def _check_range(self, value: float) -> None:
        if self.minimum is not None and value < self.minimum:
            raise invalid(
                f"parameter '{self.name}' must be >= {self.minimum}", str(value)
            )
        if self.maximum is not None and value > self.maximum:
            raise invalid(
                f"parameter '{self.name}' must be <= {self.maximum}", str(value)
            )


def coerce_document(
    specs: Sequence[ParamSpec],
    raw: Any,
    *,
    context: str,
    strict: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Coerce ``raw`` against ``specs``.

    ``strict`` rejects unknown keys (step parameters); the command layer instead
    reports them as warnings so a client can evolve ahead of the server.
    """

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise invalid(f"{context} must be a JSON object", f"got {type(raw).__name__}")
    by_name = {spec.name: spec for spec in specs}
    values: dict[str, Any] = {}
    warnings: list[str] = []
    for key, value in raw.items():
        spec = by_name.get(key)
        if spec is None:
            if strict:
                raise invalid(
                    f"unknown parameter '{key}' in {context}",
                    "accepted: " + ", ".join(sorted(by_name)) if by_name else "none",
                )
            warnings.append(f"unknown argument '{key}' for {context}")
            continue
        if value is None:
            # JSON null means "not provided": using it must fall back to the
            # default instead of coercing the string "None".
            continue
        values[key] = spec.coerce(value)
    for spec in specs:
        if spec.name in values:
            continue
        if spec.required:
            raise invalid(f"{context} is missing required parameter '{spec.name}'")
        if spec.default is not None:
            values[spec.name] = spec.default
    return values, warnings


def find_spec(specs: Iterable[ParamSpec], name: str) -> Optional[ParamSpec]:
    for spec in specs:
        if spec.name == name:
            return spec
    return None
