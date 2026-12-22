"""FD-Schema: the JSON-Schema subset used by ``contract/*.schema.json``.

The repository must not depend on a third-party validator, so this module
implements exactly the keywords the contract uses.  Unknown keywords are a
schema bug, not a silently ignored hint: ``iter_errors`` raises
``SchemaError`` for them.  That keeps a typo such as ``"requird"`` from
disabling a rule without anybody noticing.

The public surface is four functions:

``load``          read a schema or fixture from disk
``iter_errors``   lazily yield human readable violations
``validate``      raise :class:`ValidationError` with every violation
``is_valid``      boolean convenience wrapper

Pointers are JSON-Pointer inspired (``$``, ``$.commands[0].name``) because
they end up in test failures and error details.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Keywords that only carry documentation.  They are accepted everywhere and
# never change validation.
ANNOTATIONS = frozenset(
    {
        "$schema",
        "$id",
        "title",
        "description",
        "default",
        "examples",
        "definitions",
        "$defs",
    }
)

# Keywords that validate.  Keep this in sync with the implementation below;
# the test suite asserts that every name here has a case.
KEYWORDS = frozenset(
    {
        "$ref",
        "type",
        "enum",
        "const",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "oneOf",
        "allOf",
    }
)

_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})
_MAX_DEPTH = 64


class SchemaError(ValueError):
    """The schema itself is malformed or uses an unsupported keyword."""


class ValidationError(ValueError):
    """An instance does not satisfy a schema."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def load(path: str | Path) -> Any:
    """Read a UTF-8 JSON document, reporting the path on failure."""

    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaError(f"{target}: cannot read: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{target}: invalid JSON: {exc}") from exc


def canonical_json(value: Any) -> str:
    """Deterministic compact JSON used for hashes and fixture comparison."""

    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def same_json(left: Any, right: Any) -> bool:
    """JSON equality: ``true`` is not ``1``, but ``1`` equals ``1.0``."""

    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_json(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_json(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def is_valid(instance: Any, schema: Any) -> bool:
    """True when ``instance`` satisfies ``schema``."""

    return not list(iter_errors(instance, schema))


def validate(instance: Any, schema: Any) -> None:
    """Raise :class:`ValidationError` unless ``instance`` satisfies ``schema``."""

    errors = list(iter_errors(instance, schema))
    if errors:
        raise ValidationError(errors)


def iter_errors(instance: Any, schema: Any) -> Iterator[str]:
    """Yield every violation, in document order."""

    yield from _iter(instance, schema, schema, "$", 0)


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------


def _iter(
    instance: Any, schema: Any, root: Any, pointer: str, depth: int
) -> Iterator[str]:
    if depth > _MAX_DEPTH:
        raise SchemaError(f"{pointer}: schema nesting exceeds {_MAX_DEPTH}")
    if not isinstance(schema, dict):
        raise SchemaError(f"{pointer}: schema must be an object")

    _check_keywords(schema, pointer)

    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root, pointer)
        yield from _iter(instance, target, root, pointer, depth + 1)
        return

    declared = schema.get("type")
    if declared is not None:
        names = [declared] if isinstance(declared, str) else list(declared)
        if not names or any(name not in _TYPES for name in names):
            raise SchemaError(f"{pointer}: invalid type declaration {declared!r}")
        if not any(_matches_type(instance, name) for name in names):
            actual = _json_type(instance)
            yield f"{pointer}: expected {' or '.join(names)}, got {actual}"
            return

    if "const" in schema and not same_json(instance, schema["const"]):
        yield f"{pointer}: expected {canonical_json(schema['const'])}"

    if "enum" in schema:
        options = schema["enum"]
        if not isinstance(options, list) or not options:
            raise SchemaError(f"{pointer}: enum must be a non-empty array")
        if not any(same_json(instance, option) for option in options):
            rendered = ", ".join(canonical_json(option) for option in options)
            yield f"{pointer}: expected one of [{rendered}]"

    if isinstance(instance, bool):
        pass  # bool is not a number for the numeric keywords
    elif isinstance(instance, (int, float)):
        if not math.isfinite(instance):
            yield f"{pointer}: number must be finite"
        else:
            if "minimum" in schema and instance < schema["minimum"]:
                yield f"{pointer}: {instance} is below minimum {schema['minimum']}"
            if "maximum" in schema and instance > schema["maximum"]:
                yield f"{pointer}: {instance} is above maximum {schema['maximum']}"

    if isinstance(instance, str):
        yield from _check_string(instance, schema, pointer)

    if isinstance(instance, list):
        yield from _check_array(instance, schema, root, pointer, depth)

    if isinstance(instance, dict):
        yield from _check_object(instance, schema, root, pointer, depth)

    if "oneOf" in schema:
        branches = schema["oneOf"]
        if not isinstance(branches, list) or not branches:
            raise SchemaError(f"{pointer}: oneOf must be a non-empty array")
        matches = sum(1 for branch in branches if not list(_iter(instance, branch, root, pointer, depth + 1)))
        if matches != 1:
            yield f"{pointer}: expected exactly one oneOf branch, matched {matches}"

    if "allOf" in schema:
        branches = schema["allOf"]
        if not isinstance(branches, list) or not branches:
            raise SchemaError(f"{pointer}: allOf must be a non-empty array")
        for branch in branches:
            yield from _iter(instance, branch, root, pointer, depth + 1)


def _check_keywords(schema: dict[str, Any], pointer: str) -> None:
    for key in schema:
        if key in ANNOTATIONS or key in KEYWORDS:
            continue
        raise SchemaError(f"{pointer}: unsupported keyword {key!r}")


def _check_string(instance: str, schema: dict[str, Any], pointer: str) -> Iterator[str]:
    if "minLength" in schema and len(instance) < schema["minLength"]:
        yield f"{pointer}: string is shorter than {schema['minLength']}"
    if "maxLength" in schema and len(instance) > schema["maxLength"]:
        yield f"{pointer}: string is longer than {schema['maxLength']}"
    if "pattern" in schema:
        pattern = schema["pattern"]
        if not isinstance(pattern, str):
            raise SchemaError(f"{pointer}: pattern must be a string")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise SchemaError(f"{pointer}: invalid pattern {pattern!r}: {exc}") from exc
        if compiled.search(instance) is None:
            yield f"{pointer}: does not match {pattern!r}"


def _check_array(
    instance: list[Any], schema: dict[str, Any], root: Any, pointer: str, depth: int
) -> Iterator[str]:
    if "minItems" in schema and len(instance) < schema["minItems"]:
        yield f"{pointer}: expected at least {schema['minItems']} item(s)"
    if "maxItems" in schema and len(instance) > schema["maxItems"]:
        yield f"{pointer}: expected at most {schema['maxItems']} item(s)"
    if schema.get("uniqueItems"):
        seen: list[Any] = []
        for index, item in enumerate(instance):
            if any(same_json(item, previous) for previous in seen):
                yield f"{pointer}[{index}]: duplicate item"
            else:
                seen.append(item)
    if "items" in schema:
        item_schema = schema["items"]
        for index, item in enumerate(instance):
            yield from _iter(item, item_schema, root, f"{pointer}[{index}]", depth + 1)


def _check_object(
    instance: dict[str, Any], schema: dict[str, Any], root: Any, pointer: str, depth: int
) -> Iterator[str]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise SchemaError(f"{pointer}: properties must be an object")

    for name in schema.get("required", []):
        if name not in instance:
            yield f"{pointer}: missing required property {name!r}"

    for name, sub_schema in properties.items():
        if name in instance:
            yield from _iter(
                instance[name], sub_schema, root, _property_pointer(pointer, name), depth + 1
            )

    extra = schema.get("additionalProperties", True)
    unknown = [name for name in instance if name not in properties]
    if extra is False:
        for name in unknown:
            yield f"{pointer}: unexpected property {name!r}"
    elif isinstance(extra, dict):
        for name in unknown:
            yield from _iter(
                instance[name], extra, root, _property_pointer(pointer, name), depth + 1
            )
    elif extra is not True:
        raise SchemaError(f"{pointer}: additionalProperties must be a boolean or schema")


def _resolve_ref(reference: Any, root: Any, pointer: str) -> Any:
    if not isinstance(reference, str) or not reference.startswith("#/"):
        raise SchemaError(f"{pointer}: only local $ref values are supported")
    node = root
    for raw in reference[2:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or token not in node:
            raise SchemaError(f"{pointer}: unresolved $ref {reference!r}")
        node = node[token]
    if not isinstance(node, dict):
        raise SchemaError(f"{pointer}: $ref {reference!r} is not a schema")
    return node


def _matches_type(instance: Any, name: str) -> bool:
    if name == "object":
        return isinstance(instance, dict)
    if name == "array":
        return isinstance(instance, list)
    if name == "string":
        return isinstance(instance, str)
    if name == "boolean":
        return isinstance(instance, bool)
    if name == "null":
        return instance is None
    if name == "integer":
        if isinstance(instance, bool):
            return False
        if isinstance(instance, int):
            return True
        return isinstance(instance, float) and math.isfinite(instance) and instance.is_integer()
    # The caller only passes names from _TYPES, so this is "number".
    if isinstance(instance, bool):
        return False
    return isinstance(instance, (int, float)) and math.isfinite(instance)


def _json_type(instance: Any) -> str:
    if instance is None:
        return "null"
    if isinstance(instance, bool):
        return "boolean"
    if isinstance(instance, (int, float)):
        return "number"
    if isinstance(instance, str):
        return "string"
    if isinstance(instance, list):
        return "array"
    if isinstance(instance, dict):
        return "object"
    return type(instance).__name__


def _property_pointer(pointer: str, name: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return f"{pointer}.{name}"
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    return f"{pointer}['{escaped}']"
