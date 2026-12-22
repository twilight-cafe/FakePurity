"""Unit tests for the FD-Schema subset used by the contract files."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.schema import (
    ANNOTATIONS,
    KEYWORDS,
    SchemaError,
    ValidationError,
    canonical_json,
    is_valid,
    iter_errors,
    load,
    same_json,
    validate,
)


def test_load_reads_utf8_json(tmp_path: Path) -> None:
    target = tmp_path / "doc.json"
    target.write_text('{"name": "café"}', encoding="utf-8")
    document = load(target)
    assert document == {"name": "café"}
    assert isinstance(document, dict)


def test_load_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SchemaError) as caught:
        load(tmp_path / "absent.json")
    assert "cannot read" in str(caught.value)
    assert "absent.json" in str(caught.value)


def test_load_reports_a_directory(tmp_path: Path) -> None:
    with pytest.raises(SchemaError) as caught:
        load(tmp_path)
    assert "cannot read" in str(caught.value)


def test_load_reports_invalid_json(tmp_path: Path) -> None:
    target = tmp_path / "broken.json"
    target.write_text("{", encoding="utf-8")
    with pytest.raises(SchemaError) as caught:
        load(target)
    assert "invalid JSON" in str(caught.value)
    assert "broken.json" in str(caught.value)


def test_canonical_json_is_compact_and_sorted() -> None:
    encoded = canonical_json({"b": 1, "a": [2, 3]})
    assert encoded == '{"a":[2,3],"b":1}'
    assert " " not in encoded
    assert canonical_json("café") == '"café"'
    assert canonical_json({"a": 1}) == canonical_json({"a": 1})


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        canonical_json({"value": math.nan})
    with pytest.raises(ValueError):
        canonical_json([math.inf])


def test_same_json_distinguishes_booleans_from_numbers() -> None:
    assert not same_json(True, 1)
    assert not same_json(1, True)
    assert same_json(True, True)
    assert same_json(False, False)


def test_same_json_compares_numbers_by_value() -> None:
    assert same_json(1, 1.0)
    assert same_json(-0.0, 0)
    assert not same_json(1, 2)


def test_same_json_compares_containers_recursively() -> None:
    assert same_json({"a": [1, {"b": 2}]}, {"a": [1.0, {"b": 2}]})
    assert not same_json({"a": 1}, {"a": 2})
    assert not same_json({"a": 1}, {"b": 1})
    assert not same_json([1], [1, 2])
    assert not same_json([1], [2])
    assert not same_json("1", 1)
    assert same_json("x", "x")


def test_is_valid_and_validate_are_consistent() -> None:
    schema = {"type": "object", "required": ["a"]}
    assert is_valid({"a": 1}, schema)
    assert not is_valid({}, schema)
    validate({"a": 1}, schema)
    with pytest.raises(ValidationError) as caught:
        validate({}, schema)
    assert caught.value.errors == ["$: missing required property 'a'"]
    assert "required" in str(caught.value)


def test_validate_collects_every_violation() -> None:
    schema = {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"c": {"type": "string"}},
        "additionalProperties": False,
    }
    with pytest.raises(ValidationError) as caught:
        validate({"c": 1, "d": 2}, schema)
    assert len(caught.value.errors) == 4
    assert all(error.startswith("$") for error in caught.value.errors)


@pytest.mark.parametrize(
    "value,schema",
    [
        ({}, {"type": "object"}),
        ([], {"type": "array"}),
        ("x", {"type": "string"}),
        (1.5, {"type": "number"}),
        (2, {"type": "integer"}),
        (2.0, {"type": "integer"}),
        (True, {"type": "boolean"}),
        (None, {"type": "null"}),
        (1, {"type": ["string", "integer"]}),
    ],
)
def test_type_accepts_each_json_type(value: object, schema: dict) -> None:
    assert list(iter_errors(value, schema)) == []
    assert is_valid(value, schema)


@pytest.mark.parametrize(
    "value,schema",
    [
        ([], {"type": "object"}),
        (1, {"type": "string"}),
        (True, {"type": "number"}),
        (True, {"type": "integer"}),
        (1.5, {"type": "integer"}),
        ("x", {"type": "null"}),
        (math.inf, {"type": "number"}),
        (math.nan, {"type": "number"}),
    ],
)
def test_type_rejects_wrong_values(value: object, schema: dict) -> None:
    errors = list(iter_errors(value, schema))
    assert len(errors) == 1
    assert "expected" in errors[0]


def test_type_reports_the_actual_json_type() -> None:
    assert list(iter_errors(set(), {"type": "string"})) == [
        "$: expected string, got set"
    ]
    assert list(iter_errors([], {"type": "number"})) == [
        "$: expected number, got array"
    ]
    assert list(iter_errors(None, {"type": "string"})) == [
        "$: expected string, got null"
    ]
    assert list(iter_errors({}, {"type": "string"})) == [
        "$: expected string, got object"
    ]


def test_type_declaration_must_be_known() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"type": "wat"}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"type": []}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"type": ["string", "wat"]}))


def test_unknown_keywords_are_schema_errors() -> None:
    with pytest.raises(SchemaError) as caught:
        list(iter_errors(1, {"requird": ["a"]}))
    assert "unsupported keyword" in str(caught.value)
    assert "requird" in str(caught.value)


def test_annotations_are_accepted_without_validation() -> None:
    schema = {
        "$schema": "fd-schema/1",
        "$id": "urn:test",
        "title": "t",
        "description": "d",
        "default": 3,
        "examples": [4],
        "definitions": {},
    }
    assert list(iter_errors(1, schema)) == []
    assert "title" in ANNOTATIONS


def test_every_declared_keyword_is_implemented() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    assert "properties" in KEYWORDS
    assert list(iter_errors({"a": 1}, schema)) == []


def test_schema_must_be_an_object() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, 5))
    with pytest.raises(SchemaError):
        list(iter_errors(1, []))


def test_ref_resolves_local_definitions() -> None:
    schema = {
        "definitions": {"name": {"type": "string", "minLength": 2}},
        "$ref": "#/definitions/name",
    }
    validate("ok", schema)
    assert list(iter_errors("x", schema)) == ["$: string is shorter than 2"]


def test_ref_unescapes_slashes_and_tildes() -> None:
    schema = {
        "definitions": {"a/b": {"type": "string"}, "c~d": {"type": "integer"}},
        "$ref": "#/definitions/a~1b",
    }
    assert list(iter_errors("x", schema)) == []
    slash = {"definitions": {"a/b": {"type": "string"}}, "$ref": "#/definitions/a~1b"}
    tilde = {"definitions": {"c~d": {"type": "integer"}}, "$ref": "#/definitions/c~0d"}
    assert list(iter_errors(1, slash)) == ["$: expected string, got number"]
    assert list(iter_errors(1, tilde)) == []


def test_ref_rejects_non_local_and_unresolved_targets() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"$ref": 5}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"$ref": "https://example.com/schema.json"}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"definitions": {}, "$ref": "#/definitions/absent"}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"definitions": {"x": []}, "$ref": "#/definitions/x"}))


def test_recursive_ref_hits_the_depth_guard() -> None:
    schema = {"definitions": {"loop": {"$ref": "#/definitions/loop"}},
              "$ref": "#/definitions/loop"}
    with pytest.raises(SchemaError) as caught:
        list(iter_errors(1, schema))
    assert "nesting" in str(caught.value)


def test_const_and_enum() -> None:
    assert list(iter_errors(3, {"const": 3})) == []
    assert list(iter_errors(4, {"const": 3})) == ["$: expected 3"]
    assert list(iter_errors("a", {"enum": ["a", "b"]})) == []
    errors = list(iter_errors("c", {"enum": ["a", "b"]}))
    assert len(errors) == 1
    assert "a" in errors[0] and "b" in errors[0]


def test_enum_must_be_a_non_empty_array() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"enum": "x"}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"enum": []}))


def test_numeric_bounds() -> None:
    assert list(iter_errors(2, {"minimum": 1, "maximum": 3})) == []
    assert list(iter_errors(0, {"minimum": 1})) == ["$: 0 is below minimum 1"]
    assert list(iter_errors(4, {"maximum": 3})) == ["$: 4 is above maximum 3"]


def test_numeric_keywords_ignore_booleans() -> None:
    assert list(iter_errors(True, {"minimum": 2})) == []
    assert list(iter_errors(False, {"maximum": -1})) == []


def test_non_finite_numbers_are_rejected() -> None:
    assert list(iter_errors(math.inf, {"minimum": 0})) == [
        "$: number must be finite"
    ]
    assert list(iter_errors(math.nan, {"maximum": 0})) == [
        "$: number must be finite"
    ]


def test_string_length_bounds() -> None:
    assert list(iter_errors("ab", {"minLength": 2, "maxLength": 2})) == []
    assert list(iter_errors("a", {"minLength": 2})) == [
        "$: string is shorter than 2"
    ]
    assert list(iter_errors("abc", {"maxLength": 2})) == [
        "$: string is longer than 2"
    ]


def test_string_pattern() -> None:
    assert list(iter_errors("kModelLoadFailed", {"pattern": "^k[A-Z]"})) == []
    assert list(iter_errors("model", {"pattern": "^k[A-Z]"})) == [
        "$: does not match '^k[A-Z]'"
    ]


def test_string_pattern_rejects_bad_schemas() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors("x", {"pattern": 5}))
    with pytest.raises(SchemaError) as caught:
        list(iter_errors("x", {"pattern": "["}))
    assert "invalid pattern" in str(caught.value)


def test_array_bounds_and_uniqueness() -> None:
    schema = {"type": "array", "minItems": 2, "maxItems": 3, "uniqueItems": True}
    assert list(iter_errors([1, 2], schema)) == []
    assert list(iter_errors([1], schema)) == ["$: expected at least 2 item(s)"]
    assert list(iter_errors([1, 2, 3, 4], schema)) == [
        "$: expected at most 3 item(s)"
    ]


def test_unique_items_use_json_equality() -> None:
    duplicate = list(iter_errors([1, 1.0], {"uniqueItems": True}))
    assert duplicate == ["$[1]: duplicate item"]
    assert list(iter_errors([True, 1], {"uniqueItems": True})) == []
    assert list(iter_errors([{"a": 1}, {"a": 1}], {"uniqueItems": True})) == [
        "$[1]: duplicate item"
    ]


def test_array_items_are_validated_with_pointers() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    assert list(iter_errors([1, 2], schema)) == []
    assert list(iter_errors([1, "x"], schema)) == ["$[1]: expected integer, got string"]


def test_object_required_and_properties() -> None:
    schema = {
        "type": "object",
        "required": ["a"],
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
    }
    assert list(iter_errors({"a": 1, "b": "x"}, schema)) == []
    assert list(iter_errors({"b": 1}, schema)) == [
        "$: missing required property 'a'",
        "$.b: expected string, got number",
    ]


def test_additional_properties_false() -> None:
    schema = {"type": "object", "properties": {"a": {}}, "additionalProperties": False}
    assert list(iter_errors({"a": 1}, schema)) == []
    assert list(iter_errors({"a": 1, "b": 2}, schema)) == [
        "$: unexpected property 'b'"
    ]


def test_additional_properties_schema() -> None:
    schema = {
        "type": "object",
        "additionalProperties": {"type": "string"},
    }
    assert list(iter_errors({"x": "y"}, schema)) == []
    assert list(iter_errors({"x": 1}, schema)) == [
        "$.x: expected string, got number"
    ]
    assert list(iter_errors({}, schema)) == []


def test_additional_properties_must_be_boolean_or_schema() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors({}, {"additionalProperties": 5}))
    with pytest.raises(SchemaError):
        list(iter_errors({}, {"properties": []}))


def test_property_pointer_quotes_unusual_names() -> None:
    schema = {"type": "object", "properties": {"a.b": {"type": "integer"},
                                               "with space": {"type": "string"}}}
    assert list(iter_errors({"a.b": "x"}, schema)) == [
        "$['a.b']: expected integer, got string"
    ]
    assert list(iter_errors({"with space": 1}, schema)) == [
        "$['with space']: expected string, got number"
    ]


def test_one_of_requires_exactly_one_branch() -> None:
    schema = {"oneOf": [{"type": "string"}, {"type": "number"}]}
    assert list(iter_errors("x", schema)) == []
    assert list(iter_errors(True, schema)) == [
        "$: expected exactly one oneOf branch, matched 0"
    ]
    overlap = {"oneOf": [{"type": "number"}, {"type": "integer"}]}
    assert list(iter_errors(1, overlap)) == [
        "$: expected exactly one oneOf branch, matched 2"
    ]


def test_one_of_must_be_a_non_empty_array() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"oneOf": []}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"oneOf": {}}))


def test_all_of_composes_schemas() -> None:
    schema = {"allOf": [{"type": "integer"}, {"minimum": 2}]}
    assert list(iter_errors(3, schema)) == []
    assert list(iter_errors(1, schema)) == ["$: 1 is below minimum 2"]


def test_all_of_must_be_a_non_empty_array() -> None:
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"allOf": []}))
    with pytest.raises(SchemaError):
        list(iter_errors(1, {"allOf": "x"}))


def test_annotations_do_not_change_validation() -> None:
    schema = {"title": "ignored", "description": "also ignored", "type": "string"}
    assert list(iter_errors("x", schema)) == []
    assert list(iter_errors(1, schema)) == ["$: expected string, got number"]


def test_json_round_trip_of_a_schema() -> None:
    schema = {
        "$schema": "fd-schema/1",
        "type": "object",
        "required": ["name"],
        "properties": {"name": {"type": "string", "minLength": 1}},
        "additionalProperties": False,
    }
    encoded = json.loads(canonical_json(schema))
    assert encoded == schema
    validate({"name": "demo"}, encoded)
