"""ParamSpec coercion corpus.

Every row is a value the command layer can receive over HTTP.  Valid rows are
compared with the python value the spec must produce; invalid rows must raise
``kInvalidArgument``.  The tables keep the cases readable and one per line.
"""

from __future__ import annotations

import pytest

from fakedream.errors import CommandError
from fakedream.spec import MAX_SEED, ParamSpec, coerce_document, find_spec

INTEGERS = [
    ("0", 0),
    ("1", 1),
    ("-1", -1),
    ("2", 2),
    ("-2", -2),
    ("3", 3),
    ("-3", -3),
    ("4", 4),
    ("-4", -4),
    ("5", 5),
    ("-5", -5),
    ("6", 6),
    ("-6", -6),
    ("7", 7),
    ("-7", -7),
    ("8", 8),
    ("-8", -8),
    ("9", 9),
    ("-9", -9),
    ("10", 10),
    ("-10", -10),
    ("11", 11),
    ("-11", -11),
    ("12", 12),
    ("-12", -12),
    ("13", 13),
    ("-13", -13),
    ("14", 14),
    ("-14", -14),
    ("15", 15),
    ("-15", -15),
    ("16", 16),
    ("-16", -16),
    ("17", 17),
    ("-17", -17),
    ("18", 18),
    ("-18", -18),
    ("19", 19),
    ("-19", -19),
    ("20", 20),
    (" 21 ", 21),
    ("\t22\t", 22),
    ("+23", 23),
    ("-24", -24),
    ("00025", 25),
    ("-00026", -26),
    ("  +27", 27),
    ("  -28", -28),
    (29.0, 29),
    (-30.0, -30),
    (2**63 - 1, 2**63 - 1),
    (2**63, None),
    (-(2**63) - 1, None),
    (10**400, None),
    (31.5, None),
    (True, None),
    (False, None),
    (None, None),
    (["1"], None),
    ({"a": 1}, None),
    ("1.5", None),
    ("1e3", None),
    ("0x10", None),
    ("1_000", None),
    ("", None),
    ("  ", None),
    ("+-1", None),
    ("--1", None),
    ("++1", None),
]

NUMBERS = [
    ("0", 0.0),
    ("0.0", 0.0),
    ("1", 1.0),
    ("1.0", 1.0),
    ("-1", -1.0),
    ("-1.0", -1.0),
    ("0.5", 0.5),
    ("-0.5", -0.5),
    ("1.25", 1.25),
    ("-1.25", -1.25),
    ("2.5", 2.5),
    ("-2.5", -2.5),
    ("3.75", 3.75),
    ("-3.75", -3.75),
    ("10.01", 10.01),
    ("-10.01", -10.01),
    ("1e3", 1000.0),
    ("1E3", 1000.0),
    ("-1e-3", -0.001),
    ("1.5e+2", 150.0),
    ("1.5e-2", 0.015),
    ("  7.5  ", 7.5),
    ("\t8.5\t", 8.5),
    ("+9.5", 9.5),
    ("-9.5", -9.5),
    (10, 10.0),
    (-10, -10.0),
    (10.5, 10.5),
    (float("nan"), None),
    (float("inf"), None),
    (float("-inf"), None),
    (10**400, None),
    ("nan", None),
    ("inf", None),
    (True, None),
    (False, None),
    (None, None),
    ("", None),
    (" ", None),
    ("abc", None),
    ("1,5", None),
    ("1 2", None),
    ("0x10", None),
    (["1"], None),
    ({"a": 1}, None),
]

BOOLEANS = [
    (True, True),
    (False, False),
    (1, True),
    (0, False),
    ("true", True),
    ("True", True),
    ("TRUE", True),
    ("  true  ", True),
    ("false", False),
    ("False", False),
    ("FALSE", False),
    (" false ", False),
    ("1", True),
    ("0", False),
    ("yes", True),
    ("YES", True),
    ("no", False),
    ("NO", False),
    ("on", True),
    ("OFF", False),
    ("maybe", None),
    ("2", None),
    (-1, None),
    (1.0, None),
    (None, None),
    ("", None),
    (" ", None),
    ([], None),
    ({}, None),
]

STRING_LISTS = [
    ("a", ["a"]),
    ("a b", ["a b"]),
    (["a"], ["a"]),
    (("a", "b"), ["a", "b"]),
    (["a", "b", "c"], ["a", "b", "c"]),
    ((1, 2, 3), ["1", "2", "3"]),
    (["1", 2, True], ["1", "2", "True"]),
    ([], []),
    ((), []),
    ([""], [""]),
    ([" x "], [" x "]),
    ({"a": 1}, None),
    ([["a"]], None),
    ([{"a": 1}], None),
    (1, None),
    (None, None),
    (True, None),
]

CHOICES = [
    ("adam", "adam"),
    ("adamw", "adamw"),
    ("sgd", "sgd"),
    ("", None),
    ("rmsprop", None),
    ("Adam", None),
    ("adam ", None),
    (1, None),
    (None, None),
]

RANGED = [
    (0, 0),
    (1, 1),
    (5, 5),
    (10, 10),
    (10.0, 10),
    ("10", 10),
    (-1, None),
    (11, None),
    (11.0, None),
    (1.5, None),
    ("11", None),
    ("-1", None),
    (True, None),
    (None, None),
]


@pytest.mark.parametrize("raw,expected", INTEGERS)
def test_integer_coercion(raw, expected) -> None:
    spec = ParamSpec("n", "integer")
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
        assert spec.name == "n"
    else:
        assert spec.coerce(raw) == expected
        assert isinstance(spec.coerce(raw), int)


@pytest.mark.parametrize("raw,expected", NUMBERS)
def test_number_coercion(raw, expected) -> None:
    spec = ParamSpec("rate", "number")
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
        assert spec.description == ""
    else:
        assert spec.coerce(raw) == expected
        assert isinstance(spec.coerce(raw), float)


@pytest.mark.parametrize("raw,expected", BOOLEANS)
def test_boolean_coercion(raw, expected) -> None:
    spec = ParamSpec("flag", "boolean")
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
        assert spec.required is False
    else:
        assert spec.coerce(raw) is expected
        assert isinstance(spec.coerce(raw), bool)


@pytest.mark.parametrize("raw,expected", STRING_LISTS)
def test_string_list_coercion(raw, expected) -> None:
    spec = ParamSpec("columns", "string-list")
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
        assert spec.to_json()["type"] == "string-list"
    else:
        assert spec.coerce(raw) == expected
        assert all(isinstance(item, str) for item in spec.coerce(raw))


@pytest.mark.parametrize("raw,expected", CHOICES)
def test_choice_coercion(raw, expected) -> None:
    spec = ParamSpec("optimizer", "string", choices=("adam", "adamw", "sgd"))
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
    else:
        assert spec.coerce(raw) == expected
        assert spec.coerce(raw) in spec.choices


@pytest.mark.parametrize("raw,expected", RANGED)
def test_range_coercion(raw, expected) -> None:
    spec = ParamSpec("epochs", "integer", minimum=0, maximum=10)
    if expected is None:
        with pytest.raises(CommandError) as raised:
            spec.coerce(raw)
        assert raised.value.code.code == "kInvalidArgument"
    else:
        assert spec.coerce(raw) == expected
        assert spec.minimum <= spec.coerce(raw) <= spec.maximum


def test_a_seed_must_fit_in_32_bits() -> None:
    # numpy's RandomState (sklearn random_state, pandas sample) rejects a larger
    # seed, so the binder rejects it before the value reaches a fit or the worker.
    spec = ParamSpec("seed", "integer", minimum=0, maximum=MAX_SEED)
    assert spec.coerce(MAX_SEED) == MAX_SEED
    with pytest.raises(CommandError) as raised:
        spec.coerce(MAX_SEED + 1)
    assert "must be <= 4294967295" in raised.value.message


def test_document_defaults_and_warnings() -> None:
    specs = [
        ParamSpec("a", "integer", default=1),
        ParamSpec("b", "string", required=True),
    ]
    values, warnings = coerce_document(specs, {"b": "x", "extra": 1}, context="demo", strict=False)
    assert values == {"b": "x", "a": 1}
    assert warnings == ["unknown argument 'extra' for demo"]


def test_document_strict_rejects_unknown() -> None:
    with pytest.raises(CommandError) as raised:
        coerce_document([ParamSpec("a")], {"b": 1}, context="demo", strict=True)
    assert raised.value.code.code == "kInvalidArgument"
    assert "unknown parameter 'b'" in raised.value.message


def test_document_requires_the_required_spec() -> None:
    with pytest.raises(CommandError) as raised:
        coerce_document([ParamSpec("a", required=True)], {}, context="demo", strict=True)
    assert raised.value.code.code == "kInvalidArgument"
    assert "missing required parameter 'a'" in raised.value.message


def test_find_spec_returns_the_first_match() -> None:
    specs = [ParamSpec("a"), ParamSpec("b")]
    assert find_spec(specs, "a") is specs[0]
    assert find_spec(specs, "missing") is None
