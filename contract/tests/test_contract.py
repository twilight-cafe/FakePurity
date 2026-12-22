"""Contract invariants: the checked-in documents must satisfy their schemas.

These tests never start a server.  They are the cheap, always-on half of the
conformance harness: shape, uniqueness, aliases and the error taxonomy.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.schema import ValidationError, is_valid, iter_errors, load, validate

CONTRACT = Path(__file__).resolve().parents[1]
COMMANDS = load(CONTRACT / "commands.json")
ERRORS = load(CONTRACT / "errors.json")


def test_commands_document_matches_its_schema() -> None:
    schema = load(CONTRACT / "commands.schema.json")
    assert is_valid(COMMANDS, schema)
    validate(COMMANDS, schema)
    assert COMMANDS["schema_version"] == "1"


def test_errors_document_matches_its_schema() -> None:
    schema = load(CONTRACT / "errors.schema.json")
    assert is_valid(ERRORS, schema)
    validate(ERRORS, schema)
    assert ERRORS["schema_version"] == "1"


def test_every_other_schema_loads_and_rejects_an_empty_object() -> None:
    for name in ("capabilities", "model-envelope", "fd-tab"):
        schema = load(CONTRACT / f"{name}.schema.json")
        assert isinstance(schema, dict)
        with pytest.raises(ValidationError):
            validate({}, schema)


def test_command_names_are_unique_and_lower_case() -> None:
    names = [command["name"] for command in COMMANDS["commands"]]
    assert len(names) == len(set(names))
    assert names[0] == "version" and names[-1] == "infer"
    assert all(name == name.lower() for name in names)
    assert len(names) == 11


def test_aliases_resolve_to_commands_and_do_not_shadow_names() -> None:
    names = {command["name"] for command in COMMANDS["commands"]}
    aliases = COMMANDS["aliases"]
    assert aliases
    for alias, target in aliases.items():
        assert target in names
        assert alias not in names
        assert alias == alias.lower()


def test_only_workspace_bound_commands_are_workspace_scoped() -> None:
    scoped = {
        command["name"]
        for command in COMMANDS["commands"]
        if command["scope_workspace"]
    }
    assert scoped == {"preprocess", "train", "hyper-search", "commit", "infer",
                      "settings"}
    assert len(scoped) == 6


def test_parameter_names_are_unique_within_a_command() -> None:
    for command in COMMANDS["commands"]:
        names = [param["name"] for param in command["positionals"] + command["options"]]
        assert len(names) == len(set(names))
        assert all(name for name in names)


def test_required_options_do_not_carry_a_default() -> None:
    for command in COMMANDS["commands"]:
        for option in command["options"]:
            if option["required"]:
                assert "default" not in option
                assert option["type"] in {"string", "integer", "number", "boolean",
                                          "string-list", "json"}


def test_parameter_bounds_are_ordered_and_choices_are_unique() -> None:
    for command in COMMANDS["commands"]:
        for param in command["positionals"] + command["options"]:
            if "minimum" in param and "maximum" in param:
                assert param["minimum"] <= param["maximum"]
            if "choices" in param:
                assert len(param["choices"]) == len(set(param["choices"]))
                assert param["choices"]


def test_every_command_has_help_text() -> None:
    for command in COMMANDS["commands"]:
        assert command["summary"].strip()
        assert command["description"].strip()
        assert command["synopsis"].startswith(command["name"])
        assert len(command["synopsis"]) >= len(command["name"])
        assert command["synopsis"].strip() == command["synopsis"]


def test_error_codes_are_unique_and_numbered() -> None:
    codes = ERRORS["codes"]
    assert len(codes) == 17
    numbers = [entry["number"] for entry in codes]
    assert len(numbers) == len(set(numbers))
    assert numbers == sorted(numbers)
    assert all(number >= 1000 for number in numbers)


def test_error_status_table_matches_the_contract() -> None:
    expected = {
        "kInvalidArgument": (1000, 400, False, 2),
        "kNotFound": (1001, 404, False, 3),
        "kConflict": (1002, 409, False, 3),
        "kParseError": (1003, 400, False, 2),
        "kIoError": (1004, 500, True, 4),
        "kDatabaseError": (1005, 500, True, 4),
        "kAlgorithmUnavailable": (2000, 409, False, 5),
        "kTrainingFailed": (2001, 422, False, 5),
        "kCancelled": (2002, 499, True, 6),
        "kModelLoadFailed": (2003, 422, False, 5),
        "kInferenceFailed": (2004, 422, False, 5),
        "kNotImplemented": (2005, 501, False, 5),
        "kPreprocessFailed": (2006, 422, False, 5),
        "kScriptRejected": (2007, 400, False, 5),
        "kDeviceUnavailable": (2008, 409, False, 5),
        "kResourceLimitExceeded": (3000, 429, True, 5),
        "kInternal": (5000, 500, False, 5),
    }
    actual = {
        entry["code"]: (entry["number"], entry["http"], entry["retryable"], entry["exit_code"])
        for entry in ERRORS["codes"]
    }
    assert actual == expected
    assert sum(1 for entry in ERRORS["codes"] if entry["retryable"]) == 4


def test_error_descriptions_are_specific() -> None:
    for entry in ERRORS["codes"]:
        assert entry["description"][0].islower()
        assert not entry["description"].endswith(".")
        assert len(entry["description"]) <= 200


def test_new_codes_are_present_with_the_right_status() -> None:
    by_name = {entry["code"]: entry for entry in ERRORS["codes"]}
    assert by_name["kScriptRejected"]["http"] == 400
    assert by_name["kDeviceUnavailable"]["http"] == 409
    assert by_name["kCancelled"]["http"] == 499
    assert by_name["kPreprocessFailed"]["http"] == 422


def test_invalid_documents_are_rejected_by_the_schema() -> None:
    schema = load(CONTRACT / "errors.schema.json")
    broken = {"schema_version": "1", "codes": ERRORS["codes"][:1]}
    assert not is_valid(broken, schema)
    assert list(iter_errors(broken, schema))


def test_capabilities_and_envelope_examples_validate() -> None:
    capabilities = {
        "host": "python",
        "version": "2.1.0",
        "model_format": "fakedream-model/2",
        "algorithms": [
            {
                "id": "lightgbm/gbdt",
                "library": "lightgbm",
                "algorithm": "gbdt",
                "devices": ["cpu"],
                "gpu": False,
                "train": True,
                "predict": True,
            }
        ],
        "preprocessing": {
            "language": "python",
            "runtime": "cpython",
            "runtime_version": "3.13.0",
            "engine": "pandas/2.3.3",
            "sandbox": "fd-python/1",
            "limits": {
                "script_seconds": 60,
                "script_max_rows": 200000,
                "script_max_columns": 1024,
            },
        },
        "devices": {"cpu": True, "cuda": False},
        "storage": {"engine": "sqlite", "persistence": "filesystem"},
        "limits": {"max_rows": 0, "window": 10000, "script_seconds": 60},
    }
    validate(capabilities, load(CONTRACT / "capabilities.schema.json"))

    envelope = {
        "format": "fakedream-model/2",
        "host": "python",
        "library": "torch",
        "algorithm": "lstm",
        "params": {},
        "columns": [{"name": "x", "role": "feature", "kind": "number"}],
        "labels": ["0", "1"],
        "features": ["x"],
        "window": 1,
        "engine": {"name": "fakedream", "version": "2.1.0", "runtime": "python"},
        "payload": {"kind": "torch", "encoding": "base64", "sha256": "a" * 64},
        "payload_bytes": "",
    }
    validate(envelope, load(CONTRACT / "model-envelope.schema.json"))

    table = {"names": ["x"], "kinds": {"x": "number"}, "rows": [[1.0], [None]]}
    validate(table, load(CONTRACT / "fd-tab.schema.json"))


def test_the_error_table_matches_the_python_implementation() -> None:
    """`errors.json` is the specification; the enum in python/ is the implementation."""

    from fakedream.errors import ErrorCode

    declared = {entry["code"]: entry for entry in ERRORS["codes"]}
    implemented = {code.code: code for code in ErrorCode if code.number != 0}

    assert sorted(implemented) == sorted(declared)
    for name, code in implemented.items():
        assert declared[name]["number"] == code.number, name
        assert declared[name]["http"] == code.http_status, name
        assert declared[name]["exit_code"] == code.exit_code, name

