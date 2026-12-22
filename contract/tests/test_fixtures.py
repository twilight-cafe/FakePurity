"""Fixture integrity (REFACTOR §5.1 / P1-T3).

A fixture that nothing consumes is a comment, and a fixture that is missing is a
hole in the conformance suite.  These tests keep the corpus honest: every
command and every error code has a file, every file validates, and the two
documented success exceptions stay exactly the two that need a trained model.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contract.tools.schema import iter_errors, load  # noqa: E402

FIXTURES = ROOT / "contract" / "fixtures"
CONTRACT = ROOT / "contract"


def manifest() -> dict:
    return json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


def command_names() -> list[str]:
    document = json.loads((CONTRACT / "commands.json").read_text(encoding="utf-8"))
    return [command["name"] for command in document["commands"]]


def error_codes() -> list[dict]:
    document = json.loads((CONTRACT / "errors.json").read_text(encoding="utf-8"))
    return document["codes"]


EXPECT_KEYS = {"status", "ok", "error", "message", "contains", "has", "non_empty"}
FIXTURE_KEYS = {"command", "args", "expect", "workspace", "files", "setup"}
FILE_KEYS = {"target", "name", "path"}
SETUP_KEYS = {"command", "args"}


def fixture_files() -> list[Path]:
    return sorted(FIXTURES.glob("commands/*/*.json"))


def test_every_command_has_a_failure_fixture() -> None:
    for name in command_names():
        path = FIXTURES / "commands" / name / "failure.json"
        assert path.is_file(), f"no failure fixture for '{name}'"


def test_every_command_has_a_success_fixture() -> None:
    for name in command_names():
        path = FIXTURES / "commands" / name / "success.json"
        assert path.is_file(), f"no success fixture for '{name}'"


def test_the_manifest_lists_every_command() -> None:
    assert manifest()["commands"] == sorted(command_names())


def test_no_orphan_command_fixture() -> None:
    known = set(command_names())
    for path in FIXTURES.glob("commands/*"):
        assert path.name in known, f"orphan fixture directory '{path.name}'"


@pytest.mark.parametrize("path", fixture_files(), ids=lambda path: path.parent.name + "/" + path.name)
def test_command_fixtures_are_well_formed(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) <= FIXTURE_KEYS, set(document) - FIXTURE_KEYS
    assert {"command", "args", "expect"} <= set(document)
    assert document["command"] == path.parent.name
    expect = document["expect"]
    assert set(expect) <= EXPECT_KEYS, set(expect) - EXPECT_KEYS
    assert "status" in expect and "ok" in expect
    if expect["ok"]:
        assert "error" not in expect
    else:
        assert expect["error"].startswith("k")
        assert 400 <= expect["status"] < 600
    for key in ("has", "non_empty"):
        for field in expect.get(key, []):
            assert field
    if "files" in document:
        assert document["workspace"], "files need a workspace"
        for entry in document["files"]:
            assert set(entry) == FILE_KEYS, set(entry) ^ FILE_KEYS
            asset = FIXTURES / entry["path"]
            assert asset.is_file(), f"missing fixture asset {entry['path']}"
            assert asset.stat().st_size > 0
    for step in document.get("setup", []):
        assert set(step) == SETUP_KEYS, set(step) ^ SETUP_KEYS
        assert step["command"] in command_names()
        assert isinstance(step["args"], dict)


def test_every_error_code_has_a_fixture_that_matches_the_table() -> None:
    for entry in error_codes():
        path = FIXTURES / "errors" / f"{entry['code']}.json"
        assert path.is_file(), f"no fixture for {entry['code']}"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["code"] == entry["code"]
        assert document["http"] == entry["http"]
        assert document["number"] == entry["number"]
        assert document["retryable"] == entry["retryable"]
        assert document["description"] == entry["description"]
        assert ("request" in document) ^ ("reason" in document), entry["code"]


def test_no_orphan_error_fixture() -> None:
    known = {entry["code"] for entry in error_codes()}
    for path in FIXTURES.glob("errors/*.json"):
        assert path.stem in known, f"orphan error fixture '{path.name}'"


def test_trigger_requests_are_well_formed() -> None:
    for path in FIXTURES.glob("errors/*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        request = document.get("request")
        if request is None:
            continue
        assert request["method"] in {"GET", "POST", "PUT", "DELETE"}
        assert request["path"].startswith("/v1/")


TABLE_PAIRS = sorted(
    (path.with_suffix(".csv"), path) for path in (FIXTURES / "tables").glob("*.json")
)


@pytest.mark.parametrize("csv_path,json_path", TABLE_PAIRS, ids=lambda path: path.stem)
def test_table_fixtures_validate_and_match_their_csv(csv_path: Path, json_path: Path) -> None:
    document = json.loads(json_path.read_text(encoding="utf-8"))
    schema = load(CONTRACT / "fd-tab.schema.json")
    assert list(iter_errors(document, schema)) == []

    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        body = [row for row in reader if row]
    assert header == document["names"]
    assert len(body) == len(document["rows"])

    for row, expected in zip(body, document["rows"]):
        assert len(row) <= len(header)
        for index, cell in enumerate(row):
            wanted = expected[index] if index < len(expected) else None
            if cell == "":
                assert wanted is None, f"{csv_path.name}: cell {index} should be null"
                continue
            if isinstance(wanted, bool):
                assert cell == ("true" if wanted else "false")
            elif isinstance(wanted, (int, float)):
                assert float(cell) == pytest.approx(wanted)
            else:
                assert cell == wanted


def test_table_fixtures_cover_the_interesting_shapes() -> None:
    names = {path.stem for path in (FIXTURES / "tables").glob("*.json")}
    assert names == {"sales", "ragged", "text"}
    ragged = json.loads((FIXTURES / "tables" / "ragged.json").read_text(encoding="utf-8"))
    assert len(ragged["rows"][1]) < len(ragged["names"])
    sales = json.loads((FIXTURES / "tables" / "sales.json").read_text(encoding="utf-8"))
    assert set(sales["kinds"].values()) == {"text", "number", "bool", "datetime"}


def table_from_fixture(document: dict):
    """Build the Python table a fixture describes, filling short rows with NaN."""

    import pandas as pd

    from fakedream.data.table import Table

    width = len(document["names"])
    columns: dict[str, list] = {name: [] for name in document["names"]}
    for row in document["rows"]:
        for index, name in enumerate(document["names"]):
            columns[name].append(row[index] if index < len(row) else None)
    frame = pd.DataFrame(columns)
    for name, kind in document["kinds"].items():
        if kind == "datetime":
            frame[name] = pd.to_datetime(frame[name])
        elif kind == "bool":
            frame[name] = frame[name].astype("boolean")
    assert len(frame.columns) == width
    runtime_kinds = {
        name: {"number": "numeric", "bool": "boolean"}.get(kind, kind)
        for name, kind in document["kinds"].items()
    }
    return Table(list(document["names"]), runtime_kinds, frame, [])


def test_tables_survive_the_fd_tab_script_boundary(tmp_path: Path) -> None:
    """The script boundary is where FD-Tab is actually produced and consumed."""

    import pandas as pd

    from fakedream.preprocess.py_engine import run_job

    identity = "def run(ctx, df):" + chr(10) + "    return df" + chr(10)
    for json_path in sorted((FIXTURES / "tables").glob("*.json")):
        document = json.loads(json_path.read_text(encoding="utf-8"))
        table = table_from_fixture(document)
        result = run_job(
            {"train": table},
            [
                {
                    "index": 0,
                    "type": "python",
                    "name": "identity",
                    "source": identity,
                    "source_name": "identity.lua",
                    "entry": "run",
                    "params": {},
                    "state": {},
                    "fit_on": "train",
                }
            ],
            job_dir=tmp_path / json_path.stem,
            seed=0,
            timeout_seconds=5,
        )
        returned = result.frames["train"]
        assert returned.names == document["names"]
        assert returned.row_count == len(document["rows"])
        for row_index, expected in enumerate(document["rows"]):
            for column_index, name in enumerate(document["names"]):
                wanted = expected[column_index] if column_index < len(expected) else None
                actual = returned.frame[name][row_index]
                if wanted is None:
                    assert pd.isna(actual), f"{json_path.name}.{name}[{row_index}]"
                    continue
                if isinstance(wanted, bool):
                    assert bool(actual) is wanted
                elif isinstance(wanted, (int, float)):
                    assert float(actual) == pytest.approx(wanted)
                elif document["kinds"][name] == "datetime":
                    assert pd.Timestamp(actual) == pd.Timestamp(wanted)
                else:
                    assert str(actual) == wanted
