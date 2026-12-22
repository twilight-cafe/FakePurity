"""The last edges: dispatch wrappers, sandbox helpers and the frame codec."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.preprocess import builtin, fdtab, py_engine, py_worker, pyscript
from fakedream.preprocess import steps as rules


def table_of(data: dict[str, list[object]], kinds: dict[str, str] | None = None) -> Table:
    frame = pd.DataFrame(data)
    resolved = kinds or {
        name: ("numeric" if pd.api.types.is_numeric_dtype(frame[name]) else "text")
        for name in frame.columns
    }
    return Table(list(frame.columns), resolved, frame, [])


def test_filter_edges() -> None:
    table = table_of({"x": [float("nan"), 2.0], "g": ["a", "b"]})
    assert rules.apply_step("filter", table, {"expression": "x > 1"})[0].row_count == 1
    assert rules.apply_step("filter", table, {"expression": "1 < x"})[0].row_count == 1
    assert rules.apply_step("filter", table, {"expression": "x <= 2"})[0].row_count == 1
    for expression in ("x in (1, 2)", "[x]", "x.real"):
        with pytest.raises(CommandError):
            rules.apply_step("filter", table, {"expression": expression})


def test_date_edges() -> None:
    table = table_of({"date": ["2024-01-01"], "x": [1.0]}, {"date": "datetime", "x": "numeric"})
    produced, _ = rules.apply_step("date_calendar", table, {"columns": ["date"]})
    assert "date_year" in produced.names
    defaulted, _ = rules.apply_step("date_cyclic", table, {})
    assert "date_weekday_sin" in defaulted.names


def test_fit_wraps_a_value_error() -> None:
    table = table_of({"x": [1.0, None]})
    with pytest.raises(CommandError):
        rules.fit_step(
            "fill_missing", table, {"columns": ["x"], "method": "constant", "value": "not-a-number"}
        )


def test_engine_maps_an_unknown_worker_code() -> None:
    with pytest.raises(CommandError) as error:
        py_engine._raise_worker_error({"error": {"code": "kNotACode", "message": "boom"}})
    assert "boom" in error.value.message


def test_worker_enforces_the_row_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fakedream.preprocess import fdtab as codec

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    codec.write_table(job_dir / "train.jsonl", table_of({"x": [1.0]}))
    job = {"dir": str(job_dir), "seed": 0, "label": None, "splits": ["train"], "steps": []}
    monkeypatch.setattr(py_worker.pyscript, "MAX_ROWS", 0)
    monkeypatch.setattr(py_worker.pyscript, "MAX_COLUMNS", 10)
    with pytest.raises(CommandError):
        py_worker.execute(job)


def test_builtin_apply_step_helper() -> None:
    table = table_of({"x": [1.0], "g": ["a"]})
    produced = builtin.apply_step("select", table, {"columns": ["x"]})
    assert produced.names == ["x"]


def test_within_survives_an_unresolvable_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(path: str) -> str:
        raise ValueError("embedded null byte")

    monkeypatch.setattr(pyscript.os.path, "realpath", explode)
    assert pyscript._within("x", ["."]) is False


def test_within_survives_an_unresolvable_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(path: str) -> str:
        raise ValueError("embedded null byte")

    monkeypatch.setattr(pyscript.os.path, "realpath", explode)
    assert pyscript._within("x", ["."]) is False


def test_sandbox_path_edges() -> None:
    assert pyscript._within("C:" + chr(0) + "/x", ["D:/y"]) is False
    pyscript.check_event(
        "open", ("C:/x", "w"), write_root="D:/y", read_roots=[], allow_write=["C:/x"]
    )
    assert pyscript._mode_writes(object()) is True
    assert pyscript._within("C:/x", ["D:/y"]) is False


def test_script_rejections_come_from_the_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    table = table_of({"x": [1.0]})

    def refuse(source, name, entry):
        def run(context, frame):
            raise pyscript.SandboxViolation("nope")

        return run

    monkeypatch.setattr(pyscript, "load_entry", refuse)
    with pytest.raises(CommandError) as rejected:
        pyscript.run_script("def run(ctx, df):\n    return df\n", table, {}, source_name="x.py")
    assert rejected.value.code.name == "kScriptRejected"


def test_frame_codec_edges(tmp_path: Path) -> None:
    assert fdtab._cell_record(None, "numeric") is None
    with pytest.raises(CommandError):
        fdtab._cell_record(float("inf"), "numeric")
    with pytest.raises(CommandError):
        fdtab._cell_record(float("inf"), "numeric")
    with pytest.raises(CommandError):
        fdtab.table_from_record({"names": ["a", "a"], "kinds": {"a": "text"}, "rows": []})
    with pytest.raises(CommandError):
        fdtab.table_from_record({"names": ["a"], "kinds": {"a": "nope"}, "rows": [["1"]]})
    with pytest.raises(CommandError):
        fdtab.table_from_record({"names": ["a"], "kinds": {"a": "text"}, "rows": [["1", "2"]]})

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(CommandError):
        fdtab.read_records(bad)
    with pytest.raises(CommandError):
        fdtab.read_records(tmp_path)

    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps({"names": ["a"], "kinds": {"a": "text"}, "rows": [["x"]]}), encoding="utf-8")
    assert fdtab.read_records(good)["names"] == ["a"]
