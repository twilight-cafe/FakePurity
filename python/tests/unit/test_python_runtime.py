"""Unit tests for the Python preprocessing runtime: sandbox, engine, worker."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError, ErrorCode
from fakedream.preprocess import py_engine, py_worker, pyscript
from fakedream.preprocess import steps as rules


def table_of(data: dict[str, list[object]], kinds: dict[str, str] | None = None) -> Table:
    frame = pd.DataFrame(data)
    resolved = kinds or {
        name: ("numeric" if pd.api.types.is_numeric_dtype(frame[name]) else "text")
        for name in frame.columns
    }
    return Table(list(frame.columns), resolved, frame, [])


# ---------------------------------------------------------------------------
# sandbox
# ---------------------------------------------------------------------------


def test_the_sandbox_refuses_the_events_it_documents(tmp_path: Path) -> None:
    root = str(tmp_path)
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("socket.socket", (), write_root=root, read_roots=[])
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("import", ("socket",), write_root=root, read_roots=[])
    pyscript.check_event("import", ("pandas",), write_root=root, read_roots=[])
    pyscript.check_event("import", (), write_root=root, read_roots=[])


def test_the_sandbox_bounds_writes_and_reads(tmp_path: Path) -> None:
    root = tmp_path / "job"
    root.mkdir()
    inside = str(root / "out.jsonl")
    outside = str(tmp_path / "elsewhere.txt")
    pyscript.check_event("open", (inside, "w"), write_root=str(root), read_roots=[])
    pyscript.check_event("open", (inside.encode(), "w"), write_root=str(root), read_roots=[])
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("open", (outside, "w"), write_root=str(root), read_roots=[])
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("open", (outside, "r"), write_root=str(root), read_roots=[])
    pyscript.check_event("open", (outside, "r"), write_root=str(root), read_roots=[str(tmp_path)])
    # Modes given as os flags count as writes too.
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("open", (outside, 0x241), write_root=str(root), read_roots=[])
    pyscript.check_event("open", (outside, 0), write_root=str(root), read_roots=[str(tmp_path)])
    # Non-path arguments are none of the sandbox's business.
    pyscript.check_event("open", (3, "w"), write_root=str(root), read_roots=[])
    pyscript.check_event("open", ("", "w"), write_root=str(root), read_roots=[])


def test_the_sandbox_bounds_directory_operations(tmp_path: Path) -> None:
    root = tmp_path / "job"
    root.mkdir()
    outside = str(tmp_path / "elsewhere")
    with pytest.raises(pyscript.SandboxViolation):
        pyscript.check_event("os.mkdir", (outside,), write_root=str(root), read_roots=[])
    pyscript.check_event("os.mkdir", (str(root / "child"),), write_root=str(root), read_roots=[])
    pyscript.check_event("os.mkdir", (7,), write_root=str(root), read_roots=[])
    pyscript.check_event("exec", ("code",), write_root=str(root), read_roots=[])


def test_fnv_and_context_helpers() -> None:
    assert pyscript.fnv1a("") == "cbf29ce484222325"
    assert pyscript.fnv1a("a") == "af63dc4c8601ec8c"
    context = pyscript.ScriptContext(params={"alpha": 1}, seed=7)
    assert context.param("alpha") == 1 and context.param("beta", 2) == 2
    assert context.require("alpha") == 1
    with pytest.raises(CommandError):
        context.require("beta")
    context.log("hello")
    assert context.logs == ["hello"]
    assert 0.0 <= context.random() < 1.0
    assert context.hash("abc") == pyscript.fnv1a("abc")


def test_source_checks(tmp_path: Path) -> None:
    with pytest.raises(CommandError):
        pyscript._check_source("   ", "empty.py")
    with pytest.raises(CommandError) as too_large:
        pyscript._check_source("#" * 300_000, "big.py")
    assert too_large.value.code is ErrorCode.kPreprocessFailed
    with pytest.raises(CommandError) as syntax:
        pyscript._check_source("def run(ctx, df)\n", "broken.py")
    assert syntax.value.code is ErrorCode.kScriptRejected
    with pytest.raises(CommandError) as importer:
        pyscript._check_source("import socket\n", "importer.py")
    assert importer.value.code is ErrorCode.kScriptRejected
    pyscript._check_source("def run(ctx, df):\n    return df\n", "ok.py")


def test_loading_and_running_a_script() -> None:
    table = table_of({"close": [1.0, 2.0], "label": ["a", "b"]})
    produced, state, logs = pyscript.run_script(
        "def run(ctx, df):\n"
        "    ctx.log('rows=%d' % len(df))\n"
        "    ctx.state['seen'] = int(len(df))\n"
        "    out = df.copy()\n"
        "    out['double'] = df['close'] * 2\n"
        "    return out\n",
        table,
        {},
        source_name="ok.py",
    )
    assert state == {"seen": 2}
    assert logs == ["rows=2"]
    assert "double" in produced.names and produced.kinds["double"] == "numeric"

    same, _, _ = pyscript.run_script(
        "def run(ctx, df):\n    return None\n", table, {}, source_name="none.py"
    )
    assert same.names == table.names

    with pytest.raises(CommandError) as wrong_type:
        pyscript.run_script(
            "def run(ctx, df):\n    return 1\n", table, {}, source_name="bad.py"
        )
    assert "DataFrame" in wrong_type.value.message

    with pytest.raises(CommandError) as raised:
        pyscript.run_script(
            "def run(ctx, df):\n    raise RuntimeError('boom')\n", table, {}, source_name="boom.py"
        )
    assert "boom" in raised.value.message

    with pytest.raises(CommandError):
        pyscript.run_script("value = 1\n", table, {}, source_name="missing.py")

    assert callable(rules.apply_step)


def test_serialize_keeps_json_types() -> None:
    assert pyscript.serialize({"a": 1, "b": Path("x")}) == {"a": 1, "b": "x"}


def test_script_state_that_is_not_json_is_a_command_error() -> None:
    # A script can put itself into its own state; ``json.dumps`` used to raise
    # ``ValueError`` out of the worker, which the API reported as a 500.
    circular: dict[str, object] = {}
    circular["self"] = circular
    with pytest.raises(CommandError) as loop:
        pyscript.serialize(circular)
    assert "serialisable" in loop.value.message

    with pytest.raises(CommandError):
        pyscript.serialize({("a", "b"): 1})


def test_a_script_may_return_list_and_array_cells() -> None:
    table = table_of({"close": [1.0, 2.0], "label": ["a", "b"]})
    produced, _state, _logs = pyscript.run_script(
        "def run(ctx, df):\n"
        "    df['tags'] = [['x', 'y']] * len(df)\n"
        "    df['numbers'] = [np.array([1, 2])] * len(df)\n"
        "    return df\n",
        table,
        {},
        source_name="cells.py",
    )
    # ``pd.isna`` on a list returns an array, and its truth value is ambiguous;
    # that used to raise ``ValueError`` out of the worker before the step ran.
    assert produced.kinds["tags"] == "category"
    assert produced.kinds["numbers"] == "category"
    assert produced.raw[0][-2] == "['x', 'y']"


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------


def test_runtime_metadata_describes_the_python_runtime() -> None:
    metadata = py_engine.runtime_metadata()
    assert metadata["language"] == "python"
    assert metadata["runtime"] == "cpython"
    assert metadata["engine"].startswith("pandas/")
    assert metadata["limits"]["script_seconds"] == 60


def test_job_result_lookup() -> None:
    result = py_engine.JobResult(frames={}, steps=[{"index": 0}])
    assert result.step(0) == {"index": 0}
    with pytest.raises(CommandError):
        result.step(3)


def test_shape_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    table = table_of({"x": [1.0, 2.0]})
    monkeypatch.setattr(py_engine, "MAX_ROWS", 1)
    with pytest.raises(CommandError) as rows:
        py_engine._check_shape(table, "train")
    assert rows.value.code is ErrorCode.kResourceLimitExceeded
    monkeypatch.setattr(py_engine, "MAX_ROWS", 100)
    monkeypatch.setattr(py_engine, "MAX_COLUMNS", 1)
    wide = table_of({"x": [1.0], "y": [2.0]})
    with pytest.raises(CommandError) as columns:
        py_engine._check_shape(wide, "train")
    assert columns.value.code is ErrorCode.kResourceLimitExceeded


def test_engine_rejects_an_empty_job(tmp_path: Path) -> None:
    with pytest.raises(CommandError):
        py_engine.run_job({}, [], job_dir=tmp_path / "job")


def test_engine_runs_builtin_steps(tmp_path: Path) -> None:
    frames = {"train": table_of({"x": [1.0, 2.0, 3.0]})}
    result = py_engine.run_job(
        frames,
        [{"index": 0, "type": "builtin", "name": "scale", "params": {"columns": ["x"]}}],
        job_dir=tmp_path / "job",
        timeout_seconds=60,
    )
    assert result.frames["train"].row_count == 3
    assert result.steps[0]["updates"]["x"]["encoding"] == "standard"


def test_engine_stops_when_the_caller_cancels(tmp_path: Path) -> None:
    frames = {"train": table_of({"x": [1.0]})}
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CommandError) as stopped:
        py_engine.run_job(
            frames,
            [{"index": 0, "type": "builtin", "name": "drop", "params": {"columns": ["x"]}}],
            job_dir=tmp_path / "job",
            timeout_seconds=60,
            cancel=cancel,
        )
    assert stopped.value.code is ErrorCode.kCancelled


def test_engine_enforces_the_time_budget(tmp_path: Path) -> None:
    frames = {"train": table_of({"x": [1.0]})}
    script = "def run(ctx, df):\n    while True:\n        pass\n"
    with pytest.raises(CommandError) as timed_out:
        py_engine.run_job(
            frames,
            [{"index": 0, "type": "python", "source": script, "source_name": "spin.py"}],
            job_dir=tmp_path / "job",
            timeout_seconds=1,
        )
    assert timed_out.value.code is ErrorCode.kResourceLimitExceeded


def test_engine_reports_a_worker_without_a_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        py_engine, "_worker_command", lambda job, result: [sys.executable, "-c", "pass"]
    )
    with pytest.raises(CommandError) as missing:
        py_engine.run_job(
            {"train": table_of({"x": [1.0]})},
            [{"index": 0, "type": "builtin", "name": "drop", "params": {"columns": ["x"]}}],
            job_dir=tmp_path / "job",
        )
    assert missing.value.code is ErrorCode.kInternal


def test_engine_reports_an_unreadable_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = "import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('not json')"
    monkeypatch.setattr(
        py_engine,
        "_worker_command",
        lambda job, result: [sys.executable, "-c", writer, str(job), str(result)],
    )
    with pytest.raises(CommandError) as broken:
        py_engine.run_job(
            {"train": table_of({"x": [1.0]})},
            [{"index": 0, "type": "builtin", "name": "drop", "params": {"columns": ["x"]}}],
            job_dir=tmp_path / "job",
        )
    assert broken.value.code is ErrorCode.kInternal


def test_engine_surfaces_a_script_failure(tmp_path: Path) -> None:
    frames = {"train": table_of({"x": [1.0]})}
    with pytest.raises(CommandError) as failed:
        py_engine.run_job(
            frames,
            [
                {
                    "index": 0,
                    "type": "python",
                    "source": "def run(ctx, df):\n    raise RuntimeError('boom')\n",
                    "source_name": "boom.py",
                }
            ],
            job_dir=tmp_path / "job",
        )
    assert failed.value.code is ErrorCode.kPreprocessFailed
    assert "boom" in failed.value.message


def test_engine_reads_worker_output_while_the_job_runs(tmp_path: Path) -> None:
    # A script that prints more than the pipe buffer used to block on its next
    # write, so the job ended as a bogus "time budget" failure.
    frames = {"train": table_of({"x": [1.0]})}
    source = (
        "def run(ctx, df):\n"
        "    for _ in range(64):\n"
        "        print('x' * 2000)\n"
        "    return df\n"
    )
    result = py_engine.run_job(
        frames,
        [{"index": 0, "type": "python", "source": source, "source_name": "chatty.py"}],
        job_dir=tmp_path / "job",
        timeout_seconds=20,
    )
    assert result.frames["train"].row_count == 1


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


def _job(tmp_path: Path, steps: list[dict], frames: dict[str, Table]) -> dict:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    from fakedream.preprocess import fdtab

    for split, table in frames.items():
        fdtab.write_table(job_dir / f"{split}.jsonl", table)
    return {
        "dir": str(job_dir),
        "seed": 0,
        "label": "label",
        "columns": [],
        "splits": list(frames),
        "steps": steps,
    }


def test_worker_fits_per_split_when_asked(tmp_path: Path) -> None:
    job = _job(
        tmp_path,
        [
            {
                "index": 0,
                "type": "builtin",
                "name": "scale",
                "params": {"columns": ["x"]},
                "fit_on": "split",
            }
        ],
        {"train": table_of({"x": [1.0, 2.0]}), "verify": table_of({"x": [10.0, 20.0]})},
    )
    document = py_worker.execute(job)
    assert document["ok"] is True
    assert document["steps"][0]["state"] == {}


def test_worker_maps_memory_and_unexpected_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text("{}", encoding="utf-8")
    result_path = tmp_path / "result.json"

    monkeypatch.setattr(py_worker, "execute", lambda job: (_ for _ in ()).throw(MemoryError()))
    assert py_worker.main(["py_worker", str(job_path), str(result_path)]) == 1
    assert json.loads(result_path.read_text(encoding="utf-8"))["error"]["code"] == "kResourceLimitExceeded"

    monkeypatch.setattr(py_worker, "execute", lambda job: (_ for _ in ()).throw(RuntimeError("kaboom")))
    assert py_worker.main(["py_worker", str(job_path), str(result_path)]) == 1
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["error"]["code"] == "kInternal"
    assert "kaboom" in payload["error"]["detail"]
