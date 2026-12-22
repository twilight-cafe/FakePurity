"""Progress reporting: hundred-row read ticks, per-trial traces, shared encoding."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from fakedream.commands.handlers import _trial_reporter
from fakedream.data.columns import assign_columns
from fakedream.data.table import Table, read_table
from fakedream.search.space import build_space
from fakedream.search.strategies import SearchRun, Trial
from fakedream.train.specs import get_algorithm
from fakedream.train.trainer import SPLITS, Dataset, prepare


def test_reading_reports_every_hundred_rows(tmp_path: Path) -> None:
    path = tmp_path / "many.csv"
    body = "\n".join(f"{index},{index * 2}" for index in range(250))
    path.write_text("x,y\n" + body + "\n", encoding="utf-8")

    ticks: list[tuple[int, int]] = []
    table = read_table(path, on_rows=lambda done, total: ticks.append((done, total)))
    assert table.row_count == 250
    assert ticks == [(0, 250), (100, 250), (200, 250), (250, 250)]


def test_sqlite_reading_reports_every_hundred_rows(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE t (x INTEGER)")
        connection.executemany("INSERT INTO t (x) VALUES (?)", [(index,) for index in range(120)])
        connection.commit()
    finally:
        connection.close()

    ticks: list[tuple[int, int]] = []
    table = read_table(path, on_rows=lambda done, total: ticks.append((done, total)))
    assert table.row_count == 120
    assert ticks == [(0, 120), (100, 120), (120, 120)]


def test_trial_reporter_writes_one_line_and_one_tick() -> None:
    events: list[tuple] = []

    class Job:
        def log(self, level: str, message: str, **fields: object) -> None:
            events.append((level, message))

        def progress(self, current: int, total: int, message: str = "") -> None:
            events.append((current, total, message))

    report = _trial_reporter(Job(), "accuracy")  # type: ignore[arg-type]
    report(Trial(index=0, params={}, score=0.75, duration_ms=12), 2)
    report(Trial(index=1, params={}, score=None, error="kTrainingFailed: boom"), 2)

    assert events == [
        ("info", "trial 1/2: accuracy=0.75 in 12 ms"),
        (1, 2, "第 1 次：0.75"),
        ("warning", "trial 2/2 failed: kTrainingFailed: boom"),
        (2, 2, "第 2 次失败"),
    ]


def test_search_run_calls_the_observer_once_per_trial() -> None:
    space = build_space(get_algorithm("sklearn", "knn"), {})
    seen: list[tuple[int, int]] = []
    run = SearchRun(
        space=space,
        strategy="random",
        budget=3,
        seed=0,
        evaluate=lambda params: (0.5, "", "hash"),
        observer=lambda trial, budget: seen.append((trial.index, budget)),
    )
    run.run()
    assert seen == [(0, 3), (1, 3), (2, 3)]


def _small_dataset() -> Dataset:
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "c": ["a", "b", "a", "b"],
            "label": ["up", "down", "up", "down"],
        }
    )
    kinds = {"x": "numeric", "c": "category", "label": "category"}
    table = Table(list(frame.columns), kinds, frame, [])
    columns = assign_columns(table.names, kinds, label="label")
    return Dataset(
        frames={split: table for split in SPLITS},
        columns=columns,
        label="label",
        labels=["down", "up"],
        window=1,
        feature_columns=["x", "c"],
    )


def test_prepare_encodes_every_split_once() -> None:
    dataset = _small_dataset()
    bundle = prepare(dataset)
    assert list(bundle.matrices) == list(SPLITS)
    for split in SPLITS:
        assert bundle.matrices[split].shape == (4, 2)
        assert list(bundle.truths[split]) == [1, 0, 1, 0]
    assert [encoder.name for encoder in bundle.encoders] == ["x", "c"]
