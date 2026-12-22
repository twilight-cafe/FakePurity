"""Unit tests for rolling retraining during inference.

The happy path is exercised end to end in ``tests/e2e/test_pipeline.py``; these
cases pin down the validation branches and the fallback that keeps a block
predictable when it has no history to learn from.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.infer import runner as infer_runner
from fakedream.infer.runner import ModelHandle, RetrainPlan
from fakedream.model_envelope import ModelEnvelope


def _table(frame: pd.DataFrame, kinds: dict[str, str]) -> Table:
    return Table(
        list(frame.columns),
        {name: kinds.get(name, "numeric") for name in frame.columns},
        frame,
        [],
    )


def _envelope(
    *,
    library: str = "sklearn",
    algorithm: str = "logistic_regression",
    columns=None,
    labels=None,
    extra=None,
) -> ModelEnvelope:
    return ModelEnvelope(
        library=library,
        algorithm=algorithm,
        params={},
        columns=columns
        or [
            {"name": "x", "role": "feature", "kind": "number"},
            {"name": "y", "role": "label", "kind": "category"},
        ],
        labels=labels or ["up", "down"],
        feature_names=["x"],
        payload_kind="sklearn",
        payload=b"stub",
        extra=extra,
    )


def _handle(envelope: ModelEnvelope) -> ModelHandle:
    return ModelHandle(digest="a" * 64, record={}, envelope=envelope, encoders=[])


def test_retrain_plan_uses_a_single_datetime_column_and_calendar_blocks():
    frame = pd.DataFrame(
        {
            "when": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"],
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    plan = infer_runner.plan_retraining(_table(frame, {"when": "datetime"}), 2)
    assert plan.date_column == "when"
    assert [
        (
            block.index,
            block.start.date().isoformat(),
            block.end.date().isoformat(),
            block.indices.tolist(),
        )
        for block in plan.blocks
    ] == [
        (0, "2024-01-01", "2024-01-02", [0, 1]),
        (1, "2024-01-03", "2024-01-03", [2]),
        (2, "2024-01-05", "2024-01-05", [3]),
    ]


def test_retrain_date_column_uses_the_current_position_of_a_windowed_date():
    frame = pd.DataFrame(
        {
            "date_0": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "date_1": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "x_0": [1.0, 2.0, 3.0],
            "x_1": [2.0, 3.0, 4.0],
        }
    )
    plan = infer_runner.plan_retraining(
        _table(frame, {"date_0": "datetime", "date_1": "datetime"}), 2
    )
    assert plan.date_column == "date_1"
    assert [block.start.date().isoformat() for block in plan.blocks] == [
        "2024-01-02",
        "2024-01-04",
    ]


def test_retrain_date_column_uses_one_window_base_even_with_another_name():
    frame = pd.DataFrame(
        {
            "when_0": ["2024-01-01", "2024-01-02"],
            "when_1": ["2024-01-02", "2024-01-03"],
            "x": [1.0, 2.0],
        }
    )
    plan = infer_runner.plan_retraining(
        _table(frame, {"when_0": "datetime", "when_1": "datetime"}), 30
    )
    assert plan.date_column == "when_1"


def test_retrain_date_column_rejects_ambiguous_dates():
    two_datetime = _table(
        pd.DataFrame({"a": ["2024-01-01"], "b": ["2024-01-02"]}),
        {"a": "datetime", "b": "datetime"},
    )
    two_window_bases = _table(
        pd.DataFrame(
            {
                "a_0": ["2024-01-01"],
                "a_1": ["2024-01-02"],
                "b_0": ["2024-01-01"],
                "b_1": ["2024-01-02"],
            }
        ),
        {"a_0": "datetime", "a_1": "datetime", "b_0": "datetime", "b_1": "datetime"},
    )
    for table in (two_datetime, two_window_bases):
        with pytest.raises(CommandError) as caught:
            infer_runner.plan_retraining(table, 1)
        assert "more than one possible date column" in caught.value.message


def test_retrain_plan_without_dates_uses_row_order():
    table = _table(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}), {"x": "numeric"})
    plan = infer_runner.plan_retraining(table, 2)
    assert plan.date_column is None
    assert plan.dates.tolist() == [0, 1, 2, 3, 4]
    assert [
        (block.start, block.end, block.indices.tolist()) for block in plan.blocks
    ] == [(0, 1, [0, 1]), (2, 3, [2, 3]), (4, 4, [4])]
    assert infer_runner._retrain_block_label(plan.blocks[0]) == "row 1..2"


def test_retrain_context_uses_row_positions_without_dates(monkeypatch):
    table = _table(pd.DataFrame({"x": [1.0, 2.0], "y": ["up", "down"]}), {"y": "category"})
    history = _table(pd.DataFrame({"x": [3.0, 4.0], "y": ["up", "up"]}), {"y": "category"})
    paths = SimpleNamespace(handoff=Path("handoff.sqlite"))
    monkeypatch.setattr(infer_runner, "read_split", lambda path, name: history)

    plan, tables, dates = infer_runner._retrain_context(paths, table, 2, True, False)
    assert plan.date_column is None
    assert list(tables) == ["train"]
    assert dates["train"].tolist() == [0, 1]


def test_retrain_rows_uses_all_fixed_history_without_dates(monkeypatch):
    table = _table(
        pd.DataFrame(
            {"x": [1.0, 2.0, 3.0, 4.0], "y": ["up", "down", "up", "down"]}
        ),
        {"y": "category"},
    )
    train = _table(
        pd.DataFrame({"x": [5.0, 6.0, 7.0], "y": ["up", "up", "down"]}),
        {"y": "category"},
    )
    verify = _table(
        pd.DataFrame({"x": [8.0, 9.0], "y": ["down", "down"]}),
        {"y": "category"},
    )
    plan = infer_runner.plan_retraining(table, 2)
    handle = _handle(_envelope(extra={"label": "y"}))
    lengths: list[int] = []

    def encode(_handle, frame):
        lengths.append(len(frame))
        return np.zeros((len(frame), 1), dtype=float)

    monkeypatch.setattr(infer_runner, "_encode_matrix", encode)
    history = {"train": train, "verify": verify}
    history_dates = {
        "train": pd.Series(range(train.row_count), dtype="int64"),
        "verify": pd.Series(range(verify.row_count), dtype="int64"),
    }

    first_matrix, first_codes = infer_runner._retrain_rows(
        handle,
        table,
        plan,
        history,
        history_dates,
        plan.blocks[0],
        True,
        True,
    )
    # A row-order block has no shared date timeline with the fixed splits, so
    # every selected history row is used; truncating them leaves no history.
    assert lengths == [5]
    assert first_matrix.shape == (5, 1)
    assert first_codes.tolist() == [0, 0, 1, 1, 1]

    second_matrix, second_codes = infer_runner._retrain_rows(
        handle,
        table,
        plan,
        history,
        history_dates,
        plan.blocks[1],
        True,
        True,
    )
    # The second block still takes all fixed history and adds the earlier
    # labeled test rows in row order.
    assert lengths == [5, 7]
    assert second_matrix.shape == (7, 1)
    assert second_codes.tolist() == [0, 0, 1, 1, 1, 0, 1]


def test_retrain_dates_reports_missing_and_unreadable_values():
    table = _table(pd.DataFrame({"x": [1.0]}), {"x": "numeric"})
    with pytest.raises(CommandError) as missing:
        infer_runner._retrain_dates(table, "date")
    assert "no date column 'date'" in missing.value.message

    broken = _table(
        pd.DataFrame({"date": ["not a date"], "x": [1.0]}), {"date": "datetime"}
    )
    with pytest.raises(CommandError) as unreadable:
        infer_runner._retrain_dates(broken, "date")
    assert "1 row(s)" in unreadable.value.message


def test_retrain_plan_rejects_a_nonpositive_interval_and_empty_input():
    table = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [1.0]}), {"date": "datetime"}
    )
    with pytest.raises(CommandError) as interval:
        infer_runner.plan_retraining(table, 0)
    assert "at least 1" in interval.value.message

    empty = _table(
        pd.DataFrame({"date": pd.Series(dtype=str), "x": pd.Series(dtype=float)}),
        {"date": "datetime"},
    )
    with pytest.raises(CommandError) as no_rows:
        infer_runner.plan_retraining(empty, 30)
    assert "no rows" in no_rows.value.message

    empty_without_dates = _table(
        pd.DataFrame({"x": pd.Series(dtype=float)}), {"x": "numeric"}
    )
    with pytest.raises(CommandError) as no_rows_without_dates:
        infer_runner.plan_retraining(empty_without_dates, 30)
    assert "no rows" in no_rows_without_dates.value.message


def test_model_label_column_falls_back_to_the_column_role():
    described = _handle(
        _envelope(
            columns=[
                {"name": "x", "role": "feature", "kind": "number"},
                {"name": "answer", "role": "label", "kind": "category"},
            ],
            extra={},
        )
    )
    assert infer_runner._model_label_column(described) == "answer"

    unlabeled = _handle(
        _envelope(
            columns=[{"name": "x", "role": "feature", "kind": "number"}],
            extra={},
        )
    )
    assert infer_runner._model_label_column(unlabeled) is None


def test_retrain_rejects_torch_and_the_previous_label_model():
    with pytest.raises(CommandError) as torch:
        infer_runner._retrain_supported(_handle(_envelope(library="torch", algorithm="mlp")))
    assert "torch" in torch.value.message

    with pytest.raises(CommandError) as previous:
        infer_runner._retrain_supported(_handle(_envelope(algorithm="previous")))
    assert "previous-label" in previous.value.message


def test_retrain_rows_requires_a_described_label():
    table = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0]}), {"date": "datetime"}
    )
    plan = infer_runner.plan_retraining(table, 30)
    handle = _handle(
        _envelope(
            columns=[{"name": "x", "role": "feature", "kind": "number"}], extra={}
        )
    )
    with pytest.raises(CommandError) as caught:
        infer_runner._retrain_rows(
            handle, table, plan, {}, {}, plan.blocks[0], True, True
        )
    assert "no label column description" in caught.value.message


def test_retrain_rows_rejects_history_without_the_label_column():
    table = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0], "y": ["up"]}),
        {"date": "datetime", "y": "category"},
    )
    history = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [2.0]}), {"date": "datetime"}
    )
    plan = infer_runner.plan_retraining(table, 30)
    handle = _handle(_envelope(extra={"label": "y"}))
    with pytest.raises(CommandError) as caught:
        infer_runner._retrain_rows(
            handle,
            table,
            plan,
            {"train": history},
            {"train": infer_runner._retrain_dates(history, "date")},
            plan.blocks[0],
            True,
            False,
        )
    assert "has no label column 'y'" in caught.value.message


def test_retrain_rows_skips_blank_labels_and_reports_no_history():
    table = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0], "y": ["up"]}),
        {"date": "datetime", "y": "category"},
    )
    history = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [2.0], "y": [""]}),
        {"date": "datetime", "y": "category"},
    )
    plan = infer_runner.plan_retraining(table, 30)
    handle = _handle(_envelope(extra={"label": "y"}))
    assert infer_runner._retrain_rows(
        handle,
        table,
        plan,
        {"train": history},
        {"train": infer_runner._retrain_dates(history, "date")},
        plan.blocks[0],
        True,
        False,
    ) == (None, None)


def test_retrain_rows_rejects_a_label_outside_the_model_vocabulary():
    table = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0], "y": ["up"]}),
        {"date": "datetime", "y": "category"},
    )
    history = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [2.0], "y": ["sideways"]}),
        {"date": "datetime", "y": "category"},
    )
    plan = infer_runner.plan_retraining(table, 30)
    handle = _handle(_envelope(extra={"label": "y"}))
    with pytest.raises(CommandError) as caught:
        infer_runner._retrain_rows(
            handle,
            table,
            plan,
            {"train": history},
            {"train": infer_runner._retrain_dates(history, "date")},
            plan.blocks[0],
            True,
            False,
        )
    assert "not in the model vocabulary" in caught.value.message


def test_retrain_predictions_falls_back_without_history(monkeypatch):
    table = _table(
        pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02"],
                "x": [1.0, 2.0],
                "y": ["up", "down"],
            }
        ),
        {"date": "datetime", "y": "category"},
    )
    plan = infer_runner.plan_retraining(table, 30)
    handle = _handle(_envelope(extra={"label": "y"}))

    class Stub:
        def predict(self, matrix):
            return np.asarray([0, 1])

    monkeypatch.setattr(infer_runner, "runtime_model", lambda handle: Stub())
    monkeypatch.setattr(
        infer_runner, "_encode_matrix", lambda handle, matrix: np.zeros((len(matrix), 1))
    )
    checks: list[int] = []
    blocks: list[tuple[int, int, str, int]] = []
    predictions = infer_runner._retrain_predictions(
        handle,
        table,
        plan,
        {},
        {},
        include_train=False,
        include_verify=False,
        seed=0,
        threads=1,
        should_cancel=lambda: checks.append(1),
        on_block=lambda completed, total, block: blocks.append(
            (completed, total, block.start.date().isoformat(), len(block.indices))
        ),
    )
    assert predictions == ["up", "down"]
    assert len(checks) == 2
    assert blocks == [(1, 1, "2024-01-01", 2)]


def test_retrain_predictions_rejects_an_incomplete_plan():
    table = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [1.0], "y": ["up"]}),
        {"date": "datetime", "y": "category"},
    )
    plan = infer_runner.plan_retraining(table, 30)
    broken = RetrainPlan(plan.date_column, plan.dates, [])
    with pytest.raises(CommandError) as caught:
        infer_runner._retrain_predictions(
            _handle(_envelope(extra={"label": "y"})),
            table,
            broken,
            {},
            {},
            include_train=False,
            include_verify=False,
            seed=0,
            threads=1,
        )
    assert "without a prediction" in caught.value.message


def test_retrain_context_requires_an_interval_and_a_fixed_split(monkeypatch):
    table = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0], "y": ["up"]}),
        {"date": "datetime", "y": "category"},
    )
    verify = _table(
        pd.DataFrame({"date": ["2024-01-01"], "x": [2.0], "y": ["down"]}),
        {"date": "datetime", "y": "category"},
    )
    paths = SimpleNamespace(handoff=Path("handoff.sqlite"))
    monkeypatch.setattr(infer_runner, "read_split", lambda path, name: verify)

    with pytest.raises(CommandError) as interval:
        infer_runner._retrain_context(paths, table, 0, True, True)
    assert "at least 1" in interval.value.message

    with pytest.raises(CommandError) as splits:
        infer_runner._retrain_context(paths, table, 30, False, False)
    assert "at least one fixed split" in splits.value.message

    plan, history, history_dates = infer_runner._retrain_context(
        paths, table, 30, False, True
    )
    assert plan.date_column == "date"
    assert list(history) == ["verify"]
    assert list(history_dates) == ["verify"]


def test_run_rejects_retraining_when_the_test_split_lacks_the_label(
    monkeypatch, tmp_path
):
    source = _table(
        pd.DataFrame({"date": ["2024-01-03"], "x": [1.0]}), {"date": "datetime"}
    )
    handle = _handle(
        _envelope(
            columns=[{"name": "x", "role": "feature", "kind": "number"}],
            extra={"label": "y"},
        )
    )
    plan = infer_runner.plan_retraining(source, 30)
    monkeypatch.setattr(
        infer_runner,
        "load_models",
        lambda paths, database, hashes: [handle],
    )
    monkeypatch.setattr(
        infer_runner,
        "resolve_input",
        lambda paths, *, input_file, table: (
            source,
            "handoff:test",
            "i" * 64,
            tmp_path / "source.csv",
        ),
    )
    monkeypatch.setattr(
        infer_runner,
        "_retrain_context",
        lambda paths, table, every_days, include_train, include_verify: (
            plan,
            {},
            {},
        ),
    )
    paths = SimpleNamespace(handoff=tmp_path / "handoff.sqlite")
    with pytest.raises(CommandError) as caught:
        infer_runner.run(
            paths=paths,
            database=None,
            table="test",
            retrain_every_days=30,
            tmp_dir=tmp_path / "tmp",
        )
    assert "contain the label column" in caught.value.message
