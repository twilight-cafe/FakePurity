"""merge_aux: auxiliary CSV features, joins and replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.table import Table
from fakedream.errors import CommandError
from fakedream.layout import WorkspacePaths
from fakedream.preprocess import py_engine, py_worker
from fakedream.preprocess import steps as rules
from fakedream.preprocess.fdtab import table_from_frame
from fakedream.preprocess.pipeline import prepare_aux_files, replay_steps


def make_table(frame: pd.DataFrame, kinds: dict[str, str]) -> Table:
    return table_from_frame(frame, kinds)


def aux_table() -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-02", "2024-01-04", "2024-01-06", "2024-01-08", "2024-01-10"]
            ),
            "m1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "m2": [0.5, 1.5, 2.5, 3.5, 4.5],
        }
    )
    return make_table(frame, {"date": "datetime", "m1": "numeric", "m2": "numeric"})


def main_table() -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "label": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        }
    )
    return make_table(frame, {"date": "datetime", "label": "numeric"})


def test_prepare_aux_derives_features_at_native_frequency():
    prepared, meta = rules.prepare_aux(
        aux_table(),
        {
            "features": [
                {"op": "rolling_z", "column": "m1", "window": 3, "min_periods": 2, "output": "m1_z"},
                {"op": "moving_mean", "column": "m1", "window": 2, "min_periods": 1, "output": "m1_ma"},
                {"op": "combine", "left": "m1", "operator": "-", "right": "m2", "output": "gap"},
                {"op": "change", "column": "gap", "periods": 1, "output": "gap_chg"},
            ]
        },
    )
    assert prepared.names == ["date", "m1", "m2", "m1_z", "m1_ma", "gap", "gap_chg"]
    values = prepared.frame
    assert values.loc[1, "m1_z"] == pytest.approx(0.7071067811865476)
    assert values.loc[2, "m1_z"] == pytest.approx(1.0)
    assert values.loc[0, "m1_ma"] == pytest.approx(1.0)
    assert values.loc[1, "m1_ma"] == pytest.approx(1.5)
    assert list(values["gap"]) == pytest.approx([0.5] * 5)
    assert values.loc[0, "gap_chg"] != values.loc[0, "gap_chg"]
    assert values.loc[1, "gap_chg"] == pytest.approx(0.0)
    assert prepared.kinds["m1_z"] == "numeric"
    assert meta.notes == ["derived 4 auxiliary feature(s)"]


def test_prepare_aux_handles_sparse_observations_and_forward_fill():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "m1": [1.0, None, 2.0, None, None, 3.0],
        }
    )
    table = make_table(frame, {"date": "datetime", "m1": "numeric"})
    prepared, meta = rules.prepare_aux(
        table,
        {"features": [{"op": "rolling_z", "column": "m1", "window": 2, "min_periods": 2, "output": "z"}],
         "fill": "ffill"},
    )
    assert prepared.frame["m1"].tolist() == pytest.approx([1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
    assert prepared.frame.loc[2, "z"] == pytest.approx(0.7071067811865476)
    assert prepared.frame.loc[5, "z"] == pytest.approx(0.7071067811865476)
    assert "forward-filled the auxiliary table" in meta.notes


def test_prepare_aux_combines_scalars_and_all_operators():
    base = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="D"), "x": [1.0, 2.0, 4.0]})
    table = make_table(base, {"date": "datetime", "x": "numeric"})
    ops = [
        ("+", 1.0, [2.0, 3.0, 5.0]),
        ("-", 1.0, [0.0, 1.0, 3.0]),
        ("*", 2.0, [2.0, 4.0, 8.0]),
        ("/", 2.0, [0.5, 1.0, 2.0]),
    ]
    for operator, right, expected in ops:
        prepared, _ = rules.prepare_aux(
            table,
            {"features": [{"op": "combine", "left": "x", "operator": operator, "right": right, "output": "y"}]},
        )
        assert prepared.frame["y"].tolist() == pytest.approx(expected)
    divided, _ = rules.prepare_aux(
        table,
        {"features": [{"op": "combine", "left": "x", "operator": "/", "right": 0.0, "output": "y"}]},
    )
    assert divided.frame["y"].isna().all()


def test_prepare_aux_drops_columns_and_keeps_the_key():
    prepared, _ = rules.prepare_aux(aux_table(), {"drop": ["m2"]})
    assert prepared.names == ["date", "m1"]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"on": "when"}, "key 'when'"),
        ({"features": "bad"}, "features must be a list"),
        ({"features": [1]}, "feature 0 must be an object"),
        ({"features": [{"op": "unknown"}]}, "unknown op"),
        ({"features": [{"op": "rolling_z", "column": "m1"}]}, "window must be a whole number"),
        (
            {"features": [{"op": "rolling_z", "column": "m1", "window": 2, "min_periods": 3}]},
            "min_periods exceeds",
        ),
        (
            {"features": [{"op": "moving_mean", "column": "m1", "window": 2, "min_periods": 3}]},
            "min_periods exceeds",
        ),
        ({"features": [{"op": "change", "column": "m1"}]}, "periods must be a whole number"),
        ({"features": [{"op": "combine", "left": "m1", "operator": "-", "right": None}]},
         "right must be a column or a number"),
        ({"features": [{"op": "combine", "left": "m1", "operator": "^", "right": "m2"}]},
         "operator must be one of"),
        ({"features": [{"op": "combine", "left": "missing", "operator": "-", "right": "m2"}]},
         "column 'missing' does not exist"),
        ({"features": [{"op": "rolling_z", "column": "m1", "window": 2, "output": " "}]},
         "non-empty output"),
        ({"features": [{"op": "rolling_z", "column": "m1", "window": 2, "output": "m2"}]},
         "already exists"),
        ({"drop": "m2"}, "drop must be a list"),
        ({"drop": ["missing"]}, "drop names unknown columns"),
    ],
)
def test_prepare_aux_guards(params, message):
    with pytest.raises(CommandError) as error:
        rules.prepare_aux(aux_table(), params)
    assert message in str(error.value)


def test_prepare_aux_rejects_non_numeric_and_unknown_feature_column():
    frame = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=2, freq="D"), "text": ["a", "b"], "m1": [1.0, 2.0]}
    )
    table = make_table(frame, {"date": "datetime", "text": "text", "m1": "numeric"})
    with pytest.raises(CommandError, match="not numeric"):
        rules.prepare_aux(table, {"features": [{"op": "rolling_z", "column": "text", "window": 2}]})
    with pytest.raises(CommandError, match="does not exist"):
        rules.prepare_aux(table, {"features": [{"op": "rolling_z", "column": "missing", "window": 2}]})


def test_prepare_aux_empty_rolling_series_is_nan():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, freq="D"), "m1": [None, None]})
    table = make_table(frame, {"date": "datetime", "m1": "numeric"})
    prepared, _ = rules.prepare_aux(
        table,
        {"features": [{"op": "rolling_z", "column": "m1", "window": 2, "min_periods": 1, "output": "z"}]},
    )
    assert prepared.frame["z"].isna().all()


def test_merge_aux_left_and_asof_shift():
    left, _ = rules.merge_aux_frame(
        main_table(),
        rules.prepare_aux(aux_table(), {})[0],
        {"on": "date", "how": "left", "columns": ["m1"]},
    )
    assert list(left.names) == ["date", "label", "m1"]
    assert left.frame["m1"].tolist() == pytest.approx(
        [np.nan, 1.0, np.nan, 2.0, np.nan, 3.0], nan_ok=True
    )

    asof_prepared, _ = rules.prepare_aux(aux_table(), {"fill": "ffill"})
    asof, _ = rules.merge_aux_frame(
        main_table(),
        asof_prepared,
        {"on": "date", "how": "asof", "direction": "backward", "columns": ["m1"], "shift": 1},
    )
    assert asof.frame["m1"].tolist() == pytest.approx(
        [np.nan, np.nan, 1.0, 1.0, 2.0, 2.0], nan_ok=True
    )


def test_merge_aux_direction_forward_and_nearest():
    prepared, _ = rules.prepare_aux(aux_table(), {})
    forward, _ = rules.merge_aux_frame(
        main_table(), prepared, {"on": "date", "how": "asof", "direction": "forward", "columns": ["m1"]}
    )
    assert forward.frame["m1"].tolist()[:2] == pytest.approx([1.0, 1.0])
    nearest, _ = rules.merge_aux_frame(
        main_table(), prepared, {"on": "date", "how": "asof", "direction": "nearest", "columns": ["m1"]}
    )
    assert nearest.frame["m1"].notna().sum() == 6


@pytest.mark.parametrize(
    "aux_frame, params, message",
    [
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"on": "missing", "columns": ["v"]}, "key 'missing' does not exist in the primary"),
        (pd.DataFrame({"when": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"on": "date", "columns": ["v"]}, "key 'date' does not exist in the auxiliary"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"how": "inner", "columns": ["v"]}, "how must be"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"direction": "sideways", "columns": ["v"]}, "direction must be"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"columns": "v"}, "columns must be a list"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "v": [1.0]}),
         {"columns": ["missing"]}, "columns names unknown"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1)}),
         {}, "would add no columns"),
        (pd.DataFrame({"date": pd.date_range("2024-01-01", periods=1), "label": [1.0]}),
         {"columns": ["label"]}, "already exist in the primary"),
    ],
)
def test_merge_aux_frame_guards(aux_frame, params, message):
    table = make_table(aux_frame, {name: "datetime" if name == "date" else "numeric" for name in aux_frame.columns})
    with pytest.raises(CommandError) as error:
        rules.merge_aux_frame(main_table(), table, params)
    assert message in str(error.value)


def test_merge_aux_rejects_duplicate_keys_and_bad_shift():
    duplicate = make_table(
        pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-02"]), "v": [1.0, 2.0]}),
        {"date": "datetime", "v": "numeric"},
    )
    with pytest.raises(CommandError, match="could not join"):
        rules.merge_aux_frame(main_table(), duplicate, {"columns": ["v"]})
    prepared, _ = rules.prepare_aux(aux_table(), {})
    with pytest.raises(CommandError, match="shift must be a whole number"):
        rules.merge_aux_frame(main_table(), prepared, {"on": "date", "columns": ["m1"], "shift": 1.5})
    with pytest.raises(CommandError, match="shift must be at least 0"):
        rules.merge_aux_frame(main_table(), prepared, {"on": "date", "columns": ["m1"], "shift": -1})
    with pytest.raises(CommandError, match="shift must be a whole number"):
        rules.merge_aux_frame(main_table(), prepared, {"on": "date", "columns": ["m1"], "shift": True})


def test_merge_aux_feature_window_guard():
    with pytest.raises(CommandError, match="window must be at least 1"):
        rules.prepare_aux(aux_table(), {"features": [{"op": "rolling_z", "column": "m1", "window": 0}]})
    with pytest.raises(CommandError, match="window must be a whole number"):
        rules.prepare_aux(aux_table(), {"features": [{"op": "moving_mean", "column": "m1", "window": True}]})


def test_prepare_aux_files_copies_and_deduplicates(tmp_path: Path):
    workspace = WorkspacePaths("demo", tmp_path)
    (workspace.sub("data")).mkdir(parents=True)
    (workspace.sub("data") / "aux.csv").write_text("date,v\n2024-01-01,1\n", encoding="utf-8")
    files = prepare_aux_files(
        workspace,
        [(0, {"source": "aux.csv"}), (2, {"source": "aux.csv"})],
        tmp_path / "job",
    )
    assert files == {"aux.csv": "aux-0.jsonl"}
    assert (tmp_path / "job" / "aux-0.jsonl").is_file()


def test_prepare_aux_files_guards(tmp_path: Path):
    workspace = WorkspacePaths("demo", tmp_path)
    (workspace.sub("data")).mkdir(parents=True)
    with pytest.raises(CommandError, match="needs an auxiliary dataset"):
        prepare_aux_files(workspace, [(0, {})], tmp_path / "job")
    with pytest.raises(CommandError, match="needs a workspace"):
        prepare_aux_files(None, [(0, {"source": "aux.csv"})], tmp_path / "job")
    with pytest.raises(CommandError, match="does not exist"):
        prepare_aux_files(workspace, [(0, {"source": "missing.csv"})], tmp_path / "job")
    with pytest.raises(CommandError, match="must not contain"):
        prepare_aux_files(workspace, [(0, {"source": "../aux.csv"})], tmp_path / "job")


def test_prepare_aux_files_row_limit(tmp_path: Path, monkeypatch):
    workspace = WorkspacePaths("demo", tmp_path)
    (workspace.sub("data")).mkdir(parents=True)
    (workspace.sub("data") / "aux.csv").write_text("date,v\n2024-01-01,1\n2024-01-02,2\n", encoding="utf-8")
    monkeypatch.setattr(py_engine, "MAX_ROWS", 1)
    with pytest.raises(CommandError, match="has 2 row"):
        prepare_aux_files(workspace, [(0, {"source": "aux.csv"})], tmp_path / "job")


def test_prepare_aux_files_column_limit(tmp_path: Path, monkeypatch):
    workspace = WorkspacePaths("demo", tmp_path)
    (workspace.sub("data")).mkdir(parents=True)
    (workspace.sub("data") / "aux.csv").write_text("date,v,w\n2024-01-01,1,2\n", encoding="utf-8")
    monkeypatch.setattr(py_engine, "MAX_COLUMNS", 2)
    with pytest.raises(CommandError, match="has 3 column"):
        prepare_aux_files(workspace, [(0, {"source": "aux.csv"})], tmp_path / "job")


def test_replay_steps_merges_the_auxiliary_dataset(tmp_path: Path):
    workspace = WorkspacePaths("demo", tmp_path)
    (workspace.sub("data")).mkdir(parents=True)
    (workspace.sub("data") / "aux.csv").write_text(
        "date,v\n2024-01-02,1\n2024-01-04,2\n", encoding="utf-8"
    )
    table = make_table(
        pd.DataFrame({"date": pd.date_range("2024-01-01", periods=4, freq="D")}),
        {"date": "datetime"},
    )
    steps_meta = [
        {
            "index": 0,
            "type": "builtin",
            "name": "merge_aux",
            "params": {"source": "aux.csv", "on": "date", "columns": ["v"]},
            "fit_on": "train",
            "state": {},
        }
    ]
    produced = replay_steps(
        table,
        steps_meta,
        workspace=workspace,
        tmp_dir=tmp_path / "tmp",
        timeout_seconds=30,
        seed=0,
        label=None,
        columns=[],
    )
    assert produced.frame["v"].tolist() == pytest.approx(
        [np.nan, 1.0, np.nan, 2.0], nan_ok=True
    )


def test_worker_rejects_an_unprepared_auxiliary_dataset(tmp_path: Path):
    with pytest.raises(CommandError, match="was not prepared"):
        py_worker._apply_merge(
            {"params": {"source": "aux.csv"}}, {}, tmp_path, {}, {}
        )


def test_worker_reuses_a_prepared_auxiliary_table(tmp_path: Path):
    table = make_table(
        pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "v": [1.0]}),
        {"date": "datetime", "v": "numeric"},
    )
    from fakedream.preprocess import fdtab

    fdtab.write_table(tmp_path / "aux-0.jsonl", table)
    document = {"params": {"source": "aux.csv", "on": "date", "columns": ["v"]}}
    frames = {"train": make_table(
        pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "label": [1.0, 0.0]}),
        {"date": "datetime", "label": "numeric"},
    )}
    cache: dict = {}
    first, _ = py_worker._apply_merge(document, frames, tmp_path, {"aux.csv": "aux-0.jsonl"}, cache)
    second, _ = py_worker._apply_merge(document, frames, tmp_path, {"aux.csv": "aux-0.jsonl"}, cache)
    assert len(cache) == 1
    assert first["train"][0].frame["v"].tolist() == pytest.approx([np.nan, 1.0], nan_ok=True)
    assert second["train"][0].frame["v"].tolist() == pytest.approx([np.nan, 1.0], nan_ok=True)
