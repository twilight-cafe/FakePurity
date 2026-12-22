"""The extended preprocessing library: every step, policy and guard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fakedream.data.columns import ColumnSpec
from fakedream.data.kinds import KINDS
from fakedream.data.schema import (
    normalize_schema,
    require_same_schema,
    schema_for_frame,
    validate_table_schema,
)
from fakedream.data.split import split_table
from fakedream.data.table import (
    Table,
    read_json_table,
    read_parquet_table,
    read_table,
    table_from_dataframe,
)
from fakedream.errors import CommandError
from fakedream.preprocess import steps as rules
from fakedream.preprocess.builtin import BUILTIN_STEPS, StepContext, table_from_frame


def advanced_table() -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "symbol": ["A", "B", "A", "C", "B", "A", "C", "B"],
            "close": [10.0, 11.0, np.nan, 13.0, 14.0, 15.0, 16.0, 17.0],
            "volume": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            "label": ["up", "down", "up", "down", "up", "down", "up", "down"],
            "text": ["good day", "bad day", "good night", "bad day", "good day", "bad night", "good night", "bad day"],
            "group": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
        }
    )
    kinds = {
        "date": "datetime",
        "symbol": "category",
        "close": "numeric",
        "volume": "numeric",
        "label": "category",
        "text": "text",
        "group": "category",
    }
    return table_from_frame(frame, kinds)


def call(**overrides) -> rules.StepCall:
    values = {"split": "train", "label": "label", "roles": {}, "seed": 7}
    values.update(overrides)
    return rules.StepCall(**values)


def step(name: str, table: Table, params=None, *, state=None, context=None):
    values = dict(params or {})
    context = context or call()
    if name in rules.FITTABLE:
        learned = state if state is not None else rules.fit_step(
            name, table, values, label=context.label, split=context.split,
            roles=context.roles, seed=context.seed,
        )
    else:
        learned = {}
    produced, _meta = rules.apply_step(
        name, table, values, learned, split=context.split,
        label=context.label, roles=context.roles, seed=context.seed,
    )
    return produced, learned


# ---------------------------------------------------------------------------
# schema contract
# ---------------------------------------------------------------------------


def test_schema_normalization_and_guards():
    assert normalize_schema(None) == {}
    normalized = normalize_schema(
        {"required": ["close", "close"], "kinds": {"close": "numeric"}, "allow_extra": False}
    )
    assert normalized == {
        "required": ["close"],
        "kinds": {"close": "numeric"},
        "allow_extra": False,
    }
    assert normalize_schema({"required": None, "kinds": None}) == {}
    assert normalize_schema({"required": [], "kinds": {}, "allow_extra": False}) == {}
    for bad in (
        "x",
        {"unknown": 1},
        {"required": "close"},
        {"required": [1]},
        {"kinds": []},
        {"kinds": {"close": "nope"}},
        {"kinds": {"": "numeric"}},
        {"allow_extra": "yes"},
    ):
        with pytest.raises(CommandError):
            normalize_schema(bad)
    dropped = schema_for_frame(normalized, "close")
    assert dropped["required"] == [] and dropped["kinds"] == {}
    assert schema_for_frame(normalized, None) == normalized


def test_validate_table_schema_every_rule():
    table = advanced_table()
    validate_table_schema(table, {}, description="table")
    validate_table_schema(
        table,
        {"required": [], "kinds": {}, "allow_extra": False},
        description="table",
    )
    good = normalize_schema({"required": ["close"], "kinds": {"close": "numeric"}})
    validate_table_schema(table, good, description="table")
    with pytest.raises(CommandError):
        validate_table_schema(table, normalize_schema({"required": ["absent"]}), description="table")
    with pytest.raises(CommandError):
        validate_table_schema(
            table,
            normalize_schema({"kinds": {"absent": "numeric"}}),
            description="table",
        )
    with pytest.raises(CommandError):
        validate_table_schema(
            table,
            normalize_schema({"kinds": {"close": "text"}}),
            description="table",
        )
    with pytest.raises(CommandError):
        validate_table_schema(
            table,
            normalize_schema({"required": ["close"], "allow_extra": False}),
            description="table",
        )


def test_require_same_schema_names_and_kinds():
    left = advanced_table()
    right = advanced_table()
    require_same_schema({"train": left, "verify": right, "test": right}, description="files")
    missing = table_from_frame(
        left.frame.drop(columns=["volume"]), {key: value for key, value in left.kinds.items() if key != "volume"}
    )
    with pytest.raises(CommandError):
        require_same_schema({"train": left, "verify": missing, "test": right}, description="files")
    extra = table_from_frame(
        pd.concat([left.frame, pd.DataFrame({"extra": [1] * len(left.frame)})], axis=1),
        {**left.kinds, "extra": "numeric"},
    )
    with pytest.raises(CommandError):
        require_same_schema({"train": left, "verify": extra, "test": right}, description="files")
    changed = table_from_frame(
        left.frame.astype({"volume": "object"}),
        {**left.kinds, "volume": "text"},
    )
    with pytest.raises(CommandError):
        require_same_schema({"train": left, "verify": changed, "test": right}, description="files")


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def _split_table() -> Table:
    frame = pd.DataFrame(
        {
            "day": pd.date_range("2024-01-01", periods=12, freq="D"),
            "part": ["a"] * 6 + ["b"] * 3 + ["c"] * 3,
            "symbol": ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 4,
            "label": ["up", "down"] * 6,
            "value": list(range(12)),
        }
    )
    return table_from_frame(
        frame,
        {"day": "datetime", "part": "category", "symbol": "category", "label": "category", "value": "numeric"},
    )


def test_stratified_split_keeps_class_balance_and_is_reproducible():
    table = _split_table()
    spec = {"by": "stratified", "column": "label", "train": 0.5, "verify": 0.25, "test": 0.25, "seed": 3}
    first = split_table(table, spec)
    second = split_table(table, spec)
    assert first.counts == second.counts
    assert first.criteria["by"] == "stratified"
    assert set(first.criteria["strata"]) == {"down", "up"}
    assert all(sum(first.criteria["strata"][label].values()) == 6 for label in ("up", "down"))
    assert all(first.counts[name] > 0 for name in first.counts)


def test_stratified_split_guards():
    table = _split_table()
    with pytest.raises(CommandError):
        split_table(table, {"by": "stratified", "train": 0.5, "verify": 0.25, "test": 0.25})
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "stratified", "column": "label", "train": 1, "verify": 0, "test": 0},
        )


def test_time_split_uses_ordered_contiguous_slices():
    table = _split_table()
    result = split_table(
        table,
        {"by": "time", "column": "day", "train": 6, "verify": 3, "test": 3},
    )
    assert result.criteria["by"] == "time"
    train_values = list(result.tables["train"].frame["value"])
    verify_values = list(result.tables["verify"].frame["value"])
    test_values = list(result.tables["test"].frame["value"])
    assert train_values == list(range(6))
    assert verify_values == list(range(6, 9))
    assert test_values == list(range(9, 12))
    with pytest.raises(CommandError):
        split_table(table, {"by": "time", "column": "nope", "train": 6, "verify": 3, "test": 3})
    with pytest.raises(CommandError):
        split_table(
            table_from_frame(pd.DataFrame({"day": ["x"] * 12}), {"day": "text"}),
            {"by": "time", "column": "day", "train": 6, "verify": 3, "test": 3},
        )


def test_group_split_never_splits_a_group():
    table = _split_table()
    result = split_table(
        table,
        {"by": "group", "column": "symbol", "train": 2, "verify": 1, "test": 1, "seed": 4},
    )
    assert result.criteria["by"] == "group"
    seen: dict[str, set[str]] = {}
    for split, subset in result.tables.items():
        seen[split] = set(subset.frame["symbol"])
    assert not (seen["train"] & seen["verify"])
    assert not (seen["train"] & seen["test"])
    assert not (seen["verify"] & seen["test"])
    assert sum(len(values) for values in seen.values()) == 3
    with pytest.raises(CommandError):
        split_table(table, {"by": "group", "column": "nope", "train": 2, "verify": 1, "test": 1})
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "group", "column": "symbol", "train": 1, "verify": 0, "test": 0},
        )


def test_allocate_group_covers_remainder_and_donor_branch():
    first = rules_allocate(2, {"train": 1, "verify": 1, "test": 1})
    assert sum(first.values()) == 2
    assert all(value >= 0 for value in first.values())
    second = rules_allocate(4, {"train": 1, "verify": 1, "test": 1})
    assert sum(second.values()) == 4
    assert all(second[name] >= 1 for name in second)


def rules_allocate(size: int, shares: dict[str, int]) -> dict[str, int]:
    from fakedream.data.split import _allocate_group

    return _allocate_group(size, shares, tuple(shares))


def test_allocate_group_rebalances_a_starved_split():
    counts = rules_allocate(3, {"train": 10, "verify": 1, "test": 1})
    assert counts == {"train": 1, "verify": 1, "test": 1}
    assert rules._smoothed_targets(
        ["a", "rare"], [1.0, 1.0], ["a"], 0.0, 0.0, range(2)
    ) == {"a": 1.0}


# ---------------------------------------------------------------------------
# data formats
# ---------------------------------------------------------------------------


def test_table_from_dataframe_infers_kinds_and_raw():
    frame = pd.DataFrame(
        {
            "close": [1.0, np.nan],
            "symbol": ["A", "B"],
            "flag": [True, False],
            "when": pd.to_datetime(["2024-01-01", None]),
            "blob": [b"x", None],
            "list": [[1, 2], [3]],
            "close_2": [1, 2],
        }
    )
    table = table_from_dataframe(frame, description="frame")
    assert table.kinds["close"] == "numeric"
    assert table.kinds["symbol"] == "text"
    assert table.kinds["flag"] == "boolean"
    assert table.kinds["when"] == "datetime"
    assert table.raw[0][4] == "x"
    assert table.row_count == 2
    seen: list[tuple[int, int]] = []
    limited = table_from_dataframe(frame, max_rows=1, on_rows=lambda done, total: seen.append((done, total)))
    assert limited.row_count == 1
    assert seen[-1] == (1, 1)
    with pytest.raises(CommandError):
        table_from_dataframe(pd.DataFrame(index=[0]))
    with pytest.raises(CommandError):
        table_from_dataframe([1, 2])  # type: ignore[arg-type]


def test_table_from_dataframe_explicit_kind_and_bad_value():
    frame = pd.DataFrame({"x": ["1", "2"]})
    table = table_from_dataframe(frame, kind="numeric")
    assert table.frame["x"].tolist() == [1.0, 2.0]
    with pytest.raises(CommandError):
        table_from_dataframe(pd.DataFrame({"x": ["1", "nope"]}), kind="numeric")


def test_json_and_parquet_ingestion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    records = tmp_path / "records.json"
    records.write_text(json.dumps([{"close": 1.0, "symbol": "A"}]), encoding="utf-8")
    table = read_json_table(records)
    assert table.names == ["close", "symbol"]
    lines = tmp_path / "records.jsonl"
    lines.write_text('{"close": 2}\n{"close": 3}\n', encoding="utf-8")
    assert read_json_table(lines).row_count == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    with pytest.raises(CommandError):
        read_json_table(broken)
    with pytest.raises(CommandError):
        read_json_table(tmp_path / "missing.json")

    parquet = tmp_path / "data.parquet"
    parquet.write_bytes(b"PAR1")
    monkeypatch.setattr(
        pd, "read_parquet", lambda path: pd.DataFrame({"x": [1, 2]})
    )
    table = read_parquet_table(parquet)
    assert table.row_count == 2
    assert read_table(parquet).row_count == 2
    monkeypatch.setattr(pd, "read_parquet", lambda path: (_ for _ in ()).throw(ImportError("no engine")))
    with pytest.raises(CommandError):
        read_parquet_table(parquet)
    monkeypatch.setattr(pd, "read_parquet", lambda path: (_ for _ in ()).throw(OSError("bad file")))
    with pytest.raises(CommandError):
        read_parquet_table(parquet)
    with pytest.raises(CommandError):
        read_parquet_table(tmp_path / "missing.parquet")
    json_table = read_table(records)
    assert json_table.row_count == 1
    with pytest.raises(CommandError):
        read_table(records, source_table="t")
    monkeypatch.setattr(pd, "read_json", lambda path, lines=False: ["not", "a", "frame"])
    with pytest.raises(CommandError):
        read_json_table(records)


def test_table_from_dataframe_converts_numpy_scalars():
    from fakedream.data.table import _python_cell

    assert _python_cell(np.int64(5)) == 5
    table = table_from_dataframe(pd.DataFrame({"x": [np.int64(3), np.float64(4.5)]}))
    assert table.frame["x"].tolist() == [3.0, 4.5]


# ---------------------------------------------------------------------------
# missing values
# ---------------------------------------------------------------------------


def test_missing_indicator_defaults_and_explicit_columns():
    table = advanced_table()
    produced, _ = step("missing_indicator", table, {})
    assert "close_is_missing" in produced.names
    assert list(produced.frame["close_is_missing"]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    explicit, _ = step("missing_indicator", table, {"columns": ["volume"]})
    assert "volume_is_missing" in explicit.names
    duplicate = table_with_column(table, "close_is_missing")
    with pytest.raises(CommandError):
        step("missing_indicator", duplicate, {"columns": ["close"]})


def table_with_column(table: Table, name: str) -> Table:
    frame = table.frame.copy()
    frame[name] = 0.0
    return Table(list(frame.columns), {**table.kinds, name: "numeric"}, frame, [])


def test_model_impute_learns_a_linear_rule_and_fills():
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [3.0, 5.0, np.nan, 9.0, 11.0, 13.0],
            "label": ["a", "b", "a", "b", "a", "b"],
        }
    )
    table = table_from_frame(
        frame, {"x": "numeric", "y": "numeric", "label": "category"}
    )
    produced, state = step("model_impute", table, {"columns": ["y"]})
    assert produced.frame["y"].iloc[2] == pytest.approx(7.0)
    assert "y" in state["columns"]
    empty = table_from_frame(
        pd.DataFrame({"x": [None, None], "label": ["a", "b"]}),
        {"x": "numeric", "label": "category"},
    )
    filled, state = step("model_impute", empty, {})
    assert list(filled.frame["x"]) == [0.0, 0.0]
    assert state["columns"]["x"]["fallback"] == 0.0
    with pytest.raises(CommandError):
        step("model_impute", table, {"columns": ["label"]})


def test_fill_missing_per_column_strategies_and_constants():
    table = table_from_frame(
        pd.DataFrame(
            {"close": [10.0, None, 12.0], "symbol": ["A", None, "B"]}
        ),
        {"close": "numeric", "symbol": "category"},
    )
    produced, state = step(
        "fill_missing",
        table,
        {
            "columns": ["close", "symbol"],
            "method": "mean",
            "strategies": {"close": "median", "symbol": "constant"},
            "constants": {"symbol": "unknown"},
        },
    )
    assert produced.frame["close"].iloc[1] == 11.0
    assert produced.frame["symbol"].iloc[1] == "unknown"
    assert state["columns"]["close"]["method"] == "median"
    with pytest.raises(CommandError):
        rules.fit_step(
            "fill_missing",
            table,
            {"columns": ["close"], "strategies": {"volume": "ffill"}},
        )
    with pytest.raises(CommandError):
        rules.fit_step(
            "fill_missing",
            table,
            {"columns": ["close"], "strategies": {"close": "nope"}},
        )
    with pytest.raises(CommandError):
        rules.fit_step(
            "fill_missing",
            table,
            {"columns": ["close"], "strategies": []},
        )
    # ``constants`` is raw JSON: a value that no longer fits a float used to
    # escape the worker as an OverflowError, and an infinite one poisoned the
    # state instead of naming the step.
    for constant in (10**400, float("inf"), "not-a-number"):
        with pytest.raises(CommandError):
            rules.fit_step(
                "fill_missing",
                table,
                {"columns": ["close"], "method": "constant", "constants": {"close": constant}},
            )


# ---------------------------------------------------------------------------
# numeric transforms
# ---------------------------------------------------------------------------


def test_winsorize_clip_and_limits_guard():
    frame = pd.DataFrame({"x": list(range(10))})
    table = table_from_frame(frame, {"x": "numeric"})
    produced, state = step("clip_outliers", table, {"columns": ["x"], "method": "winsorize", "limits": 0.2})
    assert state["bounds"]["x"]["lower"] == 1.8
    assert state["bounds"]["x"]["upper"] == 7.2
    assert produced.frame["x"].min() == 1.8
    with pytest.raises(CommandError):
        rules.fit_step(
            "clip_outliers", table, {"columns": ["x"], "method": "winsorize", "limits": 0.6}
        )


def test_scale_log_power_and_per_column_strategies():
    frame = pd.DataFrame({"a": [-2.0, -1.0, 0.0, 1.0], "b": [1.0, 2.0, 3.0, 4.0]})
    table = table_from_frame(frame, {"a": "numeric", "b": "numeric"})
    log_produced, log_state = step(
        "scale", table, {"columns": ["a"], "method": "log"}
    )
    assert log_state["columns"]["a"]["center"] == 3.0
    np.testing.assert_allclose(
        log_produced.frame["a"].to_numpy(), np.log([1.0, 2.0, 3.0, 4.0])
    )

    power_produced, power_state = step(
        "scale", table, {"columns": ["b"], "method": "power", "power": "box-cox"}
    )
    assert power_state["columns"]["b"]["power"] == "box-cox"
    assert np.isfinite(power_produced.frame["b"]).all()

    mixed, mixed_state = step(
        "scale",
        table,
        {"columns": ["a", "b"], "method": "standard", "strategies": {"a": "log", "b": "robust"}},
    )
    assert mixed_state["columns"]["a"]["method"] == "log"
    assert mixed_state["columns"]["b"]["method"] == "robust"
    assert np.isfinite(mixed.frame["a"]).all()

    with pytest.raises(CommandError):
        rules.fit_step(
            "scale",
            table,
            {"columns": ["a"], "method": "power", "power": "box-cox"},
        )
    with pytest.raises(CommandError):
        rules.fit_step(
            "scale",
            table,
            {"columns": ["a"], "method": "power", "power": "nope"},
        )
    with pytest.raises(CommandError):
        rules.fit_step(
            "scale", table, {"columns": ["a"], "strategies": {"b": "log"}}
        )


def test_scale_rank_gauss_learns_training_ranks_and_clips_unseen_values():
    table = table_from_frame(
        pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, np.nan]}), {"x": "numeric"}
    )
    produced, state = step("scale", table, {"columns": ["x"], "method": "rank_gauss"})
    assert state["columns"]["x"]["sorted"] == [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(
        produced.frame["x"].iloc[:4],
        [-1.150349380, -0.318639364, 0.318639364, 1.150349380],
        atol=1e-9,
    )
    assert np.isnan(produced.frame["x"].iloc[4])

    unseen = table_from_frame(
        pd.DataFrame({"x": [0.0, 2.0, 5.0, np.nan]}), {"x": "numeric"}
    )
    applied, _ = step(
        "scale", unseen, {"columns": ["x"], "method": "rank_gauss"}, state=state
    )
    np.testing.assert_allclose(
        applied.frame["x"].iloc[:3],
        [-1.150349380, -0.318639364, 1.150349380],
        atol=1e-9,
    )
    assert np.isnan(applied.frame["x"].iloc[3])

    empty_state = step(
        "scale",
        table_from_frame(pd.DataFrame({"x": [np.nan]}), {"x": "numeric"}),
        {"columns": ["x"], "method": "rank_gauss"},
    )[1]
    assert empty_state["columns"]["x"]["sorted"] == []
    constant_state = step(
        "scale",
        table_from_frame(pd.DataFrame({"x": [5.0, np.nan]}), {"x": "numeric"}),
        {"columns": ["x"], "method": "rank_gauss"},
    )[1]
    assert constant_state["columns"]["x"]["sorted"] == [5.0]
    for learned, values in (
        (empty_state, [1.0, np.nan]),
        (constant_state, [1.0, np.nan]),
    ):
        applied, _ = step(
            "scale",
            table_from_frame(pd.DataFrame({"x": values}), {"x": "numeric"}),
            {"columns": ["x"], "method": "rank_gauss"},
            state=learned,
        )
        assert applied.frame["x"].iloc[0] == 0.0
        assert np.isnan(applied.frame["x"].iloc[1])

    applied, _ = step(
        "scale",
        table_from_frame(pd.DataFrame({"x": [np.nan]}), {"x": "numeric"}),
        {"columns": ["x"], "method": "rank_gauss"},
        state=state,
    )
    assert np.isnan(applied.frame["x"].iloc[0])


def test_scale_rank_gauss_averages_ranks_for_tied_values():
    table = table_from_frame(
        pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]}), {"x": "numeric"}
    )
    produced, state = step("scale", table, {"columns": ["x"], "method": "rank_gauss"})
    assert state["columns"]["x"]["sorted"] == [0.0, 0.0, 1.0, 1.0]
    np.testing.assert_allclose(
        produced.frame["x"],
        [-0.674489750, -0.674489750, 0.674489750, 0.674489750],
        atol=1e-9,
    )

    constant = table_from_frame(
        pd.DataFrame({"x": [5.0, 5.0, 5.0]}), {"x": "numeric"}
    )
    produced, _ = step("scale", constant, {"columns": ["x"], "method": "rank_gauss"})
    np.testing.assert_allclose(produced.frame["x"], [0.0, 0.0, 0.0], atol=1e-12)


def test_scale_rank_gauss_ignores_infinite_training_values():
    table = table_from_frame(
        pd.DataFrame({"x": [1.0, -np.inf, 2.0, np.inf]}), {"x": "numeric"}
    )
    produced, state = step("scale", table, {"columns": ["x"], "method": "rank_gauss"})
    # Infinity cannot be ranked: leaving it in the training order would push
    # every finite value down one rank and serialise `Infinity` into the state.
    assert state["columns"]["x"]["sorted"] == [1.0, 2.0]
    np.testing.assert_allclose(
        produced.frame["x"].iloc[[0, 2]],
        [-0.674489750, 0.674489750],
        atol=1e-9,
    )
    assert np.isnan(produced.frame["x"].iloc[[1, 3]]).all()

    applied, _ = step(
        "scale",
        table_from_frame(
            pd.DataFrame({"x": [np.inf, -np.inf, np.nan]}), {"x": "numeric"}
        ),
        {"columns": ["x"], "method": "rank_gauss"},
        state=state,
    )
    assert np.isnan(applied.frame["x"]).all()


def test_power_fit_error_becomes_invalid(monkeypatch: pytest.MonkeyPatch):
    from sklearn.preprocessing import PowerTransformer

    table = table_from_frame(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), {"x": "numeric"})

    def broken(self, values):
        raise ValueError("bad data")

    monkeypatch.setattr(PowerTransformer, "fit", broken)
    with pytest.raises(CommandError) as failure:
        rules.fit_step("scale", table, {"columns": ["x"], "method": "power"})
    assert "could not be fitted" in failure.value.message


def test_power_helpers_cover_zero_and_two_exponents():
    assert np.isfinite(rules._apply_power(np.array([1.0, -2.0]), "yeo-johnson", 0.0)).all()
    assert np.isfinite(rules._apply_power(np.array([1.0, -2.0]), "yeo-johnson", 2.0)).all()
    assert np.isfinite(rules._apply_power(np.array([1.0, 2.0]), "box-cox", 0.0)).all()
    constant = np.array([5.0, 5.0])
    assert rules._power_lambda(constant, "yeo-johnson") == 1.0
    assert rules._power_lambda(np.array([1.0]), "box-cox") == 1.0


def test_bin_numeric_quantile_uniform_and_edges():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, np.nan]})
    table = table_from_frame(frame, {"x": "numeric"})
    produced, state = step("bin_numeric", table, {"columns": ["x"], "bins": 2})
    assert produced.frame["x"].iloc[0] == 0.0
    assert produced.frame["x"].iloc[3] == 1.0
    assert np.isnan(produced.frame["x"].iloc[4])
    assert len(state["columns"]["x"]["edges"]) == 3
    uniform, _ = step(
        "bin_numeric", table, {"columns": ["x"], "method": "uniform", "bins": 2}
    )
    assert uniform.frame["x"].iloc[0] == 0.0
    empty = table_from_frame(pd.DataFrame({"x": [None, None]}), {"x": "numeric"})
    _, empty_state = step("bin_numeric", empty, {"columns": ["x"]})
    assert empty_state["columns"]["x"]["edges"] == [0.0, 1.0]
    constant = table_from_frame(pd.DataFrame({"x": [4.0, 4.0]}), {"x": "numeric"})
    _, constant_state = step("bin_numeric", constant, {"columns": ["x"]})
    assert constant_state["columns"]["x"]["edges"] == [4.0, 5.0]
    with pytest.raises(CommandError):
        rules.fit_step("bin_numeric", table, {"columns": ["x"], "method": "nope"})


def test_interaction_degree_squares_and_guards():
    table = advanced_table()
    produced, _ = step("interaction", table, {"columns": ["close", "volume"], "degree": 2})
    assert "close_x_volume" in produced.names
    assert "close_x_close" in produced.names
    assert produced.frame["close_x_volume"].iloc[0] == 1000.0
    no_squares, _ = step(
        "interaction",
        table,
        {"columns": ["close", "volume"], "degree": 2, "include_squares": False},
    )
    assert "close_x_close" not in no_squares.names
    three, _ = step(
        "interaction",
        table,
        {"columns": ["close", "volume"], "degree": 3, "include_squares": False},
    )
    assert "close_x_volume_x_volume" not in three.names
    with pytest.raises(CommandError):
        step("interaction", table, {"columns": ["close"], "degree": 1})
    with pytest.raises(CommandError):
        step("interaction", table, {"columns": ["symbol"], "degree": 2})
    with pytest.raises(CommandError):
        step(
            "interaction",
            table_with_column(table, "close_x_volume"),
            {"columns": ["close", "volume"], "degree": 2},
        )


# ---------------------------------------------------------------------------
# text features
# ---------------------------------------------------------------------------


def test_text_encode_tfidf_count_and_hash():
    table = advanced_table()
    tfidf, state = step(
        "text_encode", table, {"columns": ["text"], "method": "tfidf", "max_features": 3}
    )
    generated = [name for name in tfidf.names if name.startswith("text_tfidf_")]
    assert len(generated) == 3
    assert "text" not in tfidf.names
    assert state["columns"]["text"]["method"] == "tfidf"
    assert np.isfinite(tfidf.frame[generated].to_numpy()).all()
    norm = np.linalg.norm(tfidf.frame[generated].iloc[0].to_numpy())
    assert norm == pytest.approx(1.0)

    count, _ = step(
        "text_encode", table, {"columns": ["text"], "method": "count", "max_features": 2}
    )
    assert count.frame[[name for name in count.names if name.startswith("text_count_")]].sum().sum() > 0

    hashed, _ = step(
        "text_encode", table, {"columns": ["text"], "method": "hash", "n_features": 4}
    )
    assert len([name for name in hashed.names if name.startswith("text_hash_")]) == 4
    assert "text" not in hashed.names

    with pytest.raises(CommandError):
        rules.fit_step("text_encode", table, {"columns": ["text"], "method": "nope"})
    with pytest.raises(CommandError):
        rules.fit_step("text_encode", table, {"columns": ["absent"]})


def test_text_encode_empty_vocabulary_and_collision():
    blank = table_from_frame(
        pd.DataFrame({"text": ["", ""], "keep": [1.0, 2.0]}),
        {"text": "text", "keep": "numeric"},
    )
    produced, state = step("text_encode", blank, {"columns": ["text"], "method": "count"})
    assert "text" not in produced.names
    assert "keep" in produced.names
    assert state["columns"]["text"]["vocabulary"] == []
    only_text = table_from_frame(pd.DataFrame({"text": ["", ""]}), {"text": "text"})
    with pytest.raises(CommandError):
        step("text_encode", only_text, {"columns": ["text"], "method": "count"})
    collision = table_from_frame(
        pd.DataFrame({"text": ["a"], "text_count_0": [0.0]}),
        {"text": "text", "text_count_0": "numeric"},
    )
    with pytest.raises(CommandError):
        step("text_encode", collision, {"columns": ["text"], "method": "count"})


# ---------------------------------------------------------------------------
# feature selection
# ---------------------------------------------------------------------------


def test_select_variance_and_default_candidates_protect_label():
    table = advanced_table()
    produced, state = step(
        "select_variance", table, {"columns": ["close", "volume"], "threshold": 0.0}
    )
    assert state["keep"] == ["close", "volume"]
    assert state["dropped"] == []
    assert produced.names == table.names
    constant = table_with_column(table, "constant")
    dropped, dropped_state = step(
        "select_variance", constant, {"columns": ["close", "constant"], "threshold": 0.1}
    )
    assert dropped_state["dropped"] == ["constant"]
    assert "constant" not in dropped.names
    with pytest.raises(CommandError):
        rules.fit_step(
            "select_variance", constant, {"columns": ["constant"], "threshold": 0.1}
        )
    with pytest.raises(CommandError):
        rules.fit_step("select_variance", table, {"columns": ["symbol"]})
    default, default_state = step(
        "select_variance",
        table,
        {"threshold": 0.1},
        context=call(roles={"label": "label", "symbol": "id"}),
    )
    assert "label" not in default_state["keep"]
    assert "symbol" not in default_state["keep"]


def test_select_correlation_drops_the_later_duplicate():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    table = table_from_frame(frame, {"a": "numeric", "b": "numeric"})
    produced, state = step(
        "select_correlation", table, {"columns": ["a", "b"], "threshold": 0.99}
    )
    assert state["keep"] == ["a"]
    assert state["dropped"] == ["b"]
    assert "b" not in produced.names
    with pytest.raises(CommandError):
        rules.fit_step(
            "select_correlation", table, {"columns": ["a", "b"], "threshold": 0.0}
        )


def test_select_correlation_skips_pairs_with_too_few_rows():
    frame = pd.DataFrame({"a": [1.0, None], "b": [None, 1.0]})
    table = table_from_frame(frame, {"a": "numeric", "b": "numeric"})
    _, state = step(
        "select_correlation", table, {"columns": ["a", "b"], "threshold": 0.5}
    )
    assert state["keep"] == ["a", "b"]


def test_select_model_fit_failure_becomes_invalid(monkeypatch: pytest.MonkeyPatch):
    from sklearn.linear_model import LogisticRegression

    frame = pd.DataFrame(
        {"signal": [0.0, 1.0, 2.0, 3.0], "label": ["down", "down", "up", "up"]}
    )
    table = table_from_frame(frame, {"signal": "numeric", "label": "category"})

    def broken(self, matrix, answers):
        raise ValueError("cannot fit")

    monkeypatch.setattr(LogisticRegression, "fit", broken)
    with pytest.raises(CommandError) as failure:
        rules.fit_step("select_model", table, {"columns": ["signal"]})
    assert "could not fit" in failure.value.message


def test_apply_states_skip_columns_missing_from_a_split():
    table = advanced_table()
    encoded, encoded_state = step(
        "encode", table, {"columns": ["symbol"], "method": "onehot"}
    )
    with_generated = table_with_column(table, "symbol_A")
    with pytest.raises(CommandError):
        rules.apply_step(
            "encode", with_generated, {"columns": ["symbol"], "method": "onehot"},
            encoded_state,
        )
    other_state = rules.fit_step(
        "encode",
        table,
        {"columns": ["symbol"], "method": "frequency", "handle_unknown": "other"},
    )
    unseen = table_from_frame(pd.DataFrame({"symbol": ["Z"]}), {"symbol": "category"})
    other, _ = rules.apply_step(
        "encode", unseen, {"columns": ["symbol"], "method": "frequency"}, other_state,
        split="verify",
    )
    assert other.frame["symbol"].iloc[0] == other_state["columns"]["symbol"]["other_value"]

    imputed, imputed_state = step("model_impute", table, {"columns": ["close"]})
    without = table_from_frame(pd.DataFrame({"volume": [1.0]}), {"volume": "numeric"})
    applied, _ = rules.apply_step(
        "model_impute", without, {"columns": ["close"]}, imputed_state
    )
    assert applied.names == ["volume"]
    no_gaps, no_gap_state = step("model_impute", table, {"columns": ["volume"]})
    filled, _ = rules.apply_step(
        "model_impute", table, {"columns": ["volume"]}, no_gap_state
    )
    assert filled.frame["volume"].tolist() == table.frame["volume"].tolist()

    binned, binned_state = step("bin_numeric", table, {"columns": ["close"], "bins": 2})
    without_close = table_from_frame(pd.DataFrame({"volume": [1.0]}), {"volume": "numeric"})
    applied, _ = rules.apply_step(
        "bin_numeric", without_close, {"columns": ["close"]}, binned_state
    )
    assert applied.names == ["volume"]

    texts, text_state = step("text_encode", table, {"columns": ["text"], "method": "count"})
    applied, _ = rules.apply_step(
        "text_encode", without_close, {"columns": ["text"]}, text_state
    )
    assert applied.names == ["volume"]


def test_select_model_keeps_top_k_and_guards():
    frame = pd.DataFrame(
        {
            "signal": [0.0, 0.1, 0.2, 0.3, 10.0, 10.1, 10.2, 10.3],
            "noise": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            "label": ["down"] * 4 + ["up"] * 4,
        }
    )
    table = table_from_frame(
        frame, {"signal": "numeric", "noise": "numeric", "label": "category"}
    )
    produced, state = step(
        "select_model", table, {"columns": ["signal", "noise"], "top_k": 1}
    )
    assert state["keep"] == ["signal"]
    assert state["dropped"] == ["noise"]
    assert "noise" not in produced.names
    with pytest.raises(CommandError):
        rules.fit_step("select_model", table, {"columns": ["signal", "noise"]}, label="absent")
    missing = table_from_frame(
        frame.drop(columns=["label"]), {"signal": "numeric", "noise": "numeric"}
    )
    with pytest.raises(CommandError):
        rules.fit_step("select_model", missing, {"columns": ["signal", "noise"]})
    one_class = table_from_frame(
        pd.DataFrame({"signal": [1.0, 2.0], "label": ["up", "up"]}),
        {"signal": "numeric", "label": "category"},
    )
    with pytest.raises(CommandError):
        rules.fit_step("select_model", one_class, {"columns": ["signal"]})
    protected = table_from_frame(
        pd.DataFrame({"label": [1.0, 2.0], "signal": [1.0, 2.0]}),
        {"label": "numeric", "signal": "numeric"},
    )
    with pytest.raises(CommandError):
        rules.fit_step(
            "select_model",
            protected,
            {},
            label="label",
            roles={"label": "label", "signal": "id"},
        )


# ---------------------------------------------------------------------------
# sampling and weights
# ---------------------------------------------------------------------------


def test_balance_over_under_and_skip():
    table = advanced_table()
    over, _ = step("balance", table, {"method": "over"})
    counts = over.frame["label"].value_counts().to_dict()
    assert counts == {"up": 4, "down": 4}
    assert over.row_count == 8
    under, _ = step("balance", table, {"method": "under"})
    assert under.frame["label"].value_counts().nunique() == 1
    skipped, _ = step(
        "balance", table, {"method": "over"}, context=call(split="verify")
    )
    assert skipped.row_count == table.row_count
    with pytest.raises(CommandError):
        step("balance", table, {"method": "nope"})
    with pytest.raises(CommandError):
        rules.apply_step(
            "balance", table_without_label(table), {"method": "over"}, split="train", label=None
        )
    single = table_from_frame(
        pd.DataFrame({"x": [1.0, 2.0], "label": ["up", "up"]}),
        {"x": "numeric", "label": "category"},
    )
    with pytest.raises(CommandError):
        step("balance", single, {"method": "over"})


def test_balance_smote_generates_rows_and_guards():
    frame = pd.DataFrame(
        {
            "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6],
            "y": [0.0, 0.1, 0.2, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
            "label": ["minor"] * 3 + ["major"] * 7,
        }
    )
    table = table_from_frame(frame, {"x": "numeric", "y": "numeric", "label": "category"})
    produced, _ = step("balance", table, {"method": "smote", "k_neighbors": 3})
    counts = produced.frame["label"].value_counts().to_dict()
    assert counts["minor"] == 7
    assert produced.row_count == 14
    tiny = table_from_frame(
        pd.DataFrame({"x": [0.0], "label": ["minor"]}),
        {"x": "numeric", "label": "category"},
    )
    larger = pd.concat([tiny.frame, pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["major"] * 3})])
    combined = table_from_frame(larger, {"x": "numeric", "label": "category"})
    duplicated, _ = step("balance", combined, {"method": "smote"})
    assert duplicated.row_count == 6
    text_only = table_from_frame(
        pd.DataFrame({"text": ["a", "b", "c"], "label": ["minor", "minor", "major"]}),
        {"text": "text", "label": "category"},
    )
    with pytest.raises(CommandError):
        step("balance", text_only, {"method": "smote"})


def test_balance_over_and_under_on_imbalanced_data():
    frame = pd.DataFrame(
        {
            "x": [0.0, 0.1, 1.0, 1.1, 1.2, 1.3, 1.4],
            "label": ["minor"] * 2 + ["major"] * 5,
        }
    )
    table = table_from_frame(frame, {"x": "numeric", "label": "category"})
    over, _ = step("balance", table, {"method": "over"})
    assert over.frame["label"].value_counts().to_dict() == {"major": 5, "minor": 5}
    under, _ = step("balance", table, {"method": "under"})
    assert under.frame["label"].value_counts().to_dict() == {"major": 2, "minor": 2}


def test_sample_weight_balanced_inverse_and_apply_guards():
    table = advanced_table()
    weighted, state = step("sample_weight", table, {"method": "balanced"})
    assert "sample_weight" in weighted.names
    assert weighted.kinds["sample_weight"] == "numeric"
    assert set(weighted.frame["sample_weight"].unique()) == {1.0}
    inverse, inverse_state = step("sample_weight", table, {"method": "inverse"})
    assert inverse_state["method"] == "inverse"
    assert inverse.frame["sample_weight"].iloc[0] == 0.25
    with pytest.raises(CommandError):
        rules.fit_step("sample_weight", table, {"method": "nope"})
    with pytest.raises(CommandError):
        rules.fit_step("sample_weight", table_without_label(table), {})
    with pytest.raises(CommandError):
        rules.apply_sample_weight(
            table_with_column(table, "sample_weight"),
            {},
            state,
            call(),
        )
    with pytest.raises(CommandError):
        rules.apply_sample_weight(
            table_without_label(table),
            {},
            state,
            call(label=None),
        )


def table_without_label(table: Table) -> Table:
    frame = table.frame.drop(columns=["label"])
    return Table(list(frame.columns), {key: value for key, value in table.kinds.items() if key != "label"}, frame, [])


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------


def test_encode_frequency_hash_and_unknown_policies():
    table = advanced_table()
    frequency, state = step(
        "encode", table, {"columns": ["symbol"], "method": "frequency"}
    )
    value = frequency.frame["symbol"].iloc[0]
    assert value == pytest.approx(3 / 8)
    unseen = table_from_frame(
        pd.DataFrame({"symbol": ["Z", "A"]}), {"symbol": "category"}
    )
    unknown, _ = rules.apply_step(
        "encode", unseen, {"columns": ["symbol"], "method": "frequency"}, state,
        split="verify",
    )
    assert unknown.frame["symbol"].iloc[0] == -1.0
    ignored_state = rules.fit_step(
        "encode",
        table,
        {"columns": ["symbol"], "method": "frequency", "handle_unknown": "ignore"},
        label="label",
    )
    ignored, _ = rules.apply_step(
        "encode", unseen, {"columns": ["symbol"], "method": "frequency"}, ignored_state,
        split="verify",
    )
    assert ignored.frame["symbol"].iloc[0] == 0.0
    error_state = rules.fit_step(
        "encode",
        table,
        {"columns": ["symbol"], "method": "frequency", "handle_unknown": "error"},
        label="label",
    )
    with pytest.raises(CommandError):
        rules.apply_step(
            "encode", unseen, {"columns": ["symbol"], "method": "frequency"}, error_state,
            split="verify",
        )

    hashed, hash_state = step(
        "encode", table, {"columns": ["symbol"], "method": "hash", "hash_buckets": 8}
    )
    assert len([name for name in hashed.names if name.startswith("symbol_hash_")]) == 8
    assert "symbol" not in hashed.names
    assert hash_state["columns"]["symbol"]["buckets"] == 8


def test_encode_other_bucket_and_min_frequency():
    frame = pd.DataFrame(
        {
            "symbol": ["A", "A", "A", "B", "C", "D"],
            "label": ["up", "up", "up", "down", "down", "down"],
        }
    )
    table = table_from_frame(frame, {"symbol": "category", "label": "category"})
    produced, state = step(
        "encode",
        table,
        {
            "columns": ["symbol"],
            "method": "onehot",
            "handle_unknown": "other",
            "min_frequency": 2,
            "max_categories": 10,
        },
    )
    assert "symbol_A" in produced.names
    assert "symbol_other" in produced.names
    other = produced.frame["symbol_other"].tolist()
    assert other[:3] == [0.0, 0.0, 0.0]
    assert other[3:] == [1.0, 1.0, 1.0]
    unseen = table_from_frame(pd.DataFrame({"symbol": ["Z"]}), {"symbol": "category"})
    applied, _ = rules.apply_step(
        "encode", unseen, {"columns": ["symbol"], "method": "onehot"}, state, split="verify"
    )
    assert applied.frame["symbol_other"].iloc[0] == 1.0
    with pytest.raises(CommandError):
        step("encode", table, {"columns": ["symbol"], "handle_unknown": "nope"})
    with pytest.raises(CommandError):
        step("encode", table, {"columns": ["symbol"], "method": "nope"})
    with pytest.raises(CommandError):
        step(
            "encode", table, {"columns": ["symbol"], "strategies": {"label": "onehot"}}
        )


def test_encode_target_out_of_fold_and_full_mapping():
    frame = pd.DataFrame(
        {
            "seg": ["a", "b", "a", "b", "a", "b"] * 3,
            "label": ["up", "down", "up", "up", "down", "down"] * 3,
        }
    )
    table = table_from_frame(frame, {"seg": "category", "label": "category"})
    produced, state = step(
        "encode",
        table,
        {"columns": ["seg"], "method": "target", "smoothing": 0.0, "cv_folds": 3},
    )
    assert "row_folds" in state["columns"]["seg"]
    assert "fold_mapping" in state["columns"]["seg"]
    assert produced.frame["seg"].between(0.0, 1.0).all()
    full, _ = rules.apply_step(
        "encode", table, {"columns": ["seg"], "method": "target"}, state, split="verify"
    )
    assert full.frame["seg"].between(0.0, 1.0).all()
    no_cv, state = step(
        "encode",
        table,
        {"columns": ["seg"], "method": "target", "smoothing": 0.0, "cv_folds": 0},
    )
    assert "fold_mapping" not in state["columns"]["seg"]
    unseen = table_from_frame(pd.DataFrame({"seg": ["z"]}), {"seg": "category"})
    fallback, _ = rules.apply_step(
        "encode", unseen, {"columns": ["seg"], "method": "target"}, state, split="verify"
    )
    assert fallback.frame["seg"].iloc[0] == state["columns"]["seg"]["prior"]


def test_target_encoding_uses_the_prior_for_a_folded_rare_category():
    frame = pd.DataFrame(
        {
            "seg": ["a", "a", "b", "b", "rare"],
            "label": ["up", "up", "down", "down", "down"],
        }
    )
    table = table_from_frame(frame, {"seg": "category", "label": "category"})
    produced, state = step(
        "encode",
        table,
        {
            "columns": ["seg"],
            "method": "target",
            "handle_unknown": "other",
            "min_frequency": 2,
            "smoothing": 0.0,
            "cv_folds": 3,
        },
    )
    assert "rare" not in state["columns"]["seg"]["categories"]
    assert produced.frame["seg"].iloc[4] == state["columns"]["seg"]["prior"]


def test_encode_guards_and_parameter_edges():
    table = advanced_table()
    with pytest.raises(CommandError):
        rules.fit_step("encode", table, {"columns": []})
    with pytest.raises(CommandError):
        rules.fit_step(
            "encode",
            table_without_label(table),
            {"columns": ["symbol"], "method": "target"},
            label=None,
        )
    with pytest.raises(CommandError):
        rules.fit_step(
            "encode",
            table_without_label(table),
            {"columns": ["symbol"], "method": "target"},
            label="label",
        )
    error_state = rules.fit_step(
        "encode", table, {"columns": ["symbol"], "method": "target", "handle_unknown": "error"}
    )
    unseen = table_from_frame(pd.DataFrame({"symbol": ["Z"]}), {"symbol": "category"})
    with pytest.raises(CommandError):
        rules.apply_step(
            "encode", unseen, {"columns": ["symbol"], "method": "target"}, error_state,
            split="verify",
        )
    onehot, _ = step(
        "encode", table, {"columns": ["symbol"], "method": "onehot", "drop_first": True}
    )
    assert "symbol_A" not in onehot.names
    limited, limited_state = step(
        "encode", table, {"columns": ["symbol"], "method": "ordinal", "max_categories": 2}
    )
    assert len(limited_state["columns"]["symbol"]["categories"]) == 2
    assert limited.frame["symbol"].iloc[0] in (-1.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# dispatch-level cases
# ---------------------------------------------------------------------------


def test_step_call_protects_label_and_id():
    call_value = call(roles={"label": "label", "symbol": "id"})
    assert call_value.protected("label")
    assert call_value.protected("symbol")
    assert not call_value.protected("close")


def test_apply_step_without_state_fits_on_the_spot():
    table = advanced_table()
    produced, meta = rules.apply_step(
        "fill_missing",
        table,
        {"columns": ["close"], "method": "median"},
        split="train",
        label="label",
        roles={},
        seed=0,
    )
    assert produced.frame["close"].iloc[2] == 14.0


def test_catalog_lists_every_extended_step():
    from fakedream.preprocess.catalog import step_catalog

    catalog = step_catalog()
    names = {entry["name"] for entry in catalog["steps"]}
    assert {
        "missing_indicator",
        "model_impute",
        "bin_numeric",
        "interaction",
        "text_encode",
        "select_variance",
        "select_correlation",
        "select_model",
        "balance",
        "sample_weight",
    } <= names
    assert {recipe["name"] for recipe in catalog["recipes"]} >= {
        "clean",
        "numeric",
        "category",
        "timeseries",
        "missing",
        "selection",
        "balance",
    }
