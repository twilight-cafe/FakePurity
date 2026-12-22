"""Unit tests for the data layer: kinds, tables, splits, columns, windows, hand-off."""

from __future__ import annotations

import datetime as dt
import sqlite3
import time
from pathlib import Path

import pandas as pd
import pytest

from fakedream.data.columns import (
    ROLE_FEATURE,
    ROLE_ID,
    ROLE_IGNORED,
    ROLE_LABEL,
    ColumnSpec,
    assign_columns,
    by_name,
    feature_names,
    from_json,
    label_name,
    to_json,
    with_base_names,
)
from fakedream.data.handoff import (
    handoff_columns,
    read_all,
    read_meta,
    read_split,
    source_job,
    table_names,
    write_handoff,
    write_staged,
)
from fakedream.data.kinds import (
    coerce_value,
    describe_kinds,
    infer_kind,
    is_boolean_word,
    is_numeric_kind,
    label_text,
    parse_datetime,
    parse_number,
)
from fakedream.data.split import (
    REQUIRED_SPLITS,
    SPLITS,
    resolve_split_names,
    resolve_split_step,
    split_table,
)
from fakedream.data.table import (
    Table,
    cell_text,
    count_rows,
    read_csv_table,
    read_sqlite_table,
    read_table,
    sqlite_table_names,
    write_csv,
    write_sqlite,
)
from fakedream.data.window import (
    apply_window,
    relabel,
    slice_prefix,
    warmup_from_tail,
    window_feature_names,
)
from fakedream.errors import CommandError, ErrorCode


def test_kind_parsing():
    assert parse_number("1.5") == 1.5
    assert parse_number(2) == 2.0
    assert parse_number("") is None
    assert parse_number("nan") is None
    assert parse_number(True) is None
    assert parse_number(float("nan")) is None
    assert parse_number(None) is None
    assert parse_number(object()) is None
    assert parse_number("abc") is None

    assert parse_datetime("2024-01-02") == dt.datetime(2024, 1, 2)
    assert parse_datetime("2024/01/02") == dt.datetime(2024, 1, 2)
    assert parse_datetime("2024-01-02 03:04:05") == dt.datetime(2024, 1, 2, 3, 4, 5)
    assert parse_datetime("2024-01-02T03:04:05") == dt.datetime(2024, 1, 2, 3, 4, 5)
    assert parse_datetime("2024-01-02 03:04") == dt.datetime(2024, 1, 2, 3, 4)
    assert parse_datetime("2024-01") == dt.datetime(2024, 1, 1)
    assert parse_datetime(dt.date(2024, 1, 2)) == dt.datetime(2024, 1, 2)
    assert parse_datetime(dt.datetime(2024, 1, 2)) == dt.datetime(2024, 1, 2)
    assert parse_datetime("") is None
    assert parse_datetime("nope") is None
    assert parse_datetime(5) is None
    assert is_boolean_word("YES") is True
    assert is_boolean_word("n") is False
    assert is_boolean_word(True) is True
    assert is_boolean_word("maybe") is None
    assert is_boolean_word(1) is None


@pytest.mark.parametrize(
    "values,expected",
    [
        (["true", "false"], "boolean"),
        (["2024-01-01", "2024-01-02"], "datetime"),
        (["1", "2.5"], "numeric"),
        (["a", "a", "b", "b"], "category"),
        ([f"v{index}" for index in range(60)], "text"),
        ([None, ""], "text"),
        (["1", "x"], "text"),
    ],
)
def test_infer_kind(values, expected):
    assert infer_kind(values) == expected
    assert infer_kind(values, "text") == "text"
    with pytest.raises(CommandError):
        infer_kind(values, "nope")


def test_kind_helpers():
    assert label_text(None) == ""
    assert label_text(True) == "true"
    assert label_text(1.0) == "1"
    assert label_text(1.5) == "1.5"
    assert label_text("up") == "up"
    assert coerce_value("1", "numeric") == 1.0
    assert coerce_value("yes", "boolean") is True
    assert coerce_value("1", "boolean") is True
    assert coerce_value("2024-01-02", "datetime") == dt.datetime(2024, 1, 2)
    assert coerce_value(" x ", "text") == " x "
    assert coerce_value(None, "numeric") is None
    assert coerce_value("", "text") is None
    with pytest.raises(ValueError):
        coerce_value("x", "numeric")
    with pytest.raises(ValueError):
        coerce_value("x", "boolean")
    with pytest.raises(ValueError):
        coerce_value("x", "datetime")
    assert is_numeric_kind("numeric") is True
    assert describe_kinds(["numeric", "numeric", "category"]) == "category, numeric"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_csv_variants(tmp_path: Path):
    path = _write(tmp_path / "a.csv", "a,b,c\n1,2,x\n3,,y\n")
    table = read_csv_table(path)
    assert table.names == ["a", "b", "c"]
    assert table.row_count == 2
    assert table.kinds["a"] == "numeric"
    assert table.kinds["b"] == "numeric"
    assert table.kinds["c"] in ("category", "text")

    tab = _write(tmp_path / "a.tsv", "a\tb\n1\t2\n")
    assert read_csv_table(tab).names == ["a", "b"]
    assert read_csv_table(tab, delimiter=";").names == ["a\tb"]

    nulls = _write(tmp_path / "n.csv", "a,b\n1,NA\n2,\n")
    with_null = read_csv_table(nulls, null_token="NA")
    assert with_null.raw[0][1] is None
    assert with_null.raw[1][1] == ""

    limited = read_csv_table(nulls, max_rows=1)
    assert limited.row_count == 1

    forced = read_csv_table(path, kind="text")
    assert set(forced.kinds.values()) == {"text"}

    duplicated = _write(tmp_path / "d.csv", ",a,a\n1,2,3\n")
    assert read_csv_table(duplicated).names == ["column_1", "a", "a_1"]

    # A suffix that the header itself already uses must not be reused: two
    # columns called ``a_1`` used to collapse into one and double the row count.
    collided = _write(tmp_path / "c.csv", "a,a,a_1\n1,2,3\n4,5,6\n")
    table = read_csv_table(collided)
    assert table.names == ["a", "a_1", "a_1_1"]
    assert table.row_count == 2
    assert table.column_values("a") == [1.0, 4.0]
    assert table.column_values("a_1") == [2.0, 5.0]
    assert table.column_values("a_1_1") == [3.0, 6.0]

    shuffled = _write(tmp_path / "s2.csv", "a,a_1,a,a_2,a\n1,2,3,4,5\n")
    shuffled_table = read_csv_table(shuffled)
    assert shuffled_table.names == ["a", "a_1", "a_2", "a_2_1", "a_3"]

    short = _write(tmp_path / "s.csv", "a,b\n1\n")
    assert read_csv_table(short).raw[0][1] == ""

    empty = _write(tmp_path / "e.csv", "")
    with pytest.raises(CommandError):
        read_csv_table(empty)

    malformed = _write(tmp_path / "m.csv", "a,b\n1,2,3\n")
    with pytest.raises(CommandError):
        read_csv_table(malformed)

    with pytest.raises(CommandError):
        read_csv_table(tmp_path / "absent.csv")
    with pytest.raises(CommandError):
        read_csv_table(path, delimiter=";;")


def test_a_very_wide_duplicate_header_is_deduplicated_quickly(tmp_path: Path):
    # Each duplicate used to restart its suffix search at 1 and walk every name
    # the earlier duplicates had taken: 10k columns cost 19 seconds while one
    # upload may carry far more.  Linear work keeps this well under a second.
    start = time.perf_counter()
    wide = _write(tmp_path / "wide.csv", ",".join(["a"] * 10_000))
    table = read_csv_table(wide)
    elapsed = time.perf_counter() - start
    assert table.names[0] == "a"
    assert table.names[-1] == "a_9999"
    assert len(set(table.names)) == 10_000
    assert elapsed < 2.0


def test_blank_lines_are_not_rows(tmp_path: Path):
    path = _write(tmp_path / "blank.csv", "a,b\n1,2\n\n3,4\n\n")
    table = read_csv_table(path)
    assert table.names == ["a", "b"]
    # The blank lines used to become all-null rows, so a trailing newline in an
    # exported file silently added a row that was never in it.
    assert table.row_count == 2
    assert table.raw == [["1", "2"], ["3", "4"]]

    leading = _write(tmp_path / "leading.csv", "\n\na,b\n1,2\n")
    assert read_csv_table(leading).names == ["a", "b"]

    only_blank = _write(tmp_path / "only.csv", "\n\n\n")
    with pytest.raises(CommandError) as error:
        read_csv_table(only_blank)
    assert error.value.code is ErrorCode.kPreprocessFailed
    assert "no header row" in (error.value.detail or "")


def test_reserved_delimiters_are_rejected(tmp_path: Path):
    path = _write(tmp_path / "d.csv", "a,b\n1,2\n")
    for delimiter in ('"', "\n", "\r", "\x00"):
        with pytest.raises(CommandError) as error:
            read_csv_table(path, delimiter=delimiter)
        assert "cannot be used" in error.value.message
        assert error.value.code is ErrorCode.kInvalidArgument


def test_non_utf8_dataset_is_a_preprocess_failure(tmp_path: Path):
    path = tmp_path / "binary.csv"
    path.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(CommandError) as error:
        read_csv_table(path)
    # A client-supplied file that is not UTF-8 is not an internal error.
    assert error.value.code is ErrorCode.kPreprocessFailed
    assert "not UTF-8" in error.value.message


def test_a_value_after_the_kind_sample_is_a_preprocess_failure(tmp_path: Path):
    # Kind inference samples the first 200 present values.  A mistyped value past
    # that boundary must still be a readable 422, not a raw ValueError (500).
    rows = "\n".join(str(index) for index in range(200))
    path = _write(tmp_path / "late.csv", "a\n" + rows + "\noops\n")
    with pytest.raises(CommandError) as error:
        read_csv_table(path)
    assert error.value.code is ErrorCode.kPreprocessFailed
    assert "column 'a'" in error.value.message
    assert "not numeric" in error.value.message


def test_an_oversized_csv_field_is_reported(tmp_path: Path):
    path = _write(tmp_path / "wide.csv", 'a\n"' + "x" * 200_000 + '"\n')
    with pytest.raises(CommandError) as error:
        read_csv_table(path)
    assert error.value.code is ErrorCode.kPreprocessFailed
    assert "field limit" in (error.value.detail or "")


def test_a_read_error_is_reported_as_an_io_error(tmp_path: Path, monkeypatch):
    path = _write(tmp_path / "ok.csv", "a\n1\n")

    def boom(self, *args, **kwargs):
        raise OSError("the disk went away")

    monkeypatch.setattr(Path, "read_text", boom)
    with pytest.raises(CommandError) as error:
        read_csv_table(path)
    assert error.value.code is ErrorCode.kIoError


def test_sqlite_reading(tmp_path: Path):
    path = tmp_path / "data.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE prices (a REAL, b TEXT)")
    connection.executemany("INSERT INTO prices VALUES (?, ?)", [(1.5, "x"), (2.5, None)])
    connection.execute("CREATE TABLE other (c INTEGER)")
    connection.execute("INSERT INTO other VALUES (1)")
    connection.commit()
    connection.close()

    assert sqlite_table_names(path) == ["other", "prices"]
    with pytest.raises(CommandError):
        read_sqlite_table(path)
    table = read_sqlite_table(path, table="prices")
    assert table.row_count == 2
    assert table.kinds["a"] == "numeric"
    assert table.raw[1][1] is None
    with pytest.raises(CommandError):
        read_sqlite_table(path, table="absent")

    assert read_table(path, source_table="prices").row_count == 2
    csv_path = _write(tmp_path / "x.csv", "a\n1\n")
    with pytest.raises(CommandError):
        read_table(csv_path, source_table="prices")

    empty_db = tmp_path / "empty.sqlite"
    sqlite3.connect(empty_db).close()
    with pytest.raises(CommandError):
        read_sqlite_table(empty_db)


def test_table_helpers(tmp_path: Path):
    path = _write(tmp_path / "a.csv", "date,label,value\n2024-01-01,up,1\n2024-01-02,down,2\n")
    table = read_table(path)
    assert table.column_values("value")[0] == 1.0
    assert table.fingerprint()
    assert cell_text(1.0) == "1"
    assert cell_text(None) is None
    assert cell_text(pd.Timestamp("2024-01-01")) == "2024-01-01"
    assert cell_text(pd.Timestamp("2024-01-01 03:04:05")) == "2024-01-01 03:04:05"
    assert cell_text(True) == "True"

    out = tmp_path / "out.csv"
    write_csv(out, ["a", "b"], [[1, None], ["x", "y"]])
    assert out.read_text(encoding="utf-8").splitlines()[0] == "a,b"
    assert count_rows(out) == 2

    frame = pd.DataFrame({"a": [1.0], "b": ["x"]})
    rebuilt = table.with_frame(frame, {"a": "numeric", "b": "text"})
    assert rebuilt.names == ["a", "b"]


def test_sqlite_round_trip(tmp_path: Path):
    path = _write(tmp_path / "a.csv", "a,b\n1,x\n2,y\n")
    table = read_table(path)
    target = tmp_path / "round.sqlite"
    write_sqlite(target, {"train": table}, {"window": 1, "label": "b"})
    meta = read_meta(target)
    assert meta["window"] == 1
    back = read_split(target, "train")
    assert back.row_count == 2
    assert back.names == ["a", "b"]
    assert table_names(target) == ["train"]
    with pytest.raises(CommandError):
        read_split(target, "verify")
    with pytest.raises(CommandError):
        read_split(tmp_path / "absent.sqlite", "train")
    assert table_names(tmp_path / "absent.sqlite") == []
    assert read_meta(tmp_path / "absent.sqlite") == {}


def test_handoff_module(tmp_path: Path):
    path = _write(tmp_path / "a.csv", "a,b\n1,x\n2,y\n")
    table = read_table(path)
    handoff = tmp_path / "handoff.sqlite"
    write_staged(handoff, {"train": table}, {"split": {}})
    assert table_names(handoff) == ["train"]
    staged = read_split(handoff, "train")
    assert staged.names == ["a", "b"]

    write_handoff(
        handoff,
        {"train": table, "verify": table, "test": table},
        {"columns": [{"name": "a", "role": "feature"}], "source_job": "job"},
    )
    assert handoff_columns(handoff)[0]["name"] == "a"
    assert source_job(handoff) == "job"
    assert set(read_all(handoff)) == {"train", "verify", "test"}
    assert set(read_all(handoff, ("train",))) == {"train"}
    assert source_job(tmp_path / "absent.sqlite") == ""
    assert handoff_columns(tmp_path / "absent.sqlite") is None


def _table() -> Table:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
            "value": [1.0, 2.0, 3.0, 4.0],
            "label": ["up", "down", "up", "down"],
        }
    )
    return Table(["date", "value", "label"], {"date": "datetime", "value": "numeric", "label": "category"}, frame, [])


def test_columns_mapping():
    table = _table()
    columns = assign_columns(
        table.names, table.kinds, label="label", ids=["date"], ignored=[]
    )
    assert [column.role for column in columns] == [ROLE_ID, ROLE_FEATURE, ROLE_LABEL]
    assert feature_names(columns) == ["value"]
    assert label_name(columns) == "label"
    assert by_name(columns)["value"].name == "value"
    document = to_json(columns)
    assert from_json(document)[1].name == "value"
    assert ColumnSpec.from_json(document[0]).role == ROLE_ID

    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, ids=["absent"])
    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, ignored=["absent"])
    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, label="absent")
    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, label="label", ids=["label"])
    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, label="label", ignored=["label"])
    with pytest.raises(CommandError):
        assign_columns(table.names, table.kinds, ids=["date"], ignored=["date"])

    expanded = with_base_names(columns, 2)
    assert len(expanded) == 4
    assert expanded[1].name == "value_w0" and expanded[2].base_name == "value"
    assert with_base_names(columns, 1) == columns


def test_split_by_column():
    table = _table()
    frame = table.frame.copy()
    frame["part"] = ["a", "b", "c", "a"]
    table = Table(list(frame.columns), {**table.kinds, "part": "category"}, frame, [])
    result = split_table(
        table,
        {"by": "column", "column": "part", "assign": {"a": "train", "b": "verify", "c": "test"}},
    )
    assert result.counts == {"train": 2, "verify": 1, "test": 1}
    assert "part" not in result.tables["train"].names
    assert result.dropped_column == "part"

    with pytest.raises(CommandError):
        split_table(table, {"by": "column", "column": "absent", "assign": {"a": "train"}})
    with pytest.raises(CommandError):
        split_table(table, {"by": "column", "column": "part", "assign": {}})
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "column", "column": "part", "assign": {"a": "train", "b": "verify", "c": "nope"}},
        )
    with pytest.raises(CommandError):
        split_table(
            table, {"by": "column", "column": "part", "assign": {"a": "train", "b": "verify"}}
        )
    dropped = split_table(
        table,
        {
            "by": "column",
            "column": "part",
            "assign": {"a": "train", "b": "verify", "c": "test"},
            "drop_unknown": True,
        },
    )
    assert dropped.counts["train"] == 2
    with pytest.raises(CommandError):
        split_table(table, "nope")
    with pytest.raises(CommandError):
        split_table(table, {"by": "nope"})


def test_split_by_random():
    table = _table()
    result = split_table(table, {"by": "random", "train": 0.5, "verify": 0.25, "test": 0.25, "seed": 1})
    assert sum(result.counts.values()) == 4
    assert all(count >= 1 for count in result.counts.values())
    again = split_table(table, {"by": "random", "train": 0.5, "verify": 0.25, "test": 0.25, "seed": 1})
    assert result.counts == again.counts
    absolute = split_table(
        table, {"by": "random", "train": 2, "verify": 1, "test": 1, "seed": 3}
    )
    assert absolute.counts == {"train": 2, "verify": 1, "test": 1}

    two = split_table(table, {"by": "random", "train": 0.75, "verify": 0.25})
    assert set(two.counts) == {"train", "verify"}
    with pytest.raises(CommandError):
        split_table(
            table,
            {"by": "random", "train": 0.5, "verify": 0.5},
            include_test=True,
        )
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": -1, "verify": 1, "test": 1})
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": "x", "verify": 1, "test": 1})
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": 0, "verify": 0, "test": 0})
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": 0.5, "verify": 0.5, "test": 0.5, "seed": -1})
    for mixed in (
        {"train": 0.5, "verify": 0.5, "test": 0.5},
        {"train": 1.5, "verify": 1.5, "test": 1.5},
    ):
        with pytest.raises(CommandError) as caught:
            split_table(table, {"by": "random", **mixed})
        assert "mix ratios and row counts" in caught.value.message
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": 10, "verify": 10, "test": 10})
    with pytest.raises(CommandError):
        split_table(table, {"by": "random", "train": 4, "verify": 0, "test": 0})
    # JSON accepts NaN/Infinity and Python integers are unbounded; none of them
    # is a share or a seed the worker can turn into a numpy random state.
    for bad in (float("nan"), float("inf"), 10**400):
        with pytest.raises(CommandError) as caught:
            split_table(
                table, {"by": "random", "train": bad, "verify": 0.25, "test": 0.25}
            )
        assert "finite number" in caught.value.message
    with pytest.raises(CommandError) as caught:
        split_table(
            table,
            {"by": "random", "train": 0.75, "verify": 0.25, "seed": 2**32},
        )
    assert "32 bits" in caught.value.message
    with pytest.raises(CommandError):
        split_table(
            table, {"by": "random", "train": 0.75, "verify": 0.25}, default_seed=2**32
        )
    tiny = Table(["a"], {"a": "numeric"}, pd.DataFrame({"a": [1.0]}), [["1"]])
    with pytest.raises(CommandError):
        split_table(tiny, {"by": "random", "train": 0.5, "verify": 0.25, "test": 0.25})


def test_split_flow_names_and_parameters():
    table = _table()
    random_spec = {"by": "random", "train": 0.75, "verify": 0.25}
    assert resolve_split_names("nope") == REQUIRED_SPLITS
    assert resolve_split_names(random_spec) == REQUIRED_SPLITS
    assert resolve_split_names(random_spec, True) == SPLITS
    assert resolve_split_names(random_spec, False) == REQUIRED_SPLITS
    assert resolve_split_names({"by": "column", "assign": {"a": "test"}}) == SPLITS
    assert resolve_split_names({"by": "column", "assign": []}) == REQUIRED_SPLITS
    assert resolve_split_names({"by": "random", "test": True}) == REQUIRED_SPLITS
    assert resolve_split_names({"by": "random", "test": 0}) == REQUIRED_SPLITS
    assert resolve_split_names({"by": "random", "test": 0.2}) == SPLITS

    with pytest.raises(CommandError):
        resolve_split_step("nope")
    with pytest.raises(CommandError):
        resolve_split_step({})
    with pytest.raises(CommandError):
        resolve_split_step({"split": "nope"})
    spec, flag = resolve_split_step({"split": random_spec, "test": False})
    assert spec == random_spec and flag is False
    spec, flag = resolve_split_step({"split": random_spec, "include_test": True})
    assert flag is True
    spec, flag = resolve_split_step({"split": random_spec, "test": 0.2})
    assert flag is None
    spec, flag = resolve_split_step({"by": "random", "train": 0.5, "verify": 0.5})
    assert spec == {"by": "random", "train": 0.5, "verify": 0.5}
    assert flag is None
    spec, flag = resolve_split_step(
        {"by": "random", "train": 0.5, "verify": 0.5, "test": True}
    )
    assert "test" not in spec and flag is True
    spec, flag = resolve_split_step(
        {"by": "random", "train": 0.5, "verify": 0.3, "test": 0.2}
    )
    assert spec["test"] == 0.2 and flag is None
    spec, flag = resolve_split_step(
        {"by": "random", "train": 0.5, "verify": 0.3, "include_test": True}
    )
    assert spec["by"] == "random" and flag is True

    with pytest.raises(CommandError):
        split_table(table, random_spec, names=("train",))
    with pytest.raises(CommandError):
        split_table(table, random_spec, names=("train", "verify", "nope"))
    with pytest.raises(CommandError):
        split_table(table, random_spec, names=("train", "verify", "verify"))
    with pytest.raises(CommandError):
        split_table(table, random_spec, names=("train", "test"))
    part_table = Table(
        ["part", "value"],
        {"part": "category", "value": "numeric"},
        pd.DataFrame({"part": ["a", "b", "c", "c"], "value": [1.0, 2.0, 3.0, 4.0]}),
        [],
    )
    with pytest.raises(CommandError):
        split_table(
            part_table,
            {
                "by": "column",
                "column": "part",
                "assign": {"a": "train", "b": "verify", "c": "test"},
            },
            names=("train", "verify"),
        )


def test_concurrent_handoff_writes_do_not_share_a_temporary_file(tmp_path: Path):
    import threading

    from fakedream.data.table import read_sqlite_meta, write_sqlite

    table = Table(["a"], {"a": "numeric"}, pd.DataFrame({"a": [1.0, 2.0]}), [["1"], ["2"]])
    target = tmp_path / "handoff.sqlite"
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def worker(index: int) -> None:
        barrier.wait()
        try:
            write_sqlite(target, {"train": table}, {"writer": index})
        except BaseException as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert read_sqlite_meta(target)["writer"] in (0, 1, 2, 3)
    assert not list(tmp_path.glob(".tmp-*"))


def test_window_helpers():
    table = _table()
    assert window_feature_names(["value"], 1) == ["value"]
    assert window_feature_names(["value"], 2, label="label", label_history=True) == [
        "value_w0",
        "value_w1",
        "label_w0",
    ]
    plain = apply_window(table, features=["value"], label="label", window=1)
    assert plain.table.row_count == 4

    windowed = apply_window(table, features=["value"], label="label", window=2, label_history=True)
    assert windowed.table.row_count == 3
    assert windowed.row_offset == 1
    assert "value_w0" in windowed.table.names
    assert "label_w0" in windowed.table.names
    assert windowed.features == ["value_w0", "value_w1", "label_w0"]

    prefix = warmup_from_tail(table, 1)
    assert prefix is not None and prefix.row_count == 1
    assert warmup_from_tail(table, 0) is None
    padded = apply_window(
        table, features=["value"], label="label", window=2, prefix=prefix, label_history=True
    )
    assert padded.table.row_count == 4
    assert padded.prefix_rows == 1

    relabelled = relabel(table, "label", ["up"])
    assert relabelled.frame["label"].iloc[0] == "up"
    assert relabel(table, None, ["up"]) is table
    sliced = slice_prefix(table, 2)
    assert sliced.row_count == 2
    assert slice_prefix(table, 0).row_count == 0
