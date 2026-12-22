"""Handwritten value tables for the kind vocabulary.

Every row is a concrete value the host must classify the same way; the
assertions use an independent reference (``strptime``, ``float`` or the
documented rule) instead of the implementation under test.
"""

from __future__ import annotations

import datetime as dt

import pytest

from fakedream.data.kinds import (
    KINDS,
    ROLES,
    coerce_value,
    describe_kinds,
    infer_kind,
    is_boolean_word,
    is_numeric_kind,
    label_text,
    parse_datetime,
    parse_number,
)

NUMERIC_TEXT = [
    "0", "1", "-1", "+1", "42", "-42", "3.5", "-3.5", "0.0", "0.5",
    "1e3", "1E3", "-1e-3", "2.5e+4", "2.5E-4", "1000000", "9999999",
    "Infinity", "-Infinity", "1_000", "٣",
    "123456.789", "-123456.789", "0.0001", "10.01", "-0.01", "+0.25",
    "  7  ", "  8.25 ", "\t9.5\t", "\n10\n", "  -11.5  ", "  +12.5 ",
    "1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0", "8.0", "9.0",
    "10.0", "11.0", "12.0", "13.0", "14.0", "15.0", "16.0", "17.0",
    "18.0", "19.0", "20.0", "21.0", "22.0", "23.0", "24.0", "25.0",
    "26.0", "27.0", "28.0", "29.0", "30.0", "31.0", "32.0", "33.0",
    "34.0", "35.0", "36.0", "37.0", "38.0", "39.0", "40.0", "41.0",
    "42.0", "43.0", "44.0", "45.0", "46.0", "47.0", "48.0", "49.0",
    "50.0", "51.0", "52.0", "53.0", "54.0", "55.0", "56.0", "57.0",
    "58.0", "59.0", "60.0", "61.0", "62.0", "63.0", "64.0", "65.0",
    "66.0", "67.0", "68.0", "69.0", "70.0", "71.0", "72.0", "73.0",
    "74.0", "75.0", "76.0", "77.0", "78.0", "79.0", "80.0", "81.0",
    "82.0", "83.0", "84.0", "85.0", "86.0", "87.0", "88.0", "89.0",
    "90.0", "91.0", "92.0", "93.0", "94.0", "95.0", "96.0", "97.0",
    "98.0", "99.0", "100.0", "101.5", "102.5", "103.5", "104.5",
    "105.5", "106.5", "107.5", "108.5", "109.5", "110.5", "111.5",
    "112.5", "113.5", "114.5", "115.5", "116.5", "117.5", "118.5",
    "119.5", "120.5", "121.5", "122.5", "123.5", "124.5", "125.5",
    "126.5", "127.5", "128.5", "129.5", "130.5", "131.5", "132.5",
    "133.5", "134.5", "135.5", "136.5", "137.5", "138.5", "139.5",
    "140.5", "141.5", "142.5", "143.5", "144.5", "145.5", "146.5",
    "147.5", "148.5", "149.5", "150.5", "151.5", "152.5", "153.5",
    "154.5", "155.5", "156.5", "157.5", "158.5", "159.5", "160.5",
    "161.5", "162.5", "163.5", "164.5", "165.5", "166.5", "167.5",
    "168.5", "169.5", "170.5", "171.5", "172.5", "173.5", "174.5",
    "175.5", "176.5", "177.5", "178.5", "179.5", "180.5", "181.5",
    "182.5", "183.5", "184.5", "185.5", "186.5", "187.5", "188.5",
    "189.5", "190.5", "191.5", "192.5", "193.5", "194.5", "195.5",
    "196.5", "197.5", "198.5", "199.5", "200.5",
]

NON_NUMERIC_TEXT = [
    "", " ", "\t", "nan", "NaN", "NAN", "inf", "INF", "-inf", "+inf",
    "1,5", "1 2", "0x10", "--1",
    "++1", "+-1", "-+1", "1e", "e1", "1.2.3", ".", "+", "-", "abc",
    "one", "two", "three", " true", "false ", "null", "None", "N/A",
    "n/a", "?", "12x", "x12", "1 000", "1.000,5", "12,34", "四",
    "½", "²", "①", "€5", "$5", "5%", "5 kg", "5kg", "kg5", "5/6",
    "5-6", "5+6", "5*6", "5^6", "5e5e5", "1e+", "1e-", "e+1", "e-1",
]

BOOLEAN_WORDS = [
    ("true", True), ("True", True), ("TRUE", True), ("  true ", True),
    ("TrUe", True), ("yes", True), ("Yes", True), ("YES", True),
    (" y ", True), ("Y", True), ("t", True), ("T", True),
    ("false", False), ("False", False), ("FALSE", False), (" false ", False),
    ("FaLsE", False), ("no", False), ("No", False), ("NO", False),
    (" n ", False), ("N", False), ("f", False), ("F", False),
    ("1", None), ("0", None), ("on", None), ("off", None), ("maybe", None),
    ("", None), (" ", None), ("truthy", None), ("falsy", None),
    (True, True), (False, False), (1, None), (0, None), (None, None),
    (1.0, None), (0.0, None), ("yes ", True), (" no", False),
]

DATETIME_ROWS = [
    ("2024-01-01", dt.datetime(2024, 1, 1)),
    ("2024-01-02", dt.datetime(2024, 1, 2)),
    ("2024-01-15", dt.datetime(2024, 1, 15)),
    ("2024-01-31", dt.datetime(2024, 1, 31)),
    ("2024-02-01", dt.datetime(2024, 2, 1)),
    ("2024-02-29", dt.datetime(2024, 2, 29)),
    ("2024-03-01", dt.datetime(2024, 3, 1)),
    ("2024-04-30", dt.datetime(2024, 4, 30)),
    ("2024-05-31", dt.datetime(2024, 5, 31)),
    ("2024-06-15", dt.datetime(2024, 6, 15)),
    ("2024-07-04", dt.datetime(2024, 7, 4)),
    ("2024-08-08", dt.datetime(2024, 8, 8)),
    ("2024-09-09", dt.datetime(2024, 9, 9)),
    ("2024-10-10", dt.datetime(2024, 10, 10)),
    ("2024-11-11", dt.datetime(2024, 11, 11)),
    ("2024-12-12", dt.datetime(2024, 12, 12)),
    ("2024-12-31", dt.datetime(2024, 12, 31)),
    ("2023-01-01", dt.datetime(2023, 1, 1)),
    ("2022-06-30", dt.datetime(2022, 6, 30)),
    ("2021-12-25", dt.datetime(2021, 12, 25)),
    ("2020-02-29", dt.datetime(2020, 2, 29)),
    ("1999-12-31", dt.datetime(1999, 12, 31)),
    ("2000-01-01", dt.datetime(2000, 1, 1)),
    ("2010-05-06", dt.datetime(2010, 5, 6)),
    ("2025-03-04", dt.datetime(2025, 3, 4)),
    ("2024/01/01", dt.datetime(2024, 1, 1)),
    ("2024/02/29", dt.datetime(2024, 2, 29)),
    ("2024/06/15", dt.datetime(2024, 6, 15)),
    ("2024/12/31", dt.datetime(2024, 12, 31)),
    ("2023/07/04", dt.datetime(2023, 7, 4)),
    ("2022/11/11", dt.datetime(2022, 11, 11)),
    ("2021/01/31", dt.datetime(2021, 1, 31)),
    ("2020/12/01", dt.datetime(2020, 12, 1)),
    ("2024-01-01 00:00:00", dt.datetime(2024, 1, 1, 0, 0, 0)),
    ("2024-01-01 12:00:00", dt.datetime(2024, 1, 1, 12, 0, 0)),
    ("2024-01-01 23:59:59", dt.datetime(2024, 1, 1, 23, 59, 59)),
    ("2024-02-29 06:30:45", dt.datetime(2024, 2, 29, 6, 30, 45)),
    ("2024-12-31 18:15:30", dt.datetime(2024, 12, 31, 18, 15, 30)),
    ("2024-06-01T00:00:00", dt.datetime(2024, 6, 1, 0, 0, 0)),
    ("2024-06-01T12:34:56", dt.datetime(2024, 6, 1, 12, 34, 56)),
    ("2024-06-01T23:59:59", dt.datetime(2024, 6, 1, 23, 59, 59)),
    ("2024-01-01 06:30", dt.datetime(2024, 1, 1, 6, 30)),
    ("2024-01-01 18:45", dt.datetime(2024, 1, 1, 18, 45)),
    ("2024/01/01 12:00:00", dt.datetime(2024, 1, 1, 12, 0, 0)),
    ("2024/12/31 23:59:59", dt.datetime(2024, 12, 31, 23, 59, 59)),
    ("20240101", dt.datetime(2024, 1, 1)),
    ("20240229", dt.datetime(2024, 2, 29)),
    ("20241231", dt.datetime(2024, 12, 31)),
    ("19991231", dt.datetime(1999, 12, 31)),
    ("2024-01", dt.datetime(2024, 1, 1)),
    ("2024-02", dt.datetime(2024, 2, 1)),
    ("2024-06", dt.datetime(2024, 6, 1)),
    ("2024-12", dt.datetime(2024, 12, 1)),
    ("  2024-01-05  ", dt.datetime(2024, 1, 5)),
    ("\t2024-02-06\t", dt.datetime(2024, 2, 6)),
    ("2024-03-07 08:09:10", dt.datetime(2024, 3, 7, 8, 9, 10)),
    ("2024/04/08 09:10:11", dt.datetime(2024, 4, 8, 9, 10, 11)),
]

INVALID_DATETIME = [
    "", " ", "\t", "not a date", "2024-13-01", "2024-00-01", "2024-02-30",
    "2024-02-31", "2023-02-29", "24-01-01", "01-01-2024",
    "2024.01.01", "2024_01_01", "202401", "202401011", "2024-01-01T",
    "2024-01-01 25:00:00", "2024-01-01 12:60:00", "2024-01-01 12:00:60",
    "2024-01-01T12:00:00Z", "2024", "2024-", "January 1 2024",
    "01/01/2024", "2024-01-01 12", "2024-01-01 12:",
    "2024-01-01 12:00:", "2024-01-01T12:00:00.000", "2024-01-01 12:00:00.5",
    "2024-01-01+00:00", "2024-01-01 12:00:00+00:00", "true", "false",
    "None", "null", "nan", "inf", "2024-01-01 12:00:00Z",
]

KIND_ROWS = [
    ([1, 2, 3], "numeric"),
    ([1.5, 2.5, 3.5], "numeric"),
    (["1", "2", "3"], "numeric"),
    (["1.5", "-2.5", "3e2"], "numeric"),
    (["true", "false"], "boolean"),
    (["True", "FALSE", "yes"], "text"),
    (["y", "n"], "boolean"),
    (["2024-01-01", "2024-02-01"], "datetime"),
    (["2024/01/01", "2024/02/01"], "datetime"),
    ([dt.date(2024, 1, 1), dt.date(2024, 2, 1)], "datetime"),
    ([dt.datetime(2024, 1, 1), dt.datetime(2024, 2, 1)], "datetime"),
    (["a", "a", "a"], "category"),
    (["a", "b", "c"], "text"),
    (["red", "green", "blue", "red", "green", "blue"] * 10, "category"),
    (["a", "b"] * 20, "category"),
    ([None, None, None], "text"),
    (["", "", ""], "text"),
    ([None, "1", "2"], "numeric"),
    (["", "1", "2"], "numeric"),
    (["nan", "1", "2"], "text"),
    (["inf", "1", "2"], "text"),
    (["1", "a", "2"], "text"),
    (["true", "false", "true", "false"], "boolean"),
    (["true", "false", "maybe"], "text"),
    (["True", "FALSE", "yes"], "text"),
    (["a", "a", "a"], "category"),
    (["a", "b", "c"], "text"),
    (["2024-01-01", ""], "datetime"),
    ([0, 1], "numeric"),
    ([True, False], "boolean"),
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "numeric"),
    (["x" * 60 + str(i) for i in range(60)], "text"),
]

LABEL_ROWS = [
    (None, ""), (True, "true"), (False, "false"), (0, "0"), (1, "1"),
    (-1, "-1"), (0.0, "0"), (1.0, "1"), (-1.0, "-1"), (1.5, "1.5"),
    (-1.5, "-1.5"), (0.25, "0.25"), ("up", "up"), ("down", "down"),
    ("", ""), (" ", " "), ("UP", "UP"), ("0", "0"), ("1", "1"),
    ("true", "true"), ("false", "false"),
]

COERCE_ROWS = [
    ("1", "numeric", 1.0), ("-2.5", "numeric", -2.5), (" 3 ", "numeric", 3.0),
    ("0", "numeric", 0.0), ("1e2", "numeric", 100.0),
    ("true", "boolean", True), ("yes", "boolean", True), ("1", "boolean", True),
    ("false", "boolean", False), ("no", "boolean", False), ("0", "boolean", False),
    ("2024-01-01", "datetime", dt.datetime(2024, 1, 1)),
    ("2024-02-29T12:00:00", "datetime", dt.datetime(2024, 2, 29, 12, 0, 0)),
    ("hello", "text", "hello"), ("42", "text", "42"),
    (None, "numeric", None), ("", "numeric", None), (None, "text", None),
]


@pytest.mark.parametrize("text", NUMERIC_TEXT)
def test_numeric_text_matches_float(text: str) -> None:
    value = parse_number(text)
    assert value == float(text)
    assert isinstance(value, float)


@pytest.mark.parametrize("text", NON_NUMERIC_TEXT)
def test_non_numeric_text_is_none(text: str) -> None:
    assert parse_number(text) is None
    assert not is_numeric_kind("text")


@pytest.mark.parametrize("text,expected", BOOLEAN_WORDS)
def test_boolean_words(text, expected) -> None:
    assert is_boolean_word(text) is expected
    assert not is_numeric_kind("boolean")


@pytest.mark.parametrize("text,expected", DATETIME_ROWS)
def test_datetime_formats(text: str, expected: dt.datetime) -> None:
    parsed = parse_datetime(text)
    assert parsed == expected
    assert parsed.tzinfo is None


@pytest.mark.parametrize("text", INVALID_DATETIME)
def test_invalid_datetimes(text: str) -> None:
    assert parse_datetime(text) is None
    assert parse_number(text) is None or isinstance(parse_number(text), float)


@pytest.mark.parametrize("values,expected", KIND_ROWS)
def test_kind_inference(values, expected: str) -> None:
    assert infer_kind(values) == expected
    assert infer_kind(values) in KINDS


@pytest.mark.parametrize("value,expected", LABEL_ROWS)
def test_label_text(value, expected: str) -> None:
    assert label_text(value) == expected
    assert label_text(value) == label_text(value)


@pytest.mark.parametrize("value,kind,expected", COERCE_ROWS)
def test_coerce_value(value, kind: str, expected) -> None:
    assert coerce_value(value, kind) == expected
    assert isinstance(coerce_value(value, kind), type(expected))


@pytest.mark.parametrize(
    "value,kind",
    [
        ("abc", "numeric"),
        ("abc", "boolean"),
        ("abc", "datetime"),
        ("maybe", "boolean"),
        ("2024-13-01", "datetime"),
        ("1,5", "numeric"),
    ],
)
def test_coerce_value_rejects(value, kind: str) -> None:
    with pytest.raises(ValueError):
        coerce_value(value, kind)
    with pytest.raises(ValueError):
        coerce_value(value, kind)


def test_explicit_kind_and_roles() -> None:
    assert infer_kind(["1", "2"], "text") == "text"
    assert infer_kind(["1", "2"], "category") == "category"
    assert set(ROLES) == {"feature", "label", "id", "ignored"}


def test_unknown_explicit_kind_is_rejected() -> None:
    with pytest.raises(Exception) as raised:
        infer_kind(["1"], "ordinal")
    assert raised.value.code.code == "kInvalidArgument"
    assert "ordinal" in raised.value.message


def test_describe_kinds_is_sorted_and_unique() -> None:
    assert describe_kinds(["text", "numeric", "text"]) == "numeric, text"
    assert describe_kinds([]) == ""
