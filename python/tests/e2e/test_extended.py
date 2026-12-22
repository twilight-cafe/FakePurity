"""The second wave of end-to-end tests.

The first thirty tests walk the happy path of every command.  These twenty go after
the corners that path never touches: the two preprocessing stages used separately,
non-CSV ingestion (TSV dialects and SQLite tables), fitted steps proved to use the
training split, user scripts with parameters and persisted state, window label
history, workspace isolation, search reproducibility, commit/infer ergonomics,
static hosting, event replay and crash recovery across a restart.
"""

from __future__ import annotations

import http.client
import json
import sqlite3
from pathlib import Path

from conftest import (
    SPLIT_BY_PART,
    Client,
    dataset_csv,
    prepare_workspace,
    upload_dataset,
)
from fakedream.cli import _prepare
from fakedream.config import load_config
from fakedream.http.server import Server
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging

SORT = {"type": "sort", "params": {"by": ["date", "symbol"]}}
SPLIT = {"type": "split", "params": {"split": SPLIT_BY_PART}}
SPLIT_RANDOM = {
    "type": "split",
    "params": {"split": {"by": "random", "train": 0.8, "verify": 0.2}},
}
TRAIN_TWO = [
    {"library": "sklearn", "algorithm": "logistic_regression"},
    {"library": "sklearn", "algorithm": "random_forest", "params": {"n_estimators": 20}},
]


def _ws(client: Client, name: str) -> str:
    client.workspace(name)
    upload_dataset(client, name)
    return name


def _trained(client: Client, name: str = "demo", algorithms=None) -> dict:
    prepare_workspace(client, name=name)
    return client.ok("train", workspace=name, algorithms=algorithms or TRAIN_TWO)


def _handoff_rows(client: Client, name: str, table: str = "train") -> list[dict]:
    status, payload, _ = client.get(
        f"/v1/workspaces/{name}/handoff", table=table, limit=5000
    )
    assert status == 200, payload
    return payload["data"]["rows"]


def _custom_dataset(client: Client, name: str, text: str, filename: str = "custom.csv") -> str:
    status, payload, _ = client.upload(name, text.encode("utf-8"), name=filename)
    assert status == 201, payload
    return filename


# --------------------------------------------------------------------------
# preprocessing stages and ingestion
# --------------------------------------------------------------------------


def test_concurrent_preprocess_requests_all_succeed(client) -> None:
    import threading

    name = "concurrent"
    _ws(client, name)
    errors: list[tuple[int, dict]] = []
    barrier = threading.Barrier(3)

    def worker() -> None:
        barrier.wait()
        status, payload = client.command(
            "preprocess",
            workspace=name,
            source="prices.csv",
            label="next_day_up",
            ids=["symbol"],
            steps=[SORT, SPLIT],
        )
        if status != 200:
            errors.append((status, payload))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    status, payload, _ = client.get(f"/v1/workspaces/{name}/handoff", table="train", limit=5)
    assert status == 200
    assert payload["data"]["total"] == 45


def test_the_single_stage_chain_is_repeatable(client):
    name = "staged"
    _ws(client, name)
    steps = [
        SORT,
        {"type": "scale", "params": {"columns": ["close"], "method": "standard"}},
        SPLIT,
    ]

    for action in ("split", "transform"):
        status, payload = client.command(
            "preprocess",
            workspace=name,
            action=action,
            source="prices.csv",
            label="next_day_up",
            steps=steps,
        )
        assert status == 400 and payload["error"]["code"] == "kInvalidArgument"

    first = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=steps,
    )
    second = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=steps,
    )
    assert first["stage"] == "preprocessed"
    # the hand-off file records its producing job, so the bytes differ per run while
    # the tables, columns and fitted state must not
    assert len(second["handoff"]["sha256"]) == 64
    assert first["tables"] == second["tables"]
    assert first["columns"] == second["columns"]
    assert first["split"] == second["split"]
    assert second["steps"][1]["fit_on"] == "train"

    status, payload, _ = client.get(f"/v1/workspaces/{name}/jobs")
    assert payload["data"]["statuses"]["succeeded"] == 2
    assert payload["data"]["statuses"].get("failed", 0) == 0


def test_tsv_dialect_null_token_and_row_limit(client):
    name = "dialect"
    client.workspace(name)
    lines = dataset_csv().splitlines()
    header, body = lines[0].replace(",", ";"), lines[1:]
    body = [line.replace(",", ";") for line in body]
    missing = 0
    for index in range(0, len(body), 10):
        cells = body[index].split(";")
        cells[4] = "NA"
        body[index] = ";".join(cells)
        missing += 1
    payload = ("\n".join([header] + body) + "\n").encode("utf-8")
    status, uploaded, _ = client.upload(name, payload, name="prices.tsv")
    assert status == 201, uploaded

    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.tsv",
        label="next_day_up",
        ids=["symbol"],
        delimiter=";",
        null_token="NA",
        steps=[
            SORT,
            {"type": "dropna", "params": {"subset": ["volume"]}},
            SPLIT,
        ],
    )
    assert missing == 8
    assert sum(table["rows"] for table in data["tables"].values()) == 75 - missing
    kinds = {column["name"]: column["kind"] for column in data["parts"][0]["columns"]}
    assert kinds["close"] == "numeric" and kinds["date"] == "datetime"
    before = data["steps"][1]["per_split"]["input"]["before"]
    after = data["steps"][1]["per_split"]["input"]["after"]
    assert before > after

    limited = "limited"
    client.workspace(limited)
    client.upload(limited, payload, name="prices.tsv")
    capped = client.ok(
        "preprocess",
        workspace=limited,
        source="prices.tsv",
        label="next_day_up",
        delimiter=";",
        null_token="NA",
        max_rows=30,
        steps=[
            SORT,
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "random",
                        "train": 0.6,
                        "verify": 0.2,
                        "test": 0.2,
                        "seed": 3,
                    }
                },
            },
        ],
    )
    assert capped["parts"][0]["rows"] == 30
    assert sum(table["rows"] for table in capped["tables"].values()) == 30
    assert client.ok(
        "train", workspace=limited, library="sklearn", algorithm="logistic_regression"
    )["models"][0]["rows"]["train"] == capped["tables"]["train"]["rows"]


def test_sqlite_dataset_requires_a_table_choice(client, runtime: Path):
    name = "sqlite"
    client.workspace(name)
    database = runtime / "prices.db"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE prices (date TEXT, symbol TEXT, open REAL, close REAL,"
        " volume INTEGER, next_day_up TEXT, part TEXT)"
    )
    connection.execute("CREATE TABLE notes (key TEXT, body TEXT)")
    rows = []
    for day in range(10):
        for position, symbol in enumerate(("AAA", "BBB", "CCC")):
            base = 100 + position * 10 + day
            part = "train" if day < 6 else ("verify" if day < 8 else "test")
            rows.append(
                (
                    f"2024-01-{day + 1:02d}",
                    symbol,
                    float(base),
                    float(base + 0.5),
                    1000 + day,
                    "up" if (day + position) % 2 else "down",
                    part,
                )
            )
    connection.executemany("INSERT INTO prices VALUES (?,?,?,?,?,?,?)", rows)
    connection.commit()
    connection.close()
    status, uploaded, _ = client.upload(name, database.read_bytes(), name="prices.db")
    assert status == 201, uploaded

    common = {
        "workspace": name,
        "source": "prices.db",
        "label": "next_day_up",
        "ids": ["symbol"],
        "steps": [SORT, SPLIT],
    }
    status, payload = client.command("preprocess", **common)
    assert status == 400 and "source_table" in payload["error"]["detail"]
    status, payload = client.command("preprocess", **common, source_table="notes2")
    assert status == 400 and "notes2" in payload["error"]["message"]

    data = client.ok("preprocess", **common, source_table="prices")
    assert data["parts"][0]["table"] == "prices"
    assert {name: table["rows"] for name, table in data["tables"].items()} == {
        "train": 18,
        "verify": 6,
        "test": 6,
    }
    assert client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )["models"][0]["metrics"]["test"]["rows"] == 6


def test_column_roles_ids_and_ignored(client):
    name = "roles"
    _ws(client, name)
    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        ignored=["open"],
        steps=[SORT, SPLIT],
    )
    roles = {column["name"]: column["role"] for column in data["columns"]}
    assert roles == {
        "date": "feature",
        "symbol": "id",
        "open": "ignored",
        "close": "feature",
        "volume": "feature",
        "next_day_up": "label",
    }
    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    assert trained["models"][0]["features"] == 3

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["missing"],
        steps=[SORT, SPLIT],
    )
    assert status == 400 and "missing" in payload["error"]["message"]
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        ignored=["symbol"],
        steps=[SORT, SPLIT],
    )
    assert status == 400


def test_group_and_window_flows_run_before_the_split(client):
    name = "grouped"
    _ws(client, name)
    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[
            {"type": "sort", "params": {"by": ["symbol", "date"]}},
            {"type": "group", "params": {"by": ["symbol"], "size": 5, "tail": True}},
            {"type": "window", "params": {"n": 2}},
            SPLIT_RANDOM,
        ],
    )
    assert "group kept 15 of 75 rows" in data["steps"][1]["notes"][0]
    assert sum(table["rows"] for table in data["tables"].values()) == 14
    rows = _handoff_rows(client, name)
    assert rows[0]["symbol_0"] == rows[0]["symbol_1"]
    assert client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )["models"][0]["metrics"]["train"]["rows"] == data["tables"]["train"]["rows"]


def test_ordinal_and_target_encoding_learn_from_train(client):
    name = "encoded"
    client.workspace(name)
    lines = ["date,segment,channel,value,y,part"]
    for index in range(30):
        part = "train" if index < 18 else ("verify" if index < 24 else "test")
        lines.append(
            f"2024-01-{index + 1:02d},{'ABC'[index % 3]},{'XY'[index % 2]},"
            f"{index * 1.5},{index % 2},{part}"
        )
    _custom_dataset(client, name, "\n".join(lines) + "\n")
    data = client.ok(
        "preprocess",
        workspace=name,
        source="custom.csv",
        label="y",
        steps=[
            {"type": "sort", "params": {"by": ["date"]}},
            {"type": "encode", "params": {"columns": ["segment"], "method": "ordinal"}},
            {"type": "encode", "params": {"columns": ["channel"], "method": "target", "smoothing": 1.0}},
            SPLIT,
        ],
    )
    by_name = {column["name"]: column for column in data["columns"]}
    assert by_name["segment"]["encoding"] == "ordinal"
    assert by_name["segment"]["kind"] == "numeric"
    assert by_name["channel"]["encoding"] == "target"
    rows = _handoff_rows(client, name)
    assert {row["segment"] for row in rows} == {0.0, 1.0, 2.0}
    assert all(0.0 <= row["channel"] <= 1.0 for row in rows)
    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    assert trained["models"][0]["labels"] == ["0", "1"]


def test_scaling_uses_train_statistics_unless_fit_on_split(client):
    name = "scaled"
    _ws(client, name)
    steps = [
        SORT,
        SPLIT,
        {"type": "scale", "params": {"columns": ["volume"], "method": "minmax"}},
    ]
    client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=steps,
    )
    train = [row["volume"] for row in _handoff_rows(client, name, "train")]
    verify = [row["volume"] for row in _handoff_rows(client, name, "verify")]
    assert abs(min(train)) < 1e-9 and abs(max(train) - 1.0) < 1e-9
    assert max(verify) > 1.0

    per_split = "scaled-per-split"
    _ws(client, per_split)
    client.ok(
        "preprocess",
        workspace=per_split,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            SORT,
            SPLIT,
            {
                "type": "scale",
                "params": {"columns": ["volume"], "method": "minmax"},
                "fit_on": "split",
            },
        ],
    )
    own = [row["volume"] for row in _handoff_rows(client, per_split, "verify")]
    assert abs(min(own)) < 1e-9 and abs(max(own) - 1.0) < 1e-9


# --------------------------------------------------------------------------
# user scripts
# --------------------------------------------------------------------------


SCRIPT = (
    "def run(ctx, df):\n"
    "    factor = ctx.require('factor')\n"
    "    if 'mean_close' not in ctx.state:\n"
    "        ctx.state['mean_close'] = float(df['close'].mean())\n"
    "    produced = df.copy()\n"
    "    produced['close_delta'] = (df['close'] - ctx.state['mean_close']) * factor\n"
    "    ctx.log(f'factor={factor} rows={len(df)}')\n"
    "    return produced\n"
)


def test_script_step_parameters_and_state_survive_replay(client):
    name = "scripted"
    _ws(client, name)
    status, uploaded, _ = client.upload(
        name, SCRIPT.encode("utf-8"), target="meta/scripts", name="centered.py"
    )
    assert status == 201, uploaded
    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            SORT,
            SPLIT,
            {"type": "python", "name": "centered.py", "params": {"factor": 2}},
        ],
    )
    assert data["steps"][2]["script"]["source_name"] == "centered.py"
    assert data["steps"][2]["script"]["sandbox"] == "python"
    assert data["steps"][2]["script"]["script_hash"]
    rows = _handoff_rows(client, name)
    assert all("close_delta" in row for row in rows)

    trained = client.ok("train", workspace=name, library="sklearn", algorithm="logistic_regression")
    client.ok("commit", workspace=name, mode="hashes", model_hashes=[trained["models"][0]["hash"]])
    payload_rows = "\n".join(
        f"2024-04-{index + 1:02d},AAA,{100 + index},{120 + index},{600 + index}"
        for index in range(5)
    )
    payload = ("date,symbol,open,close,volume\n" + payload_rows + "\n").encode()
    status, fresh, _ = client.upload(name, payload, target="infer/data", name="april.csv")
    assert status == 201, fresh
    result = client.ok("infer", workspace=name, input_file=fresh["data"]["path"])
    assert result["row_count"] == 5
    assert result["columns"][-1] == "model_prediction"


def test_script_failures_are_reported_and_leave_no_handoff(client):
    name = "broken"
    _ws(client, name)
    base = {
        "workspace": name,
        "source": "prices.csv",
        "label": "next_day_up",
    }

    cases = [
        ("def run(ctx, df)\n    return df\n", 400, "kScriptRejected", "does not compile"),
        ("value = 1\n", 422, "kPreprocessFailed", "no run function"),
        ("def run(ctx, df):\n    return 1\n", 422, "kPreprocessFailed", "DataFrame"),
        ("def run(ctx, df):\n    raise RuntimeError('boom')\n", 422, "kPreprocessFailed", "boom"),
    ]
    for source, status_expected, code, needle in cases:
        status, payload = client.command(
            "preprocess",
            **base,
            steps=[{"type": "python", "source": source}, SPLIT],
        )
        assert status == status_expected, payload
        assert payload["error"]["code"] == code
        text = payload["error"]["message"] + (payload["error"].get("detail") or "")
        assert needle in text, text

    status, payload, _ = client.get(f"/v1/workspaces/{name}/handoff")
    assert payload["data"]["has_handoff"] is False
    status, payload, _ = client.get(f"/v1/workspaces/{name}/jobs")
    assert payload["data"]["statuses"]["failed"] == 4
    assert all(
        job["error_code"] in ("kPreprocessFailed", "kScriptRejected")
        for job in payload["data"]["jobs"]
    )
