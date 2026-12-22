"""End-to-end tests for committing models and running inference."""

from __future__ import annotations

import json

from conftest import SPLIT_BY_PART, dataset_csv, prepare_workspace, upload_dataset


def _trained(client, name="demo", algorithms=None):
    client.workspace(name)
    from conftest import upload_dataset

    upload_dataset(client, name)
    client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {
                "type": "split",
                "params": {
                    "split": {
                        "by": "column",
                        "column": "part",
                        "assign": {"train": "train", "verify": "verify", "test": "test"},
                    }
                },
            },
        ],
    )
    return client.ok(
        "train",
        workspace=name,
        algorithms=algorithms
        or [
            {"library": "sklearn", "algorithm": "logistic_regression"},
            {"library": "sklearn", "algorithm": "random_forest", "params": {"n_estimators": 20}},
        ],
    )


def test_commit_modes_and_models_view(client):
    client.workspace("empty")
    status, payload = client.command("commit", workspace="empty", mode="hashes", model_hashes=["a" * 64])
    assert status == 400

    trained = _trained(client)
    hashes = [model["hash"] for model in trained["models"]]
    status, payload, _ = client.get("/v1/workspaces/demo/models")
    assert payload["data"]["count"] == 2 and payload["data"]["committed_count"] == 0
    assert payload["data"]["models"][0]["file"]["exists"] is True

    status, payload = client.command("commit", workspace="demo", mode="hashes", model_hashes=[hashes[0]])
    assert payload["data"]["committed"] == [hashes[0]]
    status, payload, _ = client.get("/v1/workspaces/demo/models", committed="1")
    assert payload["data"]["matched"] == 1

    status, payload = client.command("commit", workspace="demo", mode="best")
    assert len(payload["data"]["committed"]) == 2
    status, payload, _ = client.get("/v1/workspaces/demo/models", committed="true")
    assert payload["data"]["committed_count"] == 2

    status, payload = client.command(
        "commit", workspace="demo", mode="filter", filter_expression="test.accuracy >= 0.0"
    )
    assert len(payload["data"]["committed"]) == 2
    status, payload = client.command(
        "commit", workspace="demo", mode="filter", filter_expression="test.accuracy > 1.5"
    )
    assert status == 404
    status, payload = client.command(
        "commit", workspace="demo", mode="filter", filter_expression="not an expression"
    )
    assert status == 400
    status, payload = client.command("commit", workspace="demo", mode="hashes")
    assert status == 400
    status, payload = client.command("commit", workspace="demo", mode="hashes", model_hashes=["b" * 64])
    assert status == 404

    status, payload = client.command("commit", workspace="demo", mode="all")
    assert payload["data"]["committed_count"] == 2

    status, payload = client.command("commit", workspace="demo", mode="uncommit")
    assert status == 400
    status, payload = client.command(
        "commit", workspace="demo", mode="uncommit", model_hashes=["b" * 64]
    )
    assert status == 404
    status, payload = client.command(
        "commit", workspace="demo", mode="uncommit", model_hashes=[hashes[0]]
    )
    assert payload["data"]["uncommitted"] == [hashes[0]]
    assert payload["data"]["committed_count"] == 1
    status, payload, _ = client.get("/v1/workspaces/demo/models")
    withdrawn = next(row for row in payload["data"]["models"] if row["hash"] == hashes[0])
    assert withdrawn["committed"] is False and withdrawn["committed_at"] == ""
    # Withdrawing an already uncommitted model is a conflict, not a silent no-op.
    status, payload = client.command(
        "commit", workspace="demo", mode="uncommit", model_hashes=[hashes[0]]
    )
    assert status == 409

    status, payload, _ = client.get("/v1/workspaces/empty/models")
    assert payload["data"]["has_database"] is False
    status, payload, _ = client.get(f"/v1/workspaces/demo/models/{hashes[0]}/evaluation", split="nope")
    assert status == 400
    status, payload, _ = client.get("/v1/workspaces/demo/models/zzz/evaluation")
    assert status == 400
    status, payload, _ = client.get(f"/v1/workspaces/demo/models/{'c' * 64}/evaluation")
    assert status == 404


def test_delete_uncommitted_models(client):
    trained = _trained(client)
    hashes = [model["hash"] for model in trained["models"]]
    status, payload, _ = client.get(f"/v1/workspaces/demo/models/{hashes[0]}/evaluation")
    assert status == 200 and payload["data"]["has_evaluation"] is True

    status, payload = client.command(
        "infer", workspace="demo", table="test", model_hashes=hashes[:1]
    )
    assert status == 400 and "not committed" in payload["error"]["message"]

    status, payload, _ = client.delete(f"/v1/workspaces/demo/models/{hashes[0]}")
    assert status == 200
    deleted = payload["data"]
    assert deleted["deleted"] == hashes[0]
    assert deleted["count"] == 1
    assert any(name.startswith("models/") for name in deleted["files"])
    status, payload, _ = client.get(f"/v1/workspaces/demo/models/{hashes[0]}/evaluation")
    assert status == 404
    status, payload, _ = client.delete(f"/v1/workspaces/demo/models/{'z' * 64}")
    assert status == 400
    status, payload, _ = client.delete(f"/v1/workspaces/demo/models/{hashes[0]}")
    assert status == 404

    client.ok("commit", workspace="demo", mode="hashes", model_hashes=[hashes[1]])
    status, payload, _ = client.delete(f"/v1/workspaces/demo/models/{hashes[1]}")
    assert status == 409 and "committed" in payload["error"]["message"]
    client.ok("commit", workspace="demo", mode="uncommit", model_hashes=[hashes[1]])
    status, payload, _ = client.delete(f"/v1/workspaces/demo/models/{hashes[1]}")
    assert status == 200 and payload["data"]["count"] == 0


def test_infer_table_and_voting(client):
    trained = _trained(client)
    hashes = [model["hash"] for model in trained["models"]]
    client.ok("commit", workspace="demo", mode="all")

    first = client.ok("infer", workspace="demo", table="test")
    assert first["row_count"] == 15
    assert first["columns"][-1] == "model_prediction"
    assert first["model_hashes"] == sorted(hashes, reverse=True) or set(first["model_hashes"]) == set(hashes)
    assert first["voting_strategy"] == "single"
    again = client.ok("infer", workspace="demo", table="test")
    assert again["result_hash"] == first["result_hash"]

    majority = client.ok(
        "infer", workspace="demo", table="test", voting_strategy="majority", model_hashes=hashes
    )
    weighted = client.ok(
        "infer",
        workspace="demo",
        table="test",
        voting_strategy="weighted_average",
        model_hashes=hashes,
        weights=[3, 1],
    )
    assert weighted["weights"][hashes[0]] == 3.0
    default_weights = client.ok(
        "infer", workspace="demo", table="test", voting_strategy="weighted_average", model_hashes=hashes
    )
    assert all(value >= 0 for value in default_weights["weights"].values())
    verify = client.ok("infer", workspace="demo", table="verify", model_hashes=[hashes[0]])
    assert verify["row_count"] == 15

    status, payload, _ = client.get("/v1/workspaces/demo/inferences")
    assert payload["data"]["count"] >= 3
    result_hash = first["result_hash"]
    status, payload, _ = client.get(f"/v1/workspaces/demo/inferences/{result_hash}", limit=5)
    data = payload["data"]
    assert data["total"] == 15
    assert len(data["rows"]) == 5
    assert "model_prediction" in data["columns"]
    # The summary covers the whole file even though only five rows were requested.
    summary = data["summary"]
    assert summary["prediction_column"] == "model_prediction"
    assert summary["label_column"] == "next_day_up"
    assert summary["feature_columns"] == len(data["columns"]) - 2
    assert summary["label_count"] == len(summary["predictions"])
    assert summary["predictions"]
    counts = [item["count"] for item in summary["predictions"]]
    assert counts == sorted(counts, reverse=True)
    assert sum(counts) == 15
    assert {item["label"] for item in summary["predictions"]} <= {"up", "down"}
    assert summary["labeled_rows"] == 15
    metrics = summary["metrics"]
    assert metrics["rows"] == 15
    assert metrics["labels"] == ["down", "up"]
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == 15
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert metrics["mcc"] is not None and metrics["kappa"] is not None
    status, payload, _ = client.get("/v1/workspaces/demo/inferences/zzz")
    assert status == 400
    status, payload, _ = client.get(f"/v1/workspaces/demo/inferences/{'d' * 64}")
    assert status == 404

    # errors -----------------------------------------------------------
    status, payload = client.command("infer", workspace="demo")
    assert status == 400
    status, payload = client.command("infer", workspace="demo", table="test", input_file="/tmp/x.csv")
    assert status == 400
    status, payload = client.command("infer", workspace="demo", table="train", voting_strategy="nope")
    assert status == 400
    status, payload = client.command(
        "infer", workspace="demo", table="test", model_hashes=hashes, weights=[1]
    )
    assert status == 400
    status, payload = client.command(
        "infer", workspace="demo", table="test", model_hashes=hashes, weights=[-1, 1]
    )
    assert status == 400
    status, payload = client.command("infer", workspace="demo", table="test", model_hashes=["e" * 64])
    assert status == 404
    status, payload = client.command("infer", workspace="empty")
    assert status == 404


def test_inference_result_without_a_prediction_column_is_rejected(client, service):
    _client, setup, _config, _layout = service
    client.workspace("legacy")
    paths = setup["service"].existing("legacy")
    digest = "a" * 64
    path = paths.infer_result(digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("date,close\n2024-01-01,1.0\n", encoding="utf-8")
    status, payload, _ = client.get(f"/v1/workspaces/legacy/inferences/{digest}")
    assert status == 400
    assert payload["error"]["code"] == "kParseError"
    assert "model_prediction" in payload["error"]["message"]


def test_inference_retrains_while_scoring(client, service):
    _client, setup, _config, _layout = service
    trained = _trained(client)
    hashes = [model["hash"] for model in trained["models"]]
    client.ok("commit", workspace="demo", mode="all")
    result = client.ok(
        "infer",
        workspace="demo",
        table="test",
        model_hashes=hashes,
        voting_strategy="weighted_average",
        retrain_every_days=30,
        retrain_include_train=True,
        retrain_include_verify=True,
    )
    assert result["row_count"] == 15
    assert result["retrain"] == {
        "every_days": 30,
        "include_train": True,
        "include_verify": True,
        "date_column": "date",
        "blocks": 1,
    }
    status, page, _ = client.get(f"/v1/workspaces/demo/inferences/{result['result_hash']}")
    assert len(page["data"]["rows"]) == 15
    assert all(row["model_prediction"] in ("up", "down") for row in page["data"]["rows"])

    paths = setup["service"].existing("demo")
    log = (paths.root / result["log_path"]).read_text(encoding="utf-8")
    messages = [json.loads(line)["message"] for line in log.splitlines() if line]
    assert any("loaded 2 committed model(s)" in message for message in messages)
    assert any("scoring handoff:test (15 row(s))" in message for message in messages)
    assert any(
        "rolling retraining every 30 day(s) in 1 block(s) on 'date'" in message
        for message in messages
    )
    assert any("model 1/2 logistic_regression" in message for message in messages)
    assert any(
        "weighted_average vote over 2 model(s), wrote" in message for message in messages
    )
    progress = [
        event
        for event in setup["hub"].ring
        if event.get("event") == "progress" and event.get("stage") == "infer"
    ]
    assert any(event["current"] == event["total"] == 2 for event in progress)

    status, payload = client.command(
        "infer",
        workspace="demo",
        table="test",
        model_hashes=hashes,
        retrain_every_days=30,
        retrain_include_train=False,
        retrain_include_verify=False,
    )
    assert status == 400
    assert "at least one fixed split" in payload["error"]["message"]

    rows = "2024-03-01,AAA,1,2,3\n"
    status, uploaded, _ = client.upload(
        "demo", ("date,symbol,open,close,volume\n" + rows).encode(),
        target="infer/data", name="retrain.csv",
    )
    status, payload = client.command(
        "infer",
        workspace="demo",
        input_file=uploaded["data"]["path"],
        retrain_every_days=30,
    )
    assert status == 400
    assert "labeled hand-off test split" in payload["error"]["message"]


def test_retraining_without_a_date_column_runs_in_row_order(client):
    client.workspace("nodate")
    upload_dataset(client, "nodate")
    client.ok(
        "preprocess",
        workspace="nodate",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "drop", "params": {"columns": ["date"]}},
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    trained = client.ok(
        "train",
        workspace="nodate",
        library="sklearn",
        algorithm="logistic_regression",
    )
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="nodate", mode="hashes", model_hashes=[digest])
    result = client.ok(
        "infer",
        workspace="nodate",
        table="test",
        model_hashes=[digest],
        retrain_every_days=3,
    )
    assert result["row_count"] == 15
    assert result["retrain"]["date_column"] == ""
    assert result["retrain"]["blocks"] == 5
    assert all(
        row["model_prediction"] in ("up", "down")
        for row in client.get(f"/v1/workspaces/nodate/inferences/{result['result_hash']}")[1][
            "data"
        ]["rows"]
    )


def test_retraining_finds_the_current_position_of_a_windowed_date(client):
    client.workspace("windowed")
    upload_dataset(client, "windowed")
    client.ok(
        "preprocess",
        workspace="windowed",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "window", "params": {"n": 2}},
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    trained = client.ok(
        "train",
        workspace="windowed",
        library="sklearn",
        algorithm="logistic_regression",
    )
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="windowed", mode="hashes", model_hashes=[digest])
    result = client.ok(
        "infer",
        workspace="windowed",
        table="test",
        model_hashes=[digest],
        retrain_every_days=30,
    )
    assert result["retrain"]["date_column"] == "date_1"
    assert result["retrain"]["blocks"] >= 1
    assert result["row_count"] == 15


def test_infer_file_and_window_replay(client):
    trained = _trained(client)
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="demo", mode="hashes", model_hashes=[digest])

    rows = "\n".join(
        f"2024-03-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index}"
        for index in range(6)
    )
    payload = ("date,symbol,open,close,volume\n" + rows + "\n").encode()
    status, uploaded, _ = client.upload("demo", payload, target="infer/data", name="new.csv")
    assert status == 201
    path = uploaded["data"]["path"]

    result = client.ok("infer", workspace="demo", input_file=path)
    assert result["row_count"] == 6
    assert result["columns"] == ["date", "symbol", "open", "close", "volume", "model_prediction"]
    assert result["input_name"] == "new.csv"
    status, payload, _ = client.get(f"/v1/workspaces/demo/inferences/{result['result_hash']}")
    # A raw file without the hand-off label has predictions but no ground truth.
    summary = payload["data"]["summary"]
    assert summary["label_column"] == ""
    assert summary["labeled_rows"] == 0
    assert summary["metrics"] is None
    assert summary["feature_columns"] == len(result["columns"]) - 1

    status, conflict, _ = client.upload(
        "demo",
        ("date,symbol,open,close,volume,model_prediction\n2024-03-01,AAA,1,2,3,up\n").encode(),
        target="infer/data",
        name="with_prediction.csv",
    )
    status, error = client.command("infer", workspace="demo", input_file=conflict["data"]["path"])
    assert status == 400 and "model_prediction" in error["error"]["message"]

    status, missing, _ = client.upload(
        "demo", b"date,symbol,open,volume\n2024-03-01,AAA,1,2\n", target="infer/data", name="missing.csv"
    )
    status, error = client.command("infer", workspace="demo", input_file=missing["data"]["path"])
    assert status == 400 and "close" in error["error"]["message"]

    status, error = client.command("infer", workspace="demo", input_file="relative.csv")
    assert status == 400
    status, error = client.command(
        "infer", workspace="demo", input_file=str(uploaded["data"]["path"]).replace("demo", "empty")
    )
    assert status in (400, 404)
    status, error = client.command("infer", workspace="demo", input_file="/definitely/absent.csv")
    assert status == 400

    # "inf" is not a number when the column is read, but the model re-tags the
    # feature numeric and pandas turns it back into infinity; scikit-learn then
    # refuses to predict and that ValueError used to reach the client as a 500.
    status, finite, _ = client.upload(
        "demo",
        b"date,symbol,open,close,volume\n2024-03-01,AAA,inf,2,3\n",
        target="infer/data",
        name="infinite.csv",
    )
    assert status == 201
    status, error = client.command("infer", workspace="demo", input_file=finite["data"]["path"])
    assert status == 422 and "finite" in error["error"]["message"]

    # a windowed workspace replays the whole preprocessing chain on new data
    windowed = prepare_workspace(client, name="windowed", window=3, bootstrap="train")
    trained_window = client.ok(
        "train", workspace="windowed", library="sklearn", algorithm="logistic_regression"
    )
    client.ok(
        "commit",
        workspace="windowed",
        mode="hashes",
        model_hashes=[trained_window["models"][0]["hash"]],
    )
    teacher = client.ok("infer", workspace="windowed", table="test", teacher_forcing=True)
    auto = client.ok("infer", workspace="windowed", table="test", teacher_forcing=False)
    assert teacher["row_count"] == auto["row_count"] == 15

    window_rows = "\n".join(
        f"2024-05-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index},up"
        for index in range(8)
    )
    window_payload = ("date,symbol,open,close,volume,next_day_up\n" + window_rows + "\n").encode()
    status, window_upload, _ = client.upload(
        "windowed", window_payload, target="infer/data", name="window.csv"
    )
    assert status == 201, window_upload
    window_result = client.ok(
        "infer", workspace="windowed", input_file=window_upload["data"]["path"], teacher_forcing=False
    )
    # Eight raw rows become six complete three-row windows.
    assert window_result["row_count"] == 6
    assert "close_2" in window_result["columns"]


def test_inference_replays_the_models_own_preprocess_plan(client):
    from conftest import upload_dataset

    client.workspace("bound")
    upload_dataset(client, "bound")
    split = {
        "by": "column",
        "column": "part",
        "assign": {"train": "train", "verify": "verify", "test": "test"},
    }

    def preprocess(column: str) -> dict:
        return client.ok(
            "preprocess",
            workspace="bound",
            source="prices.csv",
            label="next_day_up",
            ids=["symbol"],
            steps=[
                {"type": "sort", "params": {"by": ["date", "symbol"]}},
                {
                    "type": "pandas",
                    "op": "assign",
                    "params": {"column": column, "expression": "close + 1"},
                },
                {"type": "split", "params": {"split": split}},
            ],
        )

    first = preprocess("recipe_a")
    assert "recipe_a" in first["tables"]["train"]["names"]
    trained = client.ok(
        "train",
        workspace="bound",
        algorithms=[
            {"library": "sklearn", "algorithm": "logistic_regression"},
            {"library": "sklearn", "algorithm": "random_forest", "params": {"n_estimators": 20}},
        ],
    )
    hashes = [model["hash"] for model in trained["models"]]
    client.ok("commit", workspace="bound", mode="hashes", model_hashes=hashes)

    # The workspace now has a different recipe; the models keep the first one.
    second = preprocess("recipe_b")
    assert "recipe_a" not in second["tables"]["train"]["names"]
    status, conflict = client.command(
        "infer", workspace="bound", table="test", model_hashes=[hashes[0]]
    )
    assert status == 400
    assert "different" in conflict["error"]["message"]
    assert "preprocessing recipe" in conflict["error"]["message"]

    rows = "\n".join(
        f"2024-04-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index}"
        for index in range(6)
    )
    payload = ("date,symbol,open,close,volume\n" + rows + "\n").encode()
    status, uploaded, _ = client.upload(
        "bound", payload, target="infer/data", name="bound.csv"
    )
    assert status == 201, uploaded
    result = client.ok(
        "infer",
        workspace="bound",
        input_file=uploaded["data"]["path"],
        model_hashes=hashes,
    )
    assert "recipe_a" in result["columns"]
    assert "recipe_b" not in result["columns"]
    assert result["columns"][-1] == "model_prediction"
    assert result["row_count"] == 6


def test_infer_file_does_not_need_the_current_handoff(client, service):
    trained = _trained(client, name="detached")
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="detached", mode="hashes", model_hashes=[digest])
    _client, setup, _config, _layout = service
    paths = setup["service"].existing("detached")
    paths.handoff.write_bytes(b"not a sqlite database")

    rows = "\n".join(
        f"2024-07-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index}"
        for index in range(6)
    )
    payload = ("date,symbol,open,close,volume\n" + rows + "\n").encode()
    status, uploaded, _ = client.upload(
        "detached", payload, target="infer/data", name="detached.csv"
    )
    assert status == 201, uploaded
    result = client.ok(
        "infer",
        workspace="detached",
        input_file=uploaded["data"]["path"],
        model_hashes=[digest],
    )
    assert result["row_count"] == 6
    assert result["columns"][-1] == "model_prediction"


def test_infer_voting_across_different_preprocess_recipes(client):
    prepare_workspace(client, name="mixed-shapes", window=2)
    windowed = client.ok(
        "train", workspace="mixed-shapes", library="sklearn", algorithm="logistic_regression"
    )
    window_hash = windowed["models"][0]["hash"]

    # The second recipe keeps every row; the first one had already collapsed
    # adjacent rows, so the two models cannot align their predictions by row.
    client.ok(
        "preprocess",
        workspace="mixed-shapes",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    plain = client.ok(
        "train", workspace="mixed-shapes", library="sklearn", algorithm="logistic_regression"
    )
    plain_hash = plain["models"][0]["hash"]
    client.ok(
        "commit",
        workspace="mixed-shapes",
        mode="hashes",
        model_hashes=[window_hash, plain_hash],
    )

    labels = ["up", "down", "up", "down", "up", "down", "up", "down"]
    rows = "\n".join(
        f"2024-06-{index + 1:02d},AAA,{100 + index},{101 + index},{500 + index},{labels[index]}"
        for index in range(8)
    )
    payload = ("date,symbol,open,close,volume,next_day_up\n" + rows + "\n").encode()
    status, uploaded, _ = client.upload(
        "mixed-shapes", payload, target="infer/data", name="mixed.csv"
    )
    assert status == 201, uploaded
    # `single` still validates that the selected models align by row.
    status, payload = client.command(
        "infer",
        workspace="mixed-shapes",
        input_file=uploaded["data"]["path"],
        model_hashes=[window_hash, plain_hash],
        teacher_forcing=False,
    )
    assert status == 400
    assert "different row counts" in payload["error"]["message"]

    status, payload = client.command(
        "infer",
        workspace="mixed-shapes",
        input_file=uploaded["data"]["path"],
        model_hashes=[window_hash, plain_hash],
        teacher_forcing=False,
        voting_strategy="majority",
    )
    assert status == 400
    assert "different preprocessing recipes" in payload["error"]["message"]


def test_models_view_reports_empty_source_without_applied_job(client, service):
    client.workspace("orphan")
    _client, setup, _config, _layout = service
    paths = setup["service"].existing("orphan")
    database = setup["service"].database(paths)
    database.ensure_schema()
    database.upsert_model(
        {
            "hash": "d" * 64,
            "library": "sklearn",
            "algorithm": "knn",
            "created_at": "2026-01-01T00:00:00",
        }
    )
    status, payload, _ = client.get("/v1/workspaces/orphan/models")
    assert status == 200
    row = payload["data"]["models"][0]
    assert row["applied_job"] == ""
    assert row["data_source"] == ""
