"""End-to-end tests for the read-only views and the event stream."""

from __future__ import annotations

import http.client
import json

from conftest import prepare_workspace


def test_read_only_views_and_events(client, service):
    _, setup, config, layout = service
    hub = setup["hub"]
    assert hub is not None

    client.workspace("empty")
    status, payload, _ = client.get("/v1/workspaces/empty/handoff")
    assert payload["data"]["has_handoff"] is False
    status, payload, _ = client.get("/v1/history", workspace="empty")
    assert status == 404
    status, payload, _ = client.get("/v1/workspaces/empty/jobs")
    assert payload["data"]["has_database"] is False
    status, payload, _ = client.get("/v1/workspaces/empty/inferences")
    assert payload["data"]["has_database"] is False
    status, payload, _ = client.get("/v1/workspaces/empty/search")
    assert payload["data"]["has_database"] is False
    status, payload, _ = client.get("/v1/workspaces/empty/scripts")
    assert payload["data"]["count"] == 0

    prepare_workspace(client)
    trained = client.ok(
        "train",
        workspace="demo",
        algorithms=[
            {"library": "sklearn", "algorithm": "logistic_regression"},
            {"library": "sklearn", "algorithm": "knn", "params": {"n_neighbors": 3}},
        ],
    )
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="demo", mode="all")

    status, payload, _ = client.get("/v1/history", workspace="demo", limit=5)
    data = payload["data"]
    assert data["total"] == 75
    assert len(data["items"]) == 5
    assert data["date_field"] == "date" and data["label_field"] == "next_day_up"
    assert data["items"][0]["split"] == "train"
    status, payload, _ = client.get("/v1/history", workspace="demo", limit=6, offset=42)
    page = payload["data"]
    assert page["total"] == 75 and page["offset"] == 42
    assert [item["split"] for item in page["items"]] == ["train"] * 3 + ["verify"] * 3
    status, payload, _ = client.get(
        "/v1/history", workspace="demo", start_date="2024-01-01", end_date="2024-01-05"
    )
    assert payload["data"]["total"] < 75
    # A timezone-qualified ISO bound is valid input.  It used to reach pandas
    # unchanged and raise TypeError against the naive hand-off dates, which the
    # server reported as a 500.
    status, payload, _ = client.get(
        "/v1/history", workspace="demo", start_date="2024-01-02T11:00:00+08:00"
    )
    assert status == 200
    assert payload["data"]["total"] > 0
    status, payload, _ = client.get(
        "/v1/history", workspace="demo", end_date="2024-01-04T23:00:00+08:00", limit=5
    )
    assert status == 200
    assert payload["data"]["total"] > 0
    # pandas parses "nan" into NaT instead of raising, which used to filter every
    # row out and look like an empty history instead of bad input.
    status, payload, _ = client.get("/v1/history", workspace="demo", start_date="nan")
    assert status == 400
    status, payload, _ = client.get("/v1/history", workspace="demo", end_date="nan")
    assert status == 400
    status, payload, _ = client.get("/v1/history", workspace="demo", limit=5, page=1)
    assert status == 400
    status, payload, _ = client.get("/v1/history", workspace="demo", limit=500)
    assert status == 400
    status, payload, _ = client.get("/v1/history", workspace="demo", limit="x")
    assert status == 400
    status, payload, _ = client.get("/v1/history")
    assert status == 400
    status, payload, _ = client.get("/v1/history", workspace="ghost")
    assert status == 404

    status, payload, _ = client.get("/v1/workspaces/demo/handoff", table="train", limit=3)
    data = payload["data"]
    assert data["has_handoff"] is True and data["total"] == 45
    assert data["label"] == "next_day_up"
    assert len(data["rows"]) == 3
    assert data["columns"][0]["name"] == "date"
    status, payload, _ = client.get("/v1/workspaces/demo/handoff", table="nope")
    assert status == 400

    status, payload, _ = client.get(f"/v1/workspaces/demo/models/{digest}/evaluation", split="train", limit=2)
    data = payload["data"]
    assert data["total"] == 45 and len(data["rows"]) == 2
    assert data["rows"][0]["correct"] in (True, False)

    status, payload, _ = client.get("/v1/workspaces/demo/dataset", name="prices.csv", rows=20)
    columns = {item["name"]: item for item in payload["data"]["columns"]}
    assert columns["symbol"]["kind"] == "category"
    assert columns["date"]["kind"] == "datetime"
    assert payload["data"]["rows_sampled"] == 20

    status, payload, _ = client.get("/v1/workspaces/demo/jobs", status="succeeded", limit=5)
    data = payload["data"]
    assert data["statuses"]["succeeded"] >= 1
    assert data["filtered_after_window"] is True
    status, payload, _ = client.get("/v1/workspaces/demo/jobs", status="nope")
    assert status == 400
    status, payload, _ = client.get("/v1/workspaces/demo/jobs", limit=1)
    assert len(payload["data"]["jobs"]) == 1

    result = client.ok("infer", workspace="demo", table="test", model_hashes=[digest])
    status, payload, _ = client.get("/v1/workspaces/demo/inferences", limit=1)
    assert payload["data"]["count"] >= 1
    assert payload["data"]["inferences"][0]["files"]["result"]["exists"] is True
    status, payload, _ = client.get("/v1/workspaces/demo/search")
    assert payload["data"]["count"] == 0

    # events -----------------------------------------------------------
    def open_stream():
        connection = http.client.HTTPConnection("127.0.0.1", client.port, timeout=10)
        connection.request("GET", "/v1/events")
        return connection, connection.getresponse()

    # a late subscriber first receives the ring, then live frames
    connection, response = open_stream()
    assert json.loads(response.readline()) == {"event": "ready", "protocol": "ndjson/1"}
    replayed = json.loads(response.readline())
    assert replayed["event"] in ("log", "progress", "result")
    hub.log("info", "hello from the test")
    found = False
    for _ in range(100):
        line = json.loads(response.readline())
        if line.get("message") == "hello from the test":
            found = True
            break
    assert found

    # three subscribers are the limit with four worker threads
    second_connection, second = open_stream()
    assert json.loads(second.readline())["event"] == "ready"
    third_connection, third = open_stream()
    assert json.loads(third.readline())["event"] == "ready"
    status, payload, _ = client.get("/v1/events")
    assert status == 429 and payload["error"]["code"] == "kResourceLimitExceeded"
    connection.close()
    second.close()
    third.close()
    second_connection.close()
    third_connection.close()

    status, payload, headers = client.request("HEAD", "/v1/events")
    assert status == 200
    assert headers["content-type"].startswith("application/x-ndjson")
