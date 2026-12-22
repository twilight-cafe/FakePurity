"""DELETE /v1/workspaces/:name/files removes exactly one dataset."""

from __future__ import annotations

from conftest import upload_dataset


def test_delete_file_removes_the_dataset(client):
    client.workspace("demo")
    upload_dataset(client)
    status, payload, _ = client.delete(
        "/v1/workspaces/demo/files?target=data&name=prices.csv"
    )
    assert status == 200, payload
    data = payload["data"]
    assert data["removed"] is True
    assert data["target"] == "data"
    assert data["name"] == "prices.csv"
    assert data["bytes"] > 0
    assert data["path"].endswith("prices.csv")

    inventory = client.get("/v1/workspaces/demo/inventory")[1]
    assert inventory["data"]["directories"]["data"]["file_count"] == 0


def test_delete_file_reports_a_missing_dataset(client):
    client.workspace("demo")
    status, payload, _ = client.delete(
        "/v1/workspaces/demo/files?target=data&name=absent.csv"
    )
    assert status == 404
    assert payload["error"]["code"] == "kNotFound"
    assert payload["error"]["message"] == "dataset 'absent.csv' does not exist"


def test_delete_file_only_accepts_the_data_target(client):
    client.workspace("demo")
    status, payload, _ = client.delete(
        "/v1/workspaces/demo/files?target=meta/scripts&name=step.py"
    )
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
    assert payload["error"]["message"] == "target 'meta/scripts' cannot be deleted"


def test_delete_file_requires_a_usable_name(client):
    client.workspace("demo")
    status, payload, _ = client.delete("/v1/workspaces/demo/files?target=data")
    assert status == 400
    assert "is not usable" in payload["error"]["message"]


def test_delete_file_strips_paths_and_reports_unknown_workspaces(client):
    client.workspace("demo")
    # only the basename survives, so the traversal cannot leave data/
    status, payload, _ = client.delete(
        "/v1/workspaces/demo/files?target=data&name=..%2Fmeta%2Fsettings.json"
    )
    assert status == 404
    assert payload["error"]["message"] == "dataset 'settings.json' does not exist"

    status, payload, _ = client.delete(
        "/v1/workspaces/ghost/files?target=data&name=prices.csv"
    )
    assert status == 404
    assert payload["error"]["code"] == "kNotFound"
