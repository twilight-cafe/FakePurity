"""End-to-end tests for the HTTP surface, workspaces and uploads."""

from __future__ import annotations

import json

from conftest import dataset_csv


def test_system_endpoints_and_command_envelope(client):
    status, payload, headers = client.get("/v1/health")
    assert status == 200 and payload["data"]["status"] == "ok"
    assert headers["access-control-allow-origin"] == "*"

    status, payload, _ = client.get("/v1/version")
    assert payload["data"]["major"] >= 1

    status, payload, _ = client.get("/v1/commands")
    commands = {item["name"] for item in payload["data"]["commands"]}
    assert {"preprocess", "train", "hyper-search", "commit", "infer"} <= commands
    preprocess = next(
        item for item in payload["data"]["commands"] if item["name"] == "preprocess"
    )
    assert preprocess["scope_workspace"] is True
    assert preprocess["synopsis"].startswith("preprocess")

    status, payload, _ = client.get("/v1/help")
    assert "hyper-search" in payload["data"]["text"]
    status, payload, _ = client.get("/v1/help", command="infer")
    assert "--voting_strategy" in payload["data"]["text"]
    status, payload, _ = client.get("/v1/help", command="nope")
    assert status == 400

    status, payload, _ = client.get("/v1/nowhere")
    assert status == 404 and payload["error"]["code"] == "kNotFound"

    status, payload, headers = client.post("/v1/health", json_body={})
    assert status == 405 and headers["allow"].startswith("GET")

    status, _, headers = client.request("OPTIONS", "/v1/command")
    assert status == 204 and "POST" in headers["access-control-allow-methods"]

    # command channel ---------------------------------------------------
    status, payload = client.command("version", short=True)
    assert status == 200 and payload["data"]["version"]

    status, payload = client.command("nope")
    assert status == 400 and payload["error"]["code"] == "kInvalidArgument"

    status, payload, _ = client.request(
        "POST", "/v1/command", body=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert status == 400 and payload["error"]["code"] == "kParseError"

    status, payload, _ = client.request(
        "POST", "/v1/command", json_body=[1, 2]
    )
    assert status == 400

    status, payload = client.command("version", bogus=1)
    assert status == 200
    assert any("bogus" in warning for warning in payload["data"]["warnings"])

    # config ------------------------------------------------------------
    status, payload = client.command("config")
    keys = {entry["key"] for entry in payload["data"]["entries"]}
    assert {"server.port", "logging.level", "sandbox.timeout_seconds"} <= keys
    status, payload = client.command("config", key="server.port")
    assert payload["data"]["value"] == 8899
    status, payload = client.command("config", key="nope.nope")
    assert status == 404

    status, payload = client.command("config-set", set=["logging.level=debug", "tool.threads=2"])
    assert status == 200, payload
    assert len(payload["data"]["applied"]) == 2
    status, payload = client.command("config", key="tool.threads")
    assert payload["data"]["value"] == 2

    status, payload = client.command("config-set", set=["nope=1"])
    assert status == 404
    status, payload = client.command("config-set", set=["logging.level=shout"])
    assert status == 400
    status, payload = client.command("config-set", set=["broken"])
    assert status == 400
    # An integer string longer than CPython's 4300-digit conversion limit used to
    # raise a bare ValueError out of the setting parser (a 500).
    status, payload = client.command("config-set", set=["server.port=" + "9" * 5000])
    assert status == 400 and "integer" in payload["error"]["message"]

    status, payload = client.command("diagnose")
    assert payload["data"]["ok"] is True
    assert len(payload["data"]["checks"]) >= 5


def test_workspace_lifecycle(client):
    status, payload, _ = client.post("/v1/workspaces", {"name": "alpha", "description": "first"})
    assert status == 201
    assert payload["data"]["stage"]["name"] == "empty"

    status, payload, _ = client.post("/v1/workspaces", {"name": "alpha"})
    assert status == 409 and payload["error"]["code"] == "kConflict"

    status, payload, _ = client.post("/v1/workspaces", {"name": "alpha", "if_exists": True})
    assert status == 201 and payload["data"]["description"] == "first"

    for bad in ("../evil", "a/b", "con", "x" * 65, "name."):
        status, payload, _ = client.post("/v1/workspaces", {"name": bad})
        assert status == 400, bad

    status, payload, _ = client.get("/v1/workspaces")
    names = {entry["name"] for entry in payload["data"]["workspaces"]}
    assert {"default", "alpha"} <= names
    assert payload["data"]["default_workspace"] == "default"

    status, payload, _ = client.get("/v1/workspaces/alpha")
    assert payload["data"]["has_metadata"] is True
    status, payload, _ = client.get("/v1/workspaces/alpha/context")
    assert payload["data"]["name"] == "alpha"

    status, payload, _ = client.get("/v1/workspaces/alpha/inventory")
    assert payload["data"]["total_files"] >= 1

    status, payload, _ = client.get("/v1/workspaces/alpha/files?target=data")
    assert status == 200
    assert payload["data"]["target"] == "data"
    assert payload["data"]["files"] == []
    status, payload, _ = client.get("/v1/workspaces/alpha/files?target=nope")
    assert status == 400
    status, payload, _ = client.get("/v1/workspaces/alpha/files", target="meta/scripts")
    assert status == 200
    assert payload["data"]["target"] == "meta/scripts"

    status, payload = client.command("workspace", action="show", name="alpha", refresh=True)
    assert payload["data"]["updated_at"]
    status, payload = client.command("workspace", action="list")
    assert payload["data"]["count"] >= 2
    status, payload = client.command("workspace", action="inventory", name="alpha")
    assert "directories" in payload["data"]
    status, payload = client.command("workspace", action="nope", name="alpha")
    assert status == 400
    status, payload = client.command("workspace", action="show", name="ghost")
    assert status == 404
    status, payload = client.command("workspace", action="create", name="beta", description="second")
    assert payload["data"]["name"] == "beta"


def test_workspace_delete_guard(client):
    client.workspace("trash")
    client.upload("trash", dataset_csv().encode(), name="prices.csv")
    status, payload, _ = client.delete("/v1/workspaces/trash")
    assert status == 409 and "file" in payload["error"]["message"]
    status, payload = client.command("workspace", action="remove", name="trash")
    assert status == 409
    status, payload = client.command("workspace", action="remove", name="trash", force=True)
    assert status == 200 and payload["data"]["removed"] is True
    status, payload, _ = client.get("/v1/workspaces/trash")
    assert status == 404

    status, payload, _ = client.delete("/v1/workspaces/default")
    assert status == 409
    status, payload, _ = client.delete("/v1/workspaces/default?force=1")
    assert status == 200


def test_method_handling_keeps_the_json_envelope(client):
    status, payload, headers = client.request("HEAD", "/v1/health")
    assert status == 200
    assert payload == b""
    status, get_payload, get_headers = client.get("/v1/health")
    assert status == 200
    assert headers["content-length"] == get_headers["content-length"]

    for method in ("PUT", "PATCH", "TRACE", "CONNECT"):
        status, payload, headers = client.request(method, "/v1/health")
        assert status == 405, method
        assert payload["error"]["code"] == "kInvalidArgument"
        assert "GET" in headers["allow"]


def test_upload_rules(client):
    client.workspace("files")
    data = dataset_csv().encode()
    status, payload, _ = client.upload("files", data, name="prices.csv")
    assert status == 201
    assert payload["data"]["created"] is True and payload["data"]["sha256"]

    status, payload, _ = client.upload("files", data, name="prices.csv")
    assert status == 409

    status, payload, _ = client.upload("files", data, name="prices.csv", overwrite=True)
    assert status == 201 and payload["data"]["replaced"] is True

    status, payload, _ = client.upload("files", data, name="../escape.csv")
    assert status == 201
    assert payload["data"]["name"] == "escape.csv"

    status, payload, _ = client.upload("files", b"", name="empty.csv")
    assert status == 400

    for name in ("a\x00b.csv", "a\nb.csv", "a\tb.csv", "a\x7fb.csv"):
        status, payload, _ = client.upload("files", b"a\n1\n", name=name)
        assert status == 400, repr(name)
        assert payload["error"]["code"] == "kInvalidArgument"
        assert "control characters" in payload["error"]["message"]

    # Names Windows would rewrite, or that no filesystem can hold, are rejected
    # before the write instead of failing inside it with an internal error.
    status, payload, _ = client.upload("files", b"a\n1\n", name="trail.")
    assert status == 400
    assert "ends with a dot" in payload["error"]["message"]

    # The startup sweep treats ``.tmp-*`` as its own crash leftovers, so an
    # upload with that prefix would silently disappear on the next start.
    status, payload, _ = client.upload("files", b"a\n1\n", name=".tmp-prices.csv")
    assert status == 400
    assert "temporary prefix" in payload["error"]["message"]

    status, payload, _ = client.upload("files", b"a\n1\n", name="x" * 256 + ".csv")
    assert status == 400
    assert "too long" in payload["error"]["message"]

    status, payload, _ = client.upload(
        "files", b"a\n1\n", name="x" * 200 + ".csv"
    )
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
    assert "characters long" in payload["error"]["message"]

    status, payload, _ = client.upload("files", data, target="elsewhere", name="x.csv")
    assert status == 400

    status, payload, _ = client.upload("files", b"print(1)\n", target="meta/scripts", name="step.py.txt")
    assert status == 400
    status, payload, _ = client.upload("files", b"print(1)\n", target="meta/scripts", name="step.py")
    assert status == 201
    status, payload, _ = client.upload("files", b"print(1)\n", target="meta/scripts", name="step.py")
    assert status == 409
    status, payload, _ = client.upload(
        "files", b"print(2)\n", target="meta/scripts", name="step.py", overwrite=True
    )
    assert status == 201

    status, payload, _ = client.upload("files", b"a,b\n1,2\n", target="infer/data", name="input.csv")
    assert status == 201 and payload["data"]["created"] is True
    status, payload, _ = client.upload("files", b"a,b\n1,2\n", target="infer/data", name="input.csv")
    assert status == 201 and payload["data"]["created"] is False

    status, payload, _ = client.upload("ghost", b"x", name="x.csv")
    assert status == 404

    status, payload, _ = client.get("/v1/workspaces/files/dataset", name="prices.csv", rows=10)
    assert payload["data"]["rows_sampled"] == 10
    status, payload, _ = client.get("/v1/workspaces/files/dataset", name="prices.csv", rows=0)
    assert status == 400
    status, payload, _ = client.get("/v1/workspaces/files/dataset", name="nope.csv")
    assert status == 404
