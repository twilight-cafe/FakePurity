"""Command-level tests for branches that are awkward to reach through a full run."""

from __future__ import annotations

from conftest import SPLIT_BY_PART, prepare_workspace, upload_dataset


def test_workspace_command_branches(client):
    client.workspace("demo")
    status, payload = client.command("workspace", action="remove", name="default")
    assert status == 409
    status, payload = client.command("workspace", action="refresh", name="demo")
    assert status == 200 and payload["data"]["name"] == "demo"
    status, payload = client.command("workspace", action="create", name="demo")
    assert status == 409
    status, payload = client.command("workspace", action="create", name="demo", if_exists=True)
    assert status == 200


def test_preprocess_command_branches(client):
    client.workspace("demo")
    upload_dataset(client, "demo")
    split = {"type": "split", "params": {"split": SPLIT_BY_PART}}
    base = {
        "workspace": "demo",
        "steps": [{"type": "sort", "params": {"by": ["date"]}}, split],
    }

    status, payload = client.command("preprocess", **base)
    assert status == 400 and "source" in payload["error"]["message"]

    status, payload = client.command("preprocess", action="transform", **base)
    assert status == 400 and "action" in payload["error"]["message"]

    status, payload = client.command("preprocess", action="split", **base)
    assert status == 400 and "action" in payload["error"]["message"]

    planned = client.command(
        "preprocess",
        workspace="demo",
        source="prices.csv",
        label="next_day_up",
        action="plan",
        steps=base["steps"],
    )
    assert planned[0] == 200 and planned[1]["data"]["plan"] is True

    status, payload = client.command(
        "preprocess",
        workspace="demo",
        source="prices.csv",
        label="next_day_up",
        steps=base["steps"],
    )
    assert status == 200, payload

    # The removed two-stage arguments are no longer declared; the binder reports
    # them as warnings instead of silently treating them as flow options.
    status, payload = client.command(
        "preprocess",
        workspace="demo",
        source="prices.csv",
        label="next_day_up",
        mode="files",
        steps=base["steps"],
    )
    assert status == 200, payload
    assert any("mode" in warning for warning in payload["data"]["warnings"])


def test_train_and_commit_branches(client):
    prepare_workspace(client)
    status, payload = client.command("train", workspace="demo", algorithms=[])
    assert status == 400
    status, payload = client.command("train", workspace="demo", algorithms=[1])
    assert status == 400
    status, payload = client.command(
        "train", workspace="demo", algorithms=[{"library": "sklearn"}]
    )
    assert status == 400
    # An entry whose library or algorithm is a list is unhashable, and the
    # catalogue lookup raised TypeError out of the command (a 500).
    status, payload = client.command(
        "train", workspace="demo", algorithms=[{"library": ["sklearn"], "algorithm": "knn"}]
    )
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
    status, payload = client.command(
        "train", workspace="demo", algorithms=[{"library": "sklearn", "algorithm": {"name": "knn"}}]
    )
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
    status, payload = client.command("train", workspace="demo", library="sklearn", algorithm="knn", params=[])
    assert status == 400

    trained = client.ok("train", workspace="demo", library="sklearn", algorithm="knn")
    assert trained["models"][0]["hash"]
    status, payload = client.command("commit", workspace="demo", mode="filter")
    assert status == 400 and "filter_expression" in payload["error"]["message"]
    status, payload = client.command("commit", workspace="demo", mode="hashes", model_hashes=["a" * 64])
    assert status == 404
    status, payload = client.command("commit", workspace="ghost")
    assert status == 404


def test_infer_command_branches(client):
    prepare_workspace(client)
    trained = client.ok("train", workspace="demo", library="sklearn", algorithm="knn")
    client.ok(
        "commit", workspace="demo", mode="hashes", model_hashes=[trained["models"][0]["hash"]]
    )
    status, payload = client.command("infer", workspace="demo")
    assert status == 400
    status, payload = client.command("infer", workspace="demo", table="test", model_hashes=[])
    assert status == 200
    status, payload = client.command("infer", workspace="demo", table="test", weights={"x": 1})
    assert status == 400


# --------------------------------------------------------------------------
# workspace settings
# --------------------------------------------------------------------------


def test_settings_start_empty_and_round_trip_per_workspace(client):
    client.workspace("alpha")
    client.workspace("beta")

    status, payload = client.command("settings", workspace="alpha")
    assert status == 200
    assert payload["data"]["settings"] == {}
    assert payload["data"]["exists"] is False
    assert "no settings" in payload["data"]["text"]

    recipe = {
        "search": {"enabled": True, "windows": [2, 4], "algorithms": ["gbdt", "knn"]},
        "infer": {"voting_strategy": "majority", "teacher_forcing": False},
    }
    saved = client.ok("settings", workspace="alpha", action="set", document=recipe)
    assert saved["settings"] == recipe
    assert saved["exists"] is True
    assert saved["keys"] == ["infer", "search"]
    assert saved["path"].endswith("meta\\settings.json") or saved["path"].endswith(
        "meta/settings.json"
    )

    read_back = client.ok("settings", workspace="alpha")
    assert read_back["exists"] is True
    assert read_back["settings"] == recipe
    assert '"voting_strategy": "majority"' in read_back["text"]

    untouched = client.ok("settings", workspace="beta")
    assert untouched["exists"] is False and untouched["settings"] == {}


def test_settings_set_replaces_the_whole_document(client):
    client.workspace("swap")
    client.ok("settings", workspace="swap", action="set", document={"a": 1, "b": {"nested": True}})
    client.ok("settings", workspace="swap", action="set", document={"c": "only"})
    assert client.ok("settings", workspace="swap")["settings"] == {"c": "only"}

    empty = client.ok("settings", workspace="swap", action="set", document={})
    assert empty["settings"] == {} and empty["keys"] == []
    assert client.ok("settings", workspace="swap")["settings"] == {}


def test_settings_rejects_an_unknown_action_and_a_bad_document(client):
    client.workspace("strict")

    status, payload = client.command("settings", workspace="strict", action="merge")
    assert status == 400
    assert "action" in payload["error"]["message"]

    status, payload = client.command("settings", workspace="strict", action="set")
    assert status == 400
    assert "document" in payload["error"]["message"]

    status, payload = client.command(
        "settings", workspace="strict", action="set", document=["not", "an", "object"]
    )
    assert status == 400
    assert "JSON object" in payload["error"]["message"]

    status, payload = client.command("settings", workspace="strict", action="set", document="text")
    assert status == 400

    assert client.ok("settings", workspace="strict")["exists"] is False


def test_settings_needs_a_workspace_that_exists(client):
    status, payload = client.command("settings", action="get")
    assert status == 400
    assert "needs a workspace" in payload["error"]["message"]

    status, payload = client.command("settings", workspace="missing", action="get")
    assert status == 404


def test_settings_reports_a_corrupt_or_non_object_file(service):
    client, _, _, layout = service
    paths = layout.init_workspace("damaged", "settings fixture")

    # A damaged document reads as "nothing saved" instead of blocking the page,
    # and action=set replaces it.
    paths.settings.write_text("{", encoding="utf-8")
    status, payload = client.command("settings", workspace="damaged")
    assert status == 200
    assert payload["data"]["settings"] == {}
    assert payload["data"]["exists"] is False
    assert "unreadable" in payload["data"]["text"]

    status, payload = client.command(
        "settings", workspace="damaged", action="set", document={"x": 1}
    )
    assert status == 200
    assert payload["data"]["settings"] == {"x": 1}

    paths.settings.write_text("[1, 2]", encoding="utf-8")
    status, payload = client.command("settings", workspace="damaged")
    assert status == 200
    assert payload["data"]["settings"] == {}
    assert "not a JSON object" in payload["data"]["text"]


def test_settings_write_failure_is_reported(service):
    client, _, _, layout = service
    paths = layout.init_workspace("readonly", "settings fixture")
    paths.settings.mkdir()

    status, payload = client.command(
        "settings", workspace="readonly", action="set", document={"x": 1}
    )
    assert status == 500
    assert payload["error"]["code"] == "kIoError"
    assert "cannot be written" in payload["error"]["message"]


def test_settings_is_registered_as_a_workspace_command(client):
    _, catalog, _ = client.get("/v1/commands")
    spec = next(item for item in catalog["data"]["commands"] if item["name"] == "settings")
    assert spec["scope_workspace"] is True
    assert [option["name"] for option in spec["options"]] == ["action", "document"]
    assert spec["options"][0]["choices"] == ["get", "set"]
    assert spec["options"][0]["default"] == "get"

    _, help_text, _ = client.get("/v1/help", command="settings")
    assert "meta/settings.json" in help_text["data"]["text"]
