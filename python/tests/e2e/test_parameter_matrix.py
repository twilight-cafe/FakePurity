"""Per-parameter end-to-end coverage.

Every test here targets one declared option and asserts what the option *does*,
not only that the request succeeded.  The session gate in ``conftest.py``
compares ``SPECS`` and the router table with what the suite actually sent, so a
new option or route cannot be added without a case in this file (or in the
suite it belongs to).

Valid values are checked through their observable effect; invalid values are
checked through the documented error code, because a parameter the host silently
ignores is indistinguishable from one that works.
"""

from __future__ import annotations

from conftest import SPLIT_BY_PART, prepare_workspace, upload_dataset

SORT = {"type": "sort", "params": {"by": ["date", "symbol"]}}
SPLIT = {"type": "split", "params": {"split": SPLIT_BY_PART}}
SPLIT_RANDOM = {
    "type": "split",
    "params": {"split": {"by": "random", "train": 0.6, "verify": 0.2, "test": 0.2, "seed": 1}},
}
TWO_MODELS = [
    {"library": "sklearn", "algorithm": "logistic_regression"},
    {"library": "sklearn", "algorithm": "knn", "params": {"n_neighbors": 3}},
]


def _columns(document: dict) -> dict[str, str]:
    return {column["name"]: column["kind"] for column in document["parts"][0]["columns"]}


def _split_with_kind(client, name: str, text: str, kind: str) -> dict:
    client.workspace(name)
    status, payload, _ = client.upload(name, text.encode("utf-8"), name="typed.csv")
    assert status == 201, payload
    return client.ok(
        "preprocess",
        workspace=name,
        source="typed.csv",
        label="label",
        steps=[SPLIT_RANDOM],
        kind=kind,
    )


# --------------------------------------------------------------------------
# version / diagnose
# --------------------------------------------------------------------------


def test_version_short_selects_the_document(client) -> None:
    full = client.ok("version")
    assert {"version", "build", "major", "minor", "patch", "python", "text"} <= set(full)

    short = client.ok("version", short=True)
    assert set(short) == {"version"}
    assert short["version"] == full["version"]


def test_diagnose_takes_no_parameters(client) -> None:
    data = client.ok("diagnose")
    assert data["ok"] is True
    assert len(data["checks"]) >= 5
    assert all({"name", "ok"} <= set(check) for check in data["checks"])


# --------------------------------------------------------------------------
# settings: action + document
# --------------------------------------------------------------------------


def test_settings_action_and_document_round_trip(client) -> None:
    client.workspace("cfg")

    empty = client.ok("settings", workspace="cfg", action="get")
    assert empty["exists"] is False and empty["settings"] == {}

    document = {
        "search": {"strategy": "grid", "trials": 3},
        "infer": {"voting_strategy": "majority"},
    }
    written = client.ok("settings", workspace="cfg", action="set", document=document)
    assert written["exists"] is True
    assert written["settings"] == document
    assert written["keys"] == ["infer", "search"]

    stored = client.ok("settings", workspace="cfg")
    assert stored["exists"] is True and stored["settings"] == document


def test_settings_document_is_validated(client) -> None:
    client.workspace("cfg")

    status, payload = client.command("settings", workspace="cfg", action="set")
    assert status == 400 and "document" in payload["error"]["message"]

    status, payload = client.command(
        "settings", workspace="cfg", action="set", document=["not", "an", "object"]
    )
    assert status == 400 and "object" in payload["error"]["message"]

    status, payload = client.command(
        "settings", workspace="cfg", action="replace", document={"a": 1}
    )
    assert status == 400 and "action" in payload["error"]["message"]

    status, payload = client.command("settings", workspace="ghost", action="get")
    assert status == 404


# --------------------------------------------------------------------------
# workspace: description, if_exists, refresh, force, actions
# --------------------------------------------------------------------------


def test_workspace_actions_and_their_options(client) -> None:
    created = client.ok("workspace", action="create", name="alpha", description="first")
    assert created["description"] == "first"

    status, payload = client.command("workspace", action="create", name="alpha")
    assert status == 409 and payload["error"]["code"] == "kConflict"

    adopted = client.ok(
        "workspace", action="create", name="alpha", if_exists=True, description="ignored"
    )
    assert adopted["name"] == "alpha"
    assert adopted["description"] == "first"

    refreshed = client.ok("workspace", action="refresh", name="alpha")
    assert refreshed["name"] == "alpha" and refreshed["updated_at"]

    context = client.ok("workspace", action="context", name="alpha")
    assert context["name"] == "alpha" and "counts" in context

    inventory = client.ok("workspace", action="inventory", name="alpha")
    assert inventory["name"] == "alpha" and inventory["total_files"] >= 0

    upload_dataset(client, "alpha", name="prices.csv")
    status, payload = client.command("workspace", action="remove", name="alpha")
    assert status == 409

    removed = client.ok("workspace", action="remove", name="alpha", force=True)
    assert removed["removed"] is True

    status, payload = client.command("workspace", action="show", name="alpha")
    assert status == 404


def test_workspace_copy_clones_the_whole_directory(client) -> None:
    source = "copy-source"
    prepare_workspace(client, name=source)
    settings = {"train": {"algorithms": [{"library": "sklearn", "algorithm": "knn"}]}}
    client.ok("settings", workspace=source, action="set", document=settings)
    client.ok("train", workspace=source, library="sklearn", algorithm="logistic_regression")

    copied = client.ok(
        "workspace",
        action="copy",
        name=source,
        target="copy-target",
        description="cloned workspace",
    )
    assert copied["name"] == "copy-target"
    assert copied["description"] == "cloned workspace"
    assert copied["has_handoff"] is True

    status, payload, _ = client.get("/v1/workspaces/copy-target/models")
    assert status == 200 and payload["data"]["count"] == 1
    status, payload, _ = client.get("/v1/workspaces/copy-target/handoff", table="train", limit=1)
    assert status == 200 and payload["data"]["total"] > 0
    stored = client.ok("settings", workspace="copy-target")
    assert stored["settings"] == settings
    inventory = client.ok("workspace", action="inventory", name="copy-target")
    names = [file["name"] for file in inventory["directories"]["data"]["files"]]
    assert "data/prices.csv" in names

    # The source is untouched; the same target is not copied twice.
    status, payload, _ = client.get("/v1/workspaces/copy-source/models")
    assert status == 200 and payload["data"]["count"] == 1
    duplicate = client.command("workspace", action="copy", name=source, target="copy-target")
    assert duplicate[0] == 409 and duplicate[1]["error"]["code"] == "kConflict"

    same = client.command("workspace", action="copy", name=source, target=source)
    assert same[0] == 409 and same[1]["error"]["code"] == "kConflict"
    missing_target = client.command("workspace", action="copy", name=source)
    assert missing_target[0] == 400 and "target" in missing_target[1]["error"]["message"]
    missing_source = client.command("workspace", action="copy", name="ghost", target="ghost-copy")
    assert missing_source[0] == 404


# --------------------------------------------------------------------------
# preprocess: kind + seed
# --------------------------------------------------------------------------


NUMERIC_CSV = "a,b,label\n" + "\n".join(
    f"{index}.5,{index * 2},{index % 2}" for index in range(20)
) + "\n"
BOOLEAN_CSV = "flag,other,label\n" + "\n".join(
    "true,false,true" if index % 2 else "false,true,false" for index in range(20)
) + "\n"
DATETIME_CSV = "when,other,label\n" + "\n".join(
    f"2024-01-{index + 1:02d},2024-02-{index + 1:02d},2024-03-{index + 1:02d}"
    for index in range(20)
) + "\n"
CATEGORY_CSV = "cat,other,label\n" + "\n".join(
    f"red,circle,{'up' if index % 2 else 'down'}" for index in range(20)
) + "\n"
TEXT_CSV = "note,other,label\n" + "\n".join(
    f"row-{index}-{'x' * 12},tag-{index}-{'y' * 12},class-{index}-{'z' * 12}"
    for index in range(20)
) + "\n"


def test_preprocess_kind_forces_every_column(client) -> None:
    for kind, text in (
        ("numeric", NUMERIC_CSV),
        ("boolean", BOOLEAN_CSV),
        ("datetime", DATETIME_CSV),
        ("category", CATEGORY_CSV),
        ("text", TEXT_CSV),
    ):
        data = _split_with_kind(client, f"kind-{kind}", text, kind)
        kinds = _columns(data)
        assert len(kinds) == 3, kinds
        assert set(kinds.values()) == {kind}, (kind, kinds)


def test_preprocess_rejects_an_unknown_kind(client) -> None:
    client.workspace("bad-kind")
    upload_dataset(client, "bad-kind")
    status, payload = client.command(
        "preprocess",
        workspace="bad-kind",
        source="prices.csv",
        label="next_day_up",
        steps=[SPLIT],
        kind="mystery",
    )
    assert status == 400
    assert payload["error"]["code"] == "kInvalidArgument"
    assert "parameter 'kind' must be one of" in payload["error"]["message"]


def test_preprocess_seed_is_recorded_in_the_result(client) -> None:
    client.workspace("seeded")
    upload_dataset(client, "seeded")
    data = client.ok(
        "preprocess",
        workspace="seeded",
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        seed=42,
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
                        "seed": 42,
                    }
                },
            },
        ],
    )
    assert data["seed"] == 42
    assert sum(data["split"]["counts"].values()) == 75


# --------------------------------------------------------------------------
# train: threads
# --------------------------------------------------------------------------


def test_train_threads_is_echoed_and_bounded(client) -> None:
    prepare_workspace(client)
    result = client.ok(
        "train",
        workspace="demo",
        library="sklearn",
        algorithm="logistic_regression",
        threads=2,
        seed=1,
    )
    assert result["threads"] == 2

    for invalid in (-1, 257):
        status, payload = client.command(
            "train", workspace="demo", library="sklearn", algorithm="knn", threads=invalid
        )
        assert status == 400, invalid
        assert "threads" in payload["error"]["message"]


# --------------------------------------------------------------------------
# hyper-search: time_limit_seconds + threads
# --------------------------------------------------------------------------


def test_search_stops_at_the_time_limit(client) -> None:
    prepare_workspace(client)
    data = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="random",
        trials=2000,
        time_limit_seconds=1,
        seed=3,
        space={"n_neighbors": {"min": 1, "max": 9, "step": 1}},
    )
    assert 1 <= data["trials"] < 2000
    assert data["best"]["score"] is not None

    status, payload = client.command(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        time_limit_seconds=-1,
    )
    assert status == 400 and "time_limit_seconds" in payload["error"]["message"]


def test_search_threads_is_bounded(client) -> None:
    prepare_workspace(client)
    data = client.ok(
        "hyper-search",
        workspace="demo",
        library="sklearn",
        algorithm="knn",
        strategy="grid",
        trials=2,
        threads=2,
        space={"n_neighbors": {"choices": [3, 5]}},
    )
    assert data["model"]["hash"]

    status, payload = client.command(
        "hyper-search", workspace="demo", library="sklearn", algorithm="knn", threads=300
    )
    assert status == 400 and "threads" in payload["error"]["message"]


# --------------------------------------------------------------------------
# commit / infer: option variants
# --------------------------------------------------------------------------


def test_infer_weights_accept_a_mapping_and_teacher_forcing_off(client) -> None:
    prepare_workspace(client)
    trained = client.ok("train", workspace="demo", algorithms=TWO_MODELS)
    hashes = [model["hash"] for model in trained["models"]]
    client.ok("commit", workspace="demo", mode="all")

    mapped = client.ok(
        "infer",
        workspace="demo",
        table="test",
        model_hashes=hashes,
        voting_strategy="weighted_average",
        weights={hashes[0]: 2.5, hashes[1]: 1},
        teacher_forcing=False,
    )
    assert mapped["weights"][hashes[0]] == 2.5
    assert mapped["weights"][hashes[1]] == 1.0
    assert mapped["row_count"] == 15

    status, payload = client.command(
        "infer",
        workspace="demo",
        table="test",
        model_hashes=hashes,
        voting_strategy="weighted_average",
        weights={hashes[0]: 1},
    )
    assert status == 400 and "weights has no entry" in payload["error"]["message"]


def test_commit_filter_and_best_cover_every_mode(client) -> None:
    prepare_workspace(client)
    client.ok("train", workspace="demo", algorithms=TWO_MODELS)

    best = client.ok("commit", workspace="demo", mode="best")
    assert len(best["committed"]) == 2

    everything = client.ok("commit", workspace="demo", mode="all")
    assert everything["committed_count"] == 2

    filtered = client.ok(
        "commit", workspace="demo", mode="filter", filter_expression="verify.accuracy >= 0.0"
    )
    assert len(filtered["committed"]) == 2

    hashed = client.ok(
        "commit",
        workspace="demo",
        mode="hashes",
        model_hashes=[everything["committed"][0]],
    )
    assert hashed["committed"] == [everything["committed"][0]]


# --------------------------------------------------------------------------
# routes that no other suite touches
# --------------------------------------------------------------------------


def test_capabilities_route_describes_the_python_host(client) -> None:
    status, document, _ = client.get("/v1/capabilities")
    assert status == 200
    data = document["data"]
    assert data["host"] == "python"
    assert data["model_format"] == "fakedream-model/2"
    assert data["algorithms"]
    assert data["preprocessing"]["engine"].startswith("pandas/")
    assert data["devices"]["cpu"] is True
    devices = {device for entry in data["algorithms"] for device in entry["devices"]}
    assert devices <= {"cpu", "cuda"}


def test_delete_dataset_file_route(client) -> None:
    name = "files"
    client.workspace(name)
    upload_dataset(client, name)

    status, payload, _ = client.request(
        "DELETE", f"/v1/workspaces/{name}/files?target=data&name=prices.csv"
    )
    assert status == 200
    assert payload["data"]["removed"] is True
    assert payload["data"]["name"] == "prices.csv"

    status, payload, _ = client.request(
        "DELETE", f"/v1/workspaces/{name}/files?target=data&name=prices.csv"
    )
    assert status == 404 and payload["error"]["code"] == "kNotFound"

    upload_dataset(client, name)
    status, payload, _ = client.request(
        "DELETE", f"/v1/workspaces/{name}/files?target=infer/data&name=prices.csv"
    )
    assert status == 400
    assert "only a file in data/" in payload["error"]["detail"]

    status, payload, _ = client.request(
        "DELETE", "/v1/workspaces/ghost/files?target=data&name=prices.csv"
    )
    assert status == 404


# --------------------------------------------------------------------------
# shape of the input file itself
# --------------------------------------------------------------------------


def test_csv_blank_lines_are_not_rows(client) -> None:
    name = client.workspace("csv-shape")
    status, payload, _ = client.upload(
        name, b"a,b\n1,2\n\n3,4\n\n", name="padded.csv"
    )
    assert status == 201, payload

    status, document, _ = client.get(f"/v1/workspaces/{name}/dataset?name=padded.csv")
    assert status == 200
    # The trailing blank line used to become an all-null row.
    assert document["data"]["rows_sampled"] == 2
    assert all(column["nulls"] == 0 for column in document["data"]["columns"])

    for delimiter in ('"', "\n", "\r", "\x00"):
        status, payload = client.command(
            "preprocess",
            workspace=name,
            source="padded.csv",
            label="b",
            delimiter=delimiter,
            steps=[
                {
                    "type": "split",
                    "params": {
                        "split": {"by": "random", "train": 0.5, "verify": 0.25, "test": 0.25}
                    },
                }
            ],
        )
        assert status == 400, repr(delimiter)
        assert payload["error"]["code"] == "kInvalidArgument"
        assert "cannot be used" in payload["error"]["message"]


def test_a_null_option_means_not_provided(client) -> None:
    # A JSON null must fall back to the default instead of becoming "None".
    data = prepare_workspace(client, name="nulls", window=None)
    assert data["window"] == 1
    assert "bootstrap" not in data
