"""Unit tests for the database, the event hub, the workspace service and command specs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakedream.config import load_config
from fakedream.core import WorkspaceService, job_scope
from fakedream.db import Database, decode_json
from fakedream.errors import CommandError, ErrorCode
from fakedream.events import EventHub, JobLog, Subscriber, encode
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging
from fakedream.spec import ParamSpec, coerce_document, find_spec
from fakedream.commands.spec import ArgSpec, CommandSpec, help_text
from fakedream.times import now_iso


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    db = Database(tmp_path / "fakedream.db")
    db.ensure_schema()
    return db


def test_database_jobs(database: Database):
    assert database.exists is True
    database.insert_job("j1", "train", "run", now_iso(), {"a": 1}, "log/j1.ndjson")
    row = database.job("j1")
    assert row["status"] == "running"
    assert json.loads(row["params_json"]) == {"a": 1}
    database.finish_job("j1", now_iso(), {"ok": True})
    assert database.job("j1")["status"] == "succeeded"
    assert database.latest_job("train")["job_id"] == "j1"
    assert database.latest_job("preprocess") is None

    database.insert_job("j2", "preprocess", "", now_iso(), {}, "log/j2.ndjson")
    database.fail_job("j2", now_iso(), "kTrainingFailed", "boom")
    assert database.job("j2")["error_code"] == "kTrainingFailed"
    assert database.job_counts()["failed"] == 1
    assert len(database.jobs(status="succeeded")) == 1
    assert len(database.jobs(limit=1)) == 1
    assert len(database.jobs(offset=1)) == 1

    database.insert_job("j3", "train", "", now_iso(), {}, "log/j3.ndjson")
    database.cancel_job("j3", now_iso())
    assert database.job("j3")["status"] == "cancelled"
    assert database.recover_running_jobs(now_iso()) == 0
    database.insert_job("j4", "train", "", now_iso(), {}, "log/j4.ndjson")
    assert database.recover_running_jobs(now_iso()) == 1
    assert database.job("j4")["error_message"] == "interrupted"


def test_database_models(database: Database):
    record = {
        "hash": "a" * 64,
        "library": "sklearn",
        "algorithm": "knn",
        "applied_job": "p1",
        "trained_job": "t1",
        "params_json": "{}",
        "metrics_json": json.dumps({"verify": {"accuracy": 0.5}}),
        "columns_json": "[]",
        "labels_json": json.dumps(["a", "b"]),
        "created_at": now_iso(),
        "file_bytes": 10,
    }
    database.upsert_model(record)
    database.upsert_model({**record, "trained_job": "t2", "is_best": 1, "search_job": "s1"})
    row = database.model("a" * 64)
    assert row["trained_job"] == "t1"
    assert row["is_best"] == 1
    assert row["search_job"] == "s1"
    assert len(database.models(algorithm="knn")) == 1
    assert database.models(algorithm="svm") == []
    assert len(database.models(committed=False)) == 1
    assert database.commit_models(["a" * 64], now_iso()) == 1
    assert database.committed_count() == 1
    assert database.models(committed=True)[0]["committed"] == 1
    assert database.models(is_best=True)
    assert database.models(search_job="s1")
    assert database.model("b" * 64) is None


def test_database_columns_scripts_splits(database: Database):
    columns = [
        {"ordinal": 0, "name": "x", "role": "feature", "kind": "numeric"},
        {"ordinal": 1, "name": "y", "role": "label", "kind": "category", "params": {"a": 1}},
    ]
    database.insert_columns("j1", columns)
    loaded = database.columns_for_job("j1")
    assert loaded[0]["name"] == "x"
    assert loaded[1]["params"] == {"a": 1}
    database.copy_columns("j1", "j2")
    assert database.columns_for_job("j2") == loaded
    database.copy_columns("missing", "j3")
    assert database.columns_for_job("j3") == []

    database.insert_scripts(
        "j1",
        [
            {
                "index": 0,
                "script_hash": "h",
                "source_name": "a.py",
                "source_text": "print(1)",
            }
        ],
    )
    assert database.scripts_for_job("j1")[0]["source_text"] == "print(1)"

    database.insert_splits(
        "j1", [{"name": "train", "rows": 3, "columns": 2, "criteria": {"a": 1}, "source": "x"}]
    )
    splits = database.splits_for_job("j1")
    assert splits[0]["rows"] == 3
    assert json.loads(splits[0]["criteria_json"]) == {"a": 1}


def test_database_inference_and_trials(database: Database):
    record = {
        "result_hash": "r" * 64,
        "model_hash": "m" * 64,
        "input_hash": "i" * 64,
        "input_name": "in.csv",
        "job_id": "j",
        "row_count": 2,
        "columns_json": '["a"]',
        "weights_json": "{}",
        "created_at": now_iso(),
    }
    database.insert_inference(record)
    database.insert_inference(record)
    assert database.inference_count() == 1
    assert database.inferences()[0]["input_name"] == "in.csv"
    assert database.inferences(limit=1, offset=0)
    assert database.inference_for_result("r" * 64)
    assert database.inference_for_result("z" * 64) == []

    database.insert_trial(
        "j1",
        {"trial": 1, "strategy": "random", "score": 0.5, "params": {"a": 1}, "duration_ms": 2},
    )
    database.insert_trial(
        "j1", {"trial": 2, "strategy": "random", "score": None, "status": "failed", "error": "boom"}
    )
    trials = database.trials("j1")
    assert len(trials) == 2
    assert trials[1]["status"] == "failed"
    assert database.trial_count("j1") == 2
    assert database.trials("j1", limit=1)
    assert database.trial_count("nope") == 0
    assert decode_json('{"a":1}') == {"a": 1}
    assert decode_json("{") is None
    assert decode_json("") is None
    assert decode_json("", 5) == 5


def test_database_without_file(tmp_path: Path):
    db = Database(tmp_path / "absent.db")
    assert db.exists is False
    assert db.query("SELECT 1") == []
    assert db.scalar("SELECT 1") is None
    assert db.recover_running_jobs(now_iso()) == 0


def test_event_subscriber():
    subscriber = Subscriber(limit_bytes=10)
    assert subscriber.push(b"12345") is True
    assert subscriber.pop(0.01) == b"12345"
    assert subscriber.pop(0.01) is None
    assert subscriber.push(b"12345678901") is False
    assert subscriber.overflowed is True
    assert subscriber.pop(0.01) is None
    assert subscriber.push(b"x") is False

    other = Subscriber()
    other.close()
    assert other.closed is True
    assert other.push(b"x") is False
    assert other.pop(0.01) is None


def test_event_hub():
    hub = EventHub(ring_size=2, max_subscribers=1)
    subscriber = hub.subscribe()
    hub.log("info", "one", extra="x")
    hub.progress("stage", 1, 2, "half")
    hub.progress("stage", 1, 2)
    hub.result("train", True, 0, {"a": 1})
    hub.result("train", False, 5, {"code": "x"})
    hub.heartbeat()
    assert hub.subscriber_count == 1
    assert len(hub.ring) == 2
    assert subscriber.pop(0.1) is not None
    with pytest.raises(CommandError):
        hub.subscribe()
    hub.unsubscribe(subscriber)
    assert hub.subscriber_count == 0
    assert encode({"event": "x"}).endswith(b"\n")


def test_job_log_with_and_without_hub(tmp_path: Path):
    hub = EventHub()
    path = tmp_path / "job.ndjson"
    log = JobLog(path, hub, "train")
    log.write("info", "hello", a=1)
    log.progress(1, 2, "half")
    log.close()
    assert "hello" in path.read_text(encoding="utf-8")
    assert hub.ring

    quiet = JobLog(tmp_path / "quiet.ndjson", None, "train")
    quiet.write("info", "silent")
    quiet.progress(1, 1)
    quiet.close()
    assert quiet.path.exists()

    with JobLog(tmp_path / "ctx.ndjson", None, "x") as scoped:
        scoped.write("info", "inside")
    assert scoped.path.exists()


def _service(tmp_path: Path) -> tuple[WorkspaceService, Layout]:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    return WorkspaceService(layout, config, EventHub()), layout


def test_workspace_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    service, layout = _service(tmp_path)
    paths = service.create("demo", "first")
    assert paths.metadata.is_file()
    assert service.existing("demo").name == "demo"
    adopted = service.create("demo", "second", if_exists=True)
    assert service.context("demo")["description"] == "first"
    assert adopted.name == "demo"
    with pytest.raises(CommandError):
        service.create("demo", "third")

    default = service.ensure_default()
    assert default.name == "default"
    assert service.ensure_default().name == "default"

    listing = service.list()
    assert listing["count"] == 2
    context = service.context("demo")
    assert context["is_default"] is False
    assert len(context["directories"]) == 9
    assert context["operations"]
    inventory = service.inventory("demo")
    assert inventory["total_files"] >= 1
    assert service.stage(paths).name == "empty"

    (paths.sub("data") / "a.csv").write_text("a\n1\n", encoding="utf-8")
    assert service.stage(paths).name == "has-data"
    assert any(op["available"] for op in service.operations(paths))
    files = service.files("demo")
    assert files["target"] == "data"
    assert [file["name"] for file in files["files"]] == ["data/a.csv"]
    with pytest.raises(CommandError):
        service.files("demo", "nope")

    paths.handoff.write_text("stub", encoding="utf-8")
    assert service.stage(paths).name == "preprocessed"

    (paths.sub("models") / "x.model").write_text("m", encoding="utf-8")
    assert service.stage(paths).name == "trained"

    database = service.database(paths)
    database.ensure_schema()
    database.upsert_model(
        {
            "hash": "a" * 64,
            "library": "sklearn",
            "algorithm": "knn",
            "created_at": now_iso(),
        }
    )
    database.commit_models(["a" * 64], now_iso())
    assert service.stage(paths).name == "committed"
    (paths.sub("infer/result") / "r.csv").write_text("x", encoding="utf-8")
    assert service.stage(paths).name == "scored"

    summary = service.remove("demo", force=True)
    assert summary["removed"] is True
    assert summary["files_removed"] >= 1

    service.create("guarded", "")
    (service.existing("guarded").sub("data") / "a.csv").write_text("a", encoding="utf-8")
    with pytest.raises(CommandError):
        service.remove("guarded")
    with pytest.raises(CommandError):
        service.remove("default")
    assert service.remove("guarded", force=True)["removed"] is True

    counting = service.create("counting", "")
    (counting.sub("data") / "a.csv").write_text("a", encoding="utf-8")
    (counting.sub("data") / ".tmp-junk").write_text("x", encoding="utf-8")
    counting_tmp = counting.root / "meta" / "tmp"
    counting_tmp.mkdir(parents=True, exist_ok=True)
    (counting_tmp / "leftover.bin").write_bytes(b"\x00")
    assert service.inventory("counting")["blocking_files"] == 1
    assert service.remove("counting", force=True)["removed"] is True

    links = service.create("links", "")
    (links.sub("data") / "real.csv").write_text("a", encoding="utf-8")
    (links.sub("data") / "link.csv").write_text("a", encoding="utf-8")
    original_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: self.name == "link.csv" or original_is_symlink(self),
    )
    assert [file["name"] for file in service.files("links")["files"]] == [
        "data/real.csv"
    ]
    assert service.inventory("links")["blocking_files"] == 1
    assert service.remove("links", force=True)["removed"] is True

    junction = service.create("junction", "")
    (junction.sub("data") / "real.csv").write_text("a", encoding="utf-8")
    peek = junction.sub("data") / "peek"
    peek.mkdir()
    (peek / "outside.csv").write_text("a", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)

    def is_peek(self):
        return self == peek or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_peek, raising=False)
        assert [file["name"] for file in service.files("junction")["files"]] == [
            "data/real.csv"
        ]
        listing = service.inventory("junction")
        assert listing["directories"]["data"]["file_count"] == 1
        assert listing["blocking_files"] == 1
    assert service.remove("junction", force=True)["removed"] is True

    odd = service.create("odd", "")
    (odd.sub("data") / "real.csv").write_text("a", encoding="utf-8")
    (odd.sub("data") / "pipe.bin").write_text("x", encoding="utf-8")
    original_is_file = Path.is_file
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Path,
            "is_file",
            lambda self: False if self.name == "pipe.bin" else original_is_file(self),
        )
        assert [file["name"] for file in service.files("odd")["files"]] == [
            "data/real.csv"
        ]
        listing = service.inventory("odd")
        assert listing["directories"]["data"]["file_count"] == 1
        assert listing["blocking_files"] == 1
    assert service.remove("odd", force=True)["removed"] is True

    scratch = service.create("scratch", "")
    tmp_dir = scratch.root / "meta" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "leftover.bin").write_bytes(b"\x00")
    summary = service.remove("scratch")
    assert summary["removed"] is True
    assert summary["files_removed"] >= 1


def test_workspace_service_metadata_errors(tmp_path: Path):
    service, _ = _service(tmp_path)
    paths = service.create("demo", "first")
    paths.metadata.write_text("{bad", encoding="utf-8")
    # A half-written file must not hide the workspace: it reads as absent and
    # the next access rebuilds it.
    context = service.context("demo")
    assert context["description"] == "workspace demo"
    assert context["has_metadata"] is True
    assert json.loads(paths.metadata.read_text(encoding="utf-8"))["name"] == "demo"

    missing = service.layout.workspace("orphan")
    missing.root.mkdir(parents=True, exist_ok=True)
    context = service.context("orphan")
    assert context["has_metadata"] is True


def test_workspace_copy_refuses_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    service, layout = _service(tmp_path)
    clean = service.create("clean", "")
    (clean.sub("data") / "a.csv").write_text("a", encoding="utf-8")
    clone = service.copy("clean", "clean-copy")
    assert (clone.sub("data") / "a.csv").is_file()

    source = service.create("source", "")
    (source.sub("data") / "real.csv").write_text("a", encoding="utf-8")
    peek = source.sub("data") / "peek"
    peek.mkdir()
    (peek / "outside.csv").write_text("a", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)

    def is_peek(self):
        return self == peek or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_peek, raising=False)
        with pytest.raises(CommandError) as error:
            service.copy("source", "source-copy")
        assert "junction" in error.value.message
    # The refused clone must not exist: a copy that walks the junction would
    # pull files from outside the workspace into the new one.
    assert not layout.workspace("source-copy").root.exists()

    linked = service.create("linked", "")
    (linked.sub("data") / "blocked.csv").write_text("a", encoding="utf-8")
    original_is_symlink = Path.is_symlink
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Path,
            "is_symlink",
            lambda self: self.name == "blocked.csv" or original_is_symlink(self),
        )
        with pytest.raises(CommandError):
            service.copy("linked", "linked-copy")

    # A workspace whose own root is a junction would copy the tree it points at.
    rooted = service.create("rooted", "")
    (rooted.sub("data") / "inside.csv").write_text("a", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)

    def is_root(self):
        return self == rooted.root or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_root, raising=False)
        with pytest.raises(CommandError):
            service.copy("rooted", "rooted-copy")
    assert not layout.workspace("rooted-copy").root.exists()


def test_recovery_does_not_follow_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    service, _ = _service(tmp_path)
    paths = service.create("demo", "first")
    (paths.sub("meta/tmp") / "job").mkdir(parents=True, exist_ok=True)
    inside = paths.root / ".tmp-file"
    inside.write_text("x", encoding="utf-8")
    linked = paths.root / "linked"
    linked.mkdir()
    hidden = linked / ".tmp-hidden"
    hidden.write_text("x", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)

    def is_linked(self):
        return self == linked or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_linked, raising=False)
        result = service.recover()
    # ``rglob`` descended into the linked directory and deleted that leftover.
    assert result["tmp_removed"] == 2
    assert hidden.is_file()
    assert not inside.exists()


def test_recovery_skips_a_linked_workspace_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    service, _ = _service(tmp_path)
    paths = service.create("demo", "first")
    leftover = paths.root / ".tmp-file"
    leftover.write_text("x", encoding="utf-8")
    database = service.database(paths)
    database.ensure_schema()
    database.insert_job("j", "train", "", now_iso(), {}, "log/j.ndjson")
    original_is_junction = getattr(Path, "is_junction", None)

    def is_root(self):
        return self == paths.root or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_root, raising=False)
        result = service.recover()
    # A linked root belongs to a tree outside the data root: sweeping it would
    # delete files and fail jobs there.
    assert result == {"tmp_removed": 0, "jobs_failed": 0}
    assert leftover.is_file()
    assert database.job("j")["status"] == "running"


def test_recovery(tmp_path: Path):
    service, _ = _service(tmp_path)
    paths = service.create("demo", "first")
    (paths.sub("meta/tmp") / "job").mkdir(parents=True, exist_ok=True)
    (paths.root / ".tmp-file").write_text("x", encoding="utf-8")
    database = service.database(paths)
    database.ensure_schema()
    database.insert_job("j", "train", "", now_iso(), {}, "log/j.ndjson")
    result = service.recover()
    assert result["jobs_failed"] == 1
    assert result["tmp_removed"] >= 2
    assert not (paths.sub("meta/tmp") / "job").exists()


def test_job_scope_success_and_failure(tmp_path: Path):
    service, _ = _service(tmp_path)
    service.create("demo", "first")
    with job_scope(
        service=service,
        name="demo",
        operation="train",
        action="run",
        params={"a": 1},
    ) as job:
        job.log("info", "working")
        job.progress(1, 2, "half")
        payload = job.succeed({"result": 1})
    assert payload["job_id"] == job.job_id
    assert payload["duration_ms"] >= 0
    stored = service.database(service.existing("demo")).job(job.job_id)
    assert stored["status"] == "succeeded"

    with pytest.raises(CommandError):
        with job_scope(
            service=service,
            name="demo",
            operation="train",
            action="run",
            params={},
        ) as failing:
            raise CommandError(ErrorCode.kTrainingFailed, "boom")
    failed = service.database(service.existing("demo")).job(failing.job_id)
    assert failed["status"] == "failed"

    with pytest.raises(RuntimeError):
        with job_scope(
            service=service,
            name="demo",
            operation="train",
            action="run",
            params={},
        ) as broken:
            raise RuntimeError("exploded")
    assert (
        service.database(service.existing("demo")).job(broken.job_id)["error_code"]
        == "kInternal"
    )


@pytest.mark.parametrize(
    "spec,raw,expected",
    [
        (ParamSpec("a", "integer"), "3", 3),
        (ParamSpec("a", "integer"), 3.0, 3),
        (ParamSpec("a", "number"), 2, 2.0),
        (ParamSpec("a", "number"), "2.5", 2.5),
        (ParamSpec("a", "boolean"), "on", True),
        (ParamSpec("a", "boolean"), 0, False),
        (ParamSpec("a", "string-list"), "x", ["x"]),
        (ParamSpec("a", "string-list"), ["x", 1], ["x", "1"]),
        (ParamSpec("a", "json"), {"k": 1}, {"k": 1}),
        (ParamSpec("a", "string", choices=("x",)), "x", "x"),
    ],
)
def test_param_spec_coercion(spec, raw, expected):
    assert spec.coerce(raw) == expected


@pytest.mark.parametrize(
    "spec,raw",
    [
        (ParamSpec("a", "integer"), True),
        (ParamSpec("a", "integer"), "x"),
        (ParamSpec("a", "integer", minimum=2), 1),
        (ParamSpec("a", "number"), "x"),
        (ParamSpec("a", "number", maximum=1), 2),
        (ParamSpec("a", "boolean"), "maybe"),
        (ParamSpec("a", "string-list"), 5),
        (ParamSpec("a", "string-list"), [{"a": 1}]),
        (ParamSpec("a", "string"), {"a": 1}),
        (ParamSpec("a", "string", choices=("x",)), "y"),
    ],
)
def test_param_spec_errors(spec, raw):
    with pytest.raises(CommandError):
        spec.coerce(raw)


def test_coerce_document():
    specs = [ParamSpec("a", "integer", required=True), ParamSpec("b", "boolean", default=False)]
    values, warnings = coerce_document(specs, {"a": "1"}, context="step", strict=True)
    assert values == {"a": 1, "b": False}
    assert warnings == []
    with pytest.raises(CommandError):
        coerce_document(specs, {"b": 1}, context="step", strict=True)
    with pytest.raises(CommandError):
        coerce_document(specs, {"a": 1, "zzz": 1}, context="step", strict=True)
    with pytest.raises(CommandError):
        coerce_document(specs, [1], context="step", strict=True)
    values, warnings = coerce_document(specs, {"a": 1, "zzz": 1}, context="cmd", strict=False)
    assert warnings == ["unknown argument 'zzz' for cmd"]
    with pytest.raises(CommandError):
        coerce_document(specs, None, context="cmd", strict=False)
    assert find_spec(specs, "b").name == "b"
    assert find_spec(specs, "zzz") is None


def test_command_spec_binding():
    spec = CommandSpec(
        name="demo",
        summary="demo command",
        description="long description",
        aliases=("d",),
        positionals=(ArgSpec("action", default="run"), ArgSpec("name", required=True)),
        options=(ParamSpec("force", "boolean", default=False), ParamSpec("set", "string-list")),
        scope_workspace=True,
        examples=({"args": {"workspace": "w"}, "note": "example"},),
    )
    document = spec.to_json()
    assert document["aliases"] == ["d"]
    assert document["synopsis"].startswith("demo [action] <name>")
    assert document["examples"][0]["note"] == "example"

    values, warnings = spec.bind({"workspace": "w", "name": "n", "force": True, "extra": 1})
    assert values["action"] == "run"
    assert values["force"] is True
    assert values["workspace"] == "w"
    assert warnings and "extra" in warnings[0]

    with pytest.raises(CommandError):
        spec.bind({"workspace": "w"})
    with pytest.raises(CommandError):
        spec.bind({"name": "n"})
    with pytest.raises(CommandError):
        spec.bind("nope")

    text = help_text([spec])
    assert "demo" in text
    detail = help_text([spec], "demo")
    assert "positional arguments" in detail and "options" in detail
    detail_alias = help_text([spec], "d")
    assert detail_alias == detail
    with pytest.raises(CommandError):
        help_text([spec], "ghost")
