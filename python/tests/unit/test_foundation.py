"""Unit tests for errors, time, hashing, configuration, layout and locking."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from fakedream import VERSION, build_string
from fakedream.config import (
    SETTINGS,
    Setting,
    Config,
    default_config_path,
    env_name,
    load_config,
    write_settings,
)
from fakedream.errors import (
    CommandError,
    ErrorCode,
    algorithm_unavailable,
    cancelled,
    conflict,
    db_error,
    device_unavailable,
    error_envelope,
    http_status_for_error,
    inference_failed,
    internal,
    invalid,
    io_error,
    model_load_failed,
    not_found,
    not_implemented,
    parse_error,
    preprocess_failed,
    resource_limit,
    script_rejected,
    training_failed,
)
from fakedream.hashing import (
    digest_json,
    equal,
    is_hash,
    sha256_bytes,
    sha256_file,
    sha256_text,
    short_hex,
    stable_json,
    verify_hex,
)
from fakedream.layout import (
    DIRECTORY_KEYS,
    Layout,
    count_files,
    default_workspace_name,
    directory_summary,
    directory_totals,
    ensure_path_fits,
    is_link,
    ensure_relative,
    ensure_within,
    replace_with_retry,
    iter_temporary,
    safe_filename,
    validate_workspace_name,
    write_text_atomic,
)
from fakedream.locking import FileLock
from fakedream.logsetup import configure_logging
from fakedream.times import duration_ms, format_iso, new_job_id, now, now_iso, parse_iso
from fakedream.uploads import lookup, manifest_path, record


def test_build_identity():
    assert VERSION.count(".") == 2
    assert "FakeDream" in build_string()


@pytest.mark.parametrize(
    "factory,code,status,exit_code",
    [
        (invalid, ErrorCode.kInvalidArgument, 400, 2),
        (not_found, ErrorCode.kNotFound, 404, 3),
        (conflict, ErrorCode.kConflict, 409, 3),
        (parse_error, ErrorCode.kParseError, 400, 2),
        (io_error, ErrorCode.kIoError, 500, 4),
        (db_error, ErrorCode.kDatabaseError, 500, 4),
        (algorithm_unavailable, ErrorCode.kAlgorithmUnavailable, 409, 5),
        (training_failed, ErrorCode.kTrainingFailed, 422, 5),
        (cancelled, ErrorCode.kCancelled, 499, 6),
        (model_load_failed, ErrorCode.kModelLoadFailed, 422, 5),
        (inference_failed, ErrorCode.kInferenceFailed, 422, 5),
        (not_implemented, ErrorCode.kNotImplemented, 501, 5),
        (preprocess_failed, ErrorCode.kPreprocessFailed, 422, 5),
        (script_rejected, ErrorCode.kScriptRejected, 400, 5),
        (device_unavailable, ErrorCode.kDeviceUnavailable, 409, 5),
        (resource_limit, ErrorCode.kResourceLimitExceeded, 429, 5),
        (internal, ErrorCode.kInternal, 500, 5),
    ],
)
def test_error_codes(factory, code, status, exit_code):
    error = factory("message", "detail")
    assert error.code is code
    assert error.code.number == code.value[1]
    assert http_status_for_error(code) == status
    assert code.exit_code == exit_code
    document = error.to_error()
    assert document["code"] == code.code
    assert document["detail"] == "detail"
    envelope = error_envelope(error, command_path=True)
    assert envelope["exit_code"] == exit_code
    assert "detail" not in factory("plain").to_error()
    assert ErrorCode.kOk.exit_code == 0
    assert ErrorCode.kOk.http_status == 500


def test_times():
    stamp = now_iso()
    assert stamp[10] == "T"
    assert stamp[-6] in "+-" and stamp[-3] == ":"
    parsed = parse_iso(stamp)
    assert parsed.tzinfo is not None
    assert parse_iso("2024-01-02T03:04:05Z").timestamp() == parse_iso("2024-01-02T11:04:05+08:00").timestamp()
    assert parse_iso("2024-01-02T03:04:05").tzinfo is not None
    naive = __import__("datetime").datetime(2024, 1, 2, 3, 4, 5)
    assert format_iso(naive).startswith("2024-01-02T03:04:05")
    job = new_job_id("train")
    assert job.endswith("-train-" + job.rsplit("-", 1)[1])
    assert new_job_id("train", suffix="abcd").endswith("-abcd")
    start = now()
    time.sleep(0.01)
    assert duration_ms(start) >= 5
    assert duration_ms(start, start) == 0


def test_hashing(tmp_path: Path):
    payload = b"hello"
    assert sha256_bytes(payload) == sha256_text("hello")
    target = tmp_path / "file.bin"
    target.write_bytes(payload)
    assert sha256_file(target) == sha256_bytes(payload)
    assert is_hash("a" * 64) and not is_hash("A" * 64) and not is_hash("abc")
    assert stable_json({"b": 1, "a": [2]}) == '{"a":[2],"b":1}'
    assert digest_json({"a": 1}) == sha256_text('{"a":1}')

    class Number:
        def item(self):
            return 7

    assert stable_json({"n": Number()}) == '{"n":7}'
    with pytest.raises(TypeError):
        stable_json({"n": object()})
    assert len(short_hex(2)) == 4
    assert verify_hex("AbC") == "AbC"
    with pytest.raises(ValueError):
        verify_hex("")
    with pytest.raises(ValueError):
        verify_hex("zz")
    assert equal("a", "a")


@pytest.mark.parametrize(
    "kind,raw,expected",
    [
        ("integer", "5", 5),
        ("integer", 5.0, 5),
        ("integer", -3, -3),
        ("boolean", "yes", True),
        ("boolean", "off", False),
        ("boolean", 1, True),
        ("number", "1.5", 1.5),
        ("string", 5, "5"),
    ],
)
def test_setting_coercion(kind, raw, expected):
    spec = Setting(kind, None)
    assert spec.coerce(raw, "key") == expected


@pytest.mark.parametrize(
    "kind,raw",
    [
        ("integer", True),
        ("integer", "x"),
        ("integer", 1.5),
        # int(str) refuses more than 4300 digits; the setting parser must turn
        # that ValueError into a command error, not a 500.
        ("integer", "9" * 5000),
        ("boolean", "maybe"),
        ("boolean", 2),
        ("number", "x"),
        ("number", True),
        ("string", {}),
    ],
)
def test_setting_rejects(kind, raw):
    with pytest.raises(CommandError):
        Setting(kind, None).coerce(raw, "key")


def test_setting_bounds_and_choices():
    with pytest.raises(CommandError):
        Setting("integer", 0, minimum=1).coerce(0, "k")
    with pytest.raises(CommandError):
        Setting("integer", 0, maximum=10).coerce(11, "k")
    with pytest.raises(CommandError):
        Setting("string", "", choices=("a", "b")).coerce("c", "k")
    assert Setting("string", "", choices=("a",)).coerce("a", "k") == "a"


def test_config_defaults_and_lookup(tmp_path: Path):
    config = load_config(data_root=tmp_path, env={}, overrides={})
    assert config["server.port"] == 8899
    assert config.threads >= 1
    assert config.static_root is None
    assert config.device == "auto"
    assert config.file_path == default_config_path(tmp_path)
    assert config.config_file_read is False
    entries = {entry.key: entry for entry in config.entries()}
    assert entries["data_root"].value == str(tmp_path)
    assert config.lookup("server.port").value == 8899
    with pytest.raises(CommandError):
        config.lookup("nope")
    document = config.to_json()
    assert document["settings"]["server.port"] == 8899
    assert env_name("server.port") == "FAKEDREAM_SERVER_PORT"


def test_config_file_env_and_overrides(tmp_path: Path):
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps({"server": {"port": 9100}, "tool": {"threads": 3}}), encoding="utf-8"
    )
    config = load_config(
        data_root=tmp_path,
        config_path=path,
        env={"FAKEDREAM_SERVER_PORT": "9200"},
        overrides={"server.host": "localhost"},
    )
    assert config["server.port"] == 9200
    assert config["tool.threads"] == 3
    assert config["server.host"] == "localhost"
    sources = {entry.key: entry.source for entry in config.entries()}
    assert sources["server.port"] == "environment"
    assert sources["tool.threads"] == "file"
    assert sources["server.host"] == "command-line"
    assert sources["logging.level"] == "default"


def test_config_data_root_from_environment(tmp_path: Path):
    other = tmp_path / "elsewhere"
    config = load_config(
        data_root=tmp_path, env={"FAKEDREAM_DATA_ROOT": str(other)}, overrides={}
    )
    assert config.data_root == other.resolve()


def test_config_rejects_bad_files(tmp_path: Path):
    missing = tmp_path / "absent.json"
    with pytest.raises(CommandError):
        load_config(data_root=tmp_path, config_path=missing, env={}, overrides={})

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(CommandError) as error:
        load_config(data_root=tmp_path, config_path=broken, env={}, overrides={})
    assert error.value.code is ErrorCode.kParseError

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    with pytest.raises(CommandError):
        load_config(data_root=tmp_path, config_path=array, env={}, overrides={})

    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"nope": 1}), encoding="utf-8")
    with pytest.raises(CommandError):
        load_config(data_root=tmp_path, config_path=unknown, env={}, overrides={})

    empty = tmp_path / "empty.json"
    empty.write_text("   ", encoding="utf-8")
    config = load_config(data_root=tmp_path, config_path=empty, env={}, overrides={})
    assert config.config_file_read is True


def test_write_settings(tmp_path: Path):
    path = tmp_path / "config" / "fakedream.json"
    document = write_settings(path, ["logging.level=debug", "tool.threads=2"])
    assert path.is_file()
    assert len(document["applied"]) == 2
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["logging"]["level"] == "debug"
    write_settings(path, ["server.port=9000"])
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["server"]["port"] == 9000
    assert reloaded["logging"]["level"] == "debug"

    with pytest.raises(CommandError):
        write_settings(path, ["broken"])
    with pytest.raises(CommandError):
        write_settings(path, ["nope.nope=1"])
    with pytest.raises(CommandError):
        write_settings(path, ["server.port=999999"])

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(CommandError) as error:
        write_settings(broken, ["server.port=1"])
    assert error.value.code is ErrorCode.kParseError

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    with pytest.raises(CommandError):
        write_settings(array, ["server.port=1"])


def test_config_object_directly(tmp_path: Path):
    config = Config(tmp_path, {key: spec.default for key, spec in SETTINGS.items()},
                    {key: "default" for key in SETTINGS}, None, False)
    assert config.get("server.port") == 8899
    assert config.get("nope", 1) == 1
    assert config.to_json()["config_file"] == ""
    assert config.static_root is None


def test_layout_paths(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    assert layout.workspaces_dir.is_dir()
    assert layout.lock_file.name == "fakedream.lock"
    assert layout.log_file.parent.name == "logs"
    assert layout.config_file.parent.name == "config"

    paths = layout.init_workspace("demo", "desc")
    for key in DIRECTORY_KEYS:
        assert paths.sub(key).is_dir()
    assert paths.metadata.parent.name == "meta"
    assert paths.database.name == "fakedream.db"
    assert paths.handoff.name == "handoff.sqlite"
    assert paths.split_state.name == "split.json"
    assert paths.staged.name == "staged.sqlite"
    assert paths.model_file("a" * 64).suffix == ".model"
    assert paths.evaluation_file("a" * 64).suffix == ".jsonl"
    assert paths.infer_input("a" * 64).name == f"{'a' * 64}.csv"
    assert paths.infer_result("a" * 64).parent.name == "result"
    assert paths.script_file("step.py").name == "step.py"
    assert paths.log_file("job").name == "job.ndjson"
    assert paths.tmp_job_dir("job").name == "job"

    assert layout.workspace_names() == ["demo"]
    assert layout.existing_workspace("demo").name == "demo"
    with pytest.raises(CommandError):
        layout.existing_workspace("ghost")

    data = paths.sub("data") / "prices.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    assert layout.dataset(paths, "prices.csv") == data.resolve()
    with pytest.raises(CommandError):
        layout.dataset(paths, "../prices.csv")
    with pytest.raises(CommandError):
        layout.dataset(paths, "absent.csv")
    assert layout.list_datasets(paths) == [data]
    assert layout.workspace_file(paths, "data/prices.csv") == data.resolve()
    with pytest.raises(CommandError):
        layout.workspace_file(paths, "data/absent.csv")
    with pytest.raises(CommandError):
        layout.require_within(paths.root, tmp_path / "absent")

    layout.remove_workspace("demo")
    assert not paths.root.exists()
    assert layout.workspace_names() == []


@pytest.mark.parametrize("name", ["demo", "A1_-", "x" * 64])
def test_workspace_name_ok(name):
    assert validate_workspace_name(name) == name


@pytest.mark.parametrize(
    "name", ["", " ", "a b", "a/b", "../x", "con", "NUL", "x" * 65, "name.", "name "]
)
def test_workspace_name_rejects(name):
    with pytest.raises(CommandError):
        validate_workspace_name(name)


def test_path_guards(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    assert ensure_within(base, base) == base.resolve()
    inside = base / "child.txt"
    inside.write_text("x", encoding="utf-8")
    assert ensure_within(base, inside) == inside.resolve()
    with pytest.raises(CommandError):
        ensure_within(base, tmp_path / "outside.txt")
    # A NUL byte in a client-supplied path makes ``os.stat`` raise ValueError on
    # POSIX; it must be rejected as bad input, not bubble up as a 500.
    with pytest.raises(CommandError):
        ensure_within(base, base / "bad\x00name.csv")

    assert ensure_relative("a/b.csv") == "a/b.csv"
    assert ensure_relative("a//b.csv") == "a/b.csv"
    for bad in ("", "/abs", "C:/x", "../x", "a/../../b", "a\x00b.csv", "a\nb.csv"):
        with pytest.raises(CommandError):
            ensure_relative(bad)

    assert safe_filename("../x.csv") == "x.csv"
    assert safe_filename("dir/x.csv") == "x.csv"
    for bad in (
        "",
        "..",
        "a<b.csv",
        "con",
        "a\x00b.csv",
        "a\nb.csv",
        "a\x7fb.csv",
        # Windows drops a trailing dot, so the name on disk would differ.
        "a.",
        # The startup sweep deletes everything with this prefix.
        ".tmp-prices.csv",
        # 255 bytes is the portable limit for one name component.
        "x" * 256,
    ):
        with pytest.raises(CommandError):
            safe_filename(bad)

    # A name at the limit is still accepted.
    assert len(safe_filename("x" * 251 + ".csv")) == 255


@pytest.mark.skipif(os.name != "nt", reason="MAX_PATH is a Windows limit")
def test_paths_beyond_max_path_are_rejected(tmp_path: Path):
    # Every component is fine; it is the total length that Windows refuses.
    deep = tmp_path
    for _ in range(5):
        deep = deep / ("d" * 40)
    with pytest.raises(CommandError) as error:
        ensure_path_fits(deep / "ok.csv")
    assert "characters long" in error.value.message
    ensure_path_fits(tmp_path / "ok.csv")


def test_a_file_name_plus_its_temporary_sibling_must_fit(tmp_path: Path):
    # ``safe_filename`` accepts a 255-byte name, but the atomic write's
    # ``.tmp-<name>.<token>`` sibling exceeds one component on POSIX, where the
    # total-path check never fires; the write used to raise OSError (a 500).
    with pytest.raises(CommandError) as error:
        ensure_path_fits(tmp_path / ("x" * 256))
    assert "bytes long" in error.value.message


def test_write_text_atomic_keeps_the_previous_file_on_failure(tmp_path: Path, monkeypatch):
    target = tmp_path / "meta" / "settings.json"
    write_text_atomic(target, '{"a": 1}\n')
    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert list(target.parent.glob(".tmp-*")) == []

    original_replace = Path.replace

    def failing_replace(self, other):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError):
        write_text_atomic(target, '{"a": 2}\n')
    monkeypatch.setattr(Path, "replace", original_replace)

    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert list(target.parent.glob(".tmp-*")) == []


def test_directory_summary_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    (paths.sub("data") / "a.csv").write_text("x", encoding="utf-8")
    (paths.sub("data") / "nested").mkdir()
    (paths.sub("data") / "nested" / "b.csv").write_text("y", encoding="utf-8")
    summary = directory_summary(paths)
    assert summary["data"]["file_count"] == 2
    assert summary["data"]["bytes"] >= 2
    assert summary["log"]["exists"] is True
    assert count_files(paths.sub("data")) == 2
    assert count_files(tmp_path / "absent") == 0

    original_is_symlink = Path.is_symlink
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Path,
            "is_symlink",
            lambda self: self == paths.sub("data") or original_is_symlink(self),
        )
        assert directory_summary(paths)["data"]["file_count"] == 0
        assert directory_totals(paths)["data"]["file_count"] == 0
        assert count_files(paths.sub("data")) == 0

    (paths.root / "meta" / "workspace.json").write_text("{}", encoding="utf-8")
    summary = directory_summary(paths)
    assert summary["meta"]["hidden_files"] == 1

    leftover = paths.root / ".tmp-file"
    leftover.write_text("x", encoding="utf-8")
    (paths.root / "meta" / "tmp" / "job").mkdir(parents=True, exist_ok=True)
    assert len(list(iter_temporary(paths))) == 2
    assert default_workspace_name() == "default"
    assert default_workspace_name(["x"]) == "x"


def test_iter_temporary_never_follows_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    linked = paths.root / "linked"
    linked.mkdir()
    (linked / ".tmp-hidden").write_text("x", encoding="utf-8")
    (paths.root / ".tmp-root").write_text("x", encoding="utf-8")
    spoofed = paths.root / ".tmp-file-link"
    spoofed.write_text("x", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)
    original_is_symlink = Path.is_symlink

    def is_linked(self):
        return self == linked or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", is_linked, raising=False)
        scoped.setattr(
            Path, "is_symlink", lambda self: self == spoofed or original_is_symlink(self)
        )
        assert [entry.name for entry in iter_temporary(paths)] == [".tmp-root"]
        scoped.setattr(
            Path, "is_junction", lambda self: self == paths.root or is_linked(self), raising=False
        )
        assert list(iter_temporary(paths)) == []


def test_is_link_recognises_symlinks_and_junctions(monkeypatch: pytest.MonkeyPatch):
    original_is_junction = getattr(Path, "is_junction", None)
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_symlink", lambda self: self.name == "link")
        scoped.setattr(
            Path,
            "is_junction",
            lambda self: self.name == "junction",
            raising=False,
        )
        assert is_link(Path("link")) is True
        assert is_link(Path("junction")) is True
        assert is_link(Path("plain")) is False

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", None, raising=False)
        assert is_link(Path("plain")) is False
    assert original_is_junction is getattr(Path, "is_junction", None)


def test_directory_views_skip_a_junction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    (paths.sub("data") / "open.csv").write_text("open", encoding="utf-8")
    junction = paths.sub("data") / "junction"
    junction.mkdir()
    (junction / "outside.csv").write_text("outside", encoding="utf-8")
    original_is_junction = getattr(Path, "is_junction", None)

    def marked(self):
        return self == junction or (
            original_is_junction(self) if original_is_junction is not None else False
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_junction", marked, raising=False)
        assert directory_summary(paths)["data"]["file_count"] == 1
        assert directory_totals(paths)["data"]["file_count"] == 1
        assert count_files(paths.sub("data")) == 1


def test_directory_totals_skips_unreadable_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    (paths.sub("data") / "open.csv").write_text("open", encoding="utf-8")
    blocked = paths.sub("data") / "blocked"
    blocked.mkdir()
    (blocked / "secret.csv").write_text("secret", encoding="utf-8")

    original_scandir = os.scandir

    def guarded(path):
        if Path(path) == blocked:
            raise PermissionError("blocked")
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", guarded)
    totals = directory_totals(paths)
    assert totals["data"]["file_count"] == 1
    assert totals["data"]["bytes"] == 4


def test_file_lock(tmp_path: Path):
    path = tmp_path / "fd_data" / "fakedream.lock"
    lock = FileLock(path)
    assert lock.acquire() is True
    assert path.exists()
    second = FileLock(path)
    assert second.acquire() is False
    lock.release()
    lock.release()
    assert second.acquire() is True
    second.release()


def test_upload_manifest(tmp_path: Path):
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    paths = layout.init_workspace("demo", "")
    digest = "a" * 64
    assert lookup(paths, digest) == ""
    record(paths, digest, "prices.csv")
    assert manifest_path(paths).is_file()
    assert lookup(paths, digest) == "prices.csv"
    record(paths, digest, "prices.csv")
    manifest_path(paths).write_text("{", encoding="utf-8")
    assert lookup(paths, digest, "fallback.csv") == "fallback.csv"
    manifest_path(paths).write_text("[]", encoding="utf-8")
    assert lookup(paths, digest) == ""


def test_logging_handlers(tmp_path: Path):
    logger = configure_logging(level="debug", log_file=tmp_path / "logs" / "x.log", console=False)
    assert logger.handlers
    logger.info("hello")
    assert (tmp_path / "logs" / "x.log").exists()
    silent = configure_logging(level="off", log_file=None, console=False)
    assert silent.handlers
    both = configure_logging(
        level="info", log_file=tmp_path / "logs" / "y.log", console=True, max_bytes=1024, max_files=2
    )
    assert len(both.handlers) == 2


def test_replace_with_retry_waits_out_a_windows_sharing_violation(
    tmp_path: Path, monkeypatch
):
    source = tmp_path / "a.tmp"
    target = tmp_path / "a"
    source.write_text("new", encoding="utf-8")
    target.write_text("old", encoding="utf-8")

    real = Path.replace
    attempts = {"count": 0}

    def flaky(self, other):
        attempts["count"] += 1
        if attempts["count"] < 3:
            # What Windows raises while a reader still holds the destination.
            raise PermissionError("sharing violation")
        return real(self, other)

    monkeypatch.setattr(Path, "replace", flaky)
    replace_with_retry(source, target)
    assert attempts["count"] == 3
    assert target.read_text(encoding="utf-8") == "new"
    assert not source.exists()

    monkeypatch.setattr(Path, "replace", real)


def test_replace_with_retry_gives_up_after_the_timeout(tmp_path: Path, monkeypatch):
    source = tmp_path / "a.tmp"
    target = tmp_path / "a"
    source.write_text("x", encoding="utf-8")

    def always_locked(self, other):
        raise PermissionError("still open")

    monkeypatch.setattr(Path, "replace", always_locked)
    with pytest.raises(PermissionError):
        replace_with_retry(source, target, timeout=0)
