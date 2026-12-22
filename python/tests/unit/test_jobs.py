"""Unit tests for cooperative job cancellation."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakedream.config import load_config
from fakedream.core import WorkspaceService, job_scope
from fakedream.errors import CommandError, ErrorCode
from fakedream.events import EventHub
from fakedream.jobs import JobHandle, JobRegistry
from fakedream.layout import Layout
from fakedream.logsetup import configure_logging


def _service(tmp_path: Path) -> WorkspaceService:
    layout = Layout(tmp_path / "fd_data")
    layout.ensure()
    config = load_config(data_root=layout.root, env={}, overrides={})
    logger = configure_logging(level="off", log_file=None, console=False)
    return WorkspaceService(layout, config, EventHub())


def test_registry_tracks_and_releases_handles():
    registry = JobRegistry()
    handle = registry.register("demo", "job-1")
    assert handle.requested is False
    assert registry.requested("demo", "job-1") is False
    assert registry.active("demo") is True
    assert registry.active("other") is False

    assert registry.cancel("demo", "job-1") is True
    assert handle.requested is True
    assert registry.requested("demo", "job-1") is True

    registry.release("demo", "job-1")
    assert registry.cancel("demo", "job-1") is False
    assert registry.requested("demo", "job-1") is False
    assert registry.active("demo") is False
    # Releasing a handle that is not registered is a no-op.
    registry.release("demo", "missing")


def test_copy_rejects_a_source_with_a_running_job(tmp_path: Path):
    service = _service(tmp_path)
    service.create("source", "first")
    service.jobs.register("source", "job-1")
    with pytest.raises(CommandError) as busy:
        service.copy("source", "target")
    assert busy.value.code is ErrorCode.kConflict
    assert "running job" in busy.value.message
    service.jobs.release("source", "job-1")
    assert service.copy("source", "target").name == "target"


def test_copy_keeps_the_source_description_and_rolls_back_failures(
    tmp_path: Path, monkeypatch
):
    service = _service(tmp_path)
    service.create("source", "original description")
    copied = service.copy("source", "target")
    assert copied.root.is_dir()
    metadata = service._read_metadata(copied)  # noqa: SLF001 - metadata assertion
    assert metadata["description"] == "original description"

    def explode(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("fakedream.core.shutil.copytree", explode)
    with pytest.raises(OSError):
        service.copy("source", "broken")
    assert not service.layout.workspace("broken").root.exists()


def test_copy_rejects_symbolic_links(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    service.create("source", "first")
    original = Path.is_symlink

    def fake_symlink(self: Path) -> bool:
        return self.name == "scripts" or original(self)

    monkeypatch.setattr(Path, "is_symlink", fake_symlink)
    with pytest.raises(CommandError) as links:
        service.copy("source", "target")
    assert links.value.code is ErrorCode.kConflict
    assert "symbolic links" in links.value.message
    assert not service.layout.workspace("target").root.exists()


def test_handle_checkpoint_raises_only_after_a_stop_request():
    handle = JobHandle(workspace="demo", job_id="job-1")
    handle.checkpoint()
    handle.cancel()
    with pytest.raises(CommandError) as stopped:
        handle.checkpoint()
    assert stopped.value.code is ErrorCode.kCancelled
    assert "job-1" in stopped.value.message


def test_job_scope_marks_a_stopped_job_cancelled(tmp_path: Path):
    service = _service(tmp_path)
    paths = service.create("demo", "first")
    database = service.database(paths)

    with pytest.raises(CommandError) as stopped:
        with job_scope(
            service=service,
            name="demo",
            operation="train",
            action="run",
            params={},
        ) as job:
            assert service.jobs.requested("demo", job.job_id) is False
            assert service.jobs.cancel("demo", job.job_id) is True
            assert service.jobs.requested("demo", job.job_id) is True
            job.checkpoint()

    assert stopped.value.code is ErrorCode.kCancelled
    assert database.job(job.job_id)["status"] == "cancelled"
    # The handle is released with the scope, so a late click is a 409, not a
    # silently accepted request against a finished job.
    assert service.jobs.requested("demo", job.job_id) is False


def test_job_scope_never_reports_a_stop_request_as_success(tmp_path: Path):
    service = _service(tmp_path)
    paths = service.create("demo", "first")
    database = service.database(paths)

    with pytest.raises(CommandError) as stopped:
        with job_scope(
            service=service,
            name="demo",
            operation="preprocess",
            action="run",
            params={},
        ) as job:
            service.jobs.cancel("demo", job.job_id)
            job.succeed({"rows": 1})

    assert stopped.value.code is ErrorCode.kCancelled
    assert database.job(job.job_id)["status"] == "cancelled"


def test_job_scope_cancels_the_implicit_success(tmp_path: Path):
    service = _service(tmp_path)
    paths = service.create("demo", "first")
    database = service.database(paths)

    with pytest.raises(CommandError) as stopped:
        with job_scope(
            service=service,
            name="demo",
            operation="train",
            action="run",
            params={},
        ) as job:
            service.jobs.cancel("demo", job.job_id)
            # The body just returns: __exit__ would have succeeded the job.

    assert stopped.value.code is ErrorCode.kCancelled
    assert database.job(job.job_id)["status"] == "cancelled"


def test_job_scope_marks_a_crash_after_a_stop_request_cancelled(tmp_path: Path):
    service = _service(tmp_path)
    paths = service.create("demo", "first")
    database = service.database(paths)

    with pytest.raises(RuntimeError):
        with job_scope(
            service=service,
            name="demo",
            operation="infer",
            action="",
            params={},
        ) as job:
            service.jobs.cancel("demo", job.job_id)
            raise RuntimeError("exploded while stopping")

    assert database.job(job.job_id)["status"] == "cancelled"
