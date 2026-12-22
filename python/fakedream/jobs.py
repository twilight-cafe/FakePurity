"""In-process registry for jobs that can be stopped by the user.

The command layer runs a job in the request thread.  Python cannot safely kill a
thread, so stopping is cooperative: the registry exposes a ``threading.Event``
and long-running code calls :meth:`JobHandle.checkpoint` at safe points.  The
preprocessing worker process is the exception: ``py_engine`` watches the same
event and terminates the subprocess directly.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .errors import cancelled


@dataclass
class JobHandle:
    workspace: str
    job_id: str

    def __post_init__(self) -> None:
        self.event = threading.Event()

    @property
    def requested(self) -> bool:
        return self.event.is_set()

    def cancel(self) -> None:
        self.event.set()

    def checkpoint(self) -> None:
        if self.event.is_set():
            raise cancelled(
                f"job '{self.job_id}' was stopped",
                "start the task again when you are ready",
            )


class JobRegistry:
    """Every running job in this server process, keyed by workspace and id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handles: dict[tuple[str, str], JobHandle] = {}

    def register(self, workspace: str, job_id: str) -> JobHandle:
        handle = JobHandle(workspace=workspace, job_id=job_id)
        with self._lock:
            self._handles[(workspace, job_id)] = handle
        return handle

    def release(self, workspace: str, job_id: str) -> None:
        with self._lock:
            self._handles.pop((workspace, job_id), None)

    def cancel(self, workspace: str, job_id: str) -> bool:
        with self._lock:
            handle = self._handles.get((workspace, job_id))
        if handle is None:
            return False
        handle.cancel()
        return True

    def requested(self, workspace: str, job_id: str) -> bool:
        with self._lock:
            handle = self._handles.get((workspace, job_id))
        return handle is not None and handle.requested

    def active(self, workspace: str) -> bool:
        """True while any job in this workspace is still registered."""

        with self._lock:
            return any(running == workspace for running, _job_id in self._handles)
