"""A single-writer lock for the data root.

Two servers sharing ``fd_data`` would interleave job rows and temporary files, so the
second one refuses to start.  The lock is an OS advisory lock on
``fd_data/fakedream.lock``, which the operating system releases even if the process
crashes - no stale-pid guessing needed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

WINDOWS = os.name == "nt"


class FileLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle: Optional[int] = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if WINDOWS:
                import msvcrt

                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover - POSIX branch
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(handle)
            return False
        os.write(handle, str(os.getpid()).encode("ascii"))
        os.lseek(handle, 0, os.SEEK_SET)
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            if WINDOWS:
                import msvcrt

                os.lseek(self._handle, 0, os.SEEK_SET)
                msvcrt.locking(self._handle, msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - POSIX branch
                import fcntl

                fcntl.flock(self._handle, fcntl.LOCK_UN)
        finally:
            os.close(self._handle)
            self._handle = None
