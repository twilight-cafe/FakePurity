"""NDJSON event fan-out used by ``GET /v1/events``.

A single :class:`EventHub` keeps a bounded ring of recent frames (so a late
subscriber still sees what just happened) and one bounded queue per subscriber.
A subscriber that stops reading is dropped instead of growing the server's memory.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Iterable, Optional

from .errors import resource_limit

QUEUE_BYTES = 1 << 20


def encode(event: dict[str, Any]) -> bytes:
    import json

    return (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


class Subscriber:
    """A bounded byte queue with a condition variable."""

    def __init__(self, limit_bytes: int = QUEUE_BYTES) -> None:
        self._limit = limit_bytes
        self._lines: deque[bytes] = deque()
        self._bytes = 0
        self._condition = threading.Condition()
        self._closed = False
        self._overflow = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def overflowed(self) -> bool:
        return self._overflow

    def push(self, line: bytes) -> bool:
        with self._condition:
            if self._closed:
                return False
            if self._bytes + len(line) > self._limit:
                self._overflow = True
                self._closed = True
                self._condition.notify_all()
                return False
            self._lines.append(line)
            self._bytes += len(line)
            self._condition.notify()
            return True

    def pop(self, timeout: float) -> Optional[bytes]:
        with self._condition:
            if not self._lines:
                if self._closed:
                    return None
                self._condition.wait(timeout)
            if self._lines:
                line = self._lines.popleft()
                self._bytes -= len(line)
                return line
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class EventHub:
    def __init__(self, *, ring_size: int = 200, max_subscribers: int = 3) -> None:
        self._ring: deque[dict[str, Any]] = deque(maxlen=max(0, ring_size))
        self._subscribers: set[Subscriber] = set()
        self._lock = threading.Lock()
        self._max_subscribers = max_subscribers

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def ring(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._ring)

    def publish(self, event: dict[str, Any]) -> None:
        line = encode(event)
        with self._lock:
            self._ring.append(event)
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            subscriber.push(line)

    def log(self, level: str, message: str, **fields: Any) -> None:
        event: dict[str, Any] = {"event": "log", "level": level, "message": message}
        if fields:
            event["fields"] = fields
        self.publish(event)

    def progress(
        self,
        stage: str,
        current: int,
        total: int,
        message: Optional[str] = None,
    ) -> None:
        event: dict[str, Any] = {
            "event": "progress",
            "stage": stage,
            "current": current,
            "total": total,
        }
        if message:
            event["message"] = message
        self.publish(event)

    def result(self, command: str, ok: bool, exit_code: int, payload: dict[str, Any]) -> None:
        event: dict[str, Any] = {
            "event": "result",
            "command": command,
            "ok": ok,
            "exit_code": exit_code,
        }
        if ok:
            event["data"] = payload
        else:
            event["error"] = payload
        self.publish(event)

    def subscribe(self) -> Subscriber:
        subscriber = Subscriber()
        with self._lock:
            if len(self._subscribers) >= self._max_subscribers:
                raise resource_limit(
                    "too many event subscribers",
                    "close another client or raise server.worker_threads",
                )
            self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: Subscriber) -> None:
        with self._lock:
            self._subscribers.discard(subscriber)
        subscriber.close()

    def replay(self) -> Iterable[dict[str, Any]]:
        return self.ring

    def heartbeat(self) -> None:
        self.publish({"event": "heartbeat"})


class JobLog:
    """Per-job NDJSON log file that mirrors what the hub publishes."""

    def __init__(self, path, hub: Optional[EventHub], stage: str) -> None:
        self.path = path
        self.hub = hub
        self.stage = stage
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, level: str, message: str, **fields: Any) -> None:
        event: dict[str, Any] = {
            "event": "log",
            "level": level,
            "message": message,
            "stage": self.stage,
        }
        if fields:
            event["fields"] = fields
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        event["at"] = stamp
        self._handle.write(
            __import__("json").dumps(event, ensure_ascii=False) + "\n"
        )
        self._handle.flush()
        if self.hub is not None:
            self.hub.publish({"event": "log", "level": level, "message": message, **({"fields": fields} if fields else {})})

    def progress(self, current: int, total: int, message: Optional[str] = None) -> None:
        if self.hub is not None:
            self.hub.progress(self.stage, current, total, message)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JobLog":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
