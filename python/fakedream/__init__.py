"""FakeDream: a local, single-tenant machine-learning workbench served over HTTP.

The package is the whole product: ``python -m fakedream`` starts an HTTP server
bound to the loopback interface.  Every artefact lives under ``fd_data/`` next to
the package, and nothing outside that directory is ever read or written on behalf
of a request.
"""

from __future__ import annotations

VERSION = "2.1.0"
MAJOR, MINOR, PATCH = (int(part) for part in VERSION.split("."))

__all__ = ["VERSION", "MAJOR", "MINOR", "PATCH", "build_string"]


def build_string() -> str:
    """Human readable build identity, used by ``/v1/health`` and ``version``."""

    return f"FakeDream {VERSION} (Python, CPython)"
