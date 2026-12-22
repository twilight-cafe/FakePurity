"""``python -m fakedream`` starts the server."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main(sys.argv[1:]))
