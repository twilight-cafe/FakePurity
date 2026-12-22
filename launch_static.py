"""Start the FakeDream Python host with the static workbench UI."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
PYTHON_DIR = ROOT / "python"


def free_port(preferred: int = 8899) -> int:
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return 0


def main() -> int:
    if not STATIC.is_dir():
        print(f"FakeDream: static UI directory is missing: {STATIC}", file=sys.stderr)
        return 1
    data_root = Path(os.environ.get("FAKEDREAM_DATA_ROOT") or (ROOT / "fd_data")).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get("FAKEDREAM_PORT") or 0) or free_port()
    url = f"http://127.0.0.1:{port}/"
    if os.environ.get("FAKEDREAM_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
        def open_later() -> None:
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=open_later, daemon=True).start()

    sys.path.insert(0, str(PYTHON_DIR))
    from fakedream.cli import main as cli_main

    print(f"FakeDream serving {url} (static: {STATIC}, data: {data_root})", flush=True)
    args = [
        "-p", str(port),
        "--static-root", str(STATIC),
        "--data-root", str(data_root),
        "--no-log-file",
    ]
    return int(cli_main(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
