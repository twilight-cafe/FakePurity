"""Fail when the Python host test corpus is below its ratchet floor.

Production scope: ``fakedream/**/*.py``, ``fd_utils.py`` and
``sandbox_runner.py``.  Test scope: hand-written files under ``tests/``.  The
floor ratchets towards the repository-wide 2.0x gate in scripts/test_quality.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINIMUM = 0.62
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".runtime", ".mypy_cache", ".ruff_cache"}


def line_count(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def production_files() -> list[Path]:
    files = list((ROOT / "fakedream").rglob("*.py"))
    files.extend([ROOT / "fd_utils.py", ROOT / "sandbox_runner.py"])
    return [path for path in files if path.is_file()]


def test_files() -> list[Path]:
    files = []
    for path in (ROOT / "tests").rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        files.append(path)
    return files


def main() -> int:
    production = production_files()
    tests = test_files()
    production_lines = sum(line_count(path) for path in production)
    test_lines = sum(line_count(path) for path in tests)
    ratio = test_lines / production_lines if production_lines else 0.0
    print(f"production files: {len(production)}")
    print(f"production lines: {production_lines}")
    print(f"test files: {len(tests)}")
    print(f"test lines: {test_lines}")
    print(f"test/source ratio: {ratio:.2f}x (minimum {MINIMUM:.2f}x)")
    if ratio < MINIMUM:
        print(
            f"test line ratio {ratio:.2f}x is below the required {MINIMUM:.2f}x; "
            "add real tests or generated fixtures used by the suite.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
