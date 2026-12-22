"""Meta-tests for scripts/hygiene.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from hygiene import (  # noqa: E402
    REQUIRED_PATTERNS,
    large_files,
    missing_patterns,
    tracked_but_ignored,
)

FIXTURES = SCRIPTS.parent / "build" / "quality-fixtures"


@pytest.fixture()
def repo():
    import shutil
    import uuid

    FIXTURES.mkdir(parents=True, exist_ok=True)
    root = FIXTURES / f"hygiene-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_missing_patterns_reports_every_absent_entry(tmp_path: Path) -> None:
    ignore = tmp_path / ".gitignore"
    ignore.write_text("\n".join(REQUIRED_PATTERNS[:-1]) + "\n", encoding="utf-8")
    assert missing_patterns(ignore) == [REQUIRED_PATTERNS[-1]]


def test_complete_gitignore_has_no_missing_patterns(tmp_path: Path) -> None:
    ignore = tmp_path / ".gitignore"
    ignore.write_text("\n".join(REQUIRED_PATTERNS) + "\n", encoding="utf-8")
    assert missing_patterns(ignore) == []


def test_tracked_but_ignored_is_detected(repo: Path) -> None:
    (repo / ".gitignore").write_text("build/\n", encoding="utf-8")
    (repo / "build").mkdir()
    (repo / "build" / "artifact.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "-f", "build/artifact.txt"], cwd=repo, check=True)
    assert tracked_but_ignored(repo) == ["build/artifact.txt"]


def test_large_file_is_detected(repo: Path) -> None:
    (repo / "big.txt").write_text("x" * 100, encoding="utf-8")
    subprocess.run(["git", "add", "big.txt"], cwd=repo, check=True)
    assert large_files(repo, 10)[0][0] == "big.txt"


def test_small_file_is_not_reported(repo: Path) -> None:
    (repo / "small.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "small.txt"], cwd=repo, check=True)
    assert large_files(repo, 1024) == []
