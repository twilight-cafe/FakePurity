"""Meta-tests for scripts/mutation_probe.py.

The probe must kill a mutant that a test really covers, and must report a
mutant that no test covers as survived.  Both halves are asserted here.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from mutation_probe import find_mutants, probe  # noqa: E402

FIXTURES = SCRIPTS.parent / "build" / "quality-fixtures"


@pytest.fixture()
def workspace():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    case = FIXTURES / "mutation"
    shutil.rmtree(case, ignore_errors=True)
    case.mkdir(parents=True)
    yield case
    shutil.rmtree(case, ignore_errors=True)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_covered_mutant_is_killed(workspace: Path) -> None:
    source = write(workspace / "calc.py", "def add(a, b):\n    return a + b\n")
    write(
        workspace / "check.py",
        "import calc\n\nassert calc.add(2, 3) == 5\n",
    )
    command = f'"{sys.executable}" check.py'
    result = probe(workspace, source, command, limit=5, timeout=60)
    assert result["total"] == 1
    assert result["killed"] == 1
    assert result["score"] == 1.0
    assert source.read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"


def test_uncovered_mutant_survives(workspace: Path) -> None:
    source = write(workspace / "calc.py", "def sub(a, b):\n    return a - b\n")
    write(workspace / "check.py", "print('no test')\n")
    command = f'"{sys.executable}" -c "print(1)"'
    result = probe(workspace, source, command, limit=5, timeout=60)
    assert result["total"] == 1
    assert result["killed"] == 0
    assert result["score"] == 0.0
    assert source.read_text(encoding="utf-8") == "def sub(a, b):\n    return a - b\n"


def test_comments_and_limits_are_ignored(workspace: Path) -> None:
    source = write(
        workspace / "calc.py",
        "# a + b should not be mutated\n"
        "def add(a, b):\n"
        "    return a + b\n",
    )
    mutants = find_mutants(source, limit=1)
    assert len(mutants) == 1
    assert mutants[0].operator == "+->-"
    assert mutants[0].line == 2


def test_timeout_counts_as_detected(workspace: Path) -> None:
    source = write(workspace / "calc.py", "def add(a, b):\n    return a + b\n")
    command = f'"{sys.executable}" -c "import time; time.sleep(2)"'
    result = probe(workspace, source, command, limit=1, timeout=0.5)
    assert result["killed"] == 1
    assert result["score"] == 1.0
