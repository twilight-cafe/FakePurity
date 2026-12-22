"""Keep the Python host corpus above its ratchet floor (2.0x is the final target)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_test_ratio.py"


def test_backend_test_line_ratio():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test/source ratio" in result.stdout
    assert "minimum 0.62x" in result.stdout
