"""Make ``contract/`` importable as a source root for its own test suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Two suites compare the contract against the implementation: the error table
# imports ``fakedream.errors`` and the conformance suite starts the host.  The
# package path is appended rather than inserted so ``contract/tools`` keeps its
# own name.
PACKAGE = ROOT.parent / "python"
if str(PACKAGE) not in sys.path:
    sys.path.append(str(PACKAGE))
