"""Meta-tests for scripts/privacy_scan.py.

Sensitive-looking strings are assembled at runtime so that this file itself
does not contain a personal path, e-mail or phone number.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from privacy_scan import scan_text  # noqa: E402


def joined(*parts: str) -> str:
    return "".join(parts)


def kinds(text: str) -> set[str]:
    return {finding.kind for finding in scan_text("sample.txt", text)}


def test_windows_personal_path_is_found() -> None:
    assert "windows-path" in kinds(joined("root = D:", "/", "Users/", "alice/project\n"))
    assert "windows-path" in kinds(joined("root = C:", "\\", "Documents", "\\", "work\n"))


def test_posix_home_is_found() -> None:
    assert "posix-home" in kinds(joined("open('/", "home/", "alice/data.csv')\n"))
    assert "posix-home" in kinds(joined("open('/", "Users/", "alice/data.csv')\n"))


def test_email_is_found_but_examples_are_allowed() -> None:
    assert "email" not in kinds(joined("contact: alice@", "example.org\n"))
    assert "email" in kinds(joined("contact: alice@", "real-domain.dev\n"))


def test_phone_numbers_are_found() -> None:
    assert "phone-cn" in kinds(joined("call 138", "0013", "8000 now\n"))
    assert "phone-us" in kinds(joined("call 555-", "123-", "4567 now\n"))


def test_clean_text_has_no_findings() -> None:
    text = joined("build at C:", "/", "Program Files/LLVM/bin and run cmake\n")
    assert scan_text("clean.txt", text) == []


def test_finding_carries_location_and_excerpt() -> None:
    text = joined("first\nsecond D:", "/", "Files/data\n")
    findings = scan_text("docs/page.md", text)
    assert len(findings) == 1
    assert findings[0].line == 2
    assert findings[0].path == "docs/page.md"
    assert joined("D:", "/", "Files/") in findings[0].excerpt
