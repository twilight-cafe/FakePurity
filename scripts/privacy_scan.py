#!/usr/bin/env python3
"""Privacy scan: personal paths, e-mail addresses and phone-like digit runs.

The repository is meant to be reproducible on another machine, so a tracked
file must not contain a path that only exists on the author's disk, nor a
personal contact.  Toolchain paths (``C:\\Program Files\\LLVM``) are not
personal data and are allowed.

    python scripts/privacy_scan.py
    python scripts/privacy_scan.py --report
    python scripts/privacy_scan.py --json build/privacy.json

Exit code is non-zero when a finding exists unless ``--report`` is given.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".gz", ".zip", ".7z",
    ".whl", ".wasm", ".dll", ".exe", ".lib", ".pyd", ".so", ".dylib", ".bin",
    ".woff", ".woff2", ".ttf", ".otf", ".mp4", ".webm", ".sqlite",
}

PATTERNS = (
    ("windows-path", re.compile(r"[A-Za-z]:[\\/](?:Users|Documents|Desktop|Files|home)[\\/]", re.I)),
    ("posix-home", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone-cn", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("phone-us", re.compile(r"(?<!\d)\d{3}[-.]\d{3}[-.]\d{4}(?!\d)")),
)

#: Directories that never hold hand-written source: dependency trees, build
#: output and test scratch.  The fallback walk prunes them so a checkout without
#: ``.git`` (a freshly unpacked archive) is scanned like a tracked tree.
IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", "node_modules", "dist", "build", "coverage",
    ".pytest_cache", "__pycache__", ".astro", ".e2e-data", ".e2e-artifacts",
    ".runtime", "fd_data",
}

#: Coverage writes ``.coverage.<host>.<pid>.<token>``; the token defeats a
#: suffix rule, so names starting with ``.coverage`` are skipped by prefix.
IGNORED_NAME_PREFIXES = (".coverage",)
IGNORED_FILE_NAMES = {".DS_Store", "Thumbs.db"}
IGNORED_SUFFIXES = {".log", ".profraw", ".pyc"}

ALLOWED_EMAIL_DOMAINS = {"example.com", "example.org", "example.net", "localhost"}
ALLOWED_EMAILS = {"test@example.com", "user@example.com", "noreply@example.com"}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str
    excerpt: str

    def render(self) -> str:
        return f"{self.path}:{self.line}: {self.kind}: {self.excerpt}"


def scan_text(relative: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for kind, pattern in PATTERNS:
            for match in pattern.finditer(line):
                value = match.group(0)
                if kind == "email":
                    domain = value.rsplit("@", 1)[-1].lower()
                    if value.lower() in ALLOWED_EMAILS or domain in ALLOWED_EMAIL_DOMAINS:
                        continue
                findings.append(Finding(relative, number, kind, value[:120]))
    return findings


def tracked_files(root: Path) -> list[Path]:
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.name not in IGNORED_FILE_NAMES
            and not path.name.startswith(IGNORED_NAME_PREFIXES)
            and path.suffix not in IGNORED_SUFFIXES
            and not any(part in IGNORED_DIRECTORIES for part in path.relative_to(root).parts)
        )
    names = [name for name in completed.stdout.decode("utf-8", "ignore").split("\0") if name]
    return [root / name for name in names]


def scan(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in tracked_files(root):
        if not path.is_file():
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 2 * 1024 * 1024:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        findings.extend(scan_text(path.relative_to(root).as_posix(), text))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--json", default="")
    parser.add_argument("--report", action="store_true",
                       help="print findings but exit zero")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    findings = scan(root)
    for finding in findings:
        print(finding.render())
    if args.json:
        Path(args.json).write_text(
            json.dumps([finding.__dict__ for finding in findings], indent=2),
            encoding="utf-8",
        )
    if findings:
        print(f"privacy_scan: {len(findings)} finding(s)", file=sys.stderr)
        if not args.report:
            return 1
    print("privacy_scan: OK" if not findings else "privacy_scan: report only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
