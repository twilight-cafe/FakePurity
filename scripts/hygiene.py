#!/usr/bin/env python3
"""Repository hygiene gate.

Four checks, all cheap and all able to fail:

1. no tracked file is also ignored (``git ls-files -ci --exclude-standard``);
2. a full build/test run leaves ``git status`` clean (``--expect-clean``);
3. ``.gitignore`` still contains the patterns the layout depends on;
4. no tracked file is larger than ``--max-size`` megabytes.

    python scripts/hygiene.py
    python scripts/hygiene.py --expect-clean
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATTERNS = (
    "__pycache__/",
    ".venv/",
    "build/",
    "node_modules/",
    "fd_data/",
    "coverage/",
    "simple-web/.e2e-data/",
    ".pytest_cache/",
    "!third_party/vendor/wheels/*.whl",
)

ALLOWED_LARGE = {
    # Dependency lock files are large but intentional; they are text and pinned.
    "docs/package-lock.json",
    "sdk/package-lock.json",
    "simple-web/package-lock.json",
}



def git(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)


def tracked_but_ignored(root: Path) -> list[str]:
    completed = git(root, "ls-files", "-ci", "--exclude-standard")
    return [line for line in completed.stdout.splitlines() if line.strip()]


def dirty_paths(root: Path) -> list[str]:
    completed = git(root, "status", "--porcelain")
    return [line for line in completed.stdout.splitlines() if line.strip()]


def ignored_patterns(path: Path) -> set[str]:
    patterns = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.add(line)
    return patterns


def missing_patterns(path: Path) -> list[str]:
    present = ignored_patterns(path)
    return [pattern for pattern in REQUIRED_PATTERNS if pattern not in present]


#: Build output and dependency trees that a non-git checkout must skip when the
#: file list comes from the filesystem instead of ``git ls-files``.
UNTRACKED_DIRECTORIES = {
    ".git", ".venv", "venv", "node_modules", "dist", "build", "coverage",
    ".pytest_cache", "__pycache__", ".astro", ".e2e-data", ".e2e-artifacts",
    ".runtime", "fd_data",
}


def is_git_work_tree(root: Path) -> bool:
    completed = git(root, "rev-parse", "--is-inside-work-tree")
    return completed.returncode == 0 and completed.stdout.strip() == "true"


def file_names(root: Path, *, tracked: bool) -> list[str]:
    if tracked:
        completed = git(root, "ls-files", "-z")
        return [name for name in completed.stdout.split("\0") if name]
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not any(part in UNTRACKED_DIRECTORIES for part in path.relative_to(root).parts)
    )


def large_files(root: Path, maximum: int, *, tracked: bool = True) -> list[tuple[str, int]]:
    names = file_names(root, tracked=tracked)
    big = []
    for name in names:
        if name in ALLOWED_LARGE:
            continue
        path = root / name
        if path.is_file() and path.stat().st_size > maximum:
            big.append((name, path.stat().st_size))
    return sorted(big, key=lambda item: item[1], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--max-size", type=int, default=5 * 1024 * 1024)
    parser.add_argument("--expect-clean", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    failures: list[str] = []
    tracked_files = is_git_work_tree(root)

    tracked = tracked_but_ignored(root) if tracked_files else []
    if tracked:
        failures.append("tracked files that are also ignored:\n  " + "\n  ".join(tracked))

    patterns = missing_patterns(root / ".gitignore")
    if patterns:
        failures.append("missing .gitignore patterns:\n  " + "\n  ".join(patterns))

    for name, size in large_files(root, args.max_size, tracked=tracked_files):
        failures.append(f"tracked file over {args.max_size // (1024 * 1024)} MiB: {name} ({size} bytes)")

    dirty = dirty_paths(root) if tracked_files else []
    if dirty and args.expect_clean:
        failures.append("working tree is not clean:\n  " + "\n  ".join(dirty))

    print(f"git metadata        : {'yes' if tracked_files else 'absent (filesystem scan)'}")
    print(f"tracked-but-ignored : {len(tracked)}")
    print(f"missing patterns    : {len(patterns)}")
    print(f"large tracked files : {len(large_files(root, args.max_size, tracked=tracked_files))}")
    print(f"dirty paths         : {len(dirty)}")

    for failure in failures:
        print(failure, file=sys.stderr)
    if failures and not args.report:
        print("hygiene: FAILED", file=sys.stderr)
        return 1
    print("hygiene: OK" if not failures else "hygiene: report only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
