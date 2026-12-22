#!/usr/bin/env python3
"""Test-quality gate: effective lines, ratio, assertions, duplication, clones.

The gate is deliberately independent of the packages it measures.  It reads a
small declarative description of each package, counts *effective* lines (blank
lines and comments are not lines of code), and then answers five questions:

* is the handwritten test corpus at least ``--min-ratio`` times the production
  code?
* does every test case contain at least one assertion?
* are assertion counts per case above the package's floor?
* are test bodies duplicated (copy-paste) or near-duplicated (8-gram clones)?
* is the share of test-support helpers small enough to be plausible?

Run it in report mode while a migration is in progress and with ``--enforce``
once the numbers are honest.  ``--json`` writes the same report for tooling.

    python scripts/test_quality.py
    python scripts/test_quality.py --enforce
    python scripts/test_quality.py --json build/test-quality.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PY_SUFFIXES = {".py"}
TS_SUFFIXES = {".ts"}


@dataclass
class Package:
    name: str
    root: Path
    production: tuple[str, ...]
    test_dirs: tuple[str, ...]
    test_suffixes: set[str]
    language: str
    exclude: tuple[str, ...] = ()
    min_ratio: float = 2.0
    min_assertions: float = 2.0
    support_limit: float = 0.15
    duplicate_limit: float = 0.02
    similarity_limit: float = 0.60


@dataclass
class Report:
    name: str
    production: int = 0
    tests: int = 0
    cases: int = 0
    assertions: int = 0
    support: int = 0
    duplicates: int = 0
    max_similarity: float = 0.0
    files: int = 0
    violations: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return self.tests / self.production if self.production else 0.0

    @property
    def density(self) -> float:
        return self.assertions / self.cases if self.cases else 0.0

    @property
    def duplicate_share(self) -> float:
        return self.duplicates / self.cases if self.cases else 0.0

    @property
    def support_share(self) -> float:
        return self.support / self.tests if self.tests else 0.0


DEFAULT_PACKAGES = (
    Package(
        name="python",
        root=ROOT / "python",
        production=("fakedream", "fd_utils.py", "sandbox_runner.py"),
        test_dirs=("tests",),
        test_suffixes=PY_SUFFIXES,
        language="python",
        exclude=("fixtures/", ".runtime/", "__pycache__/"),
        min_ratio=2.0,
        min_assertions=2.0,
    ),
    Package(
        name="sdk",
        root=ROOT / "sdk",
        production=("src",),
        test_dirs=("tests",),
        test_suffixes=TS_SUFFIXES,
        language="typescript",
        exclude=("support/fixtures/",),
        min_ratio=2.0,
        min_assertions=2.0,
    ),
)


def effective_lines(path: Path, language: str) -> int:
    """Count lines that carry code; comments and blank lines do not count."""
    if language == "python":
        return _effective_python(path)
    return _effective_typescript(path)


def _effective_python(path: Path) -> int:
    count = 0
    in_triple = False
    triple = '"""'
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        if in_triple:
            if triple in line:
                in_triple = False
            continue
        if line.startswith('"""') or line.startswith("'''"):
            triple = line[:3]
            if line.count(triple) == 1:
                in_triple = True
            continue
        if line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].rstrip()
        if line:
            count += 1
    return count


def _effective_typescript(path: Path) -> int:
    count = 0
    in_block = False
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw
        if in_block:
            end = line.find("*/")
            if end < 0:
                continue
            line = line[end + 2 :]
            in_block = False
        while "/*" in line:
            start = line.find("/*")
            end = line.find("*/", start + 2)
            if end < 0:
                line = line[:start]
                in_block = True
                break
            line = line[:start] + line[end + 2 :]
        if "//" in line:
            line = line.split("//", 1)[0]
        if line.strip():
            count += 1
    return count

def _is_excluded(relative: str, patterns: tuple[str, ...]) -> bool:
    normalized = relative.replace(os.sep, "/")
    return any(pattern in normalized for pattern in patterns)


def _walk_files(root: Path, suffixes: set[str], exclude: tuple[str, ...]) -> list[Path]:
    if not root.is_dir():
        return []
    files = []
    for base, _, names in os.walk(root):
        for name in names:
            if Path(name).suffix not in suffixes:
                continue
            path = Path(base) / name
            relative = path.relative_to(root).as_posix()
            if _is_excluded(relative, exclude):
                continue
            files.append(path)
    return sorted(files)


def _collect(root: Path, targets: tuple[str, ...], suffixes: set[str],
             exclude: tuple[str, ...], language: str) -> tuple[int, int]:
    total = 0
    files = 0
    for target in targets:
        path = root / target
        if path.is_file():
            total += effective_lines(path, language)
            files += 1
            continue
        for item in _walk_files(path, suffixes, exclude):
            total += effective_lines(item, language)
            files += 1
    return total, files


def _python_cases(text: str) -> list[str]:
    """Function bodies of ``test_*`` functions, located with the AST.

    A line-based walk breaks on a triple-quoted Lua script that starts in
    column zero; the AST also keeps multiline strings, decorators and nested
    helper definitions attached to the case they belong to.
    """

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    cases: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            cases.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return cases


def _ts_cases(text: str) -> list[str]:
    lines = text.splitlines()
    cases = []
    index = 0
    pattern = re.compile(r"\b(?:it|test)\s*\(")
    while index < len(lines):
        if pattern.search(lines[index]):
            start = index
            depth = 0
            opened = False
            while index < len(lines):
                depth += lines[index].count("{") - lines[index].count("}")
                if "{" in lines[index]:
                    opened = True
                if opened and depth <= 0:
                    break
                index += 1
            cases.append("\n".join(lines[start : index + 1]))
        index += 1
    return cases


def extract_cases(path: Path, language: str) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if language == "python":
        return _python_cases(text)
    return _ts_cases(text)


ASSERTION_PATTERNS = {
    # `with pytest.raises(...)` asserts that the call raises; counting only
    # bare `assert` would report every such case as empty.
    "python": re.compile(r"(?m)^\s*assert\b|\bpytest\.raises\s*\("),
    "typescript": re.compile(r"\bexpect\s*\("),
}


def count_assertions(body: str, language: str) -> int:
    return len(ASSERTION_PATTERNS[language].findall(body))


def normalize(body: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"#[^\n]*", " ", text)
    text = re.sub(r'"(?:[^"\\]|\\.)*"', '"S"', text)
    text = re.sub(r"'(?:[^'\\]|\\.)*'", "'S'", text)
    text = re.sub(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b", "N", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def grams(text: str, size: int = 8) -> set[str]:
    tokens = re.findall(r"[A-Za-z_]\w*|[^\s]", text)
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def evaluate(package: Package) -> Report:
    report = Report(name=package.name)
    if not package.root.is_dir():
        return report

    report.production, _ = _collect(
        package.root, package.production, package.test_suffixes,
        package.exclude, package.language)
    report.tests, report.files = _collect(
        package.root, package.test_dirs, package.test_suffixes,
        package.exclude, package.language)

    bodies: list[tuple[Path, str]] = []
    for path in _walk_files(package.root, package.test_suffixes, package.exclude):
        if not any(str(path).startswith(str(package.root / item)) for item in package.test_dirs):
            continue
        relative = path.relative_to(package.root).as_posix()
        if "support" in relative.lower() or path.name.startswith("support"):
            report.support += effective_lines(path, package.language)
        for body in extract_cases(path, package.language):
            bodies.append((path, body))

    report.cases = len(bodies)
    report.assertions = sum(count_assertions(body, package.language) for _, body in bodies)

    seen: dict[str, int] = {}
    for _, body in bodies:
        digest = hashlib.sha256(normalize(body).encode("utf-8")).hexdigest()
        seen[digest] = seen.get(digest, 0) + 1
    report.duplicates = sum(count - 1 for count in seen.values() if count > 1)

    file_grams: dict[str, set[str]] = {}
    for path, body in bodies:
        normalized = normalize(body)
        if not normalized:
            continue
        key = path.relative_to(package.root).as_posix()
        file_grams.setdefault(key, set()).update(grams(normalized))
    keys = sorted(file_grams)
    best = 0.0
    for left in range(len(keys)):
        for right in range(left + 1, len(keys)):
            union = file_grams[keys[left]] | file_grams[keys[right]]
            if not union:
                continue
            score = len(file_grams[keys[left]] & file_grams[keys[right]]) / len(union)
            best = max(best, score)
    report.max_similarity = best

    if report.production == 0:
        report.violations.append("no production lines found")
    if report.ratio < package.min_ratio:
        report.violations.append(
            f"ratio {report.ratio:.2f}x < {package.min_ratio:.2f}x")
    if report.cases == 0:
        report.violations.append("no test cases found")
    if report.density < package.min_assertions:
        report.violations.append(
            f"assertions/case {report.density:.2f} < {package.min_assertions:.2f}")
    if report.duplicate_share > package.duplicate_limit:
        report.violations.append(
            f"duplicate bodies {report.duplicate_share:.1%} > {package.duplicate_limit:.0%}")
    if report.max_similarity > package.similarity_limit:
        report.violations.append(
            f"max 8-gram similarity {report.max_similarity:.2f} > {package.similarity_limit:.2f}")
    if report.support_share > package.support_limit:
        report.violations.append(
            f"support share {report.support_share:.1%} > {package.support_limit:.0%}")
    empty_cases = [body for _, body in bodies
                   if count_assertions(body, package.language) == 0]
    if empty_cases:
        report.violations.append(f"{len(empty_cases)} test case(s) without assertions")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enforce", action="store_true",
                       help="exit non-zero on violations (default: report only)")
    parser.add_argument("--ignore-ratio", action="store_true",
                       help="accept the documented ratio exception (see docs/quality.md); "
                            "every other gate is still enforced")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    reports = [evaluate(package) for package in DEFAULT_PACKAGES]
    if args.ignore_ratio:
        for item in reports:
            item.violations = [
                message for message in item.violations
                if not message.startswith("ratio ")]
    total_production = sum(item.production for item in reports)
    total_tests = sum(item.tests for item in reports)
    total_ratio = total_tests / total_production if total_production else 0.0

    print(f"{'package':10}{'prod':>8}{'tests':>8}{'ratio':>8}{'cases':>7}"
          f"{'assert':>8}{'density':>9}{'dup':>7}{'sim':>7}{'support':>9}")
    for item in reports:
        if item.production == 0 and item.tests == 0:
            print(f"{item.name:10}{'-':>8}{'-':>8}{'pending':>8}")
            continue
        print(f"{item.name:10}{item.production:>8}{item.tests:>8}{item.ratio:>7.2f}x"
              f"{item.cases:>7}{item.assertions:>8}{item.density:>9.2f}"
              f"{item.duplicate_share:>6.1%}{item.max_similarity:>7.2f}"
              f"{item.support_share:>8.1%}")
    print(f"{'TOTAL':10}{total_production:>8}{total_tests:>8}{total_ratio:>7.2f}x")

    violations = [(item.name, message) for item in reports for message in item.violations]
    if args.json:
        payload = {
            "total_production": total_production,
            "total_tests": total_tests,
            "total_ratio": total_ratio,
            "packages": [
                {
                    "name": item.name,
                    "production": item.production,
                    "tests": item.tests,
                    "ratio": item.ratio,
                    "cases": item.cases,
                    "assertions": item.assertions,
                    "density": item.density,
                    "duplicate_share": item.duplicate_share,
                    "max_similarity": item.max_similarity,
                    "support_share": item.support_share,
                    "violations": item.violations,
                }
                for item in reports
            ],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, message in violations:
        stream = sys.stderr if args.enforce else sys.stdout
        print(f"violation [{name}]: {message}", file=stream)
    if args.enforce and violations:
        print("test_quality: FAILED", file=sys.stderr)
        return 1
    print("test_quality: OK" if not violations else "test_quality: report only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
