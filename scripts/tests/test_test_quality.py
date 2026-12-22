"""Meta-tests for scripts/test_quality.py.

A gate that cannot fail is worse than no gate.  Each test builds a miniature
TypeScript package inside the repository (never in the user's temp directory) and
asserts that the checker reports the exact violation it is supposed to report.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from test_quality import Package, evaluate  # noqa: E402

FIXTURES = SCRIPTS.parent / "build" / "quality-fixtures"


@pytest.fixture()
def workspace():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    case = FIXTURES / "test-quality"
    shutil.rmtree(case, ignore_errors=True)
    case.mkdir(parents=True)
    yield case
    shutil.rmtree(case, ignore_errors=True)


def make_package(workspace: Path, production: str, tests: dict[str, str],
                 **overrides) -> Package:
    root = workspace / "pkg"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src" / "code.ts").write_text(production, encoding="utf-8")
    for name, body in tests.items():
        (root / "tests" / name).write_text(body, encoding="utf-8")
    options = dict(
        name="demo",
        root=root,
        production=("src",),
        test_dirs=("tests",),
        test_suffixes={".ts"},
        language="typescript",
        min_ratio=2.0,
        min_assertions=3.0,
    )
    options.update(overrides)
    return Package(**options)


def case(name: str, checks: int = 3) -> str:
    body = "\n".join(f"  expect(add({index}, 1)).toBe({index + 1});" for index in range(checks))
    return f'it("{name}", () => {{\n{body}\n}});\n'


PRODUCTION = "\n".join([
    "export function add(a: number, b: number): number {",
    "  return a + b;",
    "}",
    "",
    "export function sub(a: number, b: number): number {",
    "  return a - b;",
    "}",
])


def test_clean_package_has_no_violations(workspace: Path) -> None:
    package = make_package(
        workspace,
        PRODUCTION,
        {"test_add.ts": case("one") + case("two", 4)},
        min_ratio=0.5,
    )
    report = evaluate(package)
    assert report.violations == []
    assert report.cases == 2
    assert report.assertions == 7


def test_case_without_assertion_is_reported(workspace: Path) -> None:
    package = make_package(
        workspace,
        PRODUCTION,
        {"test_add.ts": 'it("empty", () => {\n  const unused = add(1, 2);\n});\n' + case("one")},
        min_ratio=0.5,
    )
    report = evaluate(package)
    assert any("without assertions" in item for item in report.violations)


def test_duplicate_bodies_are_reported(workspace: Path) -> None:
    duplicate = case("same") + case("same")
    package = make_package(workspace, PRODUCTION, {"test_add.ts": duplicate}, min_ratio=0.5)
    report = evaluate(package)
    assert report.duplicates == 1
    assert any("duplicate bodies" in item for item in report.violations)


def test_low_assertion_density_is_reported(workspace: Path) -> None:
    package = make_package(
        workspace,
        PRODUCTION,
        {"test_add.ts": case("one", 1) + case("two", 1)},
        min_ratio=0.5,
    )
    report = evaluate(package)
    assert report.density == 1.0
    assert any("assertions/case" in item for item in report.violations)


def test_ratio_below_minimum_is_reported(workspace: Path) -> None:
    package = make_package(
        workspace,
        PRODUCTION * 20,
        {"test_add.ts": case("one")},
    )
    report = evaluate(package)
    assert report.ratio < 2.0
    assert any("ratio" in item for item in report.violations)


def test_cloned_files_are_reported(workspace: Path) -> None:
    body = case("one") + case("two")
    package = make_package(
        workspace,
        PRODUCTION,
        {"test_a.ts": body, "test_b.ts": body},
        min_ratio=0.5,
    )
    report = evaluate(package)
    assert report.max_similarity == 1.0
    assert any("similarity" in item for item in report.violations)


def test_oversized_support_file_is_reported(workspace: Path) -> None:
    support = "\n".join(
        f"export function helper_{index}(): number {{ return {index}; }}" for index in range(40)
    ) + "\n"
    package = make_package(
        workspace,
        PRODUCTION,
        {"test_add.ts": case("one") + case("two"), "support.ts": support},
        min_ratio=0.1,
    )
    report = evaluate(package)
    assert report.support_share > 0.15
    assert any("support share" in item for item in report.violations)


def test_missing_package_is_skipped(workspace: Path) -> None:
    package = make_package(workspace, PRODUCTION, {"test_add.ts": case("one")})
    package.root = workspace / "does-not-exist"
    report = evaluate(package)
    assert report.violations == []
    assert report.production == 0
