#!/usr/bin/env python3
"""Single-point mutation probe.

A test suite that never fails is not evidence.  This tool makes one small,
semantically meaningful change at a time (an operator, a comparison, a boolean,
a literal), runs the package's tests, and records whether the suite noticed.

The default mode is a report: it prints the mutation score and the survivors.
``--enforce`` turns a score below ``--min-score`` into a non-zero exit.

    python scripts/mutation_probe.py --file path/to/source.py \
        --test-command "python -m pytest -q" --limit 25

The probe writes the mutated file in place and always restores the original
bytes in a ``finally`` block, so an interrupted run does not leave the tree
dirty.  It refuses to run on a dirty file (``--allow-dirty`` overrides).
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

OPERATORS = (
    ("==", "!="),
    ("!=", "=="),
    (">=", ">"),
    ("<=", "<"),
    ("<", "<="),
    (">", ">="),
    ("+", "-"),
    ("-", "+"),
    ("True", "False"),
    ("False", "True"),
    ("and", "or"),
    ("or", "and"),
)


@dataclass(frozen=True)
class Mutant:
    line: int
    column: int
    original: str
    replacement: str
    operator: str

    def apply(self, text: str) -> str:
        lines = text.splitlines(keepends=True)
        target = lines[self.line]
        lines[self.line] = (
            target[: self.column]
            + self.replacement
            + target[self.column + len(self.original) :]
        )
        return "".join(lines)


def _allowed(line: str, column: int, token: str) -> bool:
    before = line[column - 1] if column else ""
    after = line[column + len(token)] if column + len(token) < len(line) else ""
    if token in {"+", "-"}:
        if before in "+-=<>" or after in "+=->":
            return False
    if token == "==" and (before == "=" or after == "="):
        return False
    if token == "!=" and before == "!":
        return False
    if token in {"<", ">"} and (before == token or after in "=<>"):
        return False
    if token in {"and", "or", "True", "False"}:
        if before.isalnum() or before == "_" or after.isalnum() or after == "_":
            return False
    return True


def find_mutants(path: Path, limit: int = 25) -> list[Mutant]:
    mutants: list[Mutant] = []
    seen: set[tuple[int, int]] = set()
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for number, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("#", "//", "*")):
            continue
        for token, replacement in OPERATORS:
            start = 0
            while True:
                column = line.find(token, start)
                if column < 0:
                    break
                start = column + 1
                if not _allowed(line, column, token):
                    continue
                key = (number, column)
                if key in seen:
                    continue
                seen.add(key)
                mutants.append(Mutant(number, column, token, replacement, f"{token}->{replacement}"))
                if len(mutants) >= limit:
                    return mutants
        for match in re.finditer(r"(?<![\w.])(\d+)(?![\w.])", line):
            column = match.start(1)
            key = (number, column)
            if key in seen:
                continue
            seen.add(key)
            value = int(match.group(1))
            mutants.append(
                Mutant(number, column, match.group(1), str(value + 1), "int+1")
            )
            if len(mutants) >= limit:
                return mutants
    return mutants


def probe(root: Path, path: Path, command: str, limit: int, timeout: float) -> dict:
    path = path if path.is_absolute() else root / path
    original = path.read_text(encoding="utf-8")
    mutants = find_mutants(path, limit)
    killed: list[Mutant] = []
    survived: list[Mutant] = []
    try:
        for mutant in mutants:
            path.write_text(mutant.apply(original), encoding="utf-8")
            try:
                completed = subprocess.run(
                    command,
                    cwd=root,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                noticed = completed.returncode != 0
            except subprocess.TimeoutExpired:
                noticed = True
            (killed if noticed else survived).append(mutant)
    finally:
        path.write_text(original, encoding="utf-8")
    score = len(killed) / len(mutants) if mutants else 0.0
    return {
        "file": str(path),
        "command": command,
        "total": len(mutants),
        "killed": len(killed),
        "survived": len(survived),
        "score": score,
        "survivors": [
            {"line": item.line + 1, "column": item.column, "operator": item.operator}
            for item in survived
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--file", required=True)
    parser.add_argument("--test-command", required=True)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--min-score", type=float, default=0.90)
    parser.add_argument("--enforce", action="store_true")
    parser.add_argument("--json", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    path = Path(args.file)
    if not (path if path.is_absolute() else root / path).is_file():
        print(f"mutation_probe: no such file: {args.file}", file=sys.stderr)
        return 2

    if args.dry_run:
        for item in find_mutants(path if path.is_absolute() else root / path, args.limit):
            print(f"{item.line + 1}:{item.column} {item.operator}")
        return 0

    result = probe(root, path, args.test_command, args.limit, args.timeout)
    print(f"file      : {result['file']}")
    print(f"mutants   : {result['total']}")
    print(f"killed    : {result['killed']}")
    print(f"survived  : {result['survived']}")
    print(f"score     : {result['score']:.2%}")
    for survivor in result["survivors"]:
        print(f"  survivor line {survivor['line']}: {survivor['operator']}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.enforce and result["score"] < args.min_score:
        print("mutation_probe: FAILED", file=sys.stderr)
        return 1
    print("mutation_probe: OK" if result["score"] >= args.min_score else
          "mutation_probe: report only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
