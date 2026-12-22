#!/usr/bin/env python3
"""Run the Python suite in parallel shards, then combine coverage.

The suite is dominated by end-to-end tests that each start a real HTTP server.
They are independent (the server binds port 0 and every test gets its own
runtime directory), so individual test node ids can be distributed over a
handful of pytest processes.  Coverage is collected with ``--parallel-mode``
and combined once.

    python scripts/run_coverage.py --jobs 8
    python scripts/run_coverage.py --jobs 1      # serial fallback

The shuffle is seeded, so a failure is reproducible with the same shard count.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def collect_node_ids() -> list[str]:
    completed = subprocess.run(
        [PYTHON, "-m", "pytest", "--collect-only", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise SystemExit("run_coverage: pytest --collect-only failed\n"
                         + completed.stdout + completed.stderr)
    ids = [line.strip() for line in completed.stdout.splitlines()
           if line.startswith("tests/") and "::" in line]
    return ids


def partition(ids: list[str], jobs: int) -> list[list[str]]:
    shuffled = list(ids)
    random.Random(0).shuffle(shuffled)
    groups: list[list[str]] = [[] for _ in range(jobs)]
    for index, node in enumerate(shuffled):
        groups[index % jobs].append(node)
    return [group for group in groups if group]


def clean_coverage() -> None:
    for path in ROOT.glob(".coverage*"):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--keep-data", action="store_true")
    args = parser.parse_args()

    node_ids = collect_node_ids()
    if not node_ids:
        print("run_coverage: no tests collected", file=sys.stderr)
        return 1
    groups = partition(node_ids, max(1, args.jobs))
    clean_coverage()

    print(f"tests: {len(node_ids)}, shards: {len(groups)}")

    def run_shard(index: int, group: list[str]):
        # A parametrised module expands to thousands of node ids, and a Windows
        # command line is limited to 32767 characters.  The ids go into a small
        # shard script; pytest still runs each node id in its own process.
        script = ROOT / ".coverage-shards" / f"shard_{index}.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(
            "import pytest\n"
            "raise SystemExit(pytest.main([\n"
            + "".join(f"    {node!r},\n" for node in group)
            + "    '-q', '-p', 'no:cacheprovider',\n]))\n",
            encoding="utf-8",
        )
        command = [PYTHON, "-m", "coverage", "run", "--parallel-mode", str(script)]
        environment = dict(os.environ)
        environment["FD_PYTHON_COVERAGE"] = "1"
        environment["PYTHONPATH"] = (
            str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        )
        started = time.perf_counter()
        try:
            completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                       text=True, timeout=args.timeout,
                                       env=environment)
            return (index, group, completed.returncode,
                    completed.stdout + completed.stderr,
                    time.perf_counter() - started)
        except subprocess.TimeoutExpired as error:
            return (index, group, -1, str(error), time.perf_counter() - started)

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        results = list(pool.map(lambda pair: run_shard(pair[0], pair[1]),
                                enumerate(groups)))

    failures = []
    for index, group, code, output, elapsed in results:
        if code != 0:
            failures.append((index, output))
        else:
            print(f"shard {index}: {len(group)} tests, {elapsed:.1f}s")

    for index, output in failures:
        print(f"--- shard {index} failed ---", file=sys.stderr)
        print(output, file=sys.stderr)
    if failures:
        print("run_coverage: pytest failed", file=sys.stderr)
        return 1

    combine = subprocess.run([PYTHON, "-m", "coverage", "combine"],
                             cwd=ROOT, capture_output=True, text=True)
    shutil.rmtree(ROOT / ".coverage-shards", ignore_errors=True)
    if combine.returncode != 0:
        print(combine.stdout + combine.stderr, file=sys.stderr)
        return 1
    report = subprocess.run([PYTHON, "-m", "coverage", "report"], cwd=ROOT)
    if not args.keep_data:
        clean_coverage()
    return report.returncode


if __name__ == "__main__":
    sys.exit(main())
