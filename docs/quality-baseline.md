# Quality baseline (2.1)

Measured on 2026-10-24 at commit `24a036e` with `scripts/test_quality.py`.
This file records the numbers the migration starts from, the exact command that
produced them, and the two places where the previous 30x claim came from.

## Method

An **effective line** is a line that carries code.  Blank lines, `//` and
`/* */` comments (and `#` comments for Python) are not counted.  Python
docstrings are documentation and are not counted either.

The numerator is handwritten test code under `tests/`; generated data
(`tests/generated/`, `tests/matrix/`, `tests/fixtures/`, `tests/support/fixtures/`)
is not part of the numerator, because counting it is the defect this baseline
exists to expose.  The denominator is the code that ships with each package.

## Baseline

| package | production | handwritten tests | ratio | generated data |
|---|---:|---:|---:|---:|
| `libs/mamba` | 4,667 | 5,156 | 1.10x | 135,002 |
| `libs/xlstm` | 2,816 | 3,954 | 1.40x | 97,354 |
| `backend/` | 18,246 | 15,499 | 0.85x | 650,088 |
| `python/` | 10,138 | 6,915 | 0.68x | 310,261 |
| `sdk/` | 1,381 | 3,775 | 2.73x | 44,831 |
| **total** | **37,248** | **35,299** | **0.95x** | **1,237,536** |

To reach 2.0x at the current production size the repository is missing
**39,197** handwritten lines.

## Why the old gate said 30x

Two scripts included generated data in the numerator:

* `backend/scripts/test_ratio.py` — docstring: "generated data included";
* `python/scripts/check_test_ratio.py` — docstring: "deterministic generated
  fixtures that the suite actually reads".

The generated corpus is 1,237,536 lines (68 MB).  It is a single
`TEST_CASE` loop in the backend (650,088 lines, nine test cases) and a
`--rows 34000 # ratio sweep` table in `libs/mamba` (135,002 rows).  It proves
that a rule matches a reference on many random inputs, which is useful, but it
is not evidence of a 30x test suite.

The 2.1 plan removes the generated corpus and the generators that produce it.
Handwritten tests are the only tests that count and the only tests that remain.

## After removing the generated corpus (commit `9c438cc`)

The corpus and its five generators are gone.  Every package still reports
100% line coverage, which is the useful part of this measurement: the 1.24M
generated rows were redundant for line coverage.  They were differential
sampling, not the thing that made the lines run.

| package | production | handwritten tests | ratio | line coverage |
|---|---:|---:|---:|---:|
| `libs/mamba` | 4,667 | 5,030 | 1.08x | 100% (3,905/3,905) |
| `libs/xlstm` | 2,816 | 3,954 | 1.40x | 100% (2,053/2,053) |
| `backend/` | 18,246 | 15,499 | 0.85x | 100% (14,632/14,632) |
| `python/` | 10,138 | 6,750 | 0.67x | 100% (6,032 statements) |
| `sdk/` | 1,381 | 3,360 | 2.43x | 100% (lines, branches, functions) |
| **total** | **37,248** | **34,593** | **0.93x** | — |

The missing differential coverage is now a test-depth problem, not a
line-coverage problem: edge classes must be written by hand (see `PLAN.md`
§6.4).  The 2.1 target is unchanged: about 63,500 handwritten lines, 2.01x,
with at most 3,000 lines of targeted replacement.

## Test runtime (24-core Windows, coverage build)

The suite is sharded; the numbers below are wall-clock, not CPU time.

| step | before | after | how |
|---|---:|---:|---|
| `backend/` coverage run | 75 s | 19 s | `--jobs 8`: eight doctest ranges (`--order-by=rand --rand-seed`) in parallel, then one profile merge |
| `python/` suite under coverage | 130 s | 64 s | `scripts/run_coverage.py --jobs 8`: 307 node ids shuffled with a fixed seed, `coverage --parallel-mode`, one combine |
| `scripts/tests` | 37 s | 9 s | the timeout fixture no longer waits for a 30 s child after the shell is killed |
| `verify.ps1 -SkipBuild` | ~4 min | ~125 s | the three changes above |

Twelve Python shards gave 60 s instead of 64 s; the extra contention was not
worth it, so `--jobs 8` is the default.  The backend shards all write distinct
`.profraw` files (`%p` in the pattern) and are merged once, so coverage is still
measured over the whole suite.  Inside the Python suite,
`test_sandbox_errors` dropped from 8.4 s to 5.2 s by running its seven
independent sandbox failures concurrently; all seven assertions are unchanged.

## Reproduce

```powershell
# one table, all packages (report mode)
./.venv/Scripts/python.exe scripts/test_quality.py

# machine-readable
./.venv/Scripts/python.exe scripts/test_quality.py --json build/test-quality.json

# the same numbers, with the per-package gates applied
./.venv/Scripts/python.exe scripts/test_quality.py --enforce
```

## Current gate output

```
package       prod   tests   ratio  cases  assert  density    dup    sim  support
mamba         4667    5156   1.10x    165     621     3.76  0.0%   0.10    8.7%
xlstm         2816    3954   1.40x    210     753     3.59  1.0%   0.69    3.7%
backend      18246   15499   0.85x    944    4537     4.81  1.3%   0.13    1.3%
python       10138    6915   0.68x    256    1335     5.21  5.1%   0.15    0.0%
sdk           1381    3775   2.73x    298     641     2.15  6.7%   0.13    3.4%
TOTAL        37248   35299   0.95x
```

Known violations in report mode (they are the work, not a surprise):

* `backend/` and `python/` are below 2.0x;
* `xlstm` has a pair of test files at 0.69 8-gram similarity;
* `python` has 5.1% duplicate bodies and 22 cases without assertions;
* `sdk` has 6.7% duplicate bodies;
* `mamba` has 16 cases without assertions.

## Target (2.1)

| item | value |
|---|---:|
| production after the refactor | ~31,300 |
| handwritten tests | 63,500 (2.01x) |
| replacement allowance for the deleted corpus | +3,000 (2.12x ceiling) |
| generated data in the repository | 0 |
| generator scripts in the repository | 0 |

The 2.0x line is a floor, not a ceiling: a package may exceed it when the code
has more behaviours to pin down.  It must never be met by padding; the
`test_quality.py` duplication/similarity checks and `mutation_probe.py` exist to
make padding visible.
