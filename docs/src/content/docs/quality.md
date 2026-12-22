---
title: Quality gates
description: The coverage and test-quality rules each package enforces, what the repository-wide gate adds, and what none of them prove.
---

Every package owns its thresholds; the root scripts only aggregate. No threshold
is lowered silently: a package that cannot meet its floor keeps the number and
records the reason instead of editing it down.

| Package | Gate | What it enforces |
|---|---|---|
| `python/` | `scripts/run_coverage.py --jobs 8` | 100% line coverage (`fail_under = 100`) |
| `python/` | `scripts/check_test_ratio.py` | test/source ratio ratchet towards 2.0x |
| `sdk/` | `npm run verify` | typecheck, 100% statements/lines/functions, 2.0x ratio, build |
| `contract/` | `pytest contract/tests --cov=contract/tools --cov-fail-under=100` | schemas, fixtures, the tool package and live conformance |
| repository | `scripts/test_quality.py --enforce` | effective lines, assertions per case, duplicate bodies, 8-gram clones |
| repository | `scripts/hygiene.py` | ignore rules in both directions, clean tree, size ceiling |

The scripts print the authoritative numbers; this table explains what they mean.

## Coverage

The Python suite runs under `pytest --cov` and fails below 100%. The SDK runs
vitest with `lines`, `statements` and `functions` at 100. `contract/tools` is
measured separately from the host, so a schema helper that no test touches fails
the contract job rather than hiding behind the Python total.

Coverage is a floor, not a target: a new branch needs a test that reaches it, and
an unreachable line is deleted rather than excluded.

## Test quality

`scripts/test_quality.py` counts *effective* lines (blank and comment-only lines do
not count), then asks five questions per package:

- is the handwritten corpus at least `min_ratio` times the production code?
- does every test case contain at least one assertion?
- are assertions per case above the floor?
- are test bodies duplicated (copy-paste) or near-duplicated (8-gram)?
- is the share of test-support helpers small enough to be plausible?

The Python suite carries a large handwritten corpus and sits below the 2.0x floor;
the shortfall is recorded rather than hidden, so the repository gate runs with
`--ignore-ratio` while assertion density, duplication and clone checks stay
enforced. Running without `--ignore-ratio` reproduces the full gate.

## End-to-end surface gate

`python/tests/conftest.py` records every option sent through the command channel
and every HTTP request the suite makes. At session end it compares those records
with the command specs in `python/fakedream/commands/handlers.py` and with the
router table, and fails the run when a declared option or route was never
exercised:

```text
end-to-end surface gate: every declared option and route must be used
  hyper-search: options threads, time_limit_seconds
  route GET /v1/capabilities
```

`tests/e2e/test_parameter_matrix.py` supplies the behaviour for each parameter —
the valid values through their observable effect, the invalid ones through the
documented error code. The gate is skipped when the run does not collect the
whole `tests/e2e` directory, so a single-file run stays useful.

## What the gates do not prove

Line coverage says a line ran, not that its result was checked. The suites use
oracles instead of snapshots:

- **Numerics** against independent references and fixed fixtures recorded with the
  pinned LightGBM and XGBoost versions.
- **Contracts** against the live host: `contract/tests/test_conformance.py` starts
  the server and replays every fixture over HTTP.
- **Invariants** stated and tested directly: determinism for a fixed seed, split
  ratios that sum to one, digest stability, "same payload, same identity".
- **Failure paths**: corrupt envelopes, truncated payloads, unknown payload kinds,
  bad Python, out-of-range arguments, a lost workspace.

A new guard test is expected to fail when the thing it guards is broken; if
breaking the implementation leaves the test green, the test is not finished.

## Repository hygiene

```bash
git ls-files -ci --exclude-standard    # must print nothing
git status --short                     # only intended changes
python scripts/privacy_scan.py         # no absolute personal paths or contacts
```

Hygiene runs last, so it sees whatever the other gates left behind.
