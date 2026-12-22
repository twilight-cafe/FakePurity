---
title: Build and test
description: How to install the Python host, verify each TypeScript package, and run the contract and documentation suites.
---

There is no compiled artefact. "Building" means installing the Python host and
running the gates of the package you changed; every package keeps its own script,
and no root build overrides them.

## Prerequisites

| Tool | Minimum | Used for |
|---|---|---|
| Python | 3.11+ | the host, the gate scripts |
| Node.js | 22.23.4+ | `sdk/`, `simple-web/`, `docs/` |
| npm | 10+ | the three npm projects |

The Python dependencies are declared once, in `python/requirements.txt`. Two of
them are pinned on purpose: `lightgbm==4.7.0` and `xgboost==3.4.1` are the versions
whose text and JSON model payloads the contract fixtures were recorded with.

## Python host

```bash
python -m venv .venv
.venv/Scripts/pip install -r python/requirements.txt     # Windows
.venv/bin/pip install -r python/requirements.txt         # Linux / macOS

cd python && python -m fakedream --port 8899            # start the host
```

Offline machines can install the Python runtime from the committed wheel:

```bash
pip install --no-index --find-links third_party/vendor/wheels pandas==2.8
```

Tests and gates:

```bash
cd python
python scripts/run_coverage.py --jobs 8     # parallel shards, 100% line coverage
python scripts/check_test_ratio.py          # test/source ratio ratchet
```

## TypeScript SDK

```bash
cd sdk
npm ci
npm run verify     # typecheck → vitest coverage (100%) → ratio → build
```

## Web console

```bash
cd simple-web
npm ci
npm run typecheck
npm run build
```

Its Playwright suite starts the Python host itself on port 8901, using the
interpreter at `<repo>/.venv` (override it with `FD_PYTHON`) and a fresh data root
under `simple-web/.e2e-data/`:

```bash
cd simple-web
npx playwright install chrome
npm run test:e2e
```

## Contract

```bash
python -m pip install pytest pytest-cov
python -m pytest contract/tests -q \
  --cov=contract/tools --cov-branch --cov-fail-under=100
```

The conformance suite starts the real host, so it needs the Python dependencies
installed as well. It is the only suite that exercises the host through HTTP
rather than through a unit seam.

## Documentation site

```bash
cd docs
npm ci
npm run dev        # http://127.0.0.1:4321
npm run build      # static output in docs/dist/
```

## Repository-wide gates

```bash
python scripts/test_quality.py --enforce     # ratio, assertions, duplication
python scripts/hygiene.py                    # ignore rules and clean tree
python scripts/privacy_scan.py               # no personal paths in tracked files
```

`third_party/` holds one committed wheel and nothing else; there is no dependency
download step, no CMake configure and no compiler in the loop.
