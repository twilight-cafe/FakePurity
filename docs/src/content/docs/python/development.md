---
title: Development and gates
description: The Python package's test layout, coverage and ratio gates, generated fixtures, and how to add a command or a preprocessing step.
---

## Layout

```text
fakedream/
  cli.py             flags, configuration layering, process lock, banner
  config.py          SETTINGS table (type, bounds, source)
  errors.py          ErrorCode, HTTP status and exit-code mapping
  events.py          NDJSON hub: ring replay + bounded subscriber queues
  core.py            workspace service, stage ladder, job lifecycle, recovery
  layout.py          path safety: the only place that resolves client input
  db.py              SQLite schema and queries
  data/              read, infer types, split, map columns, build windows
  preprocess/        step catalogue, built-ins, date features, sandbox, pipeline
  train/             algorithm specs, adapters, metrics, envelope, torch models
  search/            space, seven strategies, runner
  infer/             input resolution, replay, voting, result files
  http/              router, server, read views
sandbox_runner.py    child process for user scripts (audit hook)
fd_utils.py          helpers importable from a user script
```

Two rules keep the package testable:

- `fakedream/__main__.py` is the only module excluded from coverage; everything
  else is exercised through `cli.start()`.
- Platform branches (POSIX locking) are marked `# pragma: no cover` at the
  branch, never excluded by file.

## Tests

```bash
cd python
../.venv/Scripts/python.exe -m pytest tests -q                  # all
../.venv/Scripts/python.exe -m pytest tests/e2e                # HTTP only
../.venv/Scripts/python.exe -m pytest tests/unit -q            # module level
../.venv/Scripts/python.exe -m pytest tests -q -k search        # one area
```

| Suite | Contents |
|---|---|
| `tests/e2e/` | non-overlapping cases against a real HTTP server: every command's happy path, the single-stage flow chain with an optional test split, sliding windows before the split, re-running from the raw upload, TSV with a custom delimiter, SQLite table selection, column roles, ordinal/target encoding, `fit_on`, user scripts with state and failure diagnostics, workspace isolation, parameter bounds, reproducible search, grid budget, `commit best`, weighted voting, result pagination, static console, event replay, restart recovery |
| `tests/unit/` | per-module branch coverage: error paths, type coercion, SQLite round trips, envelope handling, torch model shapes, HTTP write paths |

The e2e server is a real `Server` on port 0 inside the test process, with a
temporary data root; nothing is mocked at the HTTP boundary.

## Gates

```bash
python -m coverage run -m pytest tests -q
python -m coverage report              # fail_under = 100
python scripts/check_test_ratio.py     # ratchet test/source, 2.0x final
```

`pyproject.toml` owns both thresholds (`[tool.coverage.report] fail_under = 100`).
The ratio script counts physical lines, ignoring blanks and comment-only lines,
on both sides. Generated fixtures count as test code because the suite executes
them; that is why the ratio stays honest rather than being padded with empty
lines.

`scripts/check_test_ratio.py` prints both numbers and the current multiple; a
change that adds production code without tests fails it before the coverage gate
even runs.

## Generated fixtures

`python/tests/fixtures/generated/**` comes from:

```bash
python scripts/generate_test_fixtures.py
```

The generator writes model rows, job rows, inference rows and hand-off tables
with fixed seeds. Tests consume them to check pagination, filtering and view
contracts at realistic sizes. Edit the generator, never the output.

## Adding a command

1. Add a `CommandSpec` in `fakedream/commands/handlers.py` (name, summary,
   positionals, options, aliases, `scope_workspace`, examples).
2. Implement the handler and register it in `dispatch`.
3. `GET /v1/commands` and `/v1/help` update automatically — they are generated
   from the same specs.
4. Add an e2e test that calls it over HTTP, and update
   [this documentation](/python/commands/).

Argument binding and type coercion live in `fakedream/spec.py`; do not validate
inside the handler what the spec can express.

## Adding a preprocessing step

1. Register the step in `fakedream/preprocess/builtin.py` (name, summary, params)
   and implement it with pandas in `steps.py`.
2. `action=catalog` and the SDK types derive from the parameter specs.
3. Add a unit test for the transformation and an e2e case that runs it through a
   pipeline, including a `fit_on="split"` variant if it is fittable.
4. To expose a new raw pandas call, add an `Operation` to `pandas_ops.py` and a
   handwritten case to `tests/unit/test_pandas_ops.py`; the console picks it up
   from the catalogue without a UI change.

## Debugging

| Symptom | First place to look |
|---|---|
| a command returns 400 with a `detail` | the spec's parameter list vs the payload |
| a step fails | the job log `log/<job-id>.ndjson`; the failing step index is in the error |
| inference misses columns | the model's `columns` mapping vs the input header |
| a torch run is slow | `device` in `config`, and whether `torch.cuda.is_available()` is true |
| tests pass alone, fail together | the e2e server uses port 0 and a temp root; a leftover global is the usual cause |

`--log-level trace` plus `-a` gives per-request access lines and the full job log
without changing code.
