# Notes for automated contributors

This repository has one engine (`python/`), two TypeScript clients (`sdk/`,
`simple-web/`) and one contract (`contract/`). The rules below keep them
independent *and* consistent; §4 lists the gates that check them mechanically.

## Ground rules

1. **One source of third-party dependencies.** Python dependencies are declared
   exactly once, in `python/requirements.txt`; the pinned LightGBM and XGBoost
   versions are part of the contract (model payload text and fixtures were
   recorded with them). Do not add a second manifest or install a package the
   manifest does not list.
2. **One Python environment.** `.venv` at the repository root. Do not create a
   second virtual environment.
3. **Each package keeps its own gates.** 100% coverage and a handwritten
   test/source ratio that ratchets towards 2.0x. The package script owns its
   floor; no package may lower it to make a change pass:

   | package | coverage | ratio |
   |---|---|---|
   | `python/` | `pytest --cov` (`fail_under = 100`) | `python/scripts/check_test_ratio.py` |
   | `sdk/` | vitest thresholds in `vitest.config.ts` | `sdk/scripts/check-test-ratio.mjs` |
   | `contract/` | `--cov=contract/tools --cov-fail-under=100` | repository gate |

   If a line is unreachable, delete the branch instead of excluding it.
4. **Tests are handwritten.** There is no test-data generator in this repository.
   If a case matters, write it in the test file with an explicit expected value.
5. **The contract is compared, not duplicated.** `contract/commands.json` is
   checked against the live `GET /v1/commands`; `contract/errors.json` is checked
   against the `ErrorCode` enum. Changing one side updates the other in the same
   change.
6. **Every option and route has an end-to-end case.** The session gate in
   `python/tests/conftest.py` fails when a declared option or a router entry was
   never used by the suite. Adding an option means adding a case to
   `python/tests/e2e/test_parameter_matrix.py` (or the suite it belongs to).
7. **Keep `.gitignore` honest, both directions.** After touching test scratch
   files: `git ls-files -ci --exclude-standard` must stay empty and
   `git status --short` must only show intended changes.
8. **No personal data.** No absolute user paths, mail addresses or phone-like
   digit runs in tracked files (`scripts/privacy_scan.py`).
9. **One engine.** There is no second host and no cross-host payload. Do not add
   a payload kind, capability field or command that only a hypothetical second
   implementation could use; the schemas reject them.

## Commands

```bash
# Python host
cd python && ../.venv/Scripts/python.exe scripts/run_coverage.py --jobs 8
cd python && ../.venv/Scripts/python.exe scripts/check_test_ratio.py

# TypeScript clients
cd sdk        && npm run verify     # typecheck, coverage, ratio, build
cd simple-web && npm run typecheck && npm run build

# Contract
python -m pytest contract/tests -q --cov=contract/tools --cov-branch --cov-fail-under=100

# Repository gates
python scripts/test_quality.py --enforce --ignore-ratio
python scripts/hygiene.py
python scripts/privacy_scan.py
```

## Layout decisions that are deliberate

* `python/` is a standalone distribution; nothing else imports it, and it imports
  nothing else from the repository.
* `sdk/` is the only client entry point. `simple-web/` imports the SDK and never
  calls `fetch` itself, so a wire change has exactly one place to land.
* `simple-web/` is private and versioned independently; it is not published.
* `contract/` holds data plus the tests that compare it to the host. It does not
  import `fakedream`.
* `docs/` is its own npm project; do not add a second one under it.
