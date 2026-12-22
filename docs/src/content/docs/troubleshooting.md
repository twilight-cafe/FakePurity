---
title: Troubleshooting
description: The failures that actually happen when running the host, the SDK, the console and the gates — and what each one means.
---

## The host

**`OSError: [WinError 10048] only one usage of each socket address`**
Another process owns the port. Either stop it or let the host pick one:

```bash
python -m fakedream --port 0        # prints the bound port in the JSON banner
```

**`kScriptRejected` on a preprocessing script**
The script check refused it before it ran: a step is a module with `run(ctx, df)`,
imports are not allowed (pandas and numpy are injected as `pd` and `np`), and the
runtime only reads the job directory and the Python installation.

**`kAlgorithmUnavailable` for every `lightgbm` algorithm**
LightGBM failed to load (usually a missing VC runtime or a version mismatch).
`GET /v1/capabilities` reports `train: false` for the library; the host keeps
serving, it just cannot train that family.

**`model file … was written by the browser host`**
The envelope names a host this build does not read. Only `host: "python"` is
accepted; a file produced by another implementation must be re-exported, not
edited by hand.

**`model file … failed its digest check`**
The payload changed after the envelope was written. The digest covers the payload
bytes only; regenerate the model instead of patching the file.

**`kScriptRejected` with a line number**
The source check refused the module before it ran. The detail names the source,
line and message; the common cause is an `import` statement, which the sandbox
does not allow because `pd` and `np` are already injected.

**`kResourceLimitExceeded`**
The script hit the memory cap or the parent's time budget. Narrow the frame with
pandas slicing (`df[columns]`) or raise the limit in the job request, not in the
script.

## The environment

**The tests import the wrong package**
Run them from `python/`, not from the repository root, so `fakedream` resolves to
the checkout. `python -m pytest tests/...` from inside `python/` is the supported
form.

**`pip install -r python/requirements.txt` upgrades LightGBM or XGBoost**
They are pinned on purpose: the `lgbm_text` and `xgb_json` fixtures were recorded
with `4.7.0` and `3.4.1`. A different version changes the payload text and the
recorded probabilities no longer match.

## The clients

**The console cannot connect**
Start both with `python launch.py` from the repository root, or start the host
first (`python -m fakedream --port 8899`) and open the console with
`?backend=http://127.0.0.1:<port>`. There is no address field: the console calls
`GET /v1/health` on load, remembers the address, and otherwise offers only a
retry.

**`npm ci` in `simple-web/` fails on `fakedream-sdk`**
The SDK is a `file:` dependency. Build it once (`cd sdk && npm run build`) or run
`npm install` from `simple-web/`, which resolves the link.

**Playwright times out waiting for the workspace grid**
Its global setup starts the host from `<repo>/.venv` on port 8901. If that
interpreter is missing, the run fails before the first test; create the venv or
point the suite at one that has the requirements installed.

## The gates

**Coverage below 100%**
The Python suite fails under `--cov-fail-under=100` on purpose. Add a test that
reaches the branch, or delete the branch — an unreachable line is not excluded.

**`scripts/test_quality.py --enforce` fails on ratio**
The Python corpus sits below the 2.0x floor. The repository gate runs with
`--ignore-ratio`; assertion density, duplication and clone checks stay enforced.
`--enforce` without the flag reproduces the strict check.

**`git status` is not clean after a run**
Test runs write under `.runtime/`, `coverage/` and `.e2e-data/`, all ignored. A
tracked file that changes means a test writes into the tree; `scripts/hygiene.py`
reports the path.
