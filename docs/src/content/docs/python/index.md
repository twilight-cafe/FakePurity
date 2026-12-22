---
title: Python workbench
description: Install and run the fakedream workbench, the five-minute tour, its design principles and package layout.
---

`python/` is the reference implementation of the FakeDream contract: a
single-tenant workbench that listens on the loopback interface and exposes
preprocessing, training, hyper-parameter search, commit and inference over HTTP.

| | |
|---|---|
| Python | 3.11+ |
| Server | stdlib `http.server` + `ThreadingHTTPServer` |
| Storage | pandas + SQLite (bookkeeping and hand-off) |
| Training | scikit-learn, LightGBM, XGBoost, PyTorch (CPU or CUDA) |
| Contract | version 1.0.0, described once in `contract/` |

## Install

The whole repository shares **one** virtual environment at its root — do not
create a second one inside `python/`.

```bash
cd <repository root>          # the directory with CMakeLists.txt
python -m venv .venv

# Windows
.venv\Scripts\python.exe -m pip install -r python/requirements.txt
# Linux / macOS
./.venv/bin/python -m pip install -r python/requirements.txt
```

`python/requirements.txt` is the only dependency manifest:
`numpy`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `torch`, `holidays`,
plus `pytest` and `pytest-cov` for the test suite.

PyTorch from PyPI is the CUDA build on Windows by default. For a CPU-only
install:

```bash
.venv/Scripts/python.exe -m pip install torch \
  --index-url https://download.pytorch.org/whl/cpu
```

## Run

All commands below are executed from `python/`:

```bash
cd python
../.venv/Scripts/python.exe -m fakedream --port 8899 --data-root ../fd_data
```

A successful start prints one JSON line to stdout:

```json
{"event":"ready","host":"127.0.0.1","port":8899,"data_root":"…/fd_data","pid":1234,"version":"1.0.0"}
```

The data root defaults to `fd_data/` next to the package; it is created when
missing. One process per data root, enforced by `fakedream.lock`. Full flags and
configuration are in [CLI and configuration](/python/cli/).

## Five-minute tour

```bash
BASE=http://127.0.0.1:8899

# 1. workspace + data
curl -s -X POST $BASE/v1/workspaces -H 'Content-Type: application/json' \
     -d '{"name":"demo"}'
curl -s -X POST "$BASE/v1/workspaces/demo/files?target=data&name=prices.csv" \
     -H 'Content-Type: application/octet-stream' --data-binary @prices.csv

# 2. preprocess: sort, calendar features, 3-row window, split by a column
curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"preprocess",
  "args":{"workspace":"demo","source":"prices.csv","label":"next_day_up",
          "ids":["symbol"],
          "steps":[{"type":"sort","params":{"by":["date","symbol"]}},
                   {"type":"date_cyclic","params":{"periods":["weekday","month"]}},
                   {"type":"window","params":{"n":3}},
                   {"type":"split","params":{"split":{"by":"column","column":"part",
                     "assign":{"train":"train","verify":"verify","test":"test"}}}}]}}'

# 3. two models in one call
curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"train",
  "args":{"workspace":"demo","algorithms":[
    {"library":"sklearn","algorithm":"logistic_regression"},
    {"library":"lightgbm","algorithm":"gbdt","params":{"n_estimators":200}}]}}'

# 4. search
curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"hyper-search",
  "args":{"workspace":"demo","library":"torch","algorithm":"lstm",
          "strategy":"perpetual-csa","trials":12,
          "space":{"hidden_size":{"min":8,"max":64,"step":8}}}}'

# 5. commit + infer
curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"commit","args":{"workspace":"demo","mode":"filter",
                             "filter_expression":"test.accuracy >= 0.6"}}'
curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"infer","args":{"workspace":"demo","table":"test",
                            "voting_strategy":"majority"}}'
```

The result lands in `fd_data/workspaces/demo/infer/result/<hash>.csv`: every
input column plus `model_prediction`.

## Design principles

**Two-step preprocessing.** `split` only cuts one dataset into train/verify/test
and writes it down; `transform` runs the same step chain on each split and builds
the window. The split decision and the per-split transformation can therefore be
re-run independently.

**Leak-free by default.** Scaling, filling, encoding and clipping fit on the
training split and are applied to the others (`fit_on="train"`). `fit_on="split"`
is available for a strictly within-dataset workflow.

**Windows keep a history.** `window=N` expands each feature into `N` columns,
oldest first; the last column is the row being predicted. Past labels are also
features by default, which is what makes `teacher_forcing` meaningful.

**Content-addressed artifacts.** Models, inference inputs and results are named
by SHA-256. Inference inputs and results are a no-op when their content repeats.
A model envelope records its microsecond `trained_at` and a unique `training_id`
in `meta`; both participate in the hash, so repeating a training run creates a
new model rather than overwriting the previous one.

**Isolation.** Every path a client can influence goes through `Layout`; `..`,
absolute escapes, symlinks and reserved device names are rejected. The only
cross-workspace channel is borrowing **models** for warm-up.

**User scripts are sandboxed.** A subprocess with `-I`, a minimal environment and
an audit hook: file access outside the job's temporary directory, writes
anywhere else, network, subprocesses and dynamic library loading are all refused;
a timeout kills the process.

## Package layout

```text
fakedream/
  cli.py             flags, configuration layering, process lock, banner
  config.py          the SETTINGS table: type, bounds, source
  errors.py          error codes (number and exit_code are the contract)
  events.py          NDJSON hub (ring replay + bounded queues)
  core.py            workspace service, stage ladder, job lifecycle, recovery
  layout.py          the single path-safety boundary
  db.py              SQLite bookkeeping
  data/              reading, type inference, splits, column mapping, window
  preprocess/        step catalogue, built-ins, date features, sandbox, pipeline
  train/             algorithm catalogue, adapters, metrics, model envelope
  search/            search space and seven strategies
  infer/             input resolution, window replay, voting, result writing
  http/              router, server, read-only views
sandbox_runner.py    subprocess runner for user scripts (audit hook lives here)
fd_utils.py          helpers a user script may import
tests/e2e/           50 end-to-end cases over real HTTP
tests/unit/          per-module branch coverage
```

## Capabilities

`GET /v1/capabilities` is the runtime truth: which algorithms can train and
predict, whether CUDA is available, which Python engine preprocessing uses, and the
row and time limits. A library that failed to import is reported with
`train: false` rather than silently disappearing from the list.

## Where to go next

- [CLI and configuration](/python/cli/) — flags, settings, precedence, exit codes.
- [Commands](/python/commands/) — all eleven commands as this implementation
  accepts them.
- [Preprocessing and scripts](/python/preprocessing/) — the 20 steps and the
  Python sandbox.
- [Training backends](/python/training/) — algorithms, parameters, metrics,
  model envelope.
- [Hyper-parameter search](/python/search/) and [Inference](/python/inference/).
- [Development and gates](/python/development/) — tests, coverage, adding a
  command or a step.
