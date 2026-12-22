---
title: Architecture
description: How the Python host, the contract, the SDK and the console fit together, and which module owns each decision.
---

The repository has one engine and two clients. The Python host owns the data, the
models and the HTTP API; the SDK is the only client entry point, and the console
is an application built on it. There is no second engine, no WebAssembly build and
no cross-host model exchange: a request has exactly one implementation behind it.

## Layers

```text
              simple-web/ (React console)
                        │
              sdk/  (TypeScript, the only client entry point)
                        │ HTTP over 127.0.0.1
                        ▼
  Python host (python/fakedream/)
  ├ http/            routing, uploads, events, error envelopes
  ├ commands/        the eleven commands and their validation
  ├ preprocess/      Python script pipeline, one worker process per job
  ├ train/           sklearn · lightgbm · xgboost · torch
  ├ search/          random · grid · bayes · halving · annealing
  ├ infer/           batch prediction and voting
  └ SQLite + files under the data root
                        │
                    contract/  (commands · errors · capabilities · envelope · python)
```

## The process

`python -m fakedream` starts one process bound to `127.0.0.1`. It owns one data
root, one SQLite database and one lock, so two servers never write the same
workspace. Preprocessing runs in a child process (`sandbox_runner.py`) because a
user script can loop or allocate; training and inference run in-process.

Startup prints one JSON banner with the bound port — that is how the e2e suite and
the conformance tests discover an ephemeral server.

## The HTTP surface

Every route returns the same envelope: `{ok, data}` or `{ok, error, exit_code}`.
Routes are thin: they parse, call a command, and format the result. The eleven
commands are declared once in `python/fakedream/commands/spec.py`, which also
drives `GET /v1/commands` and `GET /v1/help`.

| Concern | Source |
|---|---|
| Routing and uploads | `python/fakedream/http/` |
| Command specs and handlers | `python/fakedream/commands/` |
| Error table | `python/fakedream/errors.py`, mirrored in `contract/errors.json` |
| Event stream | `python/fakedream/http/events.py`, NDJSON on `/v1/events` |

## Preprocessing

A preprocessing request is one chain of Python flows: a built-in flow implemented
on pandas in `python/fakedream/preprocess/`, a curated pandas operation from the
same catalogue, or a user Python script run in a worker sandbox. Exactly one
special `split` flow ends the chain and produces `train` / `verify` (and optionally
`test`); the sliding-window flow must run before it. The chain always starts from
the uploaded file, and the hand-off between preprocessing and training is one
`handoff.sqlite` file, replaced atomically on every run, so training never re-reads
the raw CSV and no intermediate split artefact is reused.

## Training, search and inference

Training dispatches on `(library, algorithm)`:

| Library | Algorithms | Model payload |
|---|---|---|
| `sklearn` | 9 tabular classifiers and regressors | `sklearn` |
| `lightgbm` | `gbdt`, `dart` | `lgbm_text` |
| `xgboost` | `gbdt` | `xgb_json` |
| `torch` | `lstm`, `gru`, `transformer`, `mamba`, `xlstm` | `torch` |

Hyper-parameter search is a strategy over the same trainer: it proposes
parameters, runs a trial, and records the metric. Commit picks the models to keep;
inference loads a committed model and writes its results under the workspace.

Every model file is a `fakedream-model/2` envelope: metadata, a payload descriptor
with its own SHA-256, and the payload encoded as base64 or text. The model
identity is the SHA-256 of the complete canonical envelope, including
`meta.trained_at` and `meta.training_id`; the trainer writes both so identical
data and parameters still create a distinct model on every run. The envelope is
validated on read (`python/fakedream/model_envelope.py`) — format, required keys,
payload kind, payload digest, byte count, window and the `python` host marker.

## Storage

```text
<data_root>/
  fakedream.db            SQLite (WAL)
  workspaces/<name>/      workspace.json · dataset.csv · scripts/
  models/<sha256>/        payload.bin + envelope.json
  .spool/<uuid>           upload scratch, removed when the request ends
  tmp/                    per-job temporary directory
```

`fakedream.db` is the only place derived state lives: splits, column mappings, Python
script hashes, model rows, inference rows and jobs. Directories hold artefacts;
the database holds the decisions.

## Where to look in the source

| Topic | Source |
|---|---|
| Client construction | `sdk/src/host.ts`, `sdk/src/client.ts` |
| HTTP transport | `sdk/src/http/transport.ts` |
| Console pages | `simple-web/src/pages/` |
| Command catalogue | `python/fakedream/commands/spec.py` |
| Python runtime | `python/fakedream/preprocess/py_worker.py`, `py_engine.py`, `pyscript.py` |
| pandas operations | `python/fakedream/preprocess/pandas_ops.py` |
| Model envelope | `python/fakedream/model_envelope.py` |
| Conformance suite | `contract/tests/test_conformance.py` |
